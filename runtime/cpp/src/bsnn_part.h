#pragma once
// One compiled SmolVLA part (BSNN context) with inputs / outputs addressed by tensor_name.
// Tensor layout (same rule as runtime/python/smolvla_bsnn.py): the last three ONNX dims are (D,H,W);
// NCHW (meta "WHD") stores [D][H][W] with W fastest, NHWC (meta "DWH") stores [H][W][D] with D fastest;
// attr.pitches[0..2] (fastest first) may pad a row.
#include <bsnn.h>

#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <map>
#include <string>
#include <vector>

struct TensorIO {
  bsnn_tensor_attr attr{};
  BSNN_MEM mem = nullptr;
  std::string name;
  float scale = 1.f;
  int esize = 1;  // bytes per element
  std::array<int, 3> dhw{1, 1, 1};
};

class BsnnPart {
 public:
  // shapes: ONNX shape of every tensor of this part, keyed by tensor_name
  BsnnPart(const std::string& meta, const std::map<std::string, std::vector<int>>& shapes) : meta_(meta) {
    if (!ok(bsnn_init(&ctx_, meta.c_str(), BSNN_FLAG_ENABLE_BUFFER_OUTSIDE, 0, BSNN_CORE_MASK_AUTO), "bsnn_init"))
      return;
    int ni = 0, no = 0;
    if (!ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &ni, sizeof(ni)), "query inputs") ||
        !ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &no, sizeof(no)), "query outputs"))
      return;
    std::vector<bsnn_tensor_attr> ia(ni), oa(no);
    if (!ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, ia.data(), ni * sizeof(bsnn_tensor_attr)), "in attr") ||
        !ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, oa.data(), no * sizeof(bsnn_tensor_attr)), "out attr"))
      return;
    // internal (scratch) memory is attached later with attach_internal(): all parts run one after another, so they
    // share one buffer (one buffer per part does not fit the C1200 CMA: 10 parts x up to 0.14 GB)
    if (!ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal_size_, sizeof(internal_size_)), "internal size"))
      return;
    for (int i = 0; i < ni; ++i) {
      TensorIO t = make(ia[i], shapes);
      if (!t.mem || !ok(bsnn_set_input_mem(ctx_, i, 0, t.mem), "set input")) return;
      // Clear input padding only. The device owns the output buffers until sync.
      if (!shapes.empty()) std::memset(t.mem->va, 0, ia[i].size);
      in_[t.name] = in_order_.size();
      in_order_.push_back(t);
    }
    for (int i = 0; i < no; ++i) {
      TensorIO t = make(oa[i], shapes);
      if (!t.mem || !ok(bsnn_set_output_mem(ctx_, i, 0, t.mem), "set output")) return;
      out_[t.name] = out_order_.size();
      out_order_.push_back(t);
    }
    loaded_ = true;  // the data unit is taken after the internal memory is set (bsnn aborts otherwise)
  }
  ~BsnnPart() {
    if (du_) bsnn_put_dataunit(ctx_, du_);
    for (auto& t : in_order_) if (t.mem) bsnn_mem_destroy(ctx_, t.mem);
    for (auto& t : out_order_) if (t.mem) bsnn_mem_destroy(ctx_, t.mem);
    if (internal_) bsnn_mem_destroy(ctx_, internal_);
    if (ctx_) bsnn_deinit(ctx_);
  }
  bool loaded() const { return loaded_; }
  bool valid() const { return valid_; }
  size_t internal_size() const { return internal_size_; }
  // owner: allocate the shared scratch buffer (size >= every part's internal size); others: map a view of it
  BSNN_MEM create_internal(size_t size) {
    internal_ = bsnn_mem_create(ctx_, size);
    valid_ = loaded_ && internal_ && ok(bsnn_set_internal_mem(ctx_, 0, internal_), "set internal") && take_dataunit();
    return internal_;
  }
  bool attach_internal(BSNN_MEM base) {
    if (internal_size_) internal_ = bsnn_mem_create_from_mem(ctx_, base, 0, internal_size_);
    valid_ = loaded_ && (!internal_size_ || (internal_ && ok(bsnn_set_internal_mem(ctx_, 0, internal_), "set internal")))
             && take_dataunit();
    return valid_;
  }
  bool clear_scratch() {
    if (!internal_ || !internal_->va) return false;
    std::memset(internal_->va, 0, internal_size_);
    return ok(bsnn_mem_sync(ctx_, internal_, BSNN_MEM_SYNC_TO_DEVICE), "clear scratch");
  }
  bool take_dataunit() {
    du_ = bsnn_get_dataunit(ctx_);
    return du_ != nullptr;
  }
  bool has_input(const std::string& n) const { return in_.count(n) > 0; }
  const TensorIO& input(const std::string& n) const { return in_order_[in_.at(n)]; }
  const TensorIO& output(const std::string& n) const { return out_order_[out_.at(n)]; }
  const std::vector<TensorIO>& inputs() const { return in_order_; }

  // float (ONNX shape, C order) -> quantised input buffer
  bool set_input(const std::string& n, const float* x) {
    if (!has_input(n)) return true;  // input pruned from this part's graph
    TensorIO& t = in_order_[in_.at(n)];
    pack(t, x);
    return true;
  }
  // copy an upstream output into an input: raw memcpy when dtype/scale/layout are identical, else via float
  bool set_input_from(const std::string& n, const BsnnPart& up, const std::string& up_name) {
    if (!has_input(n)) return true;
    TensorIO& t = in_order_[in_.at(n)];
    const TensorIO& s = up.output(up_name);
    if (same_layout(t, s)) {
      std::memcpy(t.mem->va, s.mem->va, t.attr.size);
      ++fast_copies_;
      return true;
    }
    std::vector<float> f;
    read(s, f);
    pack(t, f.data());
    ++slow_copies_;
    return true;
  }
  // The Python bridge binds packed tensors directly, without ONNX conversion.
  const TensorIO& tensor(bool input, size_t i) const {
    return (input ? in_order_ : out_order_).at(i);
  }
  bool run(uint64_t dirty = UINT64_MAX) {
    for (size_t i = 0; i < in_order_.size(); ++i) {
      if (i < 64 && !(dirty & (uint64_t{1} << i))) continue;
      auto& t = in_order_[i];
      if (!ok(bsnn_mem_sync(ctx_, t.mem, BSNN_MEM_SYNC_TO_DEVICE), "sync in")) return false;
    }
    bsnn_infer inf{};
    inf.timeout_ms = 10000;
    inf.dataunit = du_;
    if (!ok(bsnn_run(ctx_, &inf), "bsnn_run") || !ok(bsnn_wait(ctx_, &inf), "bsnn_wait")) return false;
    for (auto& t : out_order_)
      if (!ok(bsnn_mem_sync(ctx_, t.mem, BSNN_MEM_SYNC_FROM_DEVICE), "sync out")) return false;
    return true;
  }
  // dequantised output in ONNX (C) order
  void read_output(const std::string& n, std::vector<float>& f) const { read(output(n), f); }
  int fast_copies() const { return fast_copies_; }
  int slow_copies() const { return slow_copies_; }
  const std::string& meta() const { return meta_; }

 private:
  TensorIO make(const bsnn_tensor_attr& a, const std::map<std::string, std::vector<int>>& shapes) {
    TensorIO t;
    t.attr = a;
    t.name = a.tensor_name ? a.tensor_name : "";
    t.scale = (a.quant && a.quant->quantized && a.quant->channel_count > 0) ? a.quant->quant_infos[0].scale : 1.f;
    t.esize = (a.dtype == BSNN_TENSOR_INT16 || a.dtype == BSNN_TENSOR_UINT16 || a.dtype == BSNN_TENSOR_FP16) ? 2
              : (a.dtype == BSNN_TENSOR_INT32 || a.dtype == BSNN_TENSOR_FP32) ? 4 : 1;
    if (shapes.empty()) {
      t.mem = bsnn_mem_create(ctx_, a.size);
      return t;
    }
    auto it = shapes.find(t.name);
    if (it == shapes.end()) {
      std::cerr << meta_ << ": no shape for tensor " << t.name << std::endl;
      return t;
    }
    std::vector<int> s(3, 1);
    s.insert(s.end(), it->second.begin(), it->second.end());
    t.dhw = {s[s.size() - 3], s[s.size() - 2], s[s.size() - 1]};
    t.mem = bsnn_mem_create(ctx_, a.size);
    return t;
  }
  static bool same_layout(const TensorIO& a, const TensorIO& b) {
    if (a.attr.size != b.attr.size || a.attr.dtype != b.attr.dtype || a.attr.dorder != b.attr.dorder) return false;
    if (std::fabs(a.scale - b.scale) > 1e-12f * std::max(1.f, a.scale)) return false;
    for (int i = 0; i < 3; ++i)
      if (a.attr.pitches[i] != b.attr.pitches[i]) return false;
    return a.dhw == b.dhw;
  }
  // offset (elements) of logical element (d,h,w)
  static size_t off(const TensorIO& t, int d, int h, int w) {
    const uint32_t* p = t.attr.pitches;
    if (t.attr.dorder == BSNN_TENSOR_NHWC) return (static_cast<size_t>(h) * p[1] + w) * p[0] + d;
    return (static_cast<size_t>(d) * p[1] + h) * p[0] + w;
  }
  template <typename T>
  static void pack_t(TensorIO& t, const float* x, float lo, float hi) {
    T* dst = static_cast<T*>(t.mem->va);
    const float inv = 1.f / t.scale;
    const int D = t.dhw[0], H = t.dhw[1], W = t.dhw[2];
    for (int d = 0; d < D; ++d)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) {
          float q = std::floor(x[(static_cast<size_t>(d) * H + h) * W + w] * inv + 0.5f);
          q = q < lo ? lo : (q > hi ? hi : q);
          dst[off(t, d, h, w)] = static_cast<T>(q);
        }
  }
  static void pack(TensorIO& t, const float* x) {
    if (t.attr.dtype == BSNN_TENSOR_INT16) pack_t<int16_t>(t, x, -32768.f, 32767.f);
    else if (t.attr.dtype == BSNN_TENSOR_UINT8) pack_t<uint8_t>(t, x, 0.f, 255.f);
    else pack_t<int8_t>(t, x, -128.f, 127.f);
  }
  template <typename T>
  static void read_t(const TensorIO& t, std::vector<float>& f) {
    const T* src = static_cast<const T*>(t.mem->va);
    const int D = t.dhw[0], H = t.dhw[1], W = t.dhw[2];
    f.resize(static_cast<size_t>(D) * H * W);
    for (int d = 0; d < D; ++d)
      for (int h = 0; h < H; ++h)
        for (int w = 0; w < W; ++w) f[(static_cast<size_t>(d) * H + h) * W + w] = src[off(t, d, h, w)] * t.scale;
  }
  static void read(const TensorIO& t, std::vector<float>& f) {
    if (t.attr.dtype == BSNN_TENSOR_INT16) read_t<int16_t>(t, f);
    else if (t.attr.dtype == BSNN_TENSOR_UINT8) read_t<uint8_t>(t, f);
    else read_t<int8_t>(t, f);
  }
  bool ok(BSNN_RET r, const char* what) {
    if (r != BSNN_SUCCESS) {
      std::cerr << meta_ << ": " << what << " failed: " << r << std::endl;
      return false;
    }
    return true;
  }

  std::string meta_;
  BSNN_CTX ctx_ = nullptr;
  BSNN_DATAUNIT du_ = nullptr;
  BSNN_MEM internal_ = nullptr;
  std::vector<TensorIO> in_order_, out_order_;
  std::map<std::string, size_t> in_, out_;
  bool valid_ = false, loaded_ = false;
  size_t internal_size_ = 0;
  int fast_copies_ = 0, slow_copies_ = 0;
};
