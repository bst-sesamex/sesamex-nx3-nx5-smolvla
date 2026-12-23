#pragma once
// One compiled SmolVLA part (BSNN context) with inputs / outputs addressed by tensor_name.
// Tensor layout (same rule as runtime/python/smolvla_bsnn.py): the last three ONNX dims are (D,H,W);
// NCHW (meta "WHD") stores [D][H][W] with W fastest, NHWC (meta "DWH") stores [H][W][D] with D fastest;
// BSNNRT 1.6 returns the physical pitches from outermost to innermost.
#include <bsnn.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <fstream>
#include <future>
#include <memory>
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
  using Shapes = std::map<std::string, std::vector<int>>;
  explicit BsnnPart(const std::string& meta) : meta_(meta) {}
  BsnnPart(const BsnnPart&) = delete;
  BsnnPart& operator=(const BsnnPart&) = delete;

  bool open() {
    int flags = BSNN_FLAG_DEFAULT | BSNN_FLAG_ENABLE_BUFFER_OUTSIDE;
    flags |= BSNN_FLAG_ENABLE_WEIGHT_OUTSIDE;
    return ok(bsnn_init(&ctx_, meta_.c_str(), flags, 0, BSNN_CORE_MASK_AUTO), "bsnn_init") &&
           ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_INTERNAL_SIZE, &internal_size_, sizeof(internal_size_)),
              "internal size");
  }
  void bind(const Shapes& shapes, BsnnPart* owner, size_t slot_bytes) {
    if (!bind_weights(owner, slot_bytes)) return;
    bsnn_sdk_version sdk{};
    if (!ok(bsnn_query(ctx_, BSNN_QUERY_SDK_VERSION, &sdk, sizeof(sdk)), "query SDK")) return;
    static const bool logged = [&] {
      std::cerr << "BSNN " << sdk.so_version << " / " << sdk.ko_version << " / " << sdk.fw_version << std::endl;
      return true;
    }();
    (void)logged;
    int ni = 0, no = 0;
    if (!ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_NUMS, &ni, sizeof(ni)), "query inputs") ||
        !ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_NUMS, &no, sizeof(no)), "query outputs"))
      return;
    std::vector<bsnn_tensor_attr> ia(ni), oa(no);
    if (!ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_INPUTS_ATTR, ia.data(), ni * sizeof(bsnn_tensor_attr)), "in attr") ||
        !ok(bsnn_query(ctx_, BSNN_QUERY_MODEL_OUTPUTS_ATTR, oa.data(), no * sizeof(bsnn_tensor_attr)), "out attr"))
      return;
    // One DMA allocation per graph avoids rounding each small tensor up to 2 MiB.
    size_t bytes = 0;
    for (const auto* tensors : {&ia, &oa})
      for (const auto& attr : *tensors) bytes += io_stride(attr);
    if (!bytes || bytes > INT32_MAX) return;
    pool_ = bsnn_mem_create(ctx_, bytes);
    if (!pool_) return;
    for (int i = 0; i < ni; ++i) {
      TensorIO t = make(ia[i], shapes);
      if (!t.mem) return;
      in_order_.push_back(t);
      if (!ok(bsnn_set_input_mem(ctx_, i, 0, t.mem), "set input")) return;
      // Clear input padding only. The device owns the output buffers until sync.
      std::memset(t.mem->va, 0, std::max(ia[i].size, ia[i].span_size));
      in_[t.name] = in_order_.size() - 1;
    }
    for (int i = 0; i < no; ++i) {
      TensorIO t = make(oa[i], shapes);
      if (!t.mem) return;
      out_[t.name] = out_order_.size();
      out_order_.push_back(t);
      if (!ok(bsnn_set_output_mem(ctx_, i, 0, t.mem), "set output")) return;
    }
    loaded_ = true;  // the data unit is taken after the internal memory is set (bsnn aborts otherwise)
  }
  ~BsnnPart() {
    if (du_) bsnn_put_dataunit(ctx_, du_);
    for (auto& t : in_order_) if (t.mem) bsnn_mem_destroy(ctx_, t.mem);
    for (auto& t : out_order_) if (t.mem) bsnn_mem_destroy(ctx_, t.mem);
    if (weight_view_) bsnn_mem_destroy(ctx_, weight_view_);
    if (slot_) bsnn_mem_destroy(ctx_, slot_);
    if (pool_) bsnn_mem_destroy(ctx_, pool_);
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
    if (owner_ && owner_->current_ != this) {
      std::memcpy(weight_view_->va, weights_.data(), weights_.size());
      if (!ok(bsnn_mem_sync(ctx_, weight_view_, BSNN_MEM_SYNC_TO_DEVICE), "weights")) return false;
      owner_->current_ = this;
    }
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
  // Synchronous inference lets independent contexts reuse a single weight buffer.
  bool bind_weights(BsnnPart* owner, size_t capacity) {
    std::ifstream f(meta_.substr(0, meta_.find_last_of('/')+1) + "weights.bin",
                    std::ios::binary | std::ios::ate);
    if (!f || f.tellg() <= 0 || f.tellg() > INT32_MAX) return false;
    const size_t bytes = size_t(f.tellg());
    f.seekg(0);
    if (!capacity) {
      // The experts are repeatedly used. Read directly into a dedicated device buffer.
      weight_view_ = bsnn_mem_create(ctx_, bytes);
      if (!weight_view_ || !f.read(reinterpret_cast<char*>(weight_view_->va), bytes)) return false;
      return ok(bsnn_mem_sync(ctx_, weight_view_, BSNN_MEM_SYNC_TO_DEVICE), "sync weights") &&
             ok(bsnn_set_weight_mem(ctx_, weight_view_), "set weights");
    }
    if (bytes > capacity) return false;
    owner_ = owner ? owner : this;
    weights_.resize(bytes);
    if (!f.read(weights_.data(), weights_.size())) return false;
    if (!owner) slot_ = bsnn_mem_create(ctx_, capacity);
    if (!owner_->slot_) return false;
    weight_view_ = bsnn_mem_create_from_mem(ctx_, owner_->slot_, 0, weights_.size());
    if (!weight_view_) return false;
    return ok(bsnn_set_weight_mem(ctx_, weight_view_), "set weights");
  }

  static size_t io_stride(const bsnn_tensor_attr& a) {
    const size_t bytes = std::max(a.size, a.span_size);
    return (bytes + 4095) & ~size_t(4095);
  }
  BSNN_MEM io_view(const bsnn_tensor_attr& a) {
    auto view = bsnn_mem_create_from_mem(ctx_, pool_, static_cast<int>(offset_), std::max(a.size, a.span_size));
    offset_ += io_stride(a);
    return view;
  }
  TensorIO make(const bsnn_tensor_attr& a, const std::map<std::string, std::vector<int>>& shapes) {
    TensorIO t;
    // This policy uses four physical dimensions, including batch.
    if (a.dims_size != 4) {
      std::cerr << "Expected a 4D BSNN tensor in " << meta_ << std::endl;
      return t;
    }
    t.attr = a;
    t.name = a.tensor_name ? a.tensor_name : "";
    t.scale = (a.quant && a.quant->quantized && a.quant->channel_count > 0) ? a.quant->quant_infos[0].scale : 1.f;
    t.esize = (a.dtype == BSNN_TENSOR_INT16 || a.dtype == BSNN_TENSOR_UINT16 || a.dtype == BSNN_TENSOR_FP16) ? 2
              : (a.dtype == BSNN_TENSOR_INT32 || a.dtype == BSNN_TENSOR_FP32) ? 4 : 1;
    if (shapes.empty()) {
      t.mem = io_view(a);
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
    t.mem = io_view(a);
    return t;
  }
  static bool same_layout(const TensorIO& a, const TensorIO& b) {
    if (a.attr.size != b.attr.size || a.attr.dtype != b.attr.dtype || a.attr.dorder != b.attr.dorder) return false;
    if (std::fabs(a.scale - b.scale) > 1e-12f * std::max(1.f, a.scale)) return false;
    for (int i = 0; i < 4; ++i)
      if (a.attr.pitches[i] != b.attr.pitches[i]) return false;
    return a.dhw == b.dhw;
  }
  // offset (elements) of logical element (d,h,w)
  static size_t off(const TensorIO& t, int d, int h, int w) {
    const uint32_t* p = t.attr.pitches;
    if (t.attr.dorder == BSNN_TENSOR_NHWC) return (static_cast<size_t>(h) * p[2] + w) * p[3] + d;
    return (static_cast<size_t>(d) * p[2] + h) * p[3] + w;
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

  BsnnPart *owner_ = nullptr, *current_ = nullptr;
  BSNN_MEM slot_ = nullptr, weight_view_ = nullptr;
  std::vector<char> weights_;
  std::string meta_;
  BSNN_CTX ctx_ = nullptr;
  BSNN_DATAUNIT du_ = nullptr;
  BSNN_MEM internal_ = nullptr, pool_ = nullptr;
  size_t offset_ = 0;
  std::vector<TensorIO> in_order_, out_order_;
  std::map<std::string, size_t> in_, out_;
  bool valid_ = false, loaded_ = false;
  size_t internal_size_ = 0;
  int fast_copies_ = 0, slow_copies_ = 0;
};


// Each context initializes independently. Bind shared memory sequentially and
// execute only one graph at a time. The first bound graphs own the shared
// buffers and are released last.
class BsnnGroup {
 public:
  bool load(const std::vector<std::string>& paths, const std::vector<BsnnPart::Shapes>& shapes,
            size_t shared_weights) {
    if (paths.empty() || paths.size() > 10 || shared_weights > paths.size() ||
        paths.size() != shapes.size() || !parts_.empty()) return false;
    size_t slot_bytes = 0;
    for (size_t i = 0; i < shared_weights; ++i) {
      std::ifstream f(paths[i].substr(0, paths[i].find_last_of('/') + 1) + "weights.bin",
                      std::ios::binary | std::ios::ate);
      if (!f || f.tellg() <= 0) return false;
      slot_bytes = std::max(slot_bytes, size_t(f.tellg()));
    }

    std::vector<std::future<bool>> pending;
    for (size_t i = 0; i < paths.size(); ++i) {
      parts_.push_back(std::make_unique<BsnnPart>(paths[i]));
      pending.push_back(std::async(std::launch::async, &BsnnPart::open, parts_.back().get()));
    }
    bool opened = true;
    for (auto& result : pending) opened &= result.get();
    if (!opened) return false;
    // All parts run sequentially and share one scratch allocation. The graph
    // with the largest scratch area binds first and owns it, before any
    // expert weights. Never let racing initializers choose the order of
    // large DMA allocations.
    size_t largest = 0;
    for (size_t i = 1; i < parts_.size(); ++i)
      if (parts_[i]->internal_size() > parts_[largest]->internal_size()) largest = i;
    bound_ = {largest};
    for (size_t i = 0; i < parts_.size(); ++i)
      if (i != largest) bound_.push_back(i);
    BSNN_MEM scratch = nullptr;
    BsnnPart *owner = nullptr, *slot_owner = nullptr;
    for (size_t i : bound_) {
      auto& part = *parts_[i];
      const bool shared = i < shared_weights;
      part.bind(shapes[i], shared ? slot_owner : nullptr, shared ? slot_bytes : 0);
      if (!part.loaded()) return false;
      if (shared && !slot_owner) slot_owner = &part;
      if (!owner) {
        owner = &part;
        scratch = part.create_internal(part.internal_size());
        if (!scratch || !part.valid()) return false;
      } else if (!part.attach_internal(scratch)) {
        return false;
      }
    }
    return true;
  }

  BsnnPart* at(size_t i) { return parts_.at(i).get(); }
  void clear() {
    // Views into the shared buffers go first.
    for (auto i = bound_.rbegin(); i != bound_.rend(); ++i) parts_.at(*i).reset();
    bound_.clear();
    while (!parts_.empty()) parts_.pop_back();
  }
  ~BsnnGroup() { clear(); }

 private:
  std::vector<std::unique_ptr<BsnnPart>> parts_;
  std::vector<size_t> bound_;
};
