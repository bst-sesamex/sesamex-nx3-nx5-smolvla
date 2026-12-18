#pragma once
// SmolVLA CPU glue + chaining of the 8 NPU parts (same math as runtime/python/smolvla_glue.py):
// vision1 -> vision2 per camera; prefix1..3 (KV cache); 10 Euler steps of expert1..3.
#include <opencv2/opencv.hpp>

#include <chrono>
#include <cmath>
#include <fstream>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "bsnn_part.h"

namespace smolvla {

constexpr int S = 241, NTOK = 64, NLANG = 48, CH = 50, ADIM = 32, HID = 960, EXPH = 720, HD = 64;
constexpr float NEG = -100.f;
using Shapes = std::map<std::string, std::vector<int>>;

inline std::string kvname(const char* p, int l) { return std::string(p) + std::to_string(l); }

struct PartSpec {
  std::string name;  // e.g. vision1
  int a, b;
};

inline Shapes shapes_for(const std::string& kind, int a, int b) {
  Shapes s;
  if (kind == "vision") {
    s = {{"patches", {1, 768, 32, 32}}, {"hid", {1, 1024, 768}}, {"hid_out", {1, 1024, 768}},
         {"img_emb", {1, 64, 960}}};
  } else if (kind == "prefix") {
    s = {{"xi", {1, 3 * NTOK, HID}}, {"xt", {1, S - 3 * NTOK, HID}}, {"hid_img", {1, 3 * NTOK, HID}},
         {"hid_txt", {1, S - 3 * NTOK, HID}}, {"cos", {1, 1, S, HD}}, {"sin", {1, 1, S, HD}},
         {"cosT", {1, 1, HD, S}}, {"sinT", {1, 1, HD, S}}, {"bias", {1, 1, 3 * S, S}}};
  } else {
    s = {{"x_t", {1, CH, ADIM}}, {"hid", {1, CH, EXPH}}, {"hid_out", {1, CH, EXPH}}, {"v_t", {1, CH, ADIM}},
         {"temb", {1, 1, EXPH}}, {"cosE", {1, 1, CH, HD}}, {"sinE", {1, 1, CH, HD}},
         {"maskS", {1, 1, 3 * CH, S + CH}}, {"maskC", {1, 1, 3 * CH, S}}};
  }
  if (kind != "vision")
    for (int l = a; l < b; ++l) {
      s[kvname("kt", l)] = {1, 5, HD, S};
      s[kvname("v", l)] = {1, 5, S, HD};
    }
  return s;
}

struct Timings {
  std::map<std::string, std::vector<double>> npu;  // run() per part
  double pre = 0, total = 0;
};

class Pipeline {
 public:
  bool load(const std::string& model_root, const std::string& cpu_dir, const std::string& chip = "") {
    // 若未显式指定 chip，则根据 model_root 末级目录自动判断 a1000 / c1200
    std::string resolved_chip = chip;
    if (resolved_chip.empty()) {
      std::string mr = model_root;
      while (!mr.empty() && mr.back() == '/') mr.pop_back();
      const auto pos = mr.find_last_of('/');
      const std::string tail = (pos == std::string::npos) ? mr : mr.substr(pos + 1);
      resolved_chip = (tail == "a1000" || tail == "c1200") ? tail : "c1200";
    }
    model_root_ = model_root;
    chip_ = resolved_chip;
    // A1000B0 单段 vision1/2 激活缓冲约 0.58 GB，若 10 子图全常驻会超出 Kalos 928 MiB CMA 上限；
    // 因此在 a1000 上自动启用分阶段按需加载（vision1 -> vision2 -> 常驻 prefix1..5 + expert1..3），峰值 <= 0.63 GB。
    staged_vision_ = (resolved_chip == "a1000");

    const std::vector<std::pair<std::string, std::vector<std::pair<int, int>>>> split = {
        {"vision", {{0, 6}, {6, 12}}}, {"prefix", {{0, 3}, {3, 6}, {6, 9}, {9, 12}, {12, 16}}}, {"expert", {{0, 6}, {6, 12}, {12, 16}}}};
    for (auto& k : split) {
      for (size_t i = 0; i < k.second.size(); ++i) {
        const std::string n = k.first + std::to_string(i + 1);
        const std::string v = "smolvla-base-" + n;
        meta_paths_[n] = model_root + "/" + v + "-" + resolved_chip + "/" + v + ".meta";
        part_shapes_[n] = shapes_for(k.first, k.second[i].first, k.second[i].second);
        range_[n] = k.second[i];
        order_[k.first].push_back(n);
      }
    }
    if (!staged_vision_) {
      // C1200 路径：全部 10 子图常驻并共享单块内部激活缓冲
      if (!load_group({"vision", "prefix", "expert"})) return false;
    } else {
      std::cout << "staged CMA mode enabled for " << resolved_chip
                << " (vision1/2 loaded sequentially, prefix1-5 + expert1-3 resident)" << std::endl;
    }
    // CPU tables: bf16 token embedding [49280,960], state_proj W [960,32] / b [960] float32 little-endian
    if (!read_file(cpu_dir + "/embed_tokens_bf16.bin", embed_) || !read_file(cpu_dir + "/state_proj_w.bin", sw_) ||
        !read_file(cpu_dir + "/state_proj_b.bin", sb_))
      return false;
    return true;
  }

  // rgb: two camera images (top, wrist) BGR uint8; ids/mask: 48 prompt tokens; state: 6 normalised values;
  // noise: [50*32]; out: [50*32] normalised padded actions
  bool sample(const std::vector<cv::Mat>& bgr, const std::vector<int>& ids, const std::vector<int>& mask,
              const std::vector<float>& state, const std::vector<float>& noise, int steps, std::vector<float>& out,
              Timings& tm) {
    using clk = std::chrono::steady_clock;
    auto ms = [](clk::time_point a) { return std::chrono::duration<double, std::milli>(clk::now() - a).count(); };
    const auto t0 = clk::now();
    // ---- vision (2 cameras valid, 3rd slot empty) ----
    std::vector<float> embs(static_cast<size_t>(S) * HID, 0.f), f;
    if (staged_vision_) {
      // 释放上一帧尾部子图，按需加载 vision1 跑完 2 路相机后释放，再加载 vision2 跑完 2 路相机后释放
      release_parts();
      std::vector<std::vector<float>> patches(2), hids(2);
      for (int c = 0; c < 2; ++c) preprocess(bgr[c], patches[c]);
      {
        const std::string& v1n = order_["vision"][0];
        auto v1 = std::make_unique<BsnnPart>(meta_paths_.at(v1n), part_shapes_.at(v1n));
        if (!v1->loaded() || !v1->create_internal(v1->internal_size())) return false;
        for (int c = 0; c < 2; ++c) {
          v1->set_input("patches", patches[c].data());
          auto t = clk::now();
          if (!v1->run()) return false;
          tm.npu[v1n].push_back(ms(t));
          v1->read_output("hid_out", hids[c]);
        }
      }
      {
        const std::string& v2n = order_["vision"][1];
        auto v2 = std::make_unique<BsnnPart>(meta_paths_.at(v2n), part_shapes_.at(v2n));
        if (!v2->loaded() || !v2->create_internal(v2->internal_size())) return false;
        for (int c = 0; c < 2; ++c) {
          v2->set_input("hid", hids[c].data());
          auto t = clk::now();
          if (!v2->run()) return false;
          tm.npu[v2n].push_back(ms(t));
          v2->read_output("img_emb", f);
          std::copy(f.begin(), f.end(), embs.begin() + static_cast<size_t>(c) * NTOK * HID);
        }
      }
      if (!load_group({"prefix", "expert"})) return false;
    } else {
      for (int c = 0; c < 2; ++c) {
        std::vector<float> patches;
        preprocess(bgr[c], patches);
        BsnnPart& v1 = *parts_.at(order_["vision"][0]);
        v1.set_input("patches", patches.data());
        if (!timed_run(order_["vision"][0], tm)) return false;
        for (size_t i = 1; i < order_["vision"].size(); ++i) {
          BsnnPart& vi = *parts_.at(order_["vision"][i]);
          vi.set_input_from("hid", *parts_.at(order_["vision"][i - 1]), "hid_out");
          if (!timed_run(order_["vision"][i], tm)) return false;
        }
        parts_.at(order_["vision"].back())->read_output("img_emb", f);
        std::copy(f.begin(), f.end(), embs.begin() + static_cast<size_t>(c) * NTOK * HID);
      }
    }
    // empty camera slot 3 stays zero; it is masked (bias -100) for every valid token
    // ---- language + state embeddings ----
    const float sq = std::sqrt(static_cast<float>(HID));
    for (int i = 0; i < NLANG; ++i) {
      const uint16_t* row = embed_.data() + static_cast<size_t>(ids[i]) * HID;
      float* dst = embs.data() + static_cast<size_t>(3 * NTOK + i) * HID;
      for (int j = 0; j < HID; ++j) {
        uint32_t u = static_cast<uint32_t>(row[j]) << 16;
        float v;
        std::memcpy(&v, &u, 4);
        dst[j] = v * sq;
      }
    }
    float* se = embs.data() + static_cast<size_t>(S - 1) * HID;
    for (int j = 0; j < HID; ++j) {
      float acc = sb_[j];
      for (int k = 0; k < 6 && k < static_cast<int>(state.size()); ++k) acc += sw_[j * 32 + k] * state[k];
      se[j] = acc;
    }
    // ---- masks / rope tables ----
    std::vector<char> valid(S, 0);
    for (int i = 0; i < 2 * NTOK; ++i) valid[i] = 1;
    for (int i = 0; i < NLANG; ++i) valid[3 * NTOK + i] = mask[i] ? 1 : 0;
    valid[S - 1] = 1;
    std::vector<float> pos(S), cos(S * HD), sin(S * HD), cosT(S * HD), sinT(S * HD), pbias(3 * S * S);
    int cum = -1, nvalid = 0;
    for (int i = 0; i < S; ++i) { cum += valid[i]; pos[i] = static_cast<float>(cum); nvalid += valid[i]; }
    rope(pos, cos, sin);
    for (int s = 0; s < S; ++s)
      for (int d = 0; d < HD; ++d) { cosT[d * S + s] = cos[s * HD + d]; sinT[d * S + s] = sin[s * HD + d]; }
    for (int r = 0; r < S; ++r)
      for (int c = 0; c < S; ++c) {
        const int cr = (r == S - 1), cc = (c == S - 1);  // att cumsum: 0 for images/prompt, 1 for state
        const bool m = (cc <= cr) && valid[r] && valid[c];
        for (int g = 0; g < 3; ++g) pbias[(static_cast<size_t>(g) * S + r) * S + c] = m ? 0.f : NEG;
      }
    std::vector<float> pe(CH), cosE(CH * HD), sinE(CH * HD), maskS(3 * CH * (S + CH)), maskC(3 * CH * S);
    for (int i = 0; i < CH; ++i) pe[i] = static_cast<float>(nvalid + i);
    rope(pe, cosE, sinE);
    for (int g = 0; g < 3; ++g)
      for (int r = 0; r < CH; ++r) {
        for (int c = 0; c < S; ++c) {
          const float vb = valid[c] ? 0.f : NEG;
          maskS[(static_cast<size_t>(g) * CH + r) * (S + CH) + c] = vb;
          maskC[(static_cast<size_t>(g) * CH + r) * S + c] = vb;
        }
        for (int c = 0; c < CH; ++c) maskS[(static_cast<size_t>(g) * CH + r) * (S + CH) + S + c] = c <= r ? 0.f : NEG;
      }
    // ---- prefix ----
    for (size_t i = 0; i < order_["prefix"].size(); ++i) {
      BsnnPart& p = *parts_.at(order_["prefix"][i]);
      // two residual streams: image tokens (3 x 64) and prompt + state tokens (49)
      if (i == 0) {
        p.set_input("xi", embs.data());
        p.set_input("xt", embs.data() + static_cast<size_t>(3 * NTOK) * HID);
      } else {
        p.set_input_from("xi", *parts_.at(order_["prefix"][i - 1]), "hid_img");
        p.set_input_from("xt", *parts_.at(order_["prefix"][i - 1]), "hid_txt");
      }
      p.set_input("cos", cos.data()); p.set_input("sin", sin.data()); p.set_input("bias", pbias.data());
      p.set_input("cosT", cosT.data()); p.set_input("sinT", sinT.data());
      if (!timed_run(order_["prefix"][i], tm)) return false;
    }
    // expert constant inputs: KV cache + masks/rope, set once per chunk
    for (size_t i = 0; i < order_["expert"].size(); ++i) {
      BsnnPart& e = *parts_.at(order_["expert"][i]);
      for (int l = range_[order_["expert"][i]].first; l < range_[order_["expert"][i]].second; ++l) {
        const BsnnPart& src = prefix_of_layer(l);  // KV of layer l comes from the prefix part that owns it
        e.set_input_from(kvname("kt", l), src, kvname("kt", l));
        e.set_input_from(kvname("v", l), src, kvname("v", l));
      }
      e.set_input("cosE", cosE.data()); e.set_input("sinE", sinE.data());
      e.set_input("maskS", maskS.data()); e.set_input("maskC", maskC.data());
    }
    tm.pre = 0;
    // ---- flow matching: x <- x + dt * v(x, t), t = 1 .. 1/steps ----
    std::vector<float> x(noise), temb(EXPH), v;
    const float dt = -1.f / steps;
    for (int s = 0; s < steps; ++s) {
      time_embedding(1.f + s * dt, temb);
      for (size_t i = 0; i < order_["expert"].size(); ++i) {
        BsnnPart& e = *parts_.at(order_["expert"][i]);
        if (i == 0) { e.set_input("x_t", x.data()); e.set_input("temb", temb.data()); }
        else { e.set_input_from("hid", *parts_.at(order_["expert"][i - 1]), "hid_out"); e.set_input("temb", temb.data()); }
        if (!timed_run(order_["expert"][i], tm)) return false;
      }
      parts_.at(order_["expert"].back())->read_output("v_t", v);
      for (size_t k = 0; k < x.size(); ++k) x[k] += dt * v[k];
    }
    out = x;
    tm.total = ms(t0);
    return true;
  }

  std::string copy_report() const {
    std::string r;
    for (auto& p : parts_)
      r += p.first + ": raw " + std::to_string(p.second->fast_copies()) + " / requant " +
           std::to_string(p.second->slow_copies()) + "  ";
    return r;
  }

 private:
  const BsnnPart& prefix_of_layer(int l) {
    for (auto& n : order_["prefix"])
      if (l >= range_[n].first && l < range_[n].second) return *parts_.at(n);
    return *parts_.at(order_["prefix"].back());
  }
  bool timed_run(const std::string& n, Timings& tm) {
    auto t = std::chrono::steady_clock::now();
    const bool r = parts_.at(n)->run();
    tm.npu[n].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
    return r;
  }
  template <typename T>
  static bool read_file(const std::string& path, std::vector<T>& v) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) { std::cerr << "cannot open " << path << std::endl; return false; }
    const size_t n = static_cast<size_t>(f.tellg());
    v.resize(n / sizeof(T));
    f.seekg(0);
    f.read(reinterpret_cast<char*>(v.data()), static_cast<std::streamsize>(v.size() * sizeof(T)));
    return true;
  }
  // resize-with-pad to 512x512 (pad top/left, value 0 in [0,1] space), [0,1] -> [-1,1], patchify to [768,32,32]
  static void preprocess(const cv::Mat& bgr, std::vector<float>& patches) {
    const int size = 512;
    const double ratio = std::max(bgr.cols / static_cast<double>(size), bgr.rows / static_cast<double>(size));
    const int rh = static_cast<int>(bgr.rows / ratio), rw = static_cast<int>(bgr.cols / ratio);
    cv::Mat rgb, f, r;
    cv::cvtColor(bgr, rgb, cv::COLOR_BGR2RGB);
    rgb.convertTo(f, CV_32FC3, 1.0 / 255.0);
    cv::resize(f, r, cv::Size(rw, rh), 0, 0, cv::INTER_LINEAR);
    cv::Mat canvas(size, size, CV_32FC3, cv::Scalar(0, 0, 0));
    r.copyTo(canvas(cv::Rect(size - rw, size - rh, rw, rh)));
    patches.assign(768 * 32 * 32, 0.f);
    for (int y = 0; y < size; ++y) {
      const float* row = canvas.ptr<float>(y);
      const int py = y / 16, i = y % 16;
      for (int x = 0; x < size; ++x) {
        const int px = x / 16, j = x % 16;
        for (int c = 0; c < 3; ++c)
          patches[(static_cast<size_t>(c * 256 + i * 16 + j) * 32 + py) * 32 + px] = row[x * 3 + c] * 2.f - 1.f;
      }
    }
  }
  static void rope(const std::vector<float>& pos, std::vector<float>& c, std::vector<float>& s) {
    for (size_t p = 0; p < pos.size(); ++p)
      for (int k = 0; k < HD / 2; ++k) {
        const float ts = std::pow(10000.f, (2.f / HD) * k);
        const float r = pos[p] / ts;
        c[p * HD + k] = c[p * HD + k + HD / 2] = std::cos(r);
        s[p * HD + k] = s[p * HD + k + HD / 2] = std::sin(r);
      }
  }
  static void time_embedding(float t, std::vector<float>& e) {
    const int h = EXPH / 2;
    for (int i = 0; i < h; ++i) {
      const double frac = h > 1 ? static_cast<double>(i) / (h - 1) : 0.0;
      const double period = 0.004 * std::pow(4.0 / 0.004, frac);
      const double x = (1.0 / period * 2.0 * M_PI) * t;
      e[i] = static_cast<float>(std::sin(x));
      e[i + h] = static_cast<float>(std::cos(x));
    }
  }

  std::map<std::string, std::unique_ptr<BsnnPart>> parts_;
  std::string owner_;
  std::string model_root_, chip_;
  bool staged_vision_ = false;
  std::map<std::string, std::string> meta_paths_;
  std::map<std::string, Shapes> part_shapes_;

  void release_parts() {
    for (auto& p : parts_)
      if (p.first != owner_) p.second.reset();
    parts_.clear();
    owner_.clear();
  }

  bool load_group(const std::vector<std::string>& groups) {
    release_parts();
    for (const auto& g : groups) {
      for (const auto& n : order_[g]) {
        auto p = std::make_unique<BsnnPart>(meta_paths_.at(n), part_shapes_.at(n));
        if (!p->loaded()) return false;
        parts_[n] = std::move(p);
      }
    }
    size_t mx = 0;
    for (auto& p : parts_)
      if (p.second->internal_size() > mx) { mx = p.second->internal_size(); owner_ = p.first; }
    BSNN_MEM base = parts_.at(owner_)->create_internal(mx);
    if (!base) return false;
    for (auto& p : parts_)
      if (p.first != owner_ && !p.second->attach_internal(base)) return false;
    if (!staged_vision_) {
      std::cout << "shared internal buffer " << mx / 1048576.0 << " MB (owner " << owner_ << ")" << std::endl;
    }
    return true;
  }

 public:
  ~Pipeline() {  // views of the shared buffer go before the part that owns it
    release_parts();
  }

 private:
  std::map<std::string, std::pair<int, int>> range_;
  std::map<std::string, std::vector<std::string>> order_;
  std::vector<uint16_t> embed_;
  std::vector<float> sw_, sb_;
};

}  // namespace smolvla
