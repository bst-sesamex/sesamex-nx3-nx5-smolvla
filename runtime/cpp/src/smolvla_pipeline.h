#pragma once
// SmolVLA CPU glue + chaining of the 10 NPU parts (same math as runtime/python/smolvla_glue.py):
// vision1 -> vision2 per camera; prefix1..5 (KV cache); 10 Euler steps of expert1..3.
#include <opencv2/opencv.hpp>

#include <sys/stat.h>

#include <chrono>
#include <cmath>
#include <condition_variable>
#include <fstream>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "bsnn_part.h"
#include "gpu_part.h"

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
  std::map<std::string, std::vector<double>> gpu;  // GPU run per vision part
  double load_ms = 0;
  size_t loads = 0;
};

class Pipeline {
 public:
  // model_root ends in the chip name (a1000 or c1200). gpu_vision: e.g. "vision1:1" runs the wrist camera's
  // first vision graph on the GPU; "none" or empty: NPU only; "auto": vision1:1 on c1200, none on a1000.
  bool load(const std::string& model_root, const std::string& cpu_dir, bool staged = false,
            const std::string& gpu_vision = "none") {
    release_parts();
    order_.clear();
    staged_ = staged;
    model_root_ = model_root;
    std::string root = model_root;
    while (root.size() > 1 && root.back() == '/') root.pop_back();
    chip_ = root.substr(root.find_last_of('/') + 1);
    if (chip_ != "a1000" && chip_ != "c1200") {
      std::cerr << "Expected --model-root .../model/a1000 or .../model/c1200, got " << model_root << std::endl;
      return false;
    }
    if (!parse_gpu(gpu_vision == "auto" ? (chip_ == "c1200" ? "vision1:1" : "none") : gpu_vision)) return false;
    const std::vector<std::pair<std::string, std::vector<std::pair<int, int>>>> split = {
        {"vision", {{0, 6}, {6, 12}}}, {"prefix", {{0, 3}, {3, 6}, {6, 9}, {9, 12}, {12, 16}}}, {"expert", {{0, 6}, {6, 12}, {12, 16}}}};
    for (auto& k : split) {
      for (size_t i = 0; i < k.second.size(); ++i) {
        const std::string n = k.first + std::to_string(i + 1);
        const std::string v = "smolvla-base-" + n;
        meta_paths_[n] = model_root + "/" + v + "-" + chip_ + "/" + v + ".meta";
        part_shapes_[n] = shapes_for(k.first, k.second[i].first, k.second[i].second);
        range_[n] = k.second[i];
        if (k.first == "expert")
          for (int l = range_[n].first; l < range_[n].second; ++l) expert_for_layer_[l] = n;
        order_[k.first].push_back(n);
      }
    }
    // CPU tables: compact or full bf16 token embedding [rows,960], state_proj W [960,32] / b [960] float32 little-endian
    if (!read_file(cpu_dir + "/embed_tokens_bf16.bin", embed_) || !read_file(cpu_dir + "/state_proj_w.bin", sw_) ||
        !read_file(cpu_dir + "/state_proj_b.bin", sb_) || embed_.empty() || embed_.size() % HID ||
        sw_.size() != HID * 32 || sb_.size() != HID)
      return false;
    return true;
  }

  // rgb: two camera images (top, wrist) BGR uint8; ids/mask: 48 prompt tokens; state: 6 normalised values;
  // noise: [50*32]; out: [50*32] normalised padded actions
  bool sample(const std::vector<cv::Mat>& bgr, const std::vector<int>& ids, const std::vector<int>& mask,
              const std::vector<float>& state, const std::vector<float>& noise, int steps, std::vector<float>& out,
              Timings& tm) {
    tm = Timings{};
    // Lazy initialization includes all graph loads in the first chunk's timing.
    if (!staged_ && parts_.empty()) {
      std::vector<std::string> names;
      for (const auto* group : {"prefix", "vision", "expert"})
        names.insert(names.end(), order_.at(group).begin(), order_.at(group).end());
      if (!load_parts(names, tm)) return false;
    }

    std::vector<float> embs(static_cast<size_t>(S) * HID, 0.f);
    if (!gpu_cams_.empty() && gpu_.empty() && !open_gpu(tm)) return false;
    if (staged_ && !gpu_cams_.empty()) {
      if (!vision_with_gpu(bgr, embs, tm)) return false;
    } else if (staged_ || chip_ == "a1000") {
      // Process both cameras before releasing (staged) or swapping the weights of (a1000) the current vision graph.
      std::vector<std::vector<float>> features(2);
      for (int c = 0; c < 2; ++c) preprocess(bgr[c], features[c]);
      for (const auto& name : order_["vision"]) {
        if (staged_ && !load_parts({name}, tm)) return false;
        BsnnPart& part = *parts_.at(name);
        for (auto& data : features) {
          part.set_input(name == "vision1" ? "patches" : "hid", data.data());
          if (!timed_run(name, tm)) return false;
          part.read_output(name == "vision1" ? "hid_out" : "img_emb", data);
        }
      }
      for (int c = 0; c < 2; ++c)
        std::copy(features[c].begin(), features[c].end(), embs.begin() + static_cast<size_t>(c) * NTOK * HID);
    } else if (!gpu_cams_.empty()) {
      if (!vision_with_gpu(bgr, embs, tm)) return false;
    } else {
      BsnnPart& v1 = *parts_.at("vision1");
      BsnnPart& v2 = *parts_.at("vision2");
      std::vector<float> features;
      for (int c = 0; c < 2; ++c) {
        preprocess(bgr[c], features);
        v1.set_input("patches", features.data());
        if (!timed_run("vision1", tm)) return false;
        v2.set_input_from("hid", v1, "hid_out");
        if (!timed_run("vision2", tm)) return false;
        v2.read_output("img_emb", features);
        std::copy(features.begin(), features.end(), embs.begin() + static_cast<size_t>(c) * NTOK * HID);
      }
    }
    // empty camera slot 3 stays zero; it is masked (bias -100) for every valid token
    // ---- language + state embeddings ----
    const float sq = std::sqrt(static_cast<float>(HID));
    for (int i = 0; i < NLANG; ++i) {
      if (ids[i] < 0 || static_cast<size_t>(ids[i]) >= embed_.size() / HID) return false;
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
    // Only the staged path needs host copies across graph eviction.
    std::map<std::string, std::vector<float>> cache;
    std::vector<float> xi, xt;
    for (size_t i = 0; i < order_["prefix"].size(); ++i) {
      const auto& name = order_["prefix"][i];
      if (staged_ && !load_parts({name}, tm)) return false;
      BsnnPart& p = *parts_.at(name);
      if (i == 0 || staged_) {
        p.set_input("xi", i == 0 ? embs.data() : xi.data());
        p.set_input("xt", i == 0 ? embs.data() + static_cast<size_t>(3 * NTOK) * HID : xt.data());
      } else {
        const auto& prev = *parts_.at(order_["prefix"][i - 1]);
        p.set_input_from("xi", prev, "hid_img");
        p.set_input_from("xt", prev, "hid_txt");
      }
      p.set_input("cos", cos.data()); p.set_input("sin", sin.data()); p.set_input("bias", pbias.data());
      p.set_input("cosT", cosT.data()); p.set_input("sinT", sinT.data());
      if (!timed_run(name, tm)) return false;
      if (staged_ && i + 1 < order_["prefix"].size()) {
        p.read_output("hid_img", xi);
        p.read_output("hid_txt", xt);
      }
      for (int l = range_[name].first; l < range_[name].second; ++l) {
        for (auto key : {kvname("kt", l), kvname("v", l)}) {
          if (staged_) p.read_output(key, cache[key]);
          else parts_.at(expert_for_layer_[l])->set_input_from(key, p, key);
        }
      }
    }
    if (staged_ && !load_parts(order_["expert"], tm)) return false;
    for (const auto& name : order_["expert"]) {
      BsnnPart& e = *parts_.at(name);
      if (staged_) {
        for (int l = range_[name].first; l < range_[name].second; ++l)
          for (auto key : {kvname("kt", l), kvname("v", l)}) e.set_input(key, cache.at(key).data());
      }
      e.set_input("cosE", cosE.data()); e.set_input("sinE", sinE.data());
      e.set_input("maskS", maskS.data()); e.set_input("maskC", maskC.data());
    }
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
    out.swap(x);
    return true;
  }

  // Graphs loaded per chunk in staged mode (vision stages that serve no camera on the NPU are skipped).
  size_t staged_loads() const {
    size_t n = 10;
    for (const auto& g : gpu_cams_) n -= g.second.size() == 2;
    return n;
  }

  std::string copy_report() const {
    std::string r;
    for (auto& p : parts_)
      r += p.first + ": raw " + std::to_string(p.second->fast_copies()) + " / requant " +
           std::to_string(p.second->slow_copies()) + "  ";
    return r;
  }

 private:
  bool timed_run(const std::string& n, Timings& tm) {
    auto& part = *parts_.at(n);
    auto t = std::chrono::steady_clock::now();
    const bool r = part.run();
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
    // Divide like NumPy (x / 255 in FP32) so the FP32 GPU input matches runtime/python bit for bit.
    rgb.convertTo(f, CV_32FC3);
    f.forEach<cv::Vec3f>([](cv::Vec3f& p, const int*) {
      for (int c = 0; c < 3; ++c) p[c] = p[c] / 255.f;
    });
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

  bool parse_gpu(const std::string& spec) {
    gpu_cams_.clear();
    gpu_.clear();
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
      if (item.empty() || item == "none") continue;
      const auto colon = item.find(':');
      const std::string stage = item.substr(0, colon);
      const std::string cams = colon == std::string::npos ? "01" : item.substr(colon + 1);
      if ((stage != "vision1" && stage != "vision2") || cams.empty() ||
          cams.find_first_not_of("01") != std::string::npos) {
        std::cerr << "Expected --gpu-vision like vision1:1 or none, got " << spec << std::endl;
        return false;
      }
      for (char c : cams) gpu_cams_[stage].insert(c - '0');
    }
    return true;
  }
  bool on_gpu(const std::string& stage, int cam) const {
    auto it = gpu_cams_.find(stage);
    return it != gpu_cams_.end() && it->second.count(cam);
  }
  // Lazy, like the NPU graphs: the first chunk includes the OpenCL setup. The kernel tuning cache
  // (.cache/mnn/<stage>-<bytes>-<mtime ns>.cl) is shared with the Python runtime.
  bool open_gpu(Timings& tm) {
    const auto start = std::chrono::steady_clock::now();
    const std::string cache = model_root_ + "/../../.cache/mnn";
    for (const auto& dir : {model_root_ + "/../../.cache", cache}) ::mkdir(dir.c_str(), 0755);
    for (const auto& g : gpu_cams_) {
      const std::string model = model_root_ + "/smolvla-base-" + g.first + "-gpu/smolvla-base-" + g.first + ".mnn";
      struct stat st {};
      if (::stat(model.c_str(), &st) != 0) {
        std::cerr << model << " is missing; use --gpu-vision none for the NPU only" << std::endl;
        return false;
      }
      const long long mtime = static_cast<long long>(st.st_mtim.tv_sec) * 1000000000LL + st.st_mtim.tv_nsec;
      auto part = std::make_unique<GpuPart>();
      if (!part->open(model, cache + "/" + g.first + "-" + std::to_string(st.st_size) + "-" + std::to_string(mtime) + ".cl"))
        return false;
      const size_t in = g.first == "vision1" ? 768 * 32 * 32 : 1024 * 768;
      const size_t out = g.first == "vision1" ? 1024 * 768 : NTOK * HID;
      if (part->input_size() != in || part->output_size() != out) {
        std::cerr << "Unexpected GPU tensor sizes in " << model << std::endl;
        return false;
      }
      gpu_[g.first] = std::move(part);
    }
    tm.load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
  }
  // Vision with some graphs on the GPU (same order as runtime/python/smolvla_gpu.py): the GPU thread takes its
  // jobs stage by stage, the NPU camera by camera; each job waits for the previous stage of its camera.
  bool vision_with_gpu(const std::vector<cv::Mat>& bgr, std::vector<float>& embs, Timings& tm) {
    const std::string names[2] = {"vision1", "vision2"}, ins[2] = {"patches", "hid"}, outs[2] = {"hid_out", "img_emb"};
    std::vector<float> x[2];
    for (int c = 0; c < 2; ++c) preprocess(bgr[c], x[c]);
    std::vector<std::pair<int, int>> gpu_jobs, npu_jobs;
    for (int s = 0; s < 2; ++s)
      for (int c = 0; c < 2; ++c)
        if (on_gpu(names[s], c)) gpu_jobs.emplace_back(s, c);
    for (int c = 0; c < 2; ++c)
      for (int s = 0; s < 2; ++s)
        if (!on_gpu(names[s], c)) npu_jobs.emplace_back(s, c);
    std::mutex m;
    std::condition_variable cv;
    bool done[2][2] = {}, failed = false;
    auto wait = [&](int s, int c) {
      std::unique_lock<std::mutex> lock(m);
      cv.wait(lock, [&] { return !s || done[s - 1][c] || failed; });
      return !failed;
    };
    auto mark = [&](int s, int c, bool ok) {
      {
        std::lock_guard<std::mutex> lock(m);
        done[s][c] = true;
        failed |= !ok;
      }
      cv.notify_all();
    };
    std::map<std::string, std::vector<double>> gpu_times;
    std::thread worker([&] {
      for (const auto& job : gpu_jobs) {
        const int s = job.first, c = job.second;
        if (!wait(s, c)) return;
        GpuPart& g = *gpu_.at(names[s]);
        std::vector<float> y(g.output_size());
        const auto t = std::chrono::steady_clock::now();
        const bool ok = g.run(x[c].data(), y.data());
        gpu_times[names[s]].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count());
        x[c].swap(y);
        mark(s, c, ok);
        if (!ok) return;
      }
    });
    bool ok = true;
    for (size_t i = 0; i < npu_jobs.size() && ok; ++i) {
      const int s = npu_jobs[i].first, c = npu_jobs[i].second;
      if (!wait(s, c)) { ok = false; break; }
      if (staged_ && !parts_.count(names[s]) && !load_parts({names[s]}, tm)) { ok = false; break; }
      BsnnPart& p = *parts_.at(names[s]);
      // vision1 -> vision2 of one camera on the NPU: copy the quantized codes, as without the GPU.
      const bool raw = s == 1 && i > 0 && npu_jobs[i - 1] == std::make_pair(0, c) && parts_.count(names[0]);
      if (raw) p.set_input_from(ins[1], *parts_.at(names[0]), outs[0]);
      else p.set_input(ins[s], x[c].data());
      ok = timed_run(names[s], tm);
      const bool next_raw = s == 0 && i + 1 < npu_jobs.size() && npu_jobs[i + 1] == std::make_pair(1, c) && !staged_;
      if (ok && !next_raw) p.read_output(outs[s], x[c]);
      mark(s, c, ok);
    }
    if (!ok) mark(0, 0, false);
    worker.join();
    for (auto& t : gpu_times) tm.gpu[t.first].insert(tm.gpu[t.first].end(), t.second.begin(), t.second.end());
    if (!ok || failed) return false;
    for (int c = 0; c < 2; ++c) {
      if (x[c].size() != static_cast<size_t>(NTOK) * HID) return false;
      std::copy(x[c].begin(), x[c].end(), embs.begin() + static_cast<size_t>(c) * NTOK * HID);
    }
    return true;
  }

  BsnnGroup group_;
  std::map<std::string, BsnnPart*> parts_;
  std::map<std::string, std::set<int>> gpu_cams_;
  std::map<std::string, std::unique_ptr<GpuPart>> gpu_;
  std::string model_root_, chip_;
  bool staged_ = false;
  std::map<int, std::string> expert_for_layer_;
  std::map<std::string, std::string> meta_paths_;
  std::map<std::string, Shapes> part_shapes_;

  void release_parts() {
    parts_.clear();
    group_.clear();
  }

  // The first graph owns the largest scratch allocation. Expert weights stay
  // in device memory for all ten denoising iterations.
  bool load_parts(const std::vector<std::string>& names, Timings& tm) {
    release_parts();
    const auto start = std::chrono::steady_clock::now();
    std::vector<std::string> paths;
    std::vector<Shapes> shapes;
    for (const auto& name : names) {
      paths.push_back(meta_paths_.at(name));
      shapes.push_back(part_shapes_.at(name));
    }
    const size_t shared = staged_ ? 0 : names.size() - order_.at("expert").size();
    if (!group_.load(paths, shapes, shared)) return false;
    for (size_t i = 0; i < names.size(); ++i) parts_[names[i]] = group_.at(i);
    tm.loads += names.size();
    tm.load_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
    return true;
  }

  std::map<std::string, std::pair<int, int>> range_;
  std::map<std::string, std::vector<std::string>> order_;
  std::vector<uint16_t> embed_;
  std::vector<float> sw_, sb_;
};

}  // namespace smolvla
