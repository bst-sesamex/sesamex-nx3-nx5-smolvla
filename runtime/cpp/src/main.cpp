// SmolVLA (smolvla_base) C1200 demo / benchmark: 8 NPU parts + CPU glue, one 50-step action chunk per call.
//   smolvla_policy --model-root ../../model/c1200 --cpu ../../model/cpu --top a.png --wrist b.png
//                  --state s.txt --ids prompt_ids.txt --norm norm_stats.txt [--noise noise.txt | --seed 0]
//                  [--steps 10] [-w 2] [-l 10] [-o result.jpg] [--dump actions.txt]
//   prompt_ids.txt: 48 token ids then 48 mask values (written by runtime/python/tokenize_prompt.py)
//   list mode: --list list.txt, line = "<top> <wrist> <state.txt> <ids.txt> <noise.txt>", dumps 300 floats per line
#include <algorithm>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "smolvla_pipeline.h"

static double median(std::vector<double> v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v.size() % 2 ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

static bool read_floats(const std::string& p, std::vector<float>& v) {
  std::ifstream f(p);
  if (!f) return false;
  v.clear();
  float x;
  while (f >> x) v.push_back(x);
  return !v.empty();
}

static bool read_norm(const std::string& p, std::map<std::string, std::vector<float>>& m) {
  std::ifstream f(p);
  std::string line;
  while (std::getline(f, line)) {
    std::istringstream is(line);
    std::string k;
    if (!(is >> k)) continue;
    float x;
    while (is >> x) m[k].push_back(x);
  }
  return m.count("state_mean") && m.count("state_std") && m.count("action_mean") && m.count("action_std");
}

static void draw(const cv::Mat& top, const cv::Mat& wrist, const std::vector<float>& act, cv::Mat& out) {
  cv::Mat a, b;
  cv::resize(top, a, cv::Size(320, 240));
  cv::resize(wrist, b, cv::Size(320, 240));
  cv::hconcat(a, b, out);
  cv::Mat plot(260, out.cols, CV_8UC3, cv::Scalar(255, 255, 255));
  const cv::Scalar cols[6] = {{200, 0, 0}, {0, 150, 0}, {0, 0, 200}, {180, 120, 0}, {150, 0, 150}, {0, 140, 160}};
  for (int j = 0; j < 6; ++j) {
    float lo = 1e30f, hi = -1e30f;
    for (int t = 0; t < 50; ++t) { lo = std::min(lo, act[t * 6 + j]); hi = std::max(hi, act[t * 6 + j]); }
    std::vector<cv::Point> pts;
    for (int t = 0; t < 50; ++t) {
      const float y = (act[t * 6 + j] - lo) / std::max(hi - lo, 1e-6f);
      pts.emplace_back(10 + t * (plot.cols - 20) / 49, static_cast<int>(250 - y * 210));
    }
    cv::polylines(plot, pts, false, cols[j], 1, cv::LINE_AA);
  }
  cv::putText(plot, "SmolVLA C1200 (C++): 50-step action chunk (6 joints, per-joint scaled)", {10, 18},
              cv::FONT_HERSHEY_SIMPLEX, 0.45, {0, 0, 0}, 1, cv::LINE_AA);
  cv::vconcat(out, plot, out);
}

int main(int argc, char** argv) {
  std::string root = "../../model/c1200", cpu = "../../model/cpu", td = "../../test_data/";
  std::string top = td + "sample_0_top.png", wrist = td + "sample_0_wrist.png", state_p = td + "sample_0_state.txt";
  std::string ids_p = td + "prompt_ids.txt", norm_p = td + "norm_stats.txt", noise_p, list_p, dump_p;
  std::string out_p = td + "smolvla_inferresult.jpg";
  int steps = 10, warm = 2, loops = 10, seed = 0;
  for (int i = 1; i < argc; ++i) {
    std::string a = argv[i];
    auto nx = [&]() { return std::string(i + 1 < argc ? argv[++i] : ""); };
    if (a == "--model-root") root = nx(); else if (a == "--cpu") cpu = nx();
    else if (a == "--top") top = nx(); else if (a == "--wrist") wrist = nx();
    else if (a == "--state") state_p = nx(); else if (a == "--ids") ids_p = nx();
    else if (a == "--norm") norm_p = nx(); else if (a == "--noise") noise_p = nx();
    else if (a == "--seed") seed = std::stoi(nx()); else if (a == "--steps") steps = std::stoi(nx());
    else if (a == "-w") warm = std::stoi(nx()); else if (a == "-l") loops = std::max(1, std::stoi(nx()));
    else if (a == "-o") out_p = nx(); else if (a == "--dump") dump_p = nx(); else if (a == "--list") list_p = nx();
  }
  std::map<std::string, std::vector<float>> ns;
  if (!read_norm(norm_p, ns)) { std::cerr << "bad norm stats " << norm_p << std::endl; return 2; }
  smolvla::Pipeline pipe;
  if (!pipe.load(root, cpu)) { std::cerr << "model load failed" << std::endl; return 4; }

  struct Item { std::string top, wrist, state, ids, noise; };
  std::vector<Item> items;
  if (!list_p.empty()) {
    std::ifstream f(list_p);
    Item it;
    while (f >> it.top >> it.wrist >> it.state >> it.ids >> it.noise) items.push_back(it);
  } else {
    items.push_back({top, wrist, state_p, ids_p, noise_p});
  }
  std::ofstream dump;
  if (!dump_p.empty()) dump.open(dump_p);
  const bool single = list_p.empty();
  const int iters = single ? warm + loops : static_cast<int>(items.size()) + warm;
  std::vector<double> tot, pre, chunk;
  std::map<std::string, std::vector<double>> per;
  std::vector<float> act(300);
  cv::Mat t_img, w_img;
  for (int it = 0; it < iters; ++it) {
    const Item& I = items[single ? 0 : (it < warm ? 0 : it - warm)];
    t_img = cv::imread(I.top);
    w_img = cv::imread(I.wrist);
    std::vector<float> st, idm, noise;
    if (t_img.empty() || w_img.empty() || !read_floats(I.state, st) || !read_floats(I.ids, idm) || idm.size() != 96) {
      std::cerr << "cannot read inputs for " << I.top << std::endl;
      return 3;
    }
    if (!I.noise.empty()) {
      if (!read_floats(I.noise, noise) || noise.size() != 50 * 32) { std::cerr << "bad noise " << I.noise << std::endl; return 3; }
    } else {
      std::mt19937 g(seed);
      std::normal_distribution<float> nd(0.f, 1.f);
      noise.resize(50 * 32);
      for (auto& v : noise) v = nd(g);
    }
    std::vector<int> ids(48), mask(48);
    for (int k = 0; k < 48; ++k) { ids[k] = static_cast<int>(idm[k]); mask[k] = static_cast<int>(idm[48 + k]); }
    const auto t0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 6; ++k) st[k] = (st[k] - ns["state_mean"][k]) / (ns["state_std"][k] + 1e-8f);
    std::vector<float> x;
    smolvla::Timings tm;
    if (!pipe.sample({t_img, w_img}, ids, mask, st, noise, steps, x, tm)) return 5;
    for (int t = 0; t < 50; ++t)
      for (int j = 0; j < 6; ++j) act[t * 6 + j] = x[t * 32 + j] * ns["action_std"][j] + ns["action_mean"][j];
    const double total = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (it < warm) continue;
    tot.push_back(total);
    double npu = 0;
    for (auto& p : tm.npu) {
      double s = 0;
      for (double v : p.second) s += v;
      npu += s;
      per[p.first].push_back(median(p.second));
    }
    chunk.push_back(npu);
    if (dump.is_open()) {
      for (float v : act) dump << v << ' ';
      dump << '\n';
    }
  }
  if (single) {
    cv::Mat vis;
    draw(t_img, w_img, act, vis);
    cv::imwrite(out_p, vis);
    std::cout << "first action step:";
    for (int j = 0; j < 6; ++j) std::cout << ' ' << act[j];
    std::cout << "\nresult: " << out_p << std::endl;
  }
  std::cout << "chunks: " << tot.size() << " (warmup " << warm << "), denoise steps " << steps << std::endl;
  for (auto& p : per) std::cout << "  " << p.first << " run+wait median_ms: " << median(p.second) << std::endl;
  std::cout << "npu_sum_per_chunk_median_ms: " << median(chunk) << std::endl;
  std::cout << "end_to_end_per_chunk_median_ms: " << median(tot) << " (" << (median(tot) > 0 ? 1000.0 / median(tot) : 0)
            << " chunks/s)" << std::endl;
  std::cout << "tensor copies between parts: " << pipe.copy_report() << std::endl;
  return 0;
}
