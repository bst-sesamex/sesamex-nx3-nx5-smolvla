// C ABI over GpuPart for the Python runtime.
#define SMOLVLA_GPU 1
#include "gpu_part.h"

extern "C" {
GpuPart* gpu_open(const char* model, const char* cache) {
  auto part = std::make_unique<GpuPart>();
  return part->open(model, cache ? cache : "") ? part.release() : nullptr;
}
size_t gpu_size(GpuPart* part, bool output) { return output ? part->output_size() : part->input_size(); }
bool gpu_run(GpuPart* part, const float* x, float* y) { return part->run(x, y); }
void gpu_free(GpuPart* part) { delete part; }
}
