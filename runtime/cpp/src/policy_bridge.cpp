// Synchronous bridge for the Python policy. The scratch owner must outlive all views.
#include "bsnn_part.h"
#include <memory>

extern "C" {
BsnnGroup* policy_load(const char* const* meta, size_t count, size_t shared, BsnnPart** handles) {
  try {
    auto group = std::make_unique<BsnnGroup>();
    std::vector<std::string> paths(meta, meta + count);
    if (!group->load(paths, std::vector<BsnnPart::Shapes>(count), shared)) return nullptr;
    for (size_t i = 0; i < count; ++i) handles[i] = group->at(i);
    return group.release();
  } catch (const std::exception& e) {
    std::cerr << e.what() << std::endl;
    return nullptr;
  }
}

void* policy_buffer(BsnnPart* part, bool input, size_t index, const char* name, size_t bytes) {
  try {
    const auto& t = part->tensor(input, index);
    if (t.name != name || t.attr.size != bytes) return nullptr;
    return t.mem->va;
  } catch (const std::out_of_range&) {
    return nullptr;
  }
}

bool policy_run(BsnnPart* part, uint64_t dirty) { return part->run(dirty); }
void policy_free(BsnnGroup* group) { delete group; }
}
