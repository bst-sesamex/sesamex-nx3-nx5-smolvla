// Synchronous bridge for the Python policy. The scratch owner must outlive all views.
#include "bsnn_part.h"
#include <memory>

extern "C" {
BsnnPart* policy_load(const char* meta, BSNN_MEM* scratch, size_t* capacity) {
  try {
    auto part = std::make_unique<BsnnPart>(meta, std::map<std::string, std::vector<int>>{});
    if (!part->loaded()) return nullptr;
    if (!*scratch) {
      *capacity = part->internal_size();
      *scratch = part->create_internal(*capacity);
    } else if (part->internal_size() > *capacity || !part->attach_internal(*scratch)) {
      return nullptr;
    }
    return part->valid() ? part.release() : nullptr;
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

bool policy_clear(BsnnPart* part) { return part->clear_scratch(); }
bool policy_run(BsnnPart* part, uint64_t dirty) { return part->run(dirty); }
void policy_free(BsnnPart* part) { delete part; }
}
