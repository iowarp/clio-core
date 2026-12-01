#ifndef CLIO__CTE_SINGLE_FS_AUTOGEN_METHODS_H_
#define CLIO__CTE_SINGLE_FS_AUTOGEN_METHODS_H_

#include <clio_runtime/clio_runtime.h>
#include <string>
#include <vector>

/**
 * Auto-generated method definitions for single_fs
 */

namespace clio::cte::single_fs {

namespace Method {
// Inherited methods
GLOBAL_CROSS_CONST clio::run::u32 kCreate = 0;
GLOBAL_CROSS_CONST clio::run::u32 kDestroy = 1;
GLOBAL_CROSS_CONST clio::run::u32 kMonitor = 9;

// single_fs-specific methods
GLOBAL_CROSS_CONST clio::run::u32 kDrain = 10;
GLOBAL_CROSS_CONST clio::run::u32 kSync = 11;
GLOBAL_CROSS_CONST clio::run::u32 kNsOp = 12;

GLOBAL_CROSS_CONST clio::run::u32 kMaxMethodId = 13;

inline const std::vector<std::string>& GetMethodNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v(kMaxMethodId);
    v[0] = "Create";
    v[1] = "Destroy";
    v[9] = "Monitor";
    v[10] = "Drain";
    v[11] = "Sync";
    v[12] = "NsOp";
    return v;
  }();
  return names;
}
}  // namespace Method

}  // namespace clio::cte::single_fs

#endif  // SINGLE_FS_AUTOGEN_METHODS_H_
