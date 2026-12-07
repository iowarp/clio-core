#ifndef CLIO_CTE_DATA_REORGANIZER_AUTOGEN_METHODS_H_
#define CLIO_CTE_DATA_REORGANIZER_AUTOGEN_METHODS_H_

#include <clio_runtime/clio_runtime.h>
#include <string>
#include <vector>

/**
 * Auto-generated method definitions for data_reorganizer
 */

namespace clio::cte::data_reorganizer {

namespace Method {
// Inherited methods
GLOBAL_CROSS_CONST clio::run::u32 kCreate = 0;
GLOBAL_CROSS_CONST clio::run::u32 kDestroy = 1;
GLOBAL_CROSS_CONST clio::run::u32 kMonitor = 9;

// data_reorganizer-specific methods
GLOBAL_CROSS_CONST clio::run::u32 kReorganizeHint = 10;
GLOBAL_CROSS_CONST clio::run::u32 kReorganizePass = 11;

GLOBAL_CROSS_CONST clio::run::u32 kMaxMethodId = 12;

inline const std::vector<std::string>& GetMethodNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v(kMaxMethodId);
    v[0] = "Create";
    v[1] = "Destroy";
    v[9] = "Monitor";
    v[10] = "ReorganizeHint";
    v[11] = "ReorganizePass";
    return v;
  }();
  return names;
}
}  // namespace Method

}  // namespace clio::cte::data_reorganizer

#endif  // DATA_REORGANIZER_AUTOGEN_METHODS_H_
