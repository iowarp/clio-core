#ifndef CLIO_FED_TEST_AUTOGEN_METHODS_H_
#define CLIO_FED_TEST_AUTOGEN_METHODS_H_

#include <clio_runtime/clio_runtime.h>
#include <string>
#include <vector>

/**
 * Auto-generated method definitions for fed_test
 */

namespace clio::run::fed_test {

namespace Method {
// Inherited methods
GLOBAL_CROSS_CONST clio::run::u32 kCreate = 0;
GLOBAL_CROSS_CONST clio::run::u32 kDestroy = 1;
GLOBAL_CROSS_CONST clio::run::u32 kMonitor = 9;

// fed_test-specific methods
GLOBAL_CROSS_CONST clio::run::u32 kEcho = 10;

GLOBAL_CROSS_CONST clio::run::u32 kMaxMethodId = 11;

inline const std::vector<std::string>& GetMethodNames() {
  static const std::vector<std::string> names = [] {
    std::vector<std::string> v(kMaxMethodId);
    v[0] = "Create";
    v[1] = "Destroy";
    v[9] = "Monitor";
    v[10] = "Echo";
    return v;
  }();
  return names;
}
}  // namespace Method

}  // namespace clio::run::fed_test

#endif  // FED_TEST_AUTOGEN_METHODS_H_
