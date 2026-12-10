cmake_minimum_required(VERSION 3.10)

# Federation test ChiMod (issue #270): Echo reports which runtime ran it.

add_clio_module_client(
  LIB_NAME clio_fed_test
  SOURCES
    src/fed_test_client.cc
  INCLUDE_DIRECTORIES
    ${CLIO_RUN_ROOT}/modules/admin/include
)

add_clio_module_runtime(
  LIB_NAME clio_fed_test
  SOURCES
    src/fed_test_runtime.cc
    src/autogen/fed_test_lib_exec.cc
  INCLUDE_DIRECTORIES
    ${CLIO_RUN_ROOT}/modules/admin/include
)
