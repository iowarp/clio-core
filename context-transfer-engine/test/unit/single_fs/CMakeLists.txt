# ------------------------------------------------------------------------------
# single_fs namespace unit tests -- simple_test.h framework (NOT Catch2)
# ------------------------------------------------------------------------------

if(UNIX)
  add_executable(test_sfs_ns test_sfs_ns.cc)
  target_include_directories(test_sfs_ns PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test
      ${CMAKE_SOURCE_DIR}/context-transfer-engine/single_fs/include)
  target_link_libraries(test_sfs_ns
      clio_cte_core_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_test(NAME cte_single_fs_ns COMMAND test_sfs_ns)
  set_tests_properties(cte_single_fs_ns PROPERTIES
      TIMEOUT 300
      LABELS "unit;cte"
      ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}")
endif()
