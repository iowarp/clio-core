# single_fs (sfs::Fs, the FUSE daemon's in-process namespace) against a
# live runtime. Each phase runs in a child process of the test binary.
if(UNIX)
  add_executable(test_single_fs test_single_fs.cc)
  target_include_directories(test_single_fs PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_single_fs PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>"
      SINGLE_FS_TEST_EXE="$<TARGET_FILE:test_single_fs>")
  target_link_libraries(test_single_fs
      clio_cte_single_fs
      clio_cte_core_client
      clio::run::admin_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_single_fs
      clio_run
      clio_cte_core_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME cte_single_fs
      COMMAND test_single_fs "[single_fs]"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(cte_single_fs PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 900
      LABELS "unit;cte;single_fs"
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1")
endif()
