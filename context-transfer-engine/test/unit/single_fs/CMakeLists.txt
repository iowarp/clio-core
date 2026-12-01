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

  # Live runtime: a core pool and a single_fs pool, data path, fsync, and a
  # graceful and a killed restart on the same storage. Each phase is a child
  # process of this binary, so a client never outlives its runtime.
  add_executable(test_sfs_persist test_sfs_persist.cc)
  target_include_directories(test_sfs_persist PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_sfs_persist PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>"
      SFS_PERSIST_TEST_EXE="$<TARGET_FILE:test_sfs_persist>")
  target_link_libraries(test_sfs_persist
      clio_cte_hash_fs_client
      clio_cte_single_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_sfs_persist
      clio_run
      clio_cte_core_runtime
      clio_cte_single_fs_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME cte_single_fs_persist
      COMMAND test_sfs_persist "[persist]"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(cte_single_fs_persist PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 900
      LABELS "unit;cte;single_fs;persist"
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1")

  # Crash driver and model checker (single_fs/DESIGN.md, 2.5): seeded random
  # workloads in client processes, killed at every named crash point and at
  # random times (client alone, runtime, both), recovered, then checked
  # against a model and by fsck. Long: not part of the default ctest run.
  add_executable(test_sfs_crash test_sfs_crash.cc)
  target_include_directories(test_sfs_crash PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_sfs_crash PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>"
      SFS_CRASH_TEST_EXE="$<TARGET_FILE:test_sfs_crash>")
  target_link_libraries(test_sfs_crash
      clio_cte_single_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_sfs_crash
      clio_run
      clio_cte_core_runtime
      clio_cte_single_fs_runtime
      clio_bdev_runtime
      clio_admin_runtime)
endif()
