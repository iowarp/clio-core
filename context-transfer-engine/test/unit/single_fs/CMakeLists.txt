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
      clio_cte_shm_singlefs
      clio_cte_core_client
      clio::run::admin_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_single_fs
      clio_run
      clio_cte_core_runtime
      clio_cte_core_shm_cache_writethru_runtime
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
  # shm_singlefs: the same phases (including the crash phases) with the
  # store's data path through the shm write-through cache over the core.
  add_test(NAME cte_shm_singlefs
      COMMAND test_single_fs "[single_fs]"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(cte_shm_singlefs PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 900
      LABELS "unit;cte;single_fs;shm_singlefs"
      ENVIRONMENT "SFS_TEST_SHM_CACHE=1;CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1")
  # Converting a store with a data tag per file, on both data paths. Tests of
  # their own: with the phases above they come close to the time limit. The
  # conversions killed at each step take half of the time.
  foreach(shm 0 1)
    foreach(kill "" "_kill")
      set(name cte_single_fs_convert${kill})
      if(shm)
        set(name cte_shm_singlefs_convert${kill})
      endif()
      add_test(NAME ${name}
          COMMAND test_single_fs "[single_fs_convert${kill}]"
          WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
      set_tests_properties(${name} PROPERTIES
          RESOURCE_LOCK "clio_runtime"
          TIMEOUT 900
          LABELS "unit;cte;single_fs"
          ENVIRONMENT "SFS_TEST_SHM_CACHE=${shm};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1")
    endforeach()
  endforeach()

  # Who changed a file's data: the bookkeeping behind the page drops.
  add_executable(test_change_log test_change_log.cc)
  target_include_directories(test_change_log PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_link_libraries(test_change_log
      clio_cte_single_fs_runtime
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_test(NAME cte_single_fs_change_log
      COMMAND test_change_log
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(cte_single_fs_change_log PROPERTIES
      TIMEOUT 60 LABELS "unit;cte;single_fs")
endif()
