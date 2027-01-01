# ------------------------------------------------------------------------------
# hash_fs unit tests: the filesystem module's own tests, run against the
# hash_fs copy (simple_test.h framework, NOT Catch2).
# ------------------------------------------------------------------------------

add_executable(test_hfs_inode_table test_hfs_inode_table.cc
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/hash_fs/src/fs_block_log.cc)
target_include_directories(test_hfs_inode_table PRIVATE
    ${CMAKE_SOURCE_DIR}/context-runtime/test
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/hash_fs/include)
target_link_libraries(test_hfs_inode_table
    clio_cte_core_client
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME cte_hfs_inode_table COMMAND test_hfs_inode_table)
set_tests_properties(cte_hfs_inode_table PROPERTIES
    TIMEOUT 120
    LABELS "unit;cte;hash_fs"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}")

add_executable(test_hfs_purge_rule test_hfs_purge_rule.cc)
target_include_directories(test_hfs_purge_rule PRIVATE
    ${CMAKE_SOURCE_DIR}/context-runtime/test
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/hash_fs/include)
target_link_libraries(test_hfs_purge_rule
    clio_cte_core_client
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME cte_hfs_purge_rule COMMAND test_hfs_purge_rule)
set_tests_properties(cte_hfs_purge_rule PROPERTIES
    TIMEOUT 120
    LABELS "unit;cte;hash_fs"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}")

add_executable(test_hfs_xattr_record test_hfs_xattr_record.cc)
target_include_directories(test_hfs_xattr_record PRIVATE
    ${CMAKE_SOURCE_DIR}/context-runtime/test
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/hash_fs/include)
target_link_libraries(test_hfs_xattr_record
    clio_cte_core_client
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT})
add_test(NAME cte_hfs_xattr_record COMMAND test_hfs_xattr_record)
set_tests_properties(cte_hfs_xattr_record PROPERTIES
    TIMEOUT 120
    LABELS "unit;cte;hash_fs"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}")

if(UNIX)
  # A live runtime: graceful and killed restarts on the same storage.
  add_executable(test_hfs_persistence test_hfs_persistence.cc)
  target_include_directories(test_hfs_persistence PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_hfs_persistence PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>"
      HFS_PERSIST_TEST_EXE="$<TARGET_FILE:test_hfs_persistence>")
  target_link_libraries(test_hfs_persistence
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_hfs_persistence
      clio_run
      clio_cte_core_runtime
      clio_cte_replication_runtime
      clio_cte_core_persist_write_back_runtime
      clio_cte_core_shm_cache_writethru_runtime
      clio_cte_stream_runtime
      clio_cte_hash_fs_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME hfs_persistence
      COMMAND test_hfs_persistence "[persist]"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(hfs_persistence PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 600
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
      LABELS "unit;cte;hash_fs;persist")

  # fsync through the descriptor layer reaches a persistent tier (#1188).
  add_executable(test_hfs_fsync_durable test_hfs_fsync_durable.cc)
  target_include_directories(test_hfs_fsync_durable PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_hfs_fsync_durable PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  target_link_libraries(test_hfs_fsync_durable
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_hfs_fsync_durable
      clio_run
      clio_cte_core_runtime
      clio_cte_hash_fs_runtime
      clio_cte_stream_runtime
      clio_cte_core_persist_write_back_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME hfs_fsync_durable
      COMMAND test_hfs_fsync_durable
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(hfs_fsync_durable PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 180
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
      LABELS "unit;cte;hash_fs")
  # open(O_TRUNC) at the local runtime, not through a mount (which truncates
  # again after its open); used by clio_fs_suite.
  add_executable(hfs_open_trunc hfs_open_trunc.cc)
  target_link_libraries(hfs_open_trunc
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio::run::cxx)
  # Daemon leases: grant, revoke before ack, expiry (filesystem/hash.md §8.2).
  add_executable(test_hfs_lease test_hfs_lease.cc)
  target_include_directories(test_hfs_lease PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_hfs_lease PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  target_link_libraries(test_hfs_lease
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio::run::admin_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_hfs_lease
      clio_run
      clio_cte_core_runtime
      clio_cte_hash_fs_runtime
      clio_cte_stream_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME hfs_lease
      COMMAND test_hfs_lease
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(hfs_lease PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 180
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
      LABELS "unit;cte;hash_fs")
  # Operations that share a directory commit share its failure (#1588).
  add_executable(test_hfs_commit_failure test_hfs_commit_failure.cc)
  target_include_directories(test_hfs_commit_failure PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_hfs_commit_failure PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  target_link_libraries(test_hfs_commit_failure
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_hfs_commit_failure
      clio_run
      clio_cte_core_runtime
      clio_cte_hash_fs_runtime
      clio_cte_stream_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME hfs_commit_failure
      COMMAND test_hfs_commit_failure
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(hfs_commit_failure PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 180
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
      LABELS "unit;cte;hash_fs")
  # A directory-block write that fails in a rename or a split (#1671).
  add_executable(test_hfs_block_write_failure test_hfs_block_write_failure.cc)
  target_include_directories(test_hfs_block_write_failure PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_hfs_block_write_failure PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>"
      HFS_BLOCK_FAIL_TEST_EXE="$<TARGET_FILE:test_hfs_block_write_failure>")
  target_link_libraries(test_hfs_block_write_failure
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_hfs_block_write_failure
      clio_run
      clio_cte_core_runtime
      clio_cte_hash_fs_runtime
      clio_cte_stream_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  foreach(scenario fail ops seen full)
    add_test(NAME hfs_block_write_failure_${scenario}
        COMMAND test_hfs_block_write_failure "[block_${scenario}]"
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    set_tests_properties(hfs_block_write_failure_${scenario} PROPERTIES
        RESOURCE_LOCK "clio_runtime"
        TIMEOUT 300
        ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
        LABELS "unit;cte;hash_fs")
  endforeach()
  # Small writes of a mount are joined; nobody may miss them.
  add_executable(test_hfs_write_buffer test_hfs_write_buffer.cc)
  target_include_directories(test_hfs_write_buffer PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_compile_definitions(test_hfs_write_buffer PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  target_link_libraries(test_hfs_write_buffer
      clio_cte_hash_fs_client
      clio_cte_core_client
      clio_cte_core_runtime
      clio::run::admin_client
      clio::run::bdev_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT})
  add_dependencies(test_hfs_write_buffer
      clio_run
      clio_cte_core_runtime
      clio_cte_hash_fs_runtime
      clio_cte_stream_runtime
      clio_bdev_runtime
      clio_admin_runtime)
  add_test(NAME hfs_write_buffer
      COMMAND test_hfs_write_buffer
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  set_tests_properties(hfs_write_buffer PROPERTIES
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 300
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
      LABELS "unit;cte;hash_fs")

  # shm_hashfs: a publish racing a truncate must not regrow the file (#1658).
  if(CLIO_CTE_ENABLE_SHM_HASHFS)
    add_executable(test_shm_hashfs_publish test_shm_hashfs_publish.cc)
    target_include_directories(test_shm_hashfs_publish PRIVATE
        ${CMAKE_SOURCE_DIR}/context-runtime/test)
    target_compile_definitions(test_shm_hashfs_publish PRIVATE
        CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
    target_link_libraries(test_shm_hashfs_publish
        clio_cte_shm_hashfs_client
        clio_cte_hash_fs_client
        clio_cte_core_client
        clio_cte_core_runtime
        clio::run::admin_client
        clio::run::bdev_client
        ctp::cxx
        ${CMAKE_THREAD_LIBS_INIT})
    add_dependencies(test_shm_hashfs_publish
        clio_run
        clio_cte_core_runtime
        clio_cte_hash_fs_runtime
        clio_cte_stream_runtime
        clio_cte_core_shm_cache_writethru_runtime
        clio_bdev_runtime
        clio_admin_runtime)
    add_test(NAME shm_hashfs_publish_race
        COMMAND test_shm_hashfs_publish
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
    set_tests_properties(shm_hashfs_publish_race PROPERTIES
        RESOURCE_LOCK "clio_runtime"
        TIMEOUT 300
        ENVIRONMENT "CLIO_SHM_HFS_PUBLISH_ROUNDS=40;CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
        LABELS "unit;cte;hash_fs")
  endif()
endif()
