# ---- clio_cte_fuse over every filesystem chimod (#1518) ----------------------
# One mount binary, no backend setting: CLIO_FS_POOL names the pool and the
# runtime says which chimod serves it. Each compose holds only that
# filesystem. The script also checks the mount against the POSIX adapter.
# Linux only: it mounts through /dev/fuse and unmounts with fusermount3.
# WinFsp and macFUSE mounts are checked by CI/fuse_mount_smoke.{ps1,sh}.
if(TARGET clio_cte_fuse AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  set(_fuse_cfg_dir ${CMAKE_CURRENT_SOURCE_DIR}/..)
  # The mount <-> POSIX adapter cross-check runs (and must pass) whenever
  # the adapter is part of the build; FUSE-only builds skip it.
  set(_fuse_require_posix 0)
  if(TARGET clio_cte_posix)
    set(_fuse_require_posix 1)
  endif()
  set(_fuse_cases
      "hash_fs|cfs_adapter_config.yaml|clio_cte_hash_fs|clio_cte_hash_fs_client"
      "shm_hashfs|cfs_adapter_config_shm_hashfs.yaml|clio_cte_shm_hashfs|clio_cte_shm_hashfs_client"
      "single_fs|cfs_adapter_config_single_fs.yaml|clio_cte_single_fs|clio_cte_single_fs_client"
      "shm_singlefs|cfs_adapter_config_shm_singlefs.yaml|clio_cte_shm_singlefs|clio_cte_shm_singlefs_client")
  foreach(_case ${_fuse_cases})
    string(REPLACE "|" ";" _f "${_case}")
    list(GET _f 0 _name)
    list(GET _f 1 _cfg)
    list(GET _f 2 _pool)
    list(GET _f 3 _client)
    if(NOT TARGET ${_client})
      continue()
    endif()
    add_test(NAME clio_cte_fuse_${_name}
        COMMAND bash ${CMAKE_CURRENT_SOURCE_DIR}/test_clio_cte_fuse.sh)
    set_tests_properties(clio_cte_fuse_${_name} PROPERTIES
        ENVIRONMENT "CLIO_SERVER_CONF=${_fuse_cfg_dir}/${_cfg};CLIO_FS_POOL=${_pool};CLIO_BIN_DIR=${CMAKE_BINARY_DIR}/bin;CLIO_FUSE_REQUIRE_POSIX=${_fuse_require_posix}"
        RESOURCE_LOCK "clio_runtime"
        TIMEOUT 300
        LABELS "adapter;fuse;msan_skip")
  endforeach()

  # The process that frees a killed mount's users (#1621).
  add_executable(test_fuse_guard test_fuse_guard.cc)
  target_include_directories(test_fuse_guard PRIVATE
      ${CMAKE_SOURCE_DIR}/context-transfer-engine/adapter/libfuse
      ${CMAKE_SOURCE_DIR}/context-runtime/test)
  target_link_libraries(test_fuse_guard ctp::cxx ${CMAKE_THREAD_LIBS_INIT})
  add_test(NAME cte_fuse_guard COMMAND test_fuse_guard)
  set_tests_properties(cte_fuse_guard PROPERTIES
      TIMEOUT 60
      ENVIRONMENT "CLIO_TEST_DATA_DIR=${CMAKE_BINARY_DIR}"
      LABELS "adapter;fuse;unit")
endif()
