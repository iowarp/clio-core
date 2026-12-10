# ---- clio_cte_fuse over every filesystem chimod (#1518) ----------------------
# One mount binary, no backend setting: CLIO_FS_POOL names the pool and the
# runtime says which chimod serves it. Each compose holds only that
# filesystem. The script also checks the mount against the POSIX adapter.
if(TARGET clio_cte_fuse)
  set(_fuse_cfg_dir ${CMAKE_CURRENT_SOURCE_DIR}/..)
  set(_fuse_cases
      "hash_fs|cfs_adapter_config_hash_fs.yaml|clio_cte_hash_fs|clio_cte_hash_fs_client"
      "shm_hashfs|cfs_adapter_config_shm_hashfs.yaml|clio_cte_shm_hashfs|clio_cte_shm_hashfs_client"
      "single_fs|cfs_adapter_config_single_fs.yaml|clio_cte_single_fs|clio_cte_single_fs_client"
      "shm_singlefs|cfs_adapter_config_shm_singlefs.yaml|clio_cte_shm_singlefs|clio_cte_shm_singlefs_client"
      "filesystem|cfs_adapter_config.yaml|clio_cte_filesystem|clio_cte_filesystem_client")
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
        ENVIRONMENT "CLIO_SERVER_CONF=${_fuse_cfg_dir}/${_cfg};CLIO_FS_POOL=${_pool};CLIO_BIN_DIR=${CMAKE_BINARY_DIR}/bin"
        RESOURCE_LOCK "clio_runtime"
        TIMEOUT 300
        LABELS "adapter;fuse;msan_skip")
  endforeach()
endif()
