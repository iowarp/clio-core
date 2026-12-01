cmake_minimum_required(VERSION 3.10)
project(clio_cte_sfs)

# single_fs v2 (FUSE-oriented; see filesystem/single.md section 9): the
# namespace library the FUSE daemon runs in-process, a memory-bounded cache
# of per-item CTE blobs.
add_library(clio_cte_sfs SHARED
  src/sfs_types.cc
  src/sfs_store.cc
  src/sfs_fs_cache.cc
  src/sfs_fs_apply.cc
  src/sfs_fs_ops.cc
  src/sfs_fs_data.cc
  src/sfs_fs_durable.cc
)
target_include_directories(clio_cte_sfs PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/../single_fs/include>)
target_link_libraries(clio_cte_sfs PUBLIC clio_cte_core_client)
