cmake_minimum_required(VERSION 3.10)
project(clio_cte_single_fs)

# single_fs (FUSE-oriented; see filesystem/single.md section 9): the
# namespace library the FUSE daemon runs in-process, a memory-bounded cache
# of per-item CTE blobs.
add_library(clio_cte_single_fs SHARED
  src/types.cc
  src/store.cc
  src/fs_cache.cc
  src/fs_apply.cc
  src/fs_ops.cc
  src/fs_data.cc
  src/fs_durable.cc
)
target_include_directories(clio_cte_single_fs PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(clio_cte_single_fs PUBLIC clio_cte_core_client)
