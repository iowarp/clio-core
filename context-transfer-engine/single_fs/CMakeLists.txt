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
  src/mount_lock.cc
  src/written_map.cc
)
# On Windows, export every non-static symbol so dependents get an import
# library (MSVC writes no .lib for a DLL that exports nothing).
set_target_properties(clio_cte_single_fs PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_include_directories(clio_cte_single_fs PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(clio_cte_single_fs PUBLIC clio_cte_core_client)
# clio_cte_fuse links this library, so it ships with every install.
install(TARGETS clio_cte_single_fs
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
