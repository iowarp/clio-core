cmake_minimum_required(VERSION 3.10)
project(clio_cte_single_fs)

# single_fs engine (see filesystem/single.md section 9): the namespace, a
# memory-bounded cache of per-item CTE blobs, that the single_fs chimod's
# container runs.
add_library(clio_cte_single_fs SHARED
  src/types.cc
  src/store.cc
  src/fs_cache.cc
  src/fs_apply.cc
  src/fs_ops.cc
  src/fs_data.cc
  src/fs_durable.cc
  src/fs_convert.cc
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
# In the chimod's export set: its runtime links this engine.
set_target_properties(clio_cte_single_fs PROPERTIES EXPORT_NAME single_fs_engine)
install(TARGETS clio_cte_single_fs
  EXPORT clio_cte_single_fs
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)

#------------------------------------------------------------------------------
# The single_fs chimod: a container owns the filesystem (the library above)
# and serves its operations as tasks; the client implements
# clio::cte::fs::Filesystem, so GenericFs reaches it by pool name (#1509).
#------------------------------------------------------------------------------
add_clio_module_runtime(
  SOURCES
    src/single_fs_runtime.cc
    src/change_log.cc
    src/autogen/single_fs_lib_exec.cc
)
add_clio_module_client(
  SOURCES
    src/single_fs_client.cc
)
target_link_libraries(clio_cte_single_fs_runtime PUBLIC clio_cte_single_fs)
target_link_libraries(clio_cte_single_fs_client PUBLIC clio_cte_generic_fs)
target_include_directories(clio_cte_single_fs_runtime PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_include_directories(clio_cte_single_fs_client PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
# The runtime holds a Client of its own pool (generated Init), whose vtable
# lives in the client library.
target_link_libraries(clio_cte_single_fs_runtime PUBLIC
  clio_cte_single_fs_client)
