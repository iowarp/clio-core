cmake_minimum_required(VERSION 3.10)
project(clio_cte_hash_fs)

#------------------------------------------------------------------------------
# Filesystem chimod — a filesystem interface over the CTE (sibling to the
# compressor chimod). Built via the standard ChiMod build functions.
#------------------------------------------------------------------------------

add_clio_module_runtime(
  SOURCES
    src/hash_fs_runtime.cc
    src/fs_namespace.cc
    src/fs_inode.cc
    src/fs_block_log.cc
    src/fs_inode_table.cc
    src/fs_block_persist.cc
    src/fs_home_cache.cc
    src/fs_purge.cc
    src/fs_lease.cc
    src/fs_sys_records.cc
    src/fs_volume.cc
    src/fs_missing.cc
    src/autogen/hash_fs_lib_exec.cc
)

add_clio_module_client(
  SOURCES
    src/hash_fs_client.cc
    src/fs_lease_holder.cc
    src/fs_stat_cache.cc
    src/fs_write_buffer.cc
)

# The filesystem chimod is an interface over the CTE core — link its client
# (and pull in the core headers for TagId/Context/the core client API).
target_link_libraries(clio_cte_hash_fs_runtime PUBLIC clio_cte_core_client)
# File sizes and deferred appends are the stream module's (in-process size
# reads call into the co-located stream container).
target_link_libraries(clio_cte_hash_fs_runtime PUBLIC
    clio_cte_stream_runtime clio_cte_stream_client)
# fsync syncs the size log at the file's stream home (SyncFileSize).
target_link_libraries(clio_cte_hash_fs_client PUBLIC clio_cte_core_client
    clio_cte_stream_client)
target_include_directories(clio_cte_hash_fs_runtime PRIVATE
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/core/include)
target_include_directories(clio_cte_hash_fs_client PRIVATE
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/core/include)

# Export the g_fs_client global on Windows. This must be THIS module's macro:
# defining CLIO_CTE_CORE_BUILDING_DLL here also told the core's headers that
# g_cte_client was being defined locally, which it is not -- an LNK2019 that
# stayed hidden while the descriptor layer (its only user here) was excluded
# from Windows builds.
if(TARGET clio_cte_hash_fs_client)
  target_compile_definitions(clio_cte_hash_fs_client PRIVATE
    CLIO_CTE_HFS_BUILDING_DLL=1)
endif()

# GenericFs (#1509): the client implements clio::cte::fs::Filesystem, so its
# vtable lives in the client library -- and the runtime, which holds a
# Client bound to its own pool, links the client for it.
target_link_libraries(clio_cte_hash_fs_client PUBLIC clio_cte_generic_fs)
target_link_libraries(clio_cte_hash_fs_runtime PUBLIC clio_cte_hash_fs_client)
