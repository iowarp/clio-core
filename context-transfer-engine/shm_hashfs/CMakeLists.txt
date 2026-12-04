cmake_minimum_required(VERSION 3.10)
project(clio_cte_shm_hashfs)

#------------------------------------------------------------------------------
# shm_hashfs -- a hash_fs volume whose file data path runs in the client
# process against the node's shared-memory write-through cache (pool 568).
# Phase 1 is a client library layered on the hash_fs client: namespace
# operations and misses stay hash_fs tasks (see
# context-transfer-engine/filesystem/shm_design.md).
#------------------------------------------------------------------------------

add_library(clio_cte_shm_hashfs SHARED src/data_path.cc)
target_include_directories(clio_cte_shm_hashfs PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(clio_cte_shm_hashfs PUBLIC clio_cte_hash_fs_client)
install(TARGETS clio_cte_shm_hashfs
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
