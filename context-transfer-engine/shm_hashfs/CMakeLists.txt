cmake_minimum_required(VERSION 3.10)
project(clio_cte_shm_hashfs)

#------------------------------------------------------------------------------
# shm_hashfs chimod (#1509) -- a hash_fs volume whose clients move file data
# through the node's shared-memory write-through cache (DataPath) in their
# own process. The runtime is hash_fs's container under this module; the
# client is hash_fs's with the data path (namespace operations and misses
# stay hash_fs tasks).
#------------------------------------------------------------------------------

add_clio_module_runtime(SOURCES src/shm_hashfs_runtime.cc)
add_clio_module_client(SOURCES src/shm_hashfs_client.cc src/data_path.cc)

target_link_libraries(clio_cte_shm_hashfs_runtime PUBLIC
    clio_cte_hash_fs_runtime clio_cte_shm_hashfs_client)
target_link_libraries(clio_cte_shm_hashfs_client PUBLIC
    clio_cte_hash_fs_client)
foreach(_t clio_cte_shm_hashfs_runtime clio_cte_shm_hashfs_client)
  target_include_directories(${_t} PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>)
  target_include_directories(${_t} PRIVATE
      ${CMAKE_SOURCE_DIR}/context-transfer-engine/core/include)
endforeach()
install(DIRECTORY include/ DESTINATION include)
