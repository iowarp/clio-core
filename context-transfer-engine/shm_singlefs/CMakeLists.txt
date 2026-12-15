cmake_minimum_required(VERSION 3.10)
project(clio_cte_shm_singlefs)

#------------------------------------------------------------------------------
# shm_singlefs chimod (#1509) -- a single_fs volume whose store reaches the
# CTE through the node's shared-memory write-through cache segment. The
# runtime is single_fs's container with the store connected before mount;
# the client is single_fs's.
#------------------------------------------------------------------------------

add_clio_module_runtime(SOURCES src/shm_singlefs_runtime.cc)
add_clio_module_client(SOURCES src/shm_singlefs_client.cc)

target_link_libraries(clio_cte_shm_singlefs_runtime PUBLIC
    clio_cte_single_fs_runtime clio_cte_shm_singlefs_client
    clio_cte_shm_singlefs)
target_link_libraries(clio_cte_shm_singlefs_client PUBLIC
    clio_cte_single_fs_client)
foreach(_t clio_cte_shm_singlefs_runtime clio_cte_shm_singlefs_client)
  target_include_directories(${_t} PUBLIC
      $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
      $<INSTALL_INTERFACE:include>)
endforeach()

# ConnectDataCache: the shm_singlefs container connects its single_fs
# engine's store to the shm cache segment with it.
add_library(clio_cte_shm_singlefs SHARED src/data_cache.cc)
set_target_properties(clio_cte_shm_singlefs PROPERTIES
    WINDOWS_EXPORT_ALL_SYMBOLS ON EXPORT_NAME shm_singlefs_data_cache)
target_include_directories(clio_cte_shm_singlefs PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(clio_cte_shm_singlefs PUBLIC clio_cte_single_fs)
install(TARGETS clio_cte_shm_singlefs EXPORT clio_cte_shm_singlefs
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
