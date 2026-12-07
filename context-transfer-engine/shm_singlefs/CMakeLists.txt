cmake_minimum_required(VERSION 3.10)
project(clio_cte_shm_singlefs)

#------------------------------------------------------------------------------
# shm_singlefs -- a single_fs namespace whose file data path runs in the
# client process against the node's shared-memory write-through cache (pool
# 568). Phase 1 is a client library over single_fs: the namespace, journal and
# durability are single_fs's (see context-transfer-engine/filesystem/
# shm_design.md).
#------------------------------------------------------------------------------

add_library(clio_cte_shm_singlefs SHARED src/data_cache.cc)
# On Windows, export every non-static symbol so dependents get an import
# library (MSVC writes no .lib for a DLL that exports nothing).
set_target_properties(clio_cte_shm_singlefs PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS ON)
target_include_directories(clio_cte_shm_singlefs PUBLIC
    $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
    $<INSTALL_INTERFACE:include>)
target_link_libraries(clio_cte_shm_singlefs PUBLIC clio_cte_single_fs)
install(TARGETS clio_cte_shm_singlefs
    LIBRARY DESTINATION lib
    ARCHIVE DESTINATION lib
    RUNTIME DESTINATION bin)
install(DIRECTORY include/ DESTINATION include)
