cmake_minimum_required(VERSION 3.10)
project(clio_cte_hash_fs)

# hash_fs: a namespace over a federation of single_fs instances (see
# ../single_fs/DESIGN.md section 3). Milestone 4 is a client library; the
# cross-node caches will make it a chimod.
add_library(clio_cte_hash_fs_client SHARED src/hash_fs_client.cc)
target_include_directories(clio_cte_hash_fs_client PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>)
target_link_libraries(clio_cte_hash_fs_client PUBLIC clio_cte_single_fs_client)
