cmake_minimum_required(VERSION 3.10)
project(clio_cte_single_fs)

#------------------------------------------------------------------------------
# single_fs chimod: a one-node filesystem namespace in shared memory
#------------------------------------------------------------------------------

add_clio_module_runtime(
  SOURCES
    src/single_fs_runtime.cc
    src/autogen/single_fs_lib_exec.cc
)

add_clio_module_client(
  SOURCES
    src/single_fs_client.cc
)

target_link_libraries(clio_cte_single_fs_runtime PUBLIC clio_cte_core_client)
target_link_libraries(clio_cte_single_fs_client PUBLIC clio_cte_core_client)
