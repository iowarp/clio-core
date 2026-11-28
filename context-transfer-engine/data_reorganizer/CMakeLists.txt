cmake_minimum_required(VERSION 3.10)
project(clio_cte_data_reorganizer)

add_clio_module_runtime(
  SOURCES
    src/data_reorganizer_runtime.cc
    src/policies/data_organizer.cc
    src/policies/frecency_organizer.cc
    src/policies/cyclic_organizer.cc
    src/policies/hotset_organizer.cc
    src/policies/scatter_organizer.cc
    src/policies/grayscott_organizer.cc
    src/autogen/data_reorganizer_lib_exec.cc
)

add_clio_module_client(
  SOURCES
    src/data_reorganizer_client.cc
)

target_link_libraries(clio_cte_data_reorganizer_runtime PUBLIC clio_cte_core_client)
target_link_libraries(clio_cte_data_reorganizer_client PUBLIC clio_cte_core_client)
target_include_directories(clio_cte_data_reorganizer_runtime PRIVATE
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/core/include)
target_include_directories(clio_cte_data_reorganizer_client PRIVATE
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/core/include)
