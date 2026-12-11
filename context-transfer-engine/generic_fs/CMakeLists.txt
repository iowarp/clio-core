# GenericFs (#1509): the filesystem client the I/O interceptors link. It
# reaches whichever module serves the configured pool through the runtime
# (PoolManager::GetPoolClient<Filesystem>), so it links no filesystem module.
add_library(clio_cte_generic_fs SHARED src/generic_fs.cc)
target_include_directories(clio_cte_generic_fs PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include>
  $<INSTALL_INTERFACE:include>)
target_link_libraries(clio_cte_generic_fs PUBLIC clio::run::cxx)
target_compile_definitions(clio_cte_generic_fs PRIVATE CLIO_CTE_GFS_BUILDING_DLL=1)
set_target_properties(clio_cte_generic_fs PROPERTIES POSITION_INDEPENDENT_CODE ON)
add_library(clio::cte::generic_fs ALIAS clio_cte_generic_fs)

set_target_properties(clio_cte_generic_fs PROPERTIES EXPORT_NAME generic_fs)

install(TARGETS clio_cte_generic_fs
        EXPORT clio_cte_generic_fs_targets
        LIBRARY DESTINATION lib
        ARCHIVE DESTINATION lib
        RUNTIME DESTINATION bin
        INCLUDES DESTINATION include)
install(DIRECTORY include/ DESTINATION include FILES_MATCHING PATTERN "*.h")

# Package config: the filesystem modules' clients link clio::cte::generic_fs,
# so a project that finds one of them finds this first.
include(CMakePackageConfigHelpers)
file(WRITE "${CMAKE_CURRENT_BINARY_DIR}/clio_cte_generic_fs-config.cmake.in"
"@PACKAGE_INIT@

include(CMakeFindDependencyMacro)
find_dependency(clio_run REQUIRED)
include(\"\${CMAKE_CURRENT_LIST_DIR}/clio_cte_generic_fs_targets.cmake\")
check_required_components(clio_cte_generic_fs)
")
configure_package_config_file(
  "${CMAKE_CURRENT_BINARY_DIR}/clio_cte_generic_fs-config.cmake.in"
  "${CMAKE_CURRENT_BINARY_DIR}/clio_cte_generic_fs-config.cmake"
  INSTALL_DESTINATION lib/cmake/clio_cte_generic_fs)
install(EXPORT clio_cte_generic_fs_targets
        FILE clio_cte_generic_fs_targets.cmake
        NAMESPACE clio::cte::
        DESTINATION lib/cmake/clio_cte_generic_fs)
install(FILES "${CMAKE_CURRENT_BINARY_DIR}/clio_cte_generic_fs-config.cmake"
        DESTINATION lib/cmake/clio_cte_generic_fs)
