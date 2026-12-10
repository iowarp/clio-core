# MPI-IO Adapter Unit Tests
#
# This test exercises the WRP CTE MPI-IO adapter via direct linking
# (no LD_PRELOAD). It only builds when MPI is enabled.

if(NOT CLIO_CORE_ENABLE_MPI)
    return()
endif()

include_directories(
    ${CLIO_CTE_ROOT}
    .
)

add_executable(clio_cte_mpiio_unit_tests
    test_mpiio_adapter.cc
)

target_link_libraries(clio_cte_mpiio_unit_tests
    clio_cte_mpiio
    clio_cte_core_client
    MPI::MPI_CXX
    ctp::cxx
    ctp::interceptor
    Catch2::Catch2WithMain
)

add_dependencies(clio_cte_mpiio_unit_tests
    clio_cte_core_runtime
    clio_cte_filesystem_runtime
    clio_bdev_runtime
    clio_admin_runtime)

install(
    TARGETS clio_cte_mpiio_unit_tests
    RUNTIME DESTINATION bin
)

if(CLIO_CORE_ENABLE_TESTS)
    add_test(
        NAME clio_cte_mpiio_unit_tests
        COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                ${MPIEXEC_PREFLAGS} $<TARGET_FILE:clio_cte_mpiio_unit_tests>
                ${MPIEXEC_POSTFLAGS}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(clio_cte_mpiio_unit_tests PROPERTIES
        ENVIRONMENT "CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/mpiio_adapter_config.yaml;CLIO_MPIIO_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
        RESOURCE_LOCK "clio_runtime"
        TIMEOUT 120
        LABELS "msan_skip")

    # The same tests through GenericFs against a hash_fs pool (#1509): the
    # adapter links no filesystem module; CLIO_FS_POOL picks the pool and the
    # runtime loads the module that serves it.
    if(TARGET clio_cte_hash_fs_runtime)
        add_dependencies(clio_cte_mpiio_unit_tests clio_cte_hash_fs_runtime clio_cte_hash_fs_client)
        add_test(
            NAME clio_cte_mpiio_unit_tests_hash_fs
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:clio_cte_mpiio_unit_tests>
                    ${MPIEXEC_POSTFLAGS}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        set_tests_properties(clio_cte_mpiio_unit_tests_hash_fs PROPERTIES
            ENVIRONMENT "CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/mpiio_adapter_config_hash_fs.yaml;CLIO_MPIIO_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_FS_POOL=clio_cte_hash_fs"
            RESOURCE_LOCK "clio_runtime"
            TIMEOUT 120
            LABELS "msan_skip"
        )
    endif()

    # The same tests through GenericFs against an shm_hashfs pool (#1509),
    # whose client moves file data through the shm cache segment: the
    # adapter links no filesystem module; CLIO_FS_POOL picks the pool and the
    # runtime loads the module that serves it.
    if(TARGET clio_cte_shm_hashfs_runtime)
        add_dependencies(clio_cte_mpiio_unit_tests clio_cte_shm_hashfs_runtime clio_cte_shm_hashfs_client)
        add_test(
            NAME clio_cte_mpiio_unit_tests_shm_hashfs
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:clio_cte_mpiio_unit_tests>
                    ${MPIEXEC_POSTFLAGS}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        set_tests_properties(clio_cte_mpiio_unit_tests_shm_hashfs PROPERTIES
            ENVIRONMENT "CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/mpiio_adapter_config_shm_hashfs.yaml;CLIO_MPIIO_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_FS_POOL=clio_cte_shm_hashfs"
            RESOURCE_LOCK "clio_runtime"
            TIMEOUT 120
            LABELS "msan_skip"
        )
    endif()

    # The same tests through GenericFs against an shm_singlefs pool (#1509),
    # whose container's store goes through the shm cache segment: the
    # adapter links no filesystem module; CLIO_FS_POOL picks the pool and the
    # runtime loads the module that serves it.
    if(TARGET clio_cte_shm_singlefs_runtime)
        add_dependencies(clio_cte_mpiio_unit_tests clio_cte_shm_singlefs_runtime clio_cte_shm_singlefs_client)
        add_test(
            NAME clio_cte_mpiio_unit_tests_shm_singlefs
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:clio_cte_mpiio_unit_tests>
                    ${MPIEXEC_POSTFLAGS}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        set_tests_properties(clio_cte_mpiio_unit_tests_shm_singlefs PROPERTIES
            ENVIRONMENT "CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/mpiio_adapter_config_shm_singlefs.yaml;CLIO_MPIIO_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_FS_POOL=clio_cte_shm_singlefs"
            RESOURCE_LOCK "clio_runtime"
            TIMEOUT 120
            LABELS "msan_skip"
        )
    endif()

    # ...and against a single_fs pool (the single_fs chimod).
    if(TARGET clio_cte_single_fs_runtime)
        add_dependencies(clio_cte_mpiio_unit_tests clio_cte_single_fs_runtime clio_cte_single_fs_client)
        add_test(
            NAME clio_cte_mpiio_unit_tests_single_fs
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 1
                    ${MPIEXEC_PREFLAGS} $<TARGET_FILE:clio_cte_mpiio_unit_tests>
                    ${MPIEXEC_POSTFLAGS}
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
        )
        set_tests_properties(clio_cte_mpiio_unit_tests_single_fs PROPERTIES
            ENVIRONMENT "CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/mpiio_adapter_config_single_fs.yaml;CLIO_MPIIO_TEST_DIR=${CMAKE_CURRENT_BINARY_DIR};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_FS_POOL=clio_cte_single_fs"
            RESOURCE_LOCK "clio_runtime"
            TIMEOUT 120
            LABELS "msan_skip"
        )
    endif()
endif()
