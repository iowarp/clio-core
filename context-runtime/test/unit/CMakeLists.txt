# CMakeLists.txt for CLIO Runtime core unit tests
# Note: Module-specific tests are now in their respective module directories:
#   - modules/admin/test/
#   - modules/bdev/test/
#   - modules/MOD_NAME/test/
cmake_minimum_required(VERSION 3.10)

# Include common utilities for dependency management
if(NOT COMMAND add_clio_module_client)
  include(${CMAKE_CURRENT_SOURCE_DIR}/../../cmake/ClioCoreCommon.cmake)
endif()

# Core runtime test executable
set(TEST_TARGET clio_run_unit_tests)
set(TEST_SOURCES
  test_clio_run_runtime_simple.cc
)

# IPC AllocateBuffer test executable
set(IPC_ALLOCATE_BUFFER_TEST_TARGET clio_run_ipc_allocate_buffer_tests)
set(IPC_ALLOCATE_BUFFER_TEST_SOURCES
  test_ipc_allocate_buffer.cc
)

# Unordered Map LL test executable
set(UNORDERED_MAP_LL_TEST_TARGET test_unordered_map_ll)
set(UNORDERED_MAP_LL_TEST_SOURCES
  test_unordered_map_ll.cc
)

# SaveTask and LoadTask test executable
set(SAVE_LOAD_TASK_TEST_TARGET clio_run_save_load_task_tests)
set(SAVE_LOAD_TASK_TEST_SOURCES
  test_save_load_task.cc
)

# AggregateOut contract lint (issue #915). Source-level guard: fails if any
# AggregateOut implementation anywhere in the tree delegates to Copy(), which
# is a whole-task assignment that destroys the origin task's identity. Reads
# sources only — no runtime, no links beyond ctp::cxx.
set(AGGREGATE_OUT_CONTRACT_TEST_TARGET clio_run_aggregate_out_contract_tests)
set(AGGREGATE_OUT_CONTRACT_TEST_SOURCES
  test_aggregate_out_contract.cc
)

# Local Task Archive test executable
set(LOCAL_TASK_ARCHIVE_TEST_TARGET clio_run_local_task_archive_tests)
set(LOCAL_TASK_ARCHIVE_TEST_SOURCES
  test_local_task_archive.cc
)

# Task-stat model persistence test executable (issue #956)
set(TASK_STAT_MODEL_TEST_TARGET clio_run_task_stat_model_tests)
set(TASK_STAT_MODEL_TEST_SOURCES
  test_task_stat_model.cc
)

# Creates of one pool at once (#1832)
set(POOL_CREATE_RACE_TEST_TARGET clio_run_pool_create_race_tests)
set(POOL_CREATE_RACE_TEST_SOURCES
  test_pool_create_race.cc
)

# LoadTaskArchive::bulk size bounds
set(TASK_ARCHIVE_BULK_TEST_TARGET clio_run_task_archive_bulk_tests)
set(TASK_ARCHIVE_BULK_TEST_SOURCES
  test_task_archive_bulk.cc
)

# Web dashboard test executable (issue #990). Needs Poco: the dashboard's HTTP
# transport is Poco::Net, and the test drives it with Poco's HTTP client.
set(VIZ_TEST_TARGET clio_run_viz_tests)
set(VIZ_TEST_SOURCES
  test_viz_server.cc
)

# Per-Process Shared Memory test executable
set(PER_PROCESS_SHM_TEST_TARGET clio_run_per_process_shm_tests)
set(PER_PROCESS_SHM_TEST_SOURCES
  test_per_process_shm.cc
)

# Autogen Coverage test executable
set(AUTOGEN_COVERAGE_TEST_TARGET clio_run_autogen_coverage_tests)
set(AUTOGEN_COVERAGE_TEST_SOURCES
  test_autogen_coverage.cc
)

# Output Streaming test executable
set(STREAMING_TEST_TARGET clio_run_output_streaming_tests)
set(STREAMING_TEST_SOURCES
  test_streaming.cc
)

# External Client test executable
set(EXTERNAL_CLIENT_TEST_TARGET clio_run_external_client_tests)
set(EXTERNAL_CLIENT_TEST_SOURCES
  test_external_client.cc
)

# Runtime Cleanup test executable
set(RUNTIME_CLEANUP_TEST_TARGET clio_run_runtime_cleanup_tests)
set(RUNTIME_CLEANUP_TEST_SOURCES
  test_runtime_cleanup.cc
)

# IPC Errors test executable
set(IPC_ERRORS_TEST_TARGET clio_run_ipc_errors_tests)
set(IPC_ERRORS_TEST_SOURCES
  test_ipc_errors.cc
)

# IPC Transport Modes test executable
set(IPC_TRANSPORT_MODES_TEST_TARGET clio_run_ipc_transport_modes_tests)
set(IPC_TRANSPORT_MODES_TEST_SOURCES
  test_ipc_transport_modes.cc
)

# Client Retry test executable
set(CLIENT_RETRY_TEST_TARGET clio_run_client_retry_tests)
set(CLIENT_RETRY_TEST_SOURCES
  test_client_retry.cc
)

# Worker load-reservation test executable. ReservationUs is a static member
# function, so this needs no worker, no orchestrator and no runtime -- which is
# the point: the values it guards against (non-positive, NaN, past the integer
# range) are exactly the ones a scheduler run does not reliably produce.
set(WORKER_RESERVATION_TEST_TARGET clio_run_worker_reservation_tests)
set(WORKER_RESERVATION_TEST_SOURCES
  test_worker_reservation.cc
)

# Peer lease test executable (issue #1592; needs no runtime)
set(PEER_LEASE_TEST_TARGET clio_run_peer_lease_tests)
set(PEER_LEASE_TEST_SOURCES
  test_peer_lease.cc
)

# Takeover votes test executable (needs no runtime)
set(TAKEOVER_VOTES_TEST_TARGET clio_run_takeover_votes_tests)
set(TAKEOVER_VOTES_TEST_SOURCES
  test_takeover_votes.cc
)

# Protocol number test executable (needs no runtime)
set(PEER_PROTOCOLS_TEST_TARGET clio_run_peer_protocols_tests)
set(PEER_PROTOCOLS_TEST_SOURCES
  test_peer_protocols.cc
)

# Responses to a node that cannot be dialed
set(UNREACHABLE_PEER_TEST_TARGET clio_run_unreachable_peer_tests)
set(UNREACHABLE_PEER_TEST_SOURCES
  test_unreachable_peer.cc
)

# Bdev AllocPolicy test executable (pure host: no server, no IPC, no GPU)
set(BDEV_ALLOC_POLICY_TEST_TARGET clio_run_bdev_alloc_policy_tests)
set(BDEV_ALLOC_POLICY_TEST_SOURCES
  test_bdev_alloc_policy.cc
)

# Queue-depth flurry test executable (issue #822)
set(QUEUE_DEPTH_FLURRY_TEST_TARGET clio_run_queue_depth_flurry_tests)
set(QUEUE_DEPTH_FLURRY_TEST_SOURCES
  test_queue_depth_flurry.cc
)


# GPU IPC AllocateBuffer test executable (only if CUDA or HIP is enabled)
set(IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET test_ipc_allocate_buffer_gpu)
set(IPC_ALLOCATE_BUFFER_GPU_TEST_SOURCES
  gpu/test_ipc_allocate_buffer_gpu.cc
)

# Create core test executable
add_executable(${TEST_TARGET} ${TEST_SOURCES})

target_include_directories(${TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

set_target_properties(${TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create IPC AllocateBuffer test executable
add_executable(${IPC_ALLOCATE_BUFFER_TEST_TARGET} ${IPC_ALLOCATE_BUFFER_TEST_SOURCES})

target_include_directories(${IPC_ALLOCATE_BUFFER_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For test utilities
)

target_link_libraries(${IPC_ALLOCATE_BUFFER_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

set_target_properties(${IPC_ALLOCATE_BUFFER_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${IPC_ALLOCATE_BUFFER_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create Unordered Map LL test executable
add_executable(${UNORDERED_MAP_LL_TEST_TARGET} ${UNORDERED_MAP_LL_TEST_SOURCES})

target_link_libraries(${UNORDERED_MAP_LL_TEST_TARGET}
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
  clio::run::cxx              # Core library with runtime headers
)

set_target_properties(${UNORDERED_MAP_LL_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${UNORDERED_MAP_LL_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create SaveTask and LoadTask test executable
add_executable(${SAVE_LOAD_TASK_TEST_TARGET} ${SAVE_LOAD_TASK_TEST_SOURCES})

target_include_directories(${SAVE_LOAD_TASK_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include  # For admin tasks
  ${CLIO_RUN_ROOT}/modules/bdev/include   # For bdev tasks
)

target_link_libraries(${SAVE_LOAD_TASK_TEST_TARGET}
  clio_admin_runtime          # Admin module runtime
  clio_admin_client           # Admin module client
  clio_bdev_runtime           # Bdev module runtime
  clio_bdev_client            # Bdev module client
  ctp::cxx                       # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}       # Threading support
)

set_target_properties(${SAVE_LOAD_TASK_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${SAVE_LOAD_TASK_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create AggregateOut contract lint executable (issue #915)
add_executable(${AGGREGATE_OUT_CONTRACT_TEST_TARGET}
  ${AGGREGATE_OUT_CONTRACT_TEST_SOURCES})

target_include_directories(${AGGREGATE_OUT_CONTRACT_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

# The lint reads the repository's sources, so it needs to know where they are.
# When the binary is run from an install tree the directory is gone and the
# test reports a skip instead of failing.
target_compile_definitions(${AGGREGATE_OUT_CONTRACT_TEST_TARGET} PRIVATE
  CLIO_REPO_SOURCE_DIR="${CMAKE_SOURCE_DIR}"
)

target_link_libraries(${AGGREGATE_OUT_CONTRACT_TEST_TARGET}
  ctp::cxx
  ${CMAKE_THREAD_LIBS_INIT}
)

set_target_properties(${AGGREGATE_OUT_CONTRACT_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create Local Task Archive test executable
add_executable(${LOCAL_TASK_ARCHIVE_TEST_TARGET} ${LOCAL_TASK_ARCHIVE_TEST_SOURCES})

target_include_directories(${LOCAL_TASK_ARCHIVE_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include  # For admin tasks
  ${CLIO_RUN_ROOT}/modules/bdev/include   # For bdev tasks
)

target_link_libraries(${LOCAL_TASK_ARCHIVE_TEST_TARGET}
  clio_admin_runtime          # Admin module runtime
  clio_admin_client           # Admin module client
  clio_bdev_runtime           # Bdev module runtime
  clio_bdev_client            # Bdev module client
  ctp::cxx                       # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}       # Threading support
)

set_target_properties(${LOCAL_TASK_ARCHIVE_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${LOCAL_TASK_ARCHIVE_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create Task-Stat Model test executable (issue #956)
add_executable(${TASK_STAT_MODEL_TEST_TARGET} ${TASK_STAT_MODEL_TEST_SOURCES})

target_include_directories(${TASK_STAT_MODEL_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include  # For admin tasks
  ${CLIO_RUN_ROOT}/modules/bdev/include   # For bdev tasks
)

target_link_libraries(${TASK_STAT_MODEL_TEST_TARGET}
  clio_admin_runtime          # Admin module runtime
  clio_admin_client           # Admin module client
  clio_bdev_runtime           # Bdev module runtime
  clio_bdev_client            # Bdev module client
  ctp::cxx                       # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}       # Threading support
)

set_target_properties(${TASK_STAT_MODEL_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${TASK_STAT_MODEL_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create pool create race test executable
add_executable(${POOL_CREATE_RACE_TEST_TARGET} ${POOL_CREATE_RACE_TEST_SOURCES})

target_include_directories(${POOL_CREATE_RACE_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include  # For admin tasks
  ${CLIO_RUN_ROOT}/modules/bdev/include   # For bdev tasks
)

target_link_libraries(${POOL_CREATE_RACE_TEST_TARGET}
  clio_admin_runtime          # Admin module runtime
  clio_admin_client           # Admin module client
  clio_bdev_runtime           # Bdev module runtime
  clio_bdev_client            # Bdev module client
  ctp::cxx                       # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}       # Threading support
)

set_target_properties(${POOL_CREATE_RACE_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${POOL_CREATE_RACE_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create LoadTaskArchive bulk bounds test executable
add_executable(${TASK_ARCHIVE_BULK_TEST_TARGET} ${TASK_ARCHIVE_BULK_TEST_SOURCES})

target_include_directories(${TASK_ARCHIVE_BULK_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include
)

target_link_libraries(${TASK_ARCHIVE_BULK_TEST_TARGET}
  clio_admin_runtime
  clio_admin_client
  ctp::cxx
  ${CMAKE_THREAD_LIBS_INIT}
)

set_target_properties(${TASK_ARCHIVE_BULK_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# ChiMod ABI-fingerprint check. Three stand-in ChiMods from one source, built
# into their own directory (NOT bin/, which ScanForChiMods walks): one with
# the runtime's fingerprint, one with a different one, one with none.
set(CHIMOD_ABI_TEST_TARGET clio_run_chimod_abi_check_tests)
set(_abi_fake_dir ${CMAKE_BINARY_DIR}/test_chimod_abi)
set(_abi_fake_defs "")
foreach(_mode_name IN ITEMS 0:match 1:stale 2:none 3:bare)
  string(REPLACE ":" ";" _pair ${_mode_name})
  list(GET _pair 0 _mode)
  list(GET _pair 1 _name)
  set(_tgt clio_run_abi_fake_${_name})
  add_library(${_tgt} MODULE test_chimod_abi_fake.cc)
  target_compile_definitions(${_tgt} PRIVATE FAKE_ABI_MODE=${_mode})
  # Link admin like every real module runtime does: its get_chimod_abi() is
  # then reachable through dlsym on the "none" library's handle, which the
  # check must not mistake for the library's own. "bare" links no module, so
  # no get_chimod_abi() is reachable from it at all.
  if(_name STREQUAL "bare")
    target_link_libraries(${_tgt} PRIVATE clio_run_cxx)
  else()
    target_link_libraries(${_tgt} PRIVATE clio_run_cxx clio_admin_runtime)
    if(NOT APPLE AND NOT WIN32)
      target_link_options(${_tgt} PRIVATE -Wl,--no-as-needed)
    endif()
  endif()
  set_target_properties(${_tgt} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    WINDOWS_EXPORT_ALL_SYMBOLS ON  # as add_clio_module_runtime does
    LIBRARY_OUTPUT_DIRECTORY ${_abi_fake_dir})
  string(TOUPPER ${_name} _upper)
  list(APPEND _abi_fake_defs
    "ABI_FAKE_${_upper}_LIB=\"$<TARGET_FILE:${_tgt}>\"")
  list(APPEND _abi_fake_targets ${_tgt})
endforeach()
add_executable(${CHIMOD_ABI_TEST_TARGET} test_chimod_abi_check.cc)
target_include_directories(${CHIMOD_ABI_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/test)  # For simple_test.h
target_compile_definitions(${CHIMOD_ABI_TEST_TARGET} PRIVATE ${_abi_fake_defs})
target_link_libraries(${CHIMOD_ABI_TEST_TARGET} clio_run_cxx ctp::cxx
  ${CMAKE_THREAD_LIBS_INIT})
add_dependencies(${CHIMOD_ABI_TEST_TARGET} ${_abi_fake_targets})
set_target_properties(${CHIMOD_ABI_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)

# Create web dashboard test executable (issue #990). Skipped entirely when Poco
# is absent: without it the build has no HTTP transport to test.
if(Poco_FOUND)
  add_executable(${VIZ_TEST_TARGET} ${VIZ_TEST_SOURCES})

  target_include_directories(${VIZ_TEST_TARGET} PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test  # For simple_test.h
    ${CLIO_RUN_ROOT}/modules/admin/include  # For admin tasks
  )

  target_link_libraries(${VIZ_TEST_TARGET}
    clio_admin_runtime          # Admin module runtime (starts the dashboard)
    clio_admin_client           # Admin module client
    clio_bdev_runtime           # Composed by the default config
    clio_bdev_client
    ctp::cxx                    # ClioCtp library
    Poco::Net                   # HTTP client used to drive the dashboard
    Poco::Foundation
    ${CMAKE_THREAD_LIBS_INIT}   # Threading support
  )

  # The test fetches /viz/clio_admin/index.html, so the assets have to be staged
  # next to the libraries before it runs.
  add_dependencies(${VIZ_TEST_TARGET} clio_admin_viz)

  set_target_properties(${VIZ_TEST_TARGET} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
endif()

# Create Per-Process Shared Memory test executable.
# POSIX-only: uses fork()/waitpid()/setenv() — no Windows equivalent that
# keeps the same shared-page semantics (CreateProcess gives a fresh address
# space, defeating the inheritance the test relies on).
if(NOT WIN32)
add_executable(${PER_PROCESS_SHM_TEST_TARGET} ${PER_PROCESS_SHM_TEST_SOURCES})

target_include_directories(${PER_PROCESS_SHM_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${PER_PROCESS_SHM_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# RuntimeServer launches clio_run; ensure it is built and discoverable.
add_dependencies(${PER_PROCESS_SHM_TEST_TARGET} clio_run)
target_compile_definitions(${PER_PROCESS_SHM_TEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${PER_PROCESS_SHM_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${PER_PROCESS_SHM_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()

# Create Autogen Coverage test executable (requires CAE)
if(CLIO_CORE_ENABLE_CAE)
add_executable(${AUTOGEN_COVERAGE_TEST_TARGET} ${AUTOGEN_COVERAGE_TEST_SOURCES})

  target_include_directories(${AUTOGEN_COVERAGE_TEST_TARGET} PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test  # For simple_test.h
    ${CLIO_RUN_ROOT}/modules/admin/include
    ${CLIO_RUN_ROOT}/modules/bdev/include
    ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
  )

  target_link_libraries(${AUTOGEN_COVERAGE_TEST_TARGET}
    clio_MOD_NAME_runtime
    clio_MOD_NAME_client
    clio_cte_core_runtime
    clio_cae_core_runtime
    clio_cae_core_client
    clio_bdev_runtime
    clio_admin_runtime
    clio_cte_core_client
    clio_bdev_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )

  set_target_properties(${AUTOGEN_COVERAGE_TEST_TARGET} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )

set_target_properties(${AUTOGEN_COVERAGE_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()  # CLIO_CORE_ENABLE_CAE

# Create Streaming test executable
add_executable(${STREAMING_TEST_TARGET} ${STREAMING_TEST_SOURCES})

target_include_directories(${STREAMING_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/MOD_NAME/include  # For MOD_NAME client and tasks
)

target_link_libraries(${STREAMING_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  clio_MOD_NAME_client   # MOD_NAME client
  clio_MOD_NAME_runtime  # MOD_NAME runtime
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

set_target_properties(${STREAMING_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${STREAMING_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create External Client test executable.
# POSIX-only: drives a forked client process via fork()/waitpid()/SIGKILL.
if(NOT WIN32)
add_executable(${EXTERNAL_CLIENT_TEST_TARGET} ${EXTERNAL_CLIENT_TEST_SOURCES})

target_include_directories(${EXTERNAL_CLIENT_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${EXTERNAL_CLIENT_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# RuntimeServer launches clio_run; ensure it is built and discoverable.
add_dependencies(${EXTERNAL_CLIENT_TEST_TARGET} clio_run)
target_compile_definitions(${EXTERNAL_CLIENT_TEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${EXTERNAL_CLIENT_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${EXTERNAL_CLIENT_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()

# #721 console-less (detached) daemon spawn. Verifies the daemon's transport
# initializes and stays serviceable when spawned WITHOUT a controlling console
# (the Windows WSAStartup regression the daemon originally hit). CROSS-PLATFORM:
# the process spawn/wait/kill now live in ctp::SystemInfo, so runtime_server.h no
# longer pulls <windows.h> and this test builds on Windows too (it uses no
# fork()). On Windows it spawns with DETACHED_PROCESS | CREATE_NEW_PROCESS_GROUP;
# on POSIX with POSIX_SPAWN_SETSID.
add_executable(clio_run_detached_spawn_tests test_daemon_detached_spawn.cc)
target_include_directories(clio_run_detached_spawn_tests PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h / runtime_server.h
)
target_link_libraries(clio_run_detached_spawn_tests
  clio_run_cxx
  ctp::cxx
  ${CMAKE_THREAD_LIBS_INIT}
)
add_dependencies(clio_run_detached_spawn_tests clio_run)
target_compile_definitions(clio_run_detached_spawn_tests PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
set_target_properties(clio_run_detached_spawn_tests PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create Runtime Cleanup test executable
add_executable(${RUNTIME_CLEANUP_TEST_TARGET} ${RUNTIME_CLEANUP_TEST_SOURCES})

target_include_directories(${RUNTIME_CLEANUP_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${RUNTIME_CLEANUP_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

set_target_properties(${RUNTIME_CLEANUP_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${RUNTIME_CLEANUP_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Address-table WAL replay order (#1193)
add_executable(test_address_table_wal test_address_table_wal.cc)
target_include_directories(test_address_table_wal PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)
target_link_libraries(test_address_table_wal
  clio_run_cxx
  ctp::cxx
  ${CMAKE_THREAD_LIBS_INIT}
)
set_target_properties(test_address_table_wal PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Client thread churn: per-thread IPC state is freed at thread exit (#1663).
# POSIX only: it starts an out-of-process runtime via RuntimeServer (see the
# transport modes test below for why that helper is not built on Windows).
if(NOT WIN32)
add_executable(clio_run_thread_churn_fds_tests test_thread_churn_fds.cc)
target_include_directories(clio_run_thread_churn_fds_tests PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)
target_compile_definitions(clio_run_thread_churn_fds_tests PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
target_link_libraries(clio_run_thread_churn_fds_tests
  clio_run_cxx
  clio_admin_client
  ctp::cxx
  ${CMAKE_THREAD_LIBS_INIT}
)
add_dependencies(clio_run_thread_churn_fds_tests clio_run clio_admin_runtime)
set_target_properties(clio_run_thread_churn_fds_tests PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()

# Create IPC Errors test executable
add_executable(${IPC_ERRORS_TEST_TARGET} ${IPC_ERRORS_TEST_SOURCES})

target_include_directories(${IPC_ERRORS_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${IPC_ERRORS_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

set_target_properties(${IPC_ERRORS_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${IPC_ERRORS_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create IPC Transport Modes test executable.
# Launches the runtime out-of-process via clio::run::test::RuntimeServer (clio_run
# start) instead of fork()+CLIO_INIT(kServer). POSIX-only for now: the
# RuntimeServer helper's Windows path pulls in <windows.h>, which collides with
# the ctp lightbeam headers' <winsock2.h> and leaks the Yield/min/max macros
# into widely-included headers (the project deliberately keeps <windows.h> out
# of shared headers -- see simple_test.h). Making this build on Windows is part
# of the macOS/Windows transport follow-up (see issue #476).
if(NOT WIN32)
add_executable(${IPC_TRANSPORT_MODES_TEST_TARGET} ${IPC_TRANSPORT_MODES_TEST_SOURCES})

target_include_directories(${IPC_TRANSPORT_MODES_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h / runtime_server.h
  ${CLIO_RUN_ROOT}/modules/bdev/include
  ${CLIO_RUN_ROOT}/modules/admin/include
)

target_link_libraries(${IPC_TRANSPORT_MODES_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  clio_bdev_client        # Bdev module client
  clio_fed_test_client    # Test module: echo, slow create
  clio_admin_client       # Admin module client
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# RuntimeServer launches this binary; ensure it is built and tell the helper
# where it lives.
add_dependencies(${IPC_TRANSPORT_MODES_TEST_TARGET} clio_run
  clio_fed_test_runtime)
target_compile_definitions(${IPC_TRANSPORT_MODES_TEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${IPC_TRANSPORT_MODES_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${IPC_TRANSPORT_MODES_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()

# Create Shutdown Battletest executable (issue #710).
# POSIX-only: drives the daemon with signals (SIGSTOP/SIGKILL), posix_spawn
# and waitpid. Emulates the #526 start->load->stop churn and asserts zero
# stale artifacts after every cycle.
set(SHUTDOWN_BATTLETEST_TARGET clio_run_shutdown_battletest)
if(NOT WIN32)
add_executable(${SHUTDOWN_BATTLETEST_TARGET} test_shutdown_battletest.cc)

target_include_directories(${SHUTDOWN_BATTLETEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h / runtime_server.h
  ${CLIO_RUN_ROOT}/modules/bdev/include
  ${CLIO_RUN_ROOT}/modules/admin/include
)

target_link_libraries(${SHUTDOWN_BATTLETEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  clio_bdev_client        # Bdev module client (load-client mode)
  clio_admin_client       # Admin module client
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# RuntimeServer launches clio_run; the harness also shells out to it for
# stop/status.
add_dependencies(${SHUTDOWN_BATTLETEST_TARGET} clio_run)
target_compile_definitions(${SHUTDOWN_BATTLETEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${SHUTDOWN_BATTLETEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()

# Create Client Retry test executable.
# POSIX-only: uses <sys/wait.h> / fork() for parent-child retry orchestration.
if(NOT WIN32)
add_executable(${CLIENT_RETRY_TEST_TARGET} ${CLIENT_RETRY_TEST_SOURCES})

target_include_directories(${CLIENT_RETRY_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/bdev/include
  ${CLIO_RUN_ROOT}/modules/admin/include
)

target_link_libraries(${CLIENT_RETRY_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  clio_bdev_client        # Bdev module client
  clio_admin_client       # Admin module client
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# RuntimeServer launches clio_run; ensure it is built and discoverable.
add_dependencies(${CLIENT_RETRY_TEST_TARGET} clio_run)
target_compile_definitions(${CLIENT_RETRY_TEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${CLIENT_RETRY_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${CLIENT_RETRY_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Queue-depth flurry test (issue #822): SHM client + RuntimeServer, POSIX-only
# like the other daemon-spawning tests.
add_executable(${QUEUE_DEPTH_FLURRY_TEST_TARGET} ${QUEUE_DEPTH_FLURRY_TEST_SOURCES})

target_include_directories(${QUEUE_DEPTH_FLURRY_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/bdev/include
  ${CLIO_RUN_ROOT}/modules/admin/include
)

target_link_libraries(${QUEUE_DEPTH_FLURRY_TEST_TARGET}
  clio_run_cxx               # Main CLIO Runtime library
  clio_bdev_client        # Bdev module client
  clio_admin_client       # Admin module client
  ctp::cxx                  # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# RuntimeServer launches clio_run; ensure it is built and discoverable.
add_dependencies(${QUEUE_DEPTH_FLURRY_TEST_TARGET} clio_run)
target_compile_definitions(${QUEUE_DEPTH_FLURRY_TEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${QUEUE_DEPTH_FLURRY_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${QUEUE_DEPTH_FLURRY_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)
endif()

# Create Worker load-reservation test executable (pure: no server, no GPU).
add_executable(${WORKER_RESERVATION_TEST_TARGET} ${WORKER_RESERVATION_TEST_SOURCES})

target_include_directories(${WORKER_RESERVATION_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${WORKER_RESERVATION_TEST_TARGET}
  clio_run_cxx                # Main CLIO Runtime library
  ctp::cxx                    # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}   # Threading support
)

set_target_properties(${WORKER_RESERVATION_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

add_executable(${PEER_LEASE_TEST_TARGET} ${PEER_LEASE_TEST_SOURCES})

target_include_directories(${PEER_LEASE_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${PEER_LEASE_TEST_TARGET}
  clio_run_cxx                # Main CLIO Runtime library
  ctp::cxx                    # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}   # Threading support
)

set_target_properties(${PEER_LEASE_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create takeover votes test executable.
add_executable(${TAKEOVER_VOTES_TEST_TARGET} ${TAKEOVER_VOTES_TEST_SOURCES})

target_include_directories(${TAKEOVER_VOTES_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${TAKEOVER_VOTES_TEST_TARGET}
  clio_run_cxx                # Main CLIO Runtime library
  ctp::cxx                    # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}   # Threading support
)

set_target_properties(${TAKEOVER_VOTES_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create protocol number test executable.
add_executable(${PEER_PROTOCOLS_TEST_TARGET} ${PEER_PROTOCOLS_TEST_SOURCES})

target_include_directories(${PEER_PROTOCOLS_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${PEER_PROTOCOLS_TEST_TARGET}
  clio_run_cxx                # Main CLIO Runtime library
  ctp::cxx                    # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}   # Threading support
)

set_target_properties(${PEER_PROTOCOLS_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create unreachable peer test executable.
add_executable(${UNREACHABLE_PEER_TEST_TARGET} ${UNREACHABLE_PEER_TEST_SOURCES})

target_include_directories(${UNREACHABLE_PEER_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include
)

target_link_libraries(${UNREACHABLE_PEER_TEST_TARGET}
  clio_run_cxx                # Main CLIO Runtime library
  clio_admin_client           # Admin module client
  ctp::cxx                    # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}   # Threading support
)

set_target_properties(${UNREACHABLE_PEER_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

# Create Bdev AllocPolicy test executable.
# Exercises CreateParams (serialization + YAML `alloc:` parsing) and drives
# MemBdevTransport directly, so it needs no runtime server and no GPU.
add_executable(${BDEV_ALLOC_POLICY_TEST_TARGET} ${BDEV_ALLOC_POLICY_TEST_SOURCES})

target_include_directories(${BDEV_ALLOC_POLICY_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
  ${CLIO_RUN_ROOT}/modules/admin/include
  ${CLIO_RUN_ROOT}/modules/bdev/include
)

target_link_libraries(${BDEV_ALLOC_POLICY_TEST_TARGET}
  clio_bdev_runtime           # MemBdevTransport lives here
  clio_bdev_client            # Bdev module client
  clio_admin_client           # Admin module client
  clio_run_cxx                # Main CLIO Runtime library
  ctp::cxx                    # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}   # Threading support
)

set_target_properties(${BDEV_ALLOC_POLICY_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)

set_target_properties(${BDEV_ALLOC_POLICY_TEST_TARGET} PROPERTIES
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)


# GPU runtime tests removed — kernels now submit tasks to the CPU
# runtime via gpu2cpu_queue (see test/unit/gpu/test_sycl_*.cc).
if(FALSE)
  add_cuda_executable(${IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET} TRUE ${IPC_ALLOCATE_BUFFER_GPU_TEST_SOURCES}
    INCLUDE_DIRS
      ${CLIO_RUN_ROOT}/test
      ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
    LINK_LIBS clio_run_cxx ctp::cuda_cxx
  )
  target_include_directories(${IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET} PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
    ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
  )
  target_link_libraries(${IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET}
    clio_run_cxx
    ctp::cuda_cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(${IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET} PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME ${IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET} COMMAND ${IPC_ALLOCATE_BUFFER_GPU_TEST_TARGET})

  # GPU runtime / buddy-benchmark CUDA-only tests removed along with
  # the GPU runtime concept.
endif()

# GPU producer-only stress test.
#
# Three flavors compile from the same `test_gpu_kernel_stress_common.h`
# host fixture, one per backend. Each runs the same end-to-end pipeline
# (allocate registered backend -> place N tasks -> launch a kernel
# that submits all N concurrently via gpu2cpu_queue -> CPU worker
# dispatches MOD_NAME::Runtime::GpuSubmit -> verify formula).
if(CLIO_CORE_ENABLE_CUDA)
  add_cuda_executable(test_gpu_kernel_stress FALSE
    gpu/test_gpu_kernel_stress_gpu.cc
    INCLUDE_DIRS
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
      ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
      ${CLIO_RUN_ROOT}/modules/admin/include
    LINK_LIBS
      clio_run_cxx
      clio_run_cxx_gpu
      clio_admin_client
      clio_MOD_NAME_client
      ctp::cuda_cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(test_gpu_kernel_stress PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME cr_gpu_kernel_stress_cuda COMMAND test_gpu_kernel_stress
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_gpu_kernel_stress_cuda PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
    LABELS "gpu;cuda;stress"
  )
endif()

# gpu2cpu ring backpressure: a producer-only kernel that submits far more tasks
# than `queue_depth` parks inside ring_buffer::Emplace()'s wait-for-space spin.
# Asserts the CPU consumer still drains every one of them. See the file header
# for how this relates to the gsbench chunks*snaps > queue_depth deadlock.
if(CLIO_CORE_ENABLE_CUDA)
  add_cuda_executable(test_gpu2cpu_backpressure FALSE
    gpu/test_gpu2cpu_backpressure_gpu.cc
    INCLUDE_DIRS
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
      ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
      ${CLIO_RUN_ROOT}/modules/admin/include
    LINK_LIBS
      clio_run_cxx
      clio_run_cxx_gpu
      clio_admin_client
      clio_MOD_NAME_client
      ctp::cuda_cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(test_gpu2cpu_backpressure PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME cr_gpu2cpu_backpressure_cuda COMMAND test_gpu2cpu_backpressure
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_gpu2cpu_backpressure_cuda PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10501"
    TIMEOUT 180
    LABELS "gpu;cuda;backpressure"
  )
endif()

if(CLIO_CORE_ENABLE_ROCM)
  add_rocm_gpu_executable(test_gpu_kernel_stress FALSE
    gpu/test_gpu_kernel_stress_gpu.cc
  )
  target_include_directories(test_gpu_kernel_stress PUBLIC
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
    ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
    ${CLIO_RUN_ROOT}/modules/admin/include
  )
  target_link_libraries(test_gpu_kernel_stress PUBLIC
    clio_run_cxx
    clio_run_cxx_gpu
    clio_admin_client
    clio_MOD_NAME_client
    ctp::rocm_cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(test_gpu_kernel_stress PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME cr_gpu_kernel_stress_rocm COMMAND test_gpu_kernel_stress
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_gpu_kernel_stress_rocm PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
    LABELS "gpu;rocm;stress"
  )
endif()

if(CLIO_CORE_ENABLE_SYCL)
  add_sycl_executable(test_gpu_kernel_stress FALSE
    gpu/test_gpu_kernel_stress_sycl.cc
    INCLUDE_DIRS
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
      ${CLIO_RUN_ROOT}/modules/MOD_NAME/include
      ${CLIO_RUN_ROOT}/modules/admin/include
    LINK_LIBS
      clio_run_cxx
      clio_run_cxx_gpu
      clio_admin_client
      clio_MOD_NAME_client
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(test_gpu_kernel_stress PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME cr_gpu_kernel_stress_sycl COMMAND test_gpu_kernel_stress
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_gpu_kernel_stress_sycl PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
    LABELS "gpu;sycl;stress"
    # DISABLED: a DPC++ device-codegen defect, not a product bug. Narrowed to
    # a self-contradiction inside ONE kernel invocation -- `fp.IsNull()`
    # returns FALSE twice when called explicitly, and TRUE in the very next
    # `if (!fp.IsNull())`, on the same local object:
    #
    #   host:   sizeof(FullPtr)=24 IsNull=0 ptr=0x... off=0
    #   device: sizeof=24 ptr_nonnull=1 off=0 IsNull=0 IsNull_again=0
    #   ...yet the else branch runs (proved by changing its sentinel 99->98)
    #
    # Both sides agree on layout (24 bytes) and on the field values, so this
    # is not a capture-layout or USM-coherence problem. IsNull() bottoms out
    # in opt_atomic::load(), which on the SYCL device pass is a
    # sycl::atomic_ref built over host-registered memory -- the same
    # invalid-atomic hazard already recorded for the gpu2cpu queue. The CUDA
    # twin (cr_gpu_kernel_stress_cuda) passes the identical deck.
    #
    # Disabled rather than deleted or silently skipped: the suite should be
    # green on things it can actually diagnose, and this needs a DPC++-level
    # fix (or an atomic-free IsNull path) that is out of scope here.
    DISABLED TRUE
  )
endif()

# GPU task-trace, POD-transfer, and runtime tests were removed along
# with the GPU runtime. On SYCL the kernel→CPU path currently has NO running
# test: cr_gpu_kernel_stress_sycl above is disabled, and the
# test_sycl_chimod_to_cpu / test_sycl_cte_* tests this note used to cite do
# not exist. On Intel GPUs the in-kernel Future::Wait() cannot observe the
# host's completion write at all (issue #1086), so that path needs a design
# change, not just a test.

# GPU coroutine test removed along with the GPU runtime concept.

# Enable CTest integration if testing is enabled
if(CLIO_CORE_ENABLE_TESTS)
  # Core Runtime Tests
  # Single ctest entry runs the whole binary in one clio_run init/finalize cycle.
  # Previously 8 redundant entries each invoked the full unfiltered binary, which
  # serialized via RESOURCE_LOCK but multiplied clio_run shutdown ZMQ-race exposure.
  # Task-stat model persistence (issue #956). Own ctest entry => own process:
  # it brings up an in-process runtime and CLIO_INIT is once-per-process.
  add_test(
    NAME cr_task_stat_model_tests
    COMMAND ${TASK_STAT_MODEL_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_task_stat_model_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_TEST_MODE=1;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  # Creates of one pool at once (#1832). Own process: in-process runtime.
  add_test(
    NAME cr_pool_create_race
    COMMAND ${POOL_CREATE_RACE_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_pool_create_race PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_TEST_MODE=1;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10540"
    TIMEOUT 300
  )

  # LoadTaskArchive::bulk size bounds. Own process: in-process runtime.
  add_test(
    NAME cr_task_archive_bulk_tests
    COMMAND ${TASK_ARCHIVE_BULK_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_task_archive_bulk_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_TEST_MODE=1;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
    RESOURCE_LOCK "clio_runtime_port"
  )

  # ChiMod ABI-fingerprint check: no runtime, just ModuleManager::LoadChiMod
  # on the stand-in libraries.
  add_test(
    NAME cr_chimod_abi_check
    COMMAND ${CHIMOD_ABI_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_chimod_abi_check PROPERTIES TIMEOUT 60)

  # Web dashboard (issue #990). Own ctest entry => own process: it brings up an
  # in-process runtime, and CLIO_INIT is once-per-process. The dashboard binds an
  # ephemeral port (CLIO_VIZ_PORT=0, set by the test itself) so a concurrently
  # running daemon cannot collide with it -- only the RPC port needs the shared
  # lock that CLIO_PORT implies.
  if(Poco_FOUND)
    add_test(
      NAME cr_viz_tests
      COMMAND ${VIZ_TEST_TARGET}
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_viz_tests PROPERTIES
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_TEST_MODE=1;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
      TIMEOUT 300
      RESOURCE_LOCK "clio_runtime_port"
    )
  endif()

  add_test(
    NAME cr_unit_tests
    COMMAND ${TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_unit_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;CLIO_TEST_MODE=1;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 600
  )

  # AggregateOut contract lint (issue #915). Pure source scan: fast, no
  # runtime, no ports, safe under every sanitizer.
  add_test(
    NAME cr_aggregate_out_contract
    COMMAND ${AGGREGATE_OUT_CONTRACT_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_aggregate_out_contract PROPERTIES
    TIMEOUT 120
  )

  # IPC AllocateBuffer Tests
  add_test(
    NAME cr_ipc_allocate_buffer_basic_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_basic_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_types_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_types_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_sizes_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_sizes_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_multiple_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_multiple_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_client_runtime_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_client_runtime_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_error_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_error_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_alignment_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_alignment_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  add_test(
    NAME cr_ipc_allocate_buffer_documentation_tests
    COMMAND ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_allocate_buffer_documentation_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  # Per-Process Shared Memory Tests (POSIX fork-based — Linux/macOS only)
  if(NOT WIN32)
  add_test(
    NAME cr_per_process_shm_tests
    COMMAND ${PER_PROCESS_SHM_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_per_process_shm_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 600
  )
  endif()

  # Autogen Coverage Tests (requires CAE)
  if(CLIO_CORE_ENABLE_CAE)
  add_test(
    NAME cr_autogen_coverage_tests
    COMMAND ${AUTOGEN_COVERAGE_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  # "cae": this per-method battery exercises the CAE autogen lib_exec dispatch
  # arms for the custom task types (ParseOmni/ProcessHdf5Dataset) that the
  # sweep can't construct generically. Together with cr_autogen_sweep_tests it
  # lifts context-assimilation-engine/.../autogen/core_lib_exec.cc to ~93% in
  # the single-node CAE coverage phase (was ~2% — those serialize/copy arms
  # otherwise only run when a task crosses the network).
  set_tests_properties(cr_autogen_coverage_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
    LABELS "cae;msan_skip"
  )
  endif()  # CLIO_CORE_ENABLE_CAE

  # Streaming Tests
  add_test(
    NAME cr_streaming_small_output_tests
    COMMAND ${STREAMING_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_streaming_small_output_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 60
  )

  add_test(
    NAME cr_streaming_large_output_tests
    COMMAND ${STREAMING_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_streaming_large_output_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 60
  )

  add_test(
    NAME cr_streaming_bitfield_tests
    COMMAND ${STREAMING_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_streaming_bitfield_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 60
  )

  add_test(
    NAME cr_all_streaming_tests
    COMMAND ${STREAMING_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_all_streaming_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 180
  )

  # CLIO_FORCE_NET stress variants: route every task through the loopback
  # run-to-run network path so the serialize/send/recv/aggregate path is
  # exercised for all streaming + autogen task types on a single node.
  clio_add_force_net_test(
    NAME cr_streaming_force_net
    COMMAND ${STREAMING_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )

  # Runtime-heap leak regression (issue #563 / #560). Runs only the leak-check
  # test case under force-net so every RPC exercises the ZMQ cpu2cpu path that
  # allocates the server-side FutureShm. The assertion is active only when the
  # build defines CTP_ALLOC_TRACK_SIZE (-DCLIO_CORE_ENABLE_LEAK_CHECK=ON);
  # otherwise it is a fast no-op, so it is safe to register unconditionally.
  clio_add_force_net_test(
    NAME cr_streaming_leak_force_net
    COMMAND ${STREAMING_TEST_TARGET} "Runtime Heap Leak Check"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )
  if(CLIO_CORE_ENABLE_CAE)
  clio_add_force_net_test(
    NAME cr_autogen_coverage_force_net
    COMMAND ${AUTOGEN_COVERAGE_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
  )
  endif()  # CLIO_CORE_ENABLE_CAE

  # External Client Tests (POSIX fork-based — Linux/macOS only)
  # NOTE: Each test case must run in its own process because CLIO_INIT has
  # a static guard that prevents re-initialization. Running all tests in one
  # process causes the static guard to return true for subsequent calls,
  # breaking tests that expect initialization failure.
  if(NOT WIN32)
  add_test(
    NAME cr_external_client_basic_connection
    COMMAND ${EXTERNAL_CLIENT_TEST_TARGET} "ExternalClient - Basic Connection"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_external_client_basic_connection PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )

  add_test(
    NAME cr_external_client_multiple_clients
    COMMAND ${EXTERNAL_CLIENT_TEST_TARGET} "ExternalClient - Multiple Clients"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_external_client_multiple_clients PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )

  add_test(
    NAME cr_external_client_without_server
    COMMAND ${EXTERNAL_CLIENT_TEST_TARGET} "ExternalClient - Connection Without Server"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_external_client_without_server PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )

  # Issue #1015: CLIO_WITH_RUNTIME=1 must attach to a running daemon, not fail
  # and not start a second runtime. Own process: CLIO_INIT is once-per-process.
  add_test(
    NAME cr_external_client_with_runtime_attaches
    COMMAND ${EXTERNAL_CLIENT_TEST_TARGET} "ExternalClient - WITH_RUNTIME=1 attaches to a running runtime"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_external_client_with_runtime_attaches PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )

  add_test(
    NAME cr_external_client_operations
    COMMAND ${EXTERNAL_CLIENT_TEST_TARGET} "ExternalClient - Client Operations"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_external_client_operations PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )
  endif()

  # #721: console-less daemon spawn stays serviceable. Cross-platform (registered
  # outside the NOT WIN32 block above): the SystemInfo spawn refactor lets it run
  # on Windows CI, where the WSAStartup regression actually lived. Spawns its own
  # daemon on port 10615 — serialize with the other live-runtime tests.
  add_test(
    NAME cr_detached_spawn
    COMMAND clio_run_detached_spawn_tests
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_detached_spawn PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10615"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 120
    LABELS "runtime;transport;detached"
  )

  # Runtime Cleanup Tests
  add_test(
    NAME cr_runtime_cleanup_tests
    COMMAND ${RUNTIME_CLEANUP_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_runtime_cleanup_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )

  add_test(
    NAME cr_address_table_wal
    COMMAND test_address_table_wal
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_address_table_wal PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 120
  )

  # Worker load-reservation Tests (no server, no GPU — safe to run anywhere)
  add_test(
    NAME cr_worker_reservation_tests
    COMMAND ${WORKER_RESERVATION_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_worker_reservation_tests PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
  )

  add_test(
    NAME cr_peer_lease_tests
    COMMAND ${PEER_LEASE_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_peer_lease_tests PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
  )

  add_test(
    NAME cr_takeover_votes_tests
    COMMAND ${TAKEOVER_VOTES_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_takeover_votes_tests PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
  )

  add_test(
    NAME cr_peer_protocols_tests
    COMMAND ${PEER_PROTOCOLS_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_peer_protocols_tests PROPERTIES
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 60
  )

  add_test(
    NAME cr_unreachable_peer
    COMMAND ${UNREACHABLE_PEER_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_unreachable_peer PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10620"
    TIMEOUT 60
  )

  # Bdev AllocPolicy Tests (no server, no GPU — safe to run anywhere)
  add_test(
    NAME cr_bdev_alloc_policy_tests
    COMMAND ${BDEV_ALLOC_POLICY_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_bdev_alloc_policy_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
    TIMEOUT 300
  )

  # IPC Errors Tests
  add_test(
    NAME cr_ipc_errors_tests
    COMMAND ${IPC_ERRORS_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_errors_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 120
  )

  # Client thread churn keeps the descriptor count flat (#1663), per transport
  if(NOT WIN32)
  foreach(_churn_x TCP SHM)
    string(TOLOWER ${_churn_x} _churn_lc)
    add_test(
      NAME cr_thread_churn_fds_${_churn_lc}
      COMMAND clio_run_thread_churn_fds_tests
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_thread_churn_fds_${_churn_lc} PROPERTIES
      ENVIRONMENT "CLIO_X=${_churn_x};CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 300
      LABELS "unit;runtime"
    )
  endforeach()
  endif()

  # IPC Transport Mode Tests (POSIX fork-based — Linux/macOS only)
  # NOTE: Each test case must run in its own process because CLIO_INIT has
  # a static guard that prevents re-initialization.
  if(NOT WIN32)
  add_test(
    NAME cr_ipc_transport_shm
    COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - SHM Client Connection"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_transport_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_ipc_transport_tcp
    COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - TCP Client Connection"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_transport_tcp PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_ipc_transport_ipc
    COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - IPC Client Connection"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_transport_ipc PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_ipc_transport_default
    COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - Default Mode Is TCP"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_ipc_transport_default PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )
  # issue #1039: a request that reaches the runtime before its pool exists
  # (client started mid-compose) must be held until the pool is created, not
  # consumed and dropped. One case per client ingress path.
  foreach(_late_mode SHM TCP)
    string(TOLOWER "${_late_mode}" _late_lc)
    add_test(
      NAME cr_ipc_transport_${_late_lc}_late_pool
      COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - ${_late_mode} Task Before Pool Exists"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_ipc_transport_${_late_lc}_late_pool PROPERTIES
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
      TIMEOUT 300
    )
  endforeach()
  # #1760: a request for a pool that never appears is answered with an error.
  foreach(_no_pool_mode SHM TCP IPC)
    string(TOLOWER "${_no_pool_mode}" _no_pool_lc)
    add_test(
      NAME cr_ipc_transport_${_no_pool_lc}_missing_pool
      COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - ${_no_pool_mode} Pool Never Appears"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_ipc_transport_${_no_pool_lc}_missing_pool PROPERTIES
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
      TIMEOUT 300
    )
  endforeach()
  # ... but not while this node still composes, and what was refused stays so.
  foreach(_held_case "slow_compose|Slow Compose Is Waited For"
                     "refused_twice|A Refused Request Never Runs")
    string(REPLACE "|" ";" _held_case "${_held_case}")
    list(GET _held_case 0 _held_name)
    list(GET _held_case 1 _held_title)
    add_test(
      NAME cr_ipc_transport_missing_pool_${_held_name}
      COMMAND ${IPC_TRANSPORT_MODES_TEST_TARGET} "IpcTransportMode - ${_held_title}"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_ipc_transport_missing_pool_${_held_name} PROPERTIES
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
      TIMEOUT 300
    )
  endforeach()
  endif()  # NOT WIN32 (ipc_transport_modes tests)

  # Shutdown Battletest (issue #710) — POSIX-only. Each scenario runs in its
  # own process on a dedicated port (10600) and RUN_SERIAL so no other
  # runtime-spawning test races it. Cycle count: CLIO_SHUTDOWN_BT_ITERS
  # (default 24, mirroring the #526 pipeline's 24 runs).
  if(NOT WIN32)
  set(_bt_env "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10600")
  foreach(_bt_case
      "churn|Graceful Churn|1800"
      "load|Churn Under Load|1800"
      "force|Force Under Load|1800"
      "watchdog|Watchdog Bound|600"
      "wedged|Wedged Runtime|600"
      "crash|Crash Recovery|600"
      "transports|Transport Churn|1800")
    string(REPLACE "|" ";" _bt_parts "${_bt_case}")
    list(GET _bt_parts 0 _bt_tag)
    list(GET _bt_parts 1 _bt_name)
    list(GET _bt_parts 2 _bt_timeout)
    add_test(
      NAME cr_shutdown_bt_${_bt_tag}
      COMMAND ${SHUTDOWN_BATTLETEST_TARGET} "ShutdownBattletest - ${_bt_name}"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_shutdown_bt_${_bt_tag} PROPERTIES
      ENVIRONMENT "${_bt_env}"
      TIMEOUT ${_bt_timeout}
      RUN_SERIAL TRUE
      LABELS "shutdown_battletest"
    )
  endforeach()
  endif()  # NOT WIN32 (shutdown battletest)

  # Queue-depth flurry test (issue #822): tiny queue_depth + task flurry must
  # not hang (the TIMEOUT is the hang detector).
  if(NOT WIN32)
  add_test(
    NAME cr_queue_depth_flurry
    COMMAND ${QUEUE_DEPTH_FLURRY_TEST_TARGET} "QueueDepthFlurry - depth 16 survives a 4096-task flurry"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_queue_depth_flurry PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )
  endif()

  # Client Retry Tests (POSIX fork-based — Linux/macOS only)
  # NOTE: Each test case must run in its own process because CLIO_INIT has
  # a static guard that prevents re-initialization.
  if(NOT WIN32)
  add_test(
    NAME cr_client_retry_server_restart_tcp
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Server Restart TCP"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_server_restart_tcp PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_server_restart_ipc
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Server Restart IPC"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_server_restart_ipc PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_server_restart_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Server Restart SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_server_restart_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_idle_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Idle While Runtime Replaced SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_idle_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_at_once_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Runtime Replaced At Once SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_at_once_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_mid_answer_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Runtime Killed In Mid-Answer SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_mid_answer_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_gone_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Requests While Runtime Is Gone SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_gone_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500;CLIO_SHM_IN_SHARDS=2"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_one_limit_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - One Limit Per Outage SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_one_limit_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500;CLIO_SHM_IN_SHARDS=2"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_paused_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Runtime Paused SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_paused_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_paused_tcp
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Runtime Paused TCP"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_paused_tcp PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_paused_ipc
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Runtime Paused IPC"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_paused_ipc PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_request_log
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Request Log"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_request_log PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_client_death_tcp
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Client Death TCP"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_client_death_tcp PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_client_death_ipc
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Client Death IPC"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_client_death_ipc PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )

  add_test(
    NAME cr_client_retry_client_death_shm
    COMMAND ${CLIENT_RETRY_TEST_TARGET} "ClientRetry - Client Death SHM"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_client_retry_client_death_shm PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300
  )
  endif()

  # Unordered Map LL Tests (standalone test with custom main)
  add_test(
    NAME cr_unordered_map_ll_tests
    COMMAND ${UNORDERED_MAP_LL_TEST_TARGET}
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_unordered_map_ll_tests PROPERTIES
    ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 180
  )

  # Mark all CR runtime tests as msan_skip (they use ZMQ which is uninstrumented).
  # The fork-based tests are excluded on Windows (not built there).
  set(_msan_skip_tests
    cr_unit_tests
    cr_ipc_allocate_buffer_basic_tests
    cr_ipc_allocate_buffer_types_tests
    cr_ipc_allocate_buffer_sizes_tests
    cr_ipc_allocate_buffer_multiple_tests
    cr_ipc_allocate_buffer_client_runtime_tests
    cr_ipc_allocate_buffer_error_tests
    cr_ipc_allocate_buffer_alignment_tests
    cr_ipc_allocate_buffer_documentation_tests
    cr_streaming_small_output_tests
    cr_streaming_large_output_tests
    cr_streaming_bitfield_tests
    cr_all_streaming_tests
    cr_runtime_cleanup_tests
    cr_ipc_errors_tests
    cr_unordered_map_ll_tests
  )
  if(NOT WIN32)
    list(APPEND _msan_skip_tests
      cr_per_process_shm_tests
      cr_external_client_basic_connection
      cr_external_client_multiple_clients
      cr_external_client_without_server
      cr_external_client_operations
      cr_detached_spawn
      cr_client_retry_server_restart_tcp
      cr_client_retry_server_restart_ipc
      cr_client_retry_server_restart_shm
      cr_client_retry_paused_shm
      cr_client_retry_paused_tcp
      cr_client_retry_paused_ipc
      cr_client_retry_client_death_tcp
      cr_client_retry_client_death_ipc
      cr_client_retry_client_death_shm
      cr_ipc_transport_shm
      cr_ipc_transport_tcp
      cr_ipc_transport_ipc
      cr_ipc_transport_default
    )
  endif()
  set_property(TEST ${_msan_skip_tests} APPEND PROPERTY LABELS "msan_skip")
endif()

# macOS (issue #482, fixed): the cross-process client/transport tests reach the
# runtime through a ZeroMQ DEALER->ROUTER handshake (WaitForLocalServer always
# probes over ZMQ regardless of the test's data mode). libzmq-on-Darwin cannot
# route a ROUTER reply back to a connected DEALER cross-process -- not just over
# TCP loopback but over ipc:// too (the in-process #490 ipc:// workaround did not
# fix the cross-process case). The client<->runtime control path now uses the
# non-ZMQ unix-domain SocketTransport on macOS (ClientInit / WaitForLocalServer /
# ReconnectToOriginalHost in ipc_manager.cc), which is connection-oriented and
# routes replies over the same fd with no identity routing -- exactly the path
# the kIpc tests (cr_ipc_transport_ipc, cr_client_retry_*_ipc) already take, and
# which passes on macOS 14+. ipc_mode_ is unchanged, so SHM mode keeps its
# shared-memory data path. So the tests are enabled again on macOS; they keep the
# msan_skip label (multiprocess + uninstrumented libzmq) applied above.

# Custom targets for running specific test categories
add_custom_target(test_runtime
  COMMAND ${TEST_TARGET}
  DEPENDS ${TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio runtime tests"
)

add_custom_target(test_client
  COMMAND ${TEST_TARGET}
  DEPENDS ${TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio client tests"
)

add_custom_target(test_tasks
  COMMAND ${TEST_TARGET}
  DEPENDS ${TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio task tests"
)

add_custom_target(test_errors
  COMMAND ${TEST_TARGET}
  DEPENDS ${TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio error handling tests"
)

add_custom_target(test_performance
  COMMAND ${TEST_TARGET}
  DEPENDS ${TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio performance tests"
)

# Custom targets for per-process shared memory tests (Linux/macOS only — the
# underlying binary is fork-based so it isn't built on Windows).
if(NOT WIN32)
add_custom_target(test_per_process_shm
  COMMAND ${PER_PROCESS_SHM_TEST_TARGET}
  DEPENDS ${PER_PROCESS_SHM_TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio per-process shared memory tests"
)

add_custom_target(test_per_process_shm_large
  COMMAND ${PER_PROCESS_SHM_TEST_TARGET}
  DEPENDS ${PER_PROCESS_SHM_TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio per-process shared memory large allocation tests (>1GB)"
)

add_custom_target(test_per_process_shm_stress
  COMMAND ${PER_PROCESS_SHM_TEST_TARGET}
  DEPENDS ${PER_PROCESS_SHM_TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running Clio per-process shared memory stress tests"
)
endif()  # NOT WIN32

# Custom target to run all core unit tests
add_custom_target(test_all_unit
  COMMAND ${TEST_TARGET}
  DEPENDS ${TEST_TARGET}
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  COMMENT "Running all Clio core unit tests"
)

# Install test executables.
# Fork-based POSIX-only tests are skipped on Windows (see add_executable guards).
set(_install_test_targets
  ${TEST_TARGET}
  ${IPC_ALLOCATE_BUFFER_TEST_TARGET}
  ${UNORDERED_MAP_LL_TEST_TARGET}
  ${SAVE_LOAD_TASK_TEST_TARGET}
  ${LOCAL_TASK_ARCHIVE_TEST_TARGET}
  ${TASK_STAT_MODEL_TEST_TARGET}
  ${POOL_CREATE_RACE_TEST_TARGET}
  ${TASK_ARCHIVE_BULK_TEST_TARGET}
  ${STREAMING_TEST_TARGET}
  ${RUNTIME_CLEANUP_TEST_TARGET}
  ${IPC_ERRORS_TEST_TARGET}
  ${WORKER_RESERVATION_TEST_TARGET}
  ${PEER_LEASE_TEST_TARGET}
  ${TAKEOVER_VOTES_TEST_TARGET}
  ${PEER_PROTOCOLS_TEST_TARGET}
  ${UNREACHABLE_PEER_TEST_TARGET}
)
if(NOT WIN32)
  list(APPEND _install_test_targets
    ${PER_PROCESS_SHM_TEST_TARGET}
    ${EXTERNAL_CLIENT_TEST_TARGET}
    ${CLIENT_RETRY_TEST_TARGET}
    ${IPC_TRANSPORT_MODES_TEST_TARGET}
    ${SHUTDOWN_BATTLETEST_TARGET}
  )
endif()
if(CLIO_CORE_ENABLE_CAE)
  list(APPEND _install_test_targets ${AUTOGEN_COVERAGE_TEST_TARGET})
endif()
if(Poco_FOUND)
  list(APPEND _install_test_targets ${VIZ_TEST_TARGET})
endif()
install(TARGETS ${_install_test_targets} RUNTIME DESTINATION bin)

# Note: Module-specific tests are now in their respective module directories
# Note: Distributed tests are run via Docker using the clio_run_bdev_chimod_tests binary
# See test/unit/distributed/docker-compose.yml and run_tests.sh for distributed test execution

# MPI BDev Transport Integration Test
if(CLIO_CORE_ENABLE_MPI)
  set(MPI_BDEV_TRANSPORT_TEST_TARGET clio_run_mpi_bdev_transport_tests)
  add_executable(${MPI_BDEV_TRANSPORT_TEST_TARGET} test_mpi_bdev_transport.cc)

  target_include_directories(${MPI_BDEV_TRANSPORT_TEST_TARGET} PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
    ${CLIO_RUN_ROOT}/modules/bdev/include
    ${CLIO_RUN_ROOT}/modules/admin/include
  )

  target_link_libraries(${MPI_BDEV_TRANSPORT_TEST_TARGET}
    clio_run_cxx
    clio_bdev_client
    clio_admin_client
    ctp::cxx
    ctp::mpi
    ${CMAKE_THREAD_LIBS_INIT}
  )

  set_target_properties(${MPI_BDEV_TRANSPORT_TEST_TARGET} PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )

  install(TARGETS ${MPI_BDEV_TRANSPORT_TEST_TARGET}
    RUNTIME DESTINATION bin
  )

  if(CLIO_CORE_ENABLE_TESTS)
    # 4-rank test: server + SHM + TCP + IPC clients
    add_test(
      NAME cr_mpi_bdev_transport_all_modes
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 4
              ${MPIEXEC_PREFLAGS}
              ${CMAKE_BINARY_DIR}/bin/${MPI_BDEV_TRANSPORT_TEST_TARGET}
              ${MPIEXEC_POSTFLAGS}
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    # 4 ranks: OpenMPI refuses to start more ranks than it counts slots
    # (physical cores), so a small VM or laptop failed this before the test
    # ran. The MCA env var lets it oversubscribe; MPICH ignores it (unlike
    # --oversubscribe, which MPICH rejects).
    set_tests_properties(cr_mpi_bdev_transport_all_modes PROPERTIES
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500;OMPI_MCA_rmaps_base_oversubscribe=1"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 300
    )

    # 2-rank test: server + TCP client (minimal)
    add_test(
      NAME cr_mpi_bdev_transport_minimal
      COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} 2
              ${MPIEXEC_PREFLAGS}
              ${CMAKE_BINARY_DIR}/bin/${MPI_BDEV_TRANSPORT_TEST_TARGET}
              ${MPIEXEC_POSTFLAGS}
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_mpi_bdev_transport_minimal PROPERTIES
      ENVIRONMENT "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 180
    )
  endif()
endif()

# Print configuration summary
message(STATUS "Clio core unit tests configured:")
message(STATUS "  Test target: ${TEST_TARGET}")
message(STATUS "  Test sources: ${TEST_SOURCES}")
message(STATUS "  IPC AllocateBuffer test target: ${IPC_ALLOCATE_BUFFER_TEST_TARGET}")
message(STATUS "  Per-Process SHM test target: ${PER_PROCESS_SHM_TEST_TARGET}")
message(STATUS "  CTest enabled: ${CLIO_CORE_ENABLE_TESTS}")
message(STATUS "  Output directory: ${CMAKE_BINARY_DIR}/bin")
message(STATUS "")
message(STATUS "Module-specific tests are in:")
message(STATUS "  - modules/admin/test/")
message(STATUS "  - modules/bdev/test/")
message(STATUS "  - modules/MOD_NAME/test/")
add_subdirectory(cli)
add_subdirectory(autogen_more)
add_subdirectory(internals)

#------------------------------------------------------------------------------
# Yieldable (cooperative) CUDA kernels. Pure CUDA + the header -- no runtime,
# no SHM, no ports, so it needs none of the cleanup fixtures the other GPU
# tests do and runs in well under a second.
#------------------------------------------------------------------------------
if(CLIO_CORE_ENABLE_CUDA)
  add_cuda_executable(test_yieldable FALSE
    gpu/test_yieldable_gpu.cc
    INCLUDE_DIRS
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
    LINK_LIBS
      clio_run_cxx
      ctp::cuda_cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(test_yieldable PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME cr_yieldable COMMAND test_yieldable
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_yieldable PROPERTIES
    TIMEOUT 120
    LABELS "gpu;cuda;yieldable"
    RUN_SERIAL TRUE
  )
endif()

if(CLIO_CORE_ENABLE_CUDA)
  add_cuda_executable(test_yield_stack FALSE
    gpu/test_yield_stack_gpu.cc
    INCLUDE_DIRS
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
    LINK_LIBS
      clio_run_cxx
      ctp::cuda_cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(test_yield_stack PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(NAME cr_yield_stack COMMAND test_yield_stack
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_yield_stack PROPERTIES
    TIMEOUT 120
    LABELS "gpu;cuda;yieldable"
    RUN_SERIAL TRUE
  )
endif()
