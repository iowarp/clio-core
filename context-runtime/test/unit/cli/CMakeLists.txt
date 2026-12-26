# CMakeLists.txt for clio_run CLI command unit tests
# Tests the clio_run_commands static library (refresh/monitor/compose/
# migrate/start/stop) plus the clio_run binary's argument dispatch.
cmake_minimum_required(VERSION 3.10)

# The runtime-fallback (crash-isolation punt-to-main) feature was removed pending
# a more foundational design. Its end-to-end tests (clio_run_cte_fallback_test,
# clio_run_fallback_runtime_test) are kept in-tree but gated OFF so they are
# neither built nor run until the feature is reintroduced. Flip this ON to
# resurrect them alongside a fallback implementation.
option(CLIO_CORE_ENABLE_RUNTIME_FALLBACK
       "Build/run the runtime-fallback (crash-isolation) integration tests" OFF)

# POSIX-only: the test drives the clio_run binary as a subprocess and
# inspects exit codes via <sys/wait.h>.
if(NOT WIN32)

set(CLI_TEST_TARGET clio_run_cli_command_tests)

add_executable(${CLI_TEST_TARGET} test_clio_run_cli.cc)

target_include_directories(${CLI_TEST_TARGET} PRIVATE
  ${CLIO_RUN_ROOT}/include
  ${CLIO_RUN_ROOT}/test  # For simple_test.h
)

target_link_libraries(${CLI_TEST_TARGET}
  clio_run_commands          # Command entry points (RefreshRepo, ...)
  clio_run_cxx               # Main CLIO Runtime library
  ctp::cxx                   # ClioCtp library
  ${CMAKE_THREAD_LIBS_INIT}  # Threading support
)

# The test invokes the clio_run binary as a subprocess; ensure it is built
# and tell the test where it lives.
add_dependencies(${CLI_TEST_TARGET} clio_run)
target_compile_definitions(${CLI_TEST_TARGET} PRIVATE
  CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")

set_target_properties(${CLI_TEST_TARGET} PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
  RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
)

if(CLIO_CORE_ENABLE_TESTS)
  # CLIO_WAIT_SERVER=0 makes client-mode commands (stop/monitor/compose/
  # migrate) fail immediately when no runtime is up, so no daemon is ever
  # started or waited for. CLIO_PORT is off the default 10500 to avoid
  # colliding with concurrently running runtime tests.
  set(_cli_test_env
    "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_WAIT_SERVER=0;CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10599")

  add_test(
    NAME cr_cli_refresh_repo_tests
    COMMAND ${CLI_TEST_TARGET} "RefreshRepo"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_refresh_repo_tests PROPERTIES
    ENVIRONMENT "${_cli_test_env}"
    TIMEOUT 60
    LABELS "msan_skip"
  )

  add_test(
    NAME cr_cli_dispatch_tests
    COMMAND ${CLI_TEST_TARGET} "CliDispatch"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_dispatch_tests PROPERTIES
    ENVIRONMENT "${_cli_test_env}"
    TIMEOUT 90
    LABELS "msan_skip"
  )

  add_test(
    NAME cr_cli_client_error_tests
    COMMAND ${CLI_TEST_TARGET} "CliClientError"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_client_error_tests PROPERTIES
    ENVIRONMENT "${_cli_test_env}"
    TIMEOUT 90
    LABELS "msan_skip"
  )
  # Live-runtime variant: spawns its own clio_run daemon on port 10601 via
  # clio::run::test::RuntimeServer (always reaped — destructor SIGTERM/SIGKILLs),
  # then drives monitor/compose/migrate/stop through the binary. The shared
  # memory segment name is per-user, so serialize with the other tests that
  # run a runtime.
  set(_cli_live_env
    "CLIO_REPO_PATH=${CMAKE_BINARY_DIR}/bin;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1")
  if(APPLE)
    # macOS (issue #482): the local ZMQ DEALER->ROUTER control plane does not
    # deliver ClientConnect replies on the macos-14/15/26 CI runners, so every
    # live-daemon client command times out. Drive the clients over the
    # unix-socket IPC transport instead — the path cr_ipc_transport_ipc and
    # cr_client_retry_*_ipc prove out on those same runners.
    string(APPEND _cli_live_env ";CLIO_IPC_MODE=ipc")
  endif()
  add_test(
    NAME cr_cli_runtime_command_tests
    COMMAND ${CLI_TEST_TARGET} "CliRuntime"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_runtime_command_tests PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 110
    LABELS "msan_skip"
  )
  # CTE WAL restart test: full persistence cycle (compose with restart:true,
  # write WAL, snapshot, daemon restart, replay). Spawns its own daemons on
  # port 10602 — serialize with the other live-runtime tests.
  add_executable(clio_run_cte_wal_restart_test test_cte_wal_restart.cc)
  target_include_directories(clio_run_cte_wal_restart_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_cte_wal_restart_test
    clio_cte_core_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_cte_wal_restart_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_cte_wal_restart_test clio_run)
  set_target_properties(clio_run_cte_wal_restart_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_cte_wal_restart
    COMMAND clio_run_cte_wal_restart_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_cte_wal_restart PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 110
    LABELS "msan_skip"
  )
  # CTE failure recovery (#725, #1059): corrupt snapshot/WAL on restart must
  # not kill the daemon; a PutBlob whose data write fails (RLIMIT_FSIZE on the
  # daemon, Linux) must leave the blob at its committed size. Each case runs
  # in its own process (one client init per process) on its own port.
  add_executable(clio_run_cte_failure_recovery_test test_cte_failure_recovery.cc)
  target_include_directories(clio_run_cte_failure_recovery_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_cte_failure_recovery_test
    clio_cte_core_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_cte_failure_recovery_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_cte_failure_recovery_test clio_run)
  set_target_properties(clio_run_cte_failure_recovery_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set(_recovery_cases CorruptRestore BlobTimes)
  if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
    # SystemInfo::SetProcessFileSizeLimit (prlimit) is Linux-only and fails
    # elsewhere, so the case is only registered here.
    list(APPEND _recovery_cases PutBlobRollback)
  endif()
  foreach(_case ${_recovery_cases})
    add_test(
      NAME cr_cli_cte_${_case}
      COMMAND clio_run_cte_failure_recovery_test "${_case}"
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_cli_cte_${_case} PROPERTIES
      ENVIRONMENT "${_cli_live_env}"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 120
      LABELS "msan_skip"
    )
  endforeach()
  # Client-crash PutBlob test (issues #722 + "client dies mid-op"): spawns its
  # own daemon, forks a client that fires a PutBlob burst then _exit()s without
  # waiting, and asserts the daemon (a) drops the undeliverable responses and
  # (b) leaks no SHM (ReportRuntimeLeaks at graceful shutdown). Name contains
  # "leak" so the Leak Check CI (-R "leak|...") runs it. Serialize with the other
  # live-runtime tests via the shared RESOURCE_LOCK.
  add_executable(clio_run_client_crash_putblob_test test_client_crash_putblob.cc)
  target_include_directories(clio_run_client_crash_putblob_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_client_crash_putblob_test
    clio_cte_core_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_client_crash_putblob_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  # The forked client PutBlobs against the daemon's default compose, so the CTE
  # core + bdev module runtimes must be built for the daemon to load them.
  add_dependencies(clio_run_client_crash_putblob_test
    clio_run clio_cte_core_runtime clio_bdev_runtime)
  set_target_properties(clio_run_client_crash_putblob_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_client_crash_leak
    COMMAND clio_run_client_crash_putblob_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_client_crash_leak PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 300
    LABELS "msan_skip;leak;crash"
  )

  # Issue #970: a task submitted AFTER ClientFinalize must fail rather than park
  # forever, or the process never leaves exit(). Forks a client that registers an
  # atexit handler BEFORE clio init -- reproducing HDF5's position in the LIFO
  # ordering, without needing HDF5 -- and asserts the child exits.
  add_executable(clio_run_client_exit_wait_test test_client_exit_wait.cc)
  target_include_directories(clio_run_client_exit_wait_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_client_exit_wait_test
    clio_cte_core_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_client_exit_wait_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_client_exit_wait_test
    clio_run clio_cte_core_runtime clio_bdev_runtime)
  set_target_properties(clio_run_client_exit_wait_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_client_exit_wait
    COMMAND clio_run_client_exit_wait_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  # TIMEOUT comfortably exceeds the test's own 30s child budget, so a real hang
  # is reported by the test's FAIL message rather than as an opaque ctest kill.
  set_tests_properties(cr_cli_client_exit_wait PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 180
    LABELS "msan_skip"
  )

  # Filesystem chimod test: compose bdev->cte_core->filesystem, drive the cfs
  # client (open/write/getattr/read/truncate), assert EXACT logical size.
  # Only built when the filesystem chimod is enabled.
  if(CLIO_CTE_ENABLE_FILESYSTEM)
    add_executable(clio_run_cfs_test test_cfs.cc)
    target_include_directories(clio_run_cfs_test PRIVATE
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
    )
    target_link_libraries(clio_run_cfs_test
      clio_cte_filesystem_client
      clio_cte_stream_client
      clio_cte_core_client
      clio_admin_client
      clio_run_cxx
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
    )
    target_compile_definitions(clio_run_cfs_test PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
    add_dependencies(clio_run_cfs_test clio_run clio_cte_filesystem_runtime
                     clio_cte_core_runtime clio_bdev_runtime)
    set_target_properties(clio_run_cfs_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(
      NAME cr_cli_cfs
      COMMAND clio_run_cfs_test
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_cli_cfs PROPERTIES
      ENVIRONMENT "${_cli_live_env}"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 110
      LABELS "msan_skip"
    )

    # Focused rename stress + concurrency test (issue #597): POSIX
    # rename-overwrite semantics and renames racing on shared destinations.
    add_executable(clio_run_cfs_rename_test test_cfs_rename.cc)
    target_include_directories(clio_run_cfs_rename_test PRIVATE
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
    )
    target_link_libraries(clio_run_cfs_rename_test
      clio_cte_filesystem_client
      clio_cte_core_client
      clio_admin_client
      clio_run_cxx
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
    )
    target_compile_definitions(clio_run_cfs_rename_test PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
    add_dependencies(clio_run_cfs_rename_test clio_run clio_cte_filesystem_runtime
                     clio_cte_core_runtime clio_bdev_runtime)
    set_target_properties(clio_run_cfs_rename_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(
      NAME cr_cli_cfs_rename
      COMMAND clio_run_cfs_rename_test
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_cli_cfs_rename PROPERTIES
      ENVIRONMENT "${_cli_live_env}"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 180
      LABELS "msan_skip"
    )

    # Parallel CFS overlap stress: many threads race read/write/append/unlink/
    # rmdir/readdir over a tiny shared namespace (4 files + 4 dirs). Success =
    # no crash, hang, or leak.
    add_executable(clio_run_cfs_parallel_stress_test test_cfs_parallel_stress.cc)
    target_include_directories(clio_run_cfs_parallel_stress_test PRIVATE
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
    )
    target_link_libraries(clio_run_cfs_parallel_stress_test
      clio_cte_filesystem_client
      clio_cte_core_client
      clio_admin_client
      clio_run_cxx
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
    )
    target_compile_definitions(clio_run_cfs_parallel_stress_test PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
    add_dependencies(clio_run_cfs_parallel_stress_test clio_run clio_cte_filesystem_runtime
                     clio_cte_core_runtime clio_bdev_runtime)
    set_target_properties(clio_run_cfs_parallel_stress_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(
      NAME cr_cli_cfs_parallel_stress
      COMMAND clio_run_cfs_parallel_stress_test
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_cli_cfs_parallel_stress PROPERTIES
      ENVIRONMENT "${_cli_live_env}"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 300
      LABELS "msan_skip"
    )

    # Fallback-runtime CTE test: CTE on a USER runtime backed by a bdev on a
    # MAIN runtime. Gated OFF — the runtime-fallback feature was removed (see
    # CLIO_CORE_ENABLE_RUNTIME_FALLBACK at the top of this file).
    if(CLIO_CORE_ENABLE_RUNTIME_FALLBACK)
    add_executable(clio_run_cte_fallback_test test_cte_fallback.cc)
    target_include_directories(clio_run_cte_fallback_test PRIVATE
      ${CLIO_RUN_ROOT}/include
      ${CLIO_RUN_ROOT}/test
    )
    target_link_libraries(clio_run_cte_fallback_test
      clio_cte_core_client
      clio_bdev_client
      clio_admin_client
      clio_run_cxx
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
    )
    target_compile_definitions(clio_run_cte_fallback_test PRIVATE
      CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
    add_dependencies(clio_run_cte_fallback_test clio_run clio_bdev_runtime
                     clio_cte_core_runtime)
    set_target_properties(clio_run_cte_fallback_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
      RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    add_test(
      NAME cr_cli_cte_fallback
      COMMAND clio_run_cte_fallback_test
      WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
    )
    set_tests_properties(cr_cli_cte_fallback PROPERTIES
      ENVIRONMENT "${_cli_live_env}"
      RESOURCE_LOCK "clio_runtime"
      TIMEOUT 180
      LABELS "msan_skip"
    )
    endif()
  endif()

  # Per-RPC access-control test (private containers/methods). Composes ram bdev
  # pools marked private (whole-container and per-RPC) and asserts an external
  # client's direct Write/AllocateBlocks is rejected with EACCES while a public
  # control pool succeeds. Spawns its own daemon on port 10606 — serialize with
  # the other live-runtime tests.
  add_executable(clio_run_bdev_acl_test test_bdev_acl.cc)
  target_include_directories(clio_run_bdev_acl_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_bdev_acl_test
    clio_bdev_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_bdev_acl_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_bdev_acl_test clio_run clio_bdev_runtime)
  set_target_properties(clio_run_bdev_acl_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_bdev_acl
    COMMAND clio_run_bdev_acl_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_bdev_acl PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 120
    LABELS "msan_skip"
  )

  # Fallback-runtime (crash isolation) test: spawns TWO runtimes (main with a
  # bdev, user with CLIO_FALLBACK_PORT and no bdev), then an SHM client calls the
  # bdev through the user runtime, which punts to main. Gated OFF — the
  # runtime-fallback feature was removed (see CLIO_CORE_ENABLE_RUNTIME_FALLBACK
  # at the top of this file).
  if(CLIO_CORE_ENABLE_RUNTIME_FALLBACK)
  add_executable(clio_run_fallback_runtime_test test_fallback_runtime.cc)
  target_include_directories(clio_run_fallback_runtime_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_fallback_runtime_test
    clio_bdev_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_fallback_runtime_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_fallback_runtime_test clio_run clio_bdev_runtime)
  set_target_properties(clio_run_fallback_runtime_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_fallback_runtime
    COMMAND clio_run_fallback_runtime_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_fallback_runtime PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 180
    LABELS "msan_skip"
  )
  endif()

  # Federation test (issue #270): three runtimes on this host (MAIN plus two
  # federations it does not manage), each with the fed_test pool. MAIN
  # registers a federation via `clio-run federation register`, a
  # PoolQuery::Federated Echo runs on the federation and comes back, then
  # `federation edit` moves it to the third runtime.
  add_executable(clio_run_federation_test test_federation.cc)
  target_include_directories(clio_run_federation_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_federation_test
    clio_fed_test_client
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_federation_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_federation_test clio_run clio_fed_test_runtime)
  set_target_properties(clio_run_federation_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  # One process per case: a client is initialized once per process.
  add_test(
    NAME cr_cli_federation
    COMMAND clio_run_federation_test "[cli]"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  # Compose federations: and the journal across a crash + recovering start.
  add_test(
    NAME cr_cli_federation_journal
    COMMAND clio_run_federation_test "[journal]"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  # A request for a pool the other runtime never gets is answered (#1760).
  add_test(
    NAME cr_federation_missing_pool
    COMMAND clio_run_federation_test "[fed_refuse]"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_peer_missing_pool
    COMMAND clio_run_federation_test "[peer_refuse]"
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_federation cr_cli_federation_journal
    cr_federation_missing_pool cr_peer_missing_pool PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 180
    LABELS "msan_skip"
  )

  # RestartLog unit test: pure file-level WAL behavior (no daemon).
  add_executable(clio_run_restart_log_test test_restart_log.cc)
  target_include_directories(clio_run_restart_log_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_restart_log_test
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  set_target_properties(clio_run_restart_log_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_restart_log
    COMMAND clio_run_restart_log_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_restart_log PROPERTIES
    TIMEOUT 60
    LABELS "msan_skip"
  )

  # compose start/stop/rm/list + restart-WAL integration test: drives the
  # clio_run binary against a live daemon. Spawns daemons on ports 10610-10612
  # — serialize with the other live-runtime tests.
  add_executable(clio_run_compose_restart_test test_compose_restart.cc)
  target_include_directories(clio_run_compose_restart_test PRIVATE
    ${CLIO_RUN_ROOT}/include
    ${CLIO_RUN_ROOT}/test
  )
  target_link_libraries(clio_run_compose_restart_test
    clio_admin_client
    clio_run_cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
  )
  target_compile_definitions(clio_run_compose_restart_test PRIVATE
    CLIO_RUN_EXE="$<TARGET_FILE:clio_run>")
  add_dependencies(clio_run_compose_restart_test clio_run)
  set_target_properties(clio_run_compose_restart_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
    RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  add_test(
    NAME cr_cli_compose_restart
    COMMAND clio_run_compose_restart_test
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR}/bin
  )
  set_tests_properties(cr_cli_compose_restart PROPERTIES
    ENVIRONMENT "${_cli_live_env}"
    RESOURCE_LOCK "clio_runtime"
    TIMEOUT 240
    LABELS "msan_skip"
  )
endif()  # CLIO_CORE_ENABLE_TESTS

endif()  # NOT WIN32
