#------------------------------------------------------------------------------
# Unit Tests CMakeLists.txt
#------------------------------------------------------------------------------
# This file defines all unit tests for the CAE (Content Assimilation Engine)
# and configures them as CTest targets for automated testing.
#
# Tests include:
# - Binary file assimilation
# - Range-based partial transfers
# - Error handling and validation
# - HDF5 format assimilation
# - Globus transfer integration (conditional)
#------------------------------------------------------------------------------

cmake_minimum_required(VERSION 3.10)

# Enable testing for CTest
enable_testing()

# Find required dependencies
# yaml-cpp is already found by root CMakeLists.txt

# Conditionally find HDF5 if enabled
if(CLIO_CAE_ENABLE_HDF5)
  # HDF5 is already found by root CMakeLists.txt
  if(NOT HDF5_FOUND)
    message(WARNING "CLIO_CAE_ENABLE_HDF5 is ON but HDF5 not found. HDF5 tests will be disabled.")
    set(HDF5_ENABLED FALSE)
  else()
    set(HDF5_ENABLED TRUE)
  endif()
else()
  set(HDF5_ENABLED FALSE)
endif()

#------------------------------------------------------------------------------
# Helper function to create a unit test
#------------------------------------------------------------------------------
# Creates an executable, links dependencies, and registers with CTest
#
# Arguments:
#   TEST_NAME - Name of the test executable
#   TEST_SOURCE - Path to the test source file (relative to unit/ directory)
#   EXTRA_LIBS - Additional libraries to link (optional)
#   EXTRA_INCLUDES - Additional include directories (optional)
#------------------------------------------------------------------------------
function(add_cae_unit_test TEST_NAME TEST_SOURCE)
  # Parse optional arguments
  set(options "")
  set(oneValueArgs "")
  set(multiValueArgs EXTRA_LIBS EXTRA_INCLUDES)
  cmake_parse_arguments(ARG "${options}" "${oneValueArgs}" "${multiValueArgs}" ${ARGN})

  # Create test executable
  add_executable(${TEST_NAME} ${TEST_SOURCE})

  # Link common dependencies
  target_link_libraries(${TEST_NAME}
    PRIVATE
      clio_cae_core_client
      clio_cte_core_client
      clio::run::cxx
      ctp::configure
      ${ARG_EXTRA_LIBS}
  )

  # Add common include directories
  target_include_directories(${TEST_NAME}
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${ARG_EXTRA_INCLUDES}
  )

  # Install test binary
  install(TARGETS ${TEST_NAME} DESTINATION bin)

  # Register with CTest
  add_test(NAME ${TEST_NAME} COMMAND ${TEST_NAME})

  # Set test environment variables
  set_tests_properties(${TEST_NAME} PROPERTIES
    ENVIRONMENT "CLIO_WITH_RUNTIME=1;CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/clio_config.yaml;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
    TIMEOUT 300  # 5 minute timeout
  )
endfunction()

#------------------------------------------------------------------------------
# Test 1: Binary File Assimilation
#------------------------------------------------------------------------------
# Tests basic binary file transfer functionality
# - Creates test binary file with patterned data
# - Loads OMNI configuration from YAML
# - Calls ParseOmni to transfer to CTE
# - Validates data integrity in CTE
#------------------------------------------------------------------------------
add_cae_unit_test(cae_binary_assim
  ${CMAKE_CURRENT_SOURCE_DIR}/binary_assim/test_binary_assim.cc
)

# Install test configuration
install(FILES
  ${CMAKE_CURRENT_SOURCE_DIR}/binary_assim/binary_assim_omni.yaml
  DESTINATION share/clio_cae/test/binary_assim
)

#------------------------------------------------------------------------------
# Test 2: Range-Based Partial Transfers
#------------------------------------------------------------------------------
# Tests partial file transfers using range_off and range_size
# - Creates large test file
# - Transfers specific byte ranges
# - Validates correct data and size in CTE
#------------------------------------------------------------------------------
add_cae_unit_test(cae_range_assim
  ${CMAKE_CURRENT_SOURCE_DIR}/range_test/test_range_assim.cc
)

# Set smaller file size for range test to speed up CI
set_tests_properties(cae_range_assim PROPERTIES
  ENVIRONMENT "CLIO_WITH_RUNTIME=1;CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/clio_config.yaml;TEST_FILE_SIZE=10;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"  # 10MB instead of default
)

#------------------------------------------------------------------------------
# Test 3: Error Handling and Validation
#------------------------------------------------------------------------------
# Tests error cases and validation logic
# - Invalid source paths
# - Invalid format types
# - Missing required fields
# - Malformed URIs
#------------------------------------------------------------------------------
add_cae_unit_test(cae_error_handling
  ${CMAKE_CURRENT_SOURCE_DIR}/error_test/test_error_handling.cc
)

#------------------------------------------------------------------------------
# Test 4: CAE Comprehensive Coverage Tests
#------------------------------------------------------------------------------
# Comprehensive tests for CAE Core APIs to improve code coverage
# - CAE client initialization and pool creation
# - AssimilationCtx constructors and serialization
# - ParseOmni API (binary files, ranges, multiple contexts, error cases)
# - HDF5 dataset processing (basic and error cases)
# - URL parsing and format detection
# - Integration with CTE blob storage
#------------------------------------------------------------------------------
add_executable(test_cae_comprehensive
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_comprehensive.cc
)

target_include_directories(test_cae_comprehensive
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}

)

target_link_libraries(test_cae_comprehensive
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::admin_runtime
    clio::run::bdev_runtime
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
)

# Install test binary
install(TARGETS test_cae_comprehensive DESTINATION bin)

#------------------------------------------------------------------------------
# Test 4b: CAE Config/Task Unit Tests (pure, no runtime)
#------------------------------------------------------------------------------
# Header-only coverage for core_tasks.h that the runtime tests never touch:
#   - CreateParams::LoadConfig YAML parsing (next_pool_id + empty + malformed)
#   - CreateParams serialize round-trip
#   - CreateParams copy and compose-pool-id constructors
# The summarization config moved to the summarizer chimod; its equivalent
# coverage is test_summarizer_config_units below.
# No CLIO runtime, CTE client, or network — runs in milliseconds.
#------------------------------------------------------------------------------
resolve_yaml_cpp_target()
add_executable(test_cae_config_units
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_config_units.cc
)

target_include_directories(test_cae_config_units
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_cae_config_units
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${YAML_CPP_LIBS}
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_cae_config_units DESTINATION bin)

add_test(NAME cae_config_units COMMAND test_cae_config_units)
set_tests_properties(cae_config_units PROPERTIES
  TIMEOUT 60
  LABELS "coverage;cae;config;msan_skip"
)


#------------------------------------------------------------------------------
# Test 4b: OMNI loader unit tests (pure, no runtime)
#------------------------------------------------------------------------------
# LoadOmni used to live inside util/clio_cae.cc next to main(), which made it
# unlinkable from a test and left the file at 0% coverage. It is now its own
# translation unit (cae_omni_loader) so the YAML validation can be tested.
add_executable(test_cae_omni_loader
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_omni_loader.cc
)

target_include_directories(test_cae_omni_loader
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_cae_omni_loader
  PRIVATE
    cae_omni_loader
    clio_cae_core_client
    clio::run::cxx
    ctp::cxx
    ${YAML_CPP_LIBS}
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_cae_omni_loader DESTINATION bin)

add_test(NAME cae_omni_loader COMMAND test_cae_omni_loader)
set_tests_properties(cae_omni_loader PROPERTIES
  TIMEOUT 60
  LABELS "coverage;cae;omni;msan_skip"
)
#------------------------------------------------------------------------------
# Test 4c: Summarizer Config/Task Unit Tests (pure, no runtime)
#------------------------------------------------------------------------------
# The summarization half of what test_cae_config_units used to cover, now
# against summarizer_tasks.h:
#   - SummarizerConfig::LoadConfig YAML parsing (all label_* fields + empty +
#     malformed)
#   - SummarizerConfig / LabelMatch serialize round-trips
#   - SummarizerConfig copy and compose-pool-id constructors
# Labeled "cae" so the CI coverage `cae` phase (`ctest -L cae`) keeps running
# it now that the code lives outside context-assimilation-engine/core.
#------------------------------------------------------------------------------
add_executable(test_summarizer_config_units
  ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_config_units.cc
)

target_include_directories(test_summarizer_config_units
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_summarizer_config_units
  PRIVATE
    clio_cae_summarizer_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${YAML_CPP_LIBS}
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_summarizer_config_units DESTINATION bin)

add_test(NAME summarizer_config_units COMMAND test_summarizer_config_units)
set_tests_properties(summarizer_config_units PROPERTIES
  TIMEOUT 60
  LABELS "coverage;cae;summarizer;config;msan_skip"
)

#------------------------------------------------------------------------------
# Test 4d: Summarizer rule/chunking Unit Tests (pure, no runtime)
#------------------------------------------------------------------------------
# FindLabelMatch and SplitPayload from summarizer_rules.h: rule precedence, the
# regex_search semantics and invalid-regex skip, and the chunk-boundary
# arithmetic (chunking disabled, empty payload, template deduction, sanity
# floor). Deliberately NOT labeled "integration": those two functions are the
# decision logic of the whole module, and the tests that drive them through a
# live PutBlob are integration-labeled -- which excludes them from the default
# (and PR) coverage phase. Testing them directly keeps them measured.
#------------------------------------------------------------------------------
add_executable(test_summarizer_rules
  ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_rules.cc
)

target_include_directories(test_summarizer_rules
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_summarizer_rules
  PRIVATE
    clio_cae_summarizer_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${YAML_CPP_LIBS}
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_summarizer_rules DESTINATION bin)

add_test(NAME summarizer_rules COMMAND test_summarizer_rules)
set_tests_properties(summarizer_rules PROPERTIES
  TIMEOUT 60
  LABELS "coverage;cae;summarizer;rules;msan_skip"
)

# Register individual test cases with CTest
add_test(NAME cae_clientinit COMMAND test_cae_comprehensive "[cae][core][init]")
add_test(NAME cae_assimilationctx_default COMMAND test_cae_comprehensive "[cae][ctx]")
add_test(NAME cae_assimilationctx_full COMMAND test_cae_comprehensive "[cae][ctx]")
add_test(NAME cae_assimilationctx_patterns COMMAND test_cae_comprehensive "[cae][ctx]")
add_test(NAME cae_parseomni_binary COMMAND test_cae_comprehensive "[cae][parseomni][binary]")
add_test(NAME cae_parseomni_binaryrange COMMAND test_cae_comprehensive "[cae][parseomni][binary][range]")
add_test(NAME cae_parseomni_multi COMMAND test_cae_comprehensive "[cae][parseomni][multi]")
add_test(NAME cae_parseomni_empty COMMAND test_cae_comprehensive "[cae][parseomni][error]")
add_test(NAME cae_processhdf5_basic COMMAND test_cae_comprehensive "[cae][hdf5]")
add_test(NAME cae_processhdf5_nonexistent COMMAND test_cae_comprehensive "[cae][hdf5][error]")
add_test(NAME cae_processhdf5_emptypath COMMAND test_cae_comprehensive "[cae][hdf5][error]")
add_test(NAME cae_serialization COMMAND test_cae_comprehensive "[cae][ctx][serialization]")
add_test(NAME cae_verifybinarydata COMMAND test_cae_comprehensive "[cae][integration][binary]")
add_test(NAME cae_fileurl COMMAND test_cae_comprehensive "[cae][url]")
add_test(NAME cae_iowarpurl COMMAND test_cae_comprehensive "[cae][url]")
add_test(NAME cae_binaryformat COMMAND test_cae_comprehensive "[cae][format]")
add_test(NAME cae_hdf5format COMMAND test_cae_comprehensive "[cae][format]")
add_test(NAME cae_unknownformat COMMAND test_cae_comprehensive "[cae][format]")

# Set test properties
set_tests_properties(
  cae_clientinit cae_assimilationctx_default cae_assimilationctx_full
  cae_assimilationctx_patterns cae_parseomni_binary cae_parseomni_binaryrange
  cae_parseomni_multi cae_parseomni_empty cae_processhdf5_basic
  cae_processhdf5_nonexistent cae_processhdf5_emptypath cae_serialization
  cae_verifybinarydata cae_fileurl cae_iowarpurl cae_binaryformat
  cae_hdf5format cae_unknownformat
  PROPERTIES
    TIMEOUT 120
    LABELS "coverage;cae;comprehensive;msan_skip"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
)

#------------------------------------------------------------------------------
# Test 5: HDF5 Format Assimilation (Conditional)
#------------------------------------------------------------------------------
# Tests HDF5 hierarchical data format support
# - Creates HDF5 file with multiple datasets
# - Tests dataset discovery and transfer
# - Validates metadata and tensor information
# - Tests hierarchical group structures
# Note: Requires CLIO_CORE_ENABLE_HDF5=ON
#------------------------------------------------------------------------------
if(HDF5_ENABLED)
  add_cae_unit_test(cae_hdf5_assim
    ${CMAKE_CURRENT_SOURCE_DIR}/hdf5_assim/test_hdf5_assim.cc
    EXTRA_LIBS ${HDF5_LIBRARIES}
    # The CTE root: the hdf5_vol step checks the VOL connector's cache layout
    # through adapter/hdf5_vol/clio_vol_layout.h.
    EXTRA_INCLUDES ${HDF5_INCLUDE_DIRS} ${CMAKE_SOURCE_DIR}/context-transfer-engine
  )

  # Set test labels
  set_tests_properties(cae_hdf5_assim PROPERTIES LABELS "format;cae;hdf5;msan_skip")

  # dataset_filter round trip on a generated file: one transfer per glob
  # feature of MatchGlobPattern (fnmatch on POSIX, the portable matcher on
  # Windows), each verified byte-for-byte through CTE.
  add_cae_unit_test(cae_hdf5_dataset_filter
    ${CMAKE_CURRENT_SOURCE_DIR}/hdf5_filter/test_hdf5_dataset_filter.cc
    EXTRA_LIBS ${HDF5_LIBRARIES}
    EXTRA_INCLUDES ${HDF5_INCLUDE_DIRS}
  )
  set_tests_properties(cae_hdf5_dataset_filter PROPERTIES LABELS "format;cae;hdf5;msan_skip")
endif()

#------------------------------------------------------------------------------
# Test: CSV assimilation (always on; no optional dependencies)
#------------------------------------------------------------------------------
# cae_csv_table: RFC 4180 parsing, type inference and encoding, and the
# shared dataset_filter matcher -- plain executable, no runtime.
add_executable(cae_csv_table
  ${CMAKE_CURRENT_SOURCE_DIR}/csv_assim/test_csv_table.cc
  ${CMAKE_SOURCE_DIR}/context-assimilation-engine/core/src/factory/csv_table.cc
)
target_include_directories(cae_csv_table
  PRIVATE ${CMAKE_SOURCE_DIR}/context-assimilation-engine/core/include
)
install(TARGETS cae_csv_table DESTINATION bin)
add_test(NAME cae_csv_table COMMAND cae_csv_table)
set_tests_properties(cae_csv_table PROPERTIES LABELS "format;cae;csv" TIMEOUT 60)

# cae_csv_assim: csv:: transfers with dataset_filters through ParseOmni on an
# in-process runtime, each selected column verified byte-for-byte in CTE.
add_cae_unit_test(cae_csv_assim
  ${CMAKE_CURRENT_SOURCE_DIR}/csv_assim/test_csv_assim.cc
)
set_tests_properties(cae_csv_assim PROPERTIES LABELS "format;cae;csv;msan_skip")

#------------------------------------------------------------------------------
# Test: Cloud Assimilator Factory Guard (always on)
#------------------------------------------------------------------------------
# Exercises AssimilatorFactory protocol dispatch for s3://, gs://, gcs:// — the
# loud-fail guard returns nullptr when a backend is compiled out, and a backend
# when it is compiled in. Touches no cloud service. Links the runtime library
# (where the factory + backends live) and is told which backends are enabled.
#------------------------------------------------------------------------------
add_cae_unit_test(cae_cloud_factory_guard
  ${CMAKE_CURRENT_SOURCE_DIR}/cloud_factory_guard/test_cloud_factory_guard.cc
  EXTRA_LIBS clio_cae_core_runtime
)
if(CAE_ENABLE_S3)
  target_compile_definitions(cae_cloud_factory_guard PRIVATE CAE_ENABLE_S3)
endif()
if(CAE_ENABLE_GCS)
  target_compile_definitions(cae_cloud_factory_guard PRIVATE CAE_ENABLE_GCS)
endif()
# The test's #ifdef branches must match how clio_cae_core_runtime compiled the
# factory, so mirror the HDF5 and Globus build flags onto the test target too.
if(HDF5_ENABLED)
  target_compile_definitions(cae_cloud_factory_guard PRIVATE CLIO_CAE_ENABLE_HDF5)
endif()
if(CAE_ENABLE_GLOBUS)
  target_compile_definitions(cae_cloud_factory_guard PRIVATE CAE_ENABLE_GLOBUS)
endif()
set_tests_properties(cae_cloud_factory_guard PROPERTIES LABELS "cloud;cae;factory;msan_skip")

#------------------------------------------------------------------------------
# Local path policy (path_policy.h): which paths file::/hdf5::/csv:: sources may read
# and ExportData may write. No runtime; scratch files under the temp directory.
#------------------------------------------------------------------------------
add_cae_unit_test(cae_path_policy
  ${CMAKE_CURRENT_SOURCE_DIR}/path_policy/test_path_policy.cc
  EXTRA_LIBS clio_cae_core_runtime
)
set_tests_properties(cae_path_policy PROPERTIES LABELS "cae;unit")

#------------------------------------------------------------------------------
# http(s) sources: config-file rules (http_auth.h) and the offline parts of the
# download engine (http_fetch.cc). No runtime, no network.
#------------------------------------------------------------------------------
add_executable(cae_http_auth_test
  ${CMAKE_CURRENT_SOURCE_DIR}/http_auth/test_http_auth.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/../../core/src/factory/http_fetch.cc
)
target_include_directories(cae_http_auth_test PRIVATE
  ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include
  ${CMAKE_SOURCE_DIR}/context-runtime/test         # simple_test.h
)
find_package(Threads REQUIRED)
target_link_libraries(cae_http_auth_test PRIVATE ctp::cxx Threads::Threads)
set_target_properties(cae_http_auth_test PROPERTIES
  CXX_STANDARD 20
  CXX_STANDARD_REQUIRED ON
)
add_test(NAME cae_http_auth COMMAND cae_http_auth_test)
set_tests_properties(cae_http_auth PROPERTIES TIMEOUT 60 LABELS "cae;http")
install(TARGETS cae_http_auth_test DESTINATION bin)

# The in-test HTTP server below is written against POSIX sockets, so the
# end-to-end tests are POSIX-only; the engine itself builds everywhere.
if(NOT WIN32)
  # The download engine, HttpFileAssimilator::Run and the factory's http(s)
  # dispatch end to end against an HTTP server on 127.0.0.1 inside the test,
  # through the real curl. No runtime is started and nothing leaves the host.
  add_executable(cae_http_fetch_test
    ${CMAKE_CURRENT_SOURCE_DIR}/http_fetch/test_http_fetch.cc
  )
  target_include_directories(cae_http_fetch_test PRIVATE
    ${CMAKE_SOURCE_DIR}/context-runtime/test         # simple_test.h
  )
  target_link_libraries(cae_http_fetch_test PRIVATE
    clio_cae_core_runtime
    clio_cte_core_client
    clio::run::cxx
    Threads::Threads
  )
  set_target_properties(cae_http_fetch_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )
  add_test(NAME cae_http_fetch COMMAND cae_http_fetch_test)
  set_tests_properties(cae_http_fetch PROPERTIES
    TIMEOUT 120
    LABELS "cae;http;msan_skip"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
  )
  install(TARGETS cae_http_fetch_test DESTINATION bin)
endif()

#------------------------------------------------------------------------------
# dataverse:// sources (dataverse.h): URL, JSON reader, dataset_filter rules and
# the ZIP/ZIP64 directory parser, on archives built in memory. No network.
#------------------------------------------------------------------------------
find_package(ZLIB QUIET)
if(ZLIB_FOUND)
  add_executable(cae_dataverse_test
    ${CMAKE_CURRENT_SOURCE_DIR}/dataverse/test_dataverse.cc
  )
  target_include_directories(cae_dataverse_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include
    ${CMAKE_SOURCE_DIR}/context-runtime/test         # simple_test.h
  )
  target_link_libraries(cae_dataverse_test PRIVATE ctp::cxx ZLIB::ZLIB)
  set_target_properties(cae_dataverse_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )
  add_test(NAME cae_dataverse COMMAND cae_dataverse_test)
  set_tests_properties(cae_dataverse PROPERTIES TIMEOUT 60 LABELS "cae;unit")
  install(TARGETS cae_dataverse_test DESTINATION bin)

  # Video -> HDF5 (video_hdf5.h): filter values, and a round trip of a clip the
  # test encodes. The round trip runs when CLIO_CAE_H5FFMPEG_PLUGIN_DIR names
  # the directory of libh5ffmpeg_shared.so; otherwise it checks the refusal.
  # CLIO_CAE_BUILD_H5FFMPEG_PLUGIN fetches the filter (pinned) and builds that
  # plugin here, for CI; it then becomes the default plugin directory.
  if(CLIO_CAE_ENABLE_VIDEO AND TARGET PkgConfig::CAE_FFMPEG)
    find_package(Threads REQUIRED)
    option(CLIO_CAE_BUILD_H5FFMPEG_PLUGIN
      "Fetch and build the FFMPEG HDF5 filter plugin for the video tests" OFF)
    set(_h5ffmpeg_built_dir "")
    if(CLIO_CAE_BUILD_H5FFMPEG_PLUGIN)
      include(FetchContent)
      # Sources only: the filter's own CMake project builds the Python wheel.
      FetchContent_Populate(h5ffmpeg_filter QUIET
        GIT_REPOSITORY
          https://github.com/Cai-Lab-at-University-of-Michigan/ffmpeg_HDF5_filter.git
        GIT_TAG 78f8dfa8b08c2ba610e28e7a5bcce9016b88f723
        GIT_SHALLOW FALSE
        SOURCE_DIR ${CMAKE_BINARY_DIR}/_deps/h5ffmpeg_filter-src
        SUBBUILD_DIR ${CMAKE_BINARY_DIR}/_deps/h5ffmpeg_filter-subbuild)
      set(_h5ffmpeg_src ${CMAKE_BINARY_DIR}/_deps/h5ffmpeg_filter-src/src)
      set(_h5ffmpeg_built_dir ${CMAKE_BINARY_DIR}/h5ffmpeg_plugin)
      add_library(h5ffmpeg_shared MODULE
        ${_h5ffmpeg_src}/ffmpeg_h5filter.c
        ${_h5ffmpeg_src}/ffmpeg_h5plugin.c
        ${_h5ffmpeg_src}/ffmpeg_native.c
        ${_h5ffmpeg_src}/ffmpeg_utils.c)
      target_include_directories(h5ffmpeg_shared PRIVATE ${HDF5_INCLUDE_DIRS})
      target_link_libraries(h5ffmpeg_shared PRIVATE PkgConfig::CAE_FFMPEG
        ${HDF5_LIBRARIES})
      # The filter exports generic names (encode, decode) and calls them
      # through the PLT; bind those calls to its own definitions, or another
      # library's `encode` in the process takes them over.
      target_link_options(h5ffmpeg_shared PRIVATE -Wl,-Bsymbolic)
      set_target_properties(h5ffmpeg_shared PROPERTIES
        PREFIX "lib"
        C_STANDARD 11
        C_EXTENSIONS ON
        LIBRARY_OUTPUT_DIRECTORY ${_h5ffmpeg_built_dir})
    endif()
    add_executable(cae_video_hdf5_test
      ${CMAKE_CURRENT_SOURCE_DIR}/video/test_video_hdf5.cc
      $<TARGET_OBJECTS:cae_video_hdf5_obj>)
    target_include_directories(cae_video_hdf5_test PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include
      ${CMAKE_SOURCE_DIR}/context-runtime/test         # simple_test.h
      ${HDF5_INCLUDE_DIRS})
    target_link_libraries(cae_video_hdf5_test PRIVATE ctp::cxx
      PkgConfig::CAE_FFMPEG ${HDF5_LIBRARIES} ${CMAKE_DL_LIBS} Threads::Threads)
    set_target_properties(cae_video_hdf5_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON)
    if(TARGET h5ffmpeg_shared)
      add_dependencies(cae_video_hdf5_test h5ffmpeg_shared)
    endif()
    add_test(NAME cae_video_hdf5 COMMAND cae_video_hdf5_test)
    set(CLIO_CAE_H5FFMPEG_PLUGIN_DIR "${_h5ffmpeg_built_dir}" CACHE PATH
        "Directory of libh5ffmpeg_shared.so, for the video round trips")
    set_tests_properties(cae_video_hdf5 PROPERTIES TIMEOUT 60 LABELS "cae;unit"
      ENVIRONMENT "HDF5_PLUGIN_PATH=${CLIO_CAE_H5FFMPEG_PLUGIN_DIR}")
    # The same test with no plugin to find: every transcode is refused.
    add_test(NAME cae_video_hdf5_no_plugin COMMAND cae_video_hdf5_test)
    set_tests_properties(cae_video_hdf5_no_plugin PROPERTIES TIMEOUT 60
      LABELS "cae;unit"
      ENVIRONMENT "HDF5_PLUGIN_PATH=${CMAKE_CURRENT_BINARY_DIR}/no_h5_plugins")
    install(TARGETS cae_video_hdf5_test DESTINATION bin)
  endif()

  # DataverseStage (dataverse_fetch.cc) end to end against a fake Dataverse on
  # 127.0.0.1 inside the test, through the real curl. Nothing leaves the host.
  # The fake Dataverse server (fake_dataverse.h) uses POSIX sockets, so the
  # staging and ingest tests are POSIX-only.
  if(NOT WIN32 AND TARGET clio_cae_core_runtime)
    find_package(Threads REQUIRED)
    add_executable(cae_dataverse_stage_test
      ${CMAKE_CURRENT_SOURCE_DIR}/dataverse/test_dataverse_stage.cc
    )
    target_include_directories(cae_dataverse_stage_test PRIVATE
      ${CMAKE_SOURCE_DIR}/context-runtime/test         # simple_test.h
    )
    target_link_libraries(cae_dataverse_stage_test PRIVATE
      clio_cae_core_runtime
      clio_cte_core_client
      clio::run::cxx
      Threads::Threads
      ZLIB::ZLIB
    )
    set_target_properties(cae_dataverse_stage_test PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
    )
    add_test(NAME cae_dataverse_stage COMMAND cae_dataverse_stage_test)
    set_tests_properties(cae_dataverse_stage PROPERTIES
      TIMEOUT 120
      LABELS "cae;http;msan_skip"
      ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
    )
    install(TARGETS cae_dataverse_stage_test DESTINATION bin)
  endif()

  # The same sources through a runtime (ParseOmni): dataverse:// and http(s)
  # zips ingested into CTE, HDF5 members through the HDF5 assimilator.
  if(NOT WIN32 AND HDF5_ENABLED AND TARGET clio_cae_core_runtime)
    find_package(Threads REQUIRED)
    add_cae_unit_test(cae_dataverse_ingest
      ${CMAKE_CURRENT_SOURCE_DIR}/dataverse/test_dataverse_ingest.cc
      EXTRA_LIBS ${HDF5_LIBRARIES} ZLIB::ZLIB Threads::Threads
      EXTRA_INCLUDES ${HDF5_INCLUDE_DIRS}
                     ${CMAKE_SOURCE_DIR}/context-runtime/test  # simple_test.h
    )
    set_target_properties(cae_dataverse_ingest PROPERTIES
      CXX_STANDARD 20
      CXX_STANDARD_REQUIRED ON
    )
    set_tests_properties(cae_dataverse_ingest PROPERTIES
      LABELS "cae;http;hdf5;msan_skip")
    # Video builds also ingest an MP4 through the `video:` block.
    if(CLIO_CAE_ENABLE_VIDEO AND TARGET PkgConfig::CAE_FFMPEG)
      target_compile_definitions(cae_dataverse_ingest PRIVATE CAE_TEST_VIDEO)
      target_include_directories(cae_dataverse_ingest PRIVATE
        ${CMAKE_CURRENT_SOURCE_DIR}/video)                # make_clip.h
      target_link_libraries(cae_dataverse_ingest PRIVATE PkgConfig::CAE_FFMPEG)
      if(TARGET h5ffmpeg_shared)
        add_dependencies(cae_dataverse_ingest h5ffmpeg_shared)
      endif()
      set_property(TEST cae_dataverse_ingest APPEND PROPERTY ENVIRONMENT
        "HDF5_PLUGIN_PATH=${CLIO_CAE_H5FFMPEG_PLUGIN_DIR}")
    endif()
  endif()
endif()

#------------------------------------------------------------------------------
# In-process AWS credential/region resolver (aws_creds.h). Pure functions --
# env + INI parsing, no runtime, no network, no real ~/.aws -- so it is built
# hermetically (no CLIO client libs, no live runtime), like cae_hdf5_export.
# Gated on CAE_ENABLE_S3 because the resolver only matters to the in-process
# s3:// read path.
#------------------------------------------------------------------------------
if(CAE_ENABLE_S3)
  add_executable(cae_s3_creds_test
    ${CMAKE_CURRENT_SOURCE_DIR}/aws_creds/test_aws_creds.cc
  )
  target_include_directories(cae_s3_creds_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include  # clio_cae/core/factory/aws_creds.h
    ${CMAKE_SOURCE_DIR}/context-runtime/test         # simple_test.h
  )
  target_link_libraries(cae_s3_creds_test PRIVATE
    ctp::cxx)  # simple_test.h pulls in clio_ctp (malloc allocator)
  set_target_properties(cae_s3_creds_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )
  add_test(NAME cae_s3_creds COMMAND cae_s3_creds_test)
  set_tests_properties(cae_s3_creds PROPERTIES TIMEOUT 60 LABELS "cloud;cae;s3")
  install(TARGETS cae_s3_creds_test DESTINATION bin)
endif()

#------------------------------------------------------------------------------
# Test: S3 (s3://) Assimilation (Conditional, self-skips without S3_ENDPOINT)
#------------------------------------------------------------------------------
# Seeds an object into an S3-compatible store (MinIO) and imports it through
# ParseOmni, verifying the bytes landed in CTE. Both seeding and the import run
# the AWS SDK out-of-process via the cae_s3_tool helper, so the test binary links
# NO AWS SDK (linking it would corrupt CLIO runtime startup). Requires
# -DCAE_ENABLE_S3=ON; the test self-skips at runtime unless S3_ENDPOINT is set.
#------------------------------------------------------------------------------
if(CAE_ENABLE_S3)
  add_cae_unit_test(cae_s3_assim
    ${CMAKE_CURRENT_SOURCE_DIR}/s3_assim/test_s3_assim.cc
  )
  set_tests_properties(cae_s3_assim PROPERTIES LABELS "cloud;cae;s3;msan_skip")
  # Build the helper before the test, and point both the test (seeding) and the
  # in-process assimilator (import) at the build-tree helper binary.
  add_dependencies(cae_s3_assim cae_s3_tool)
  set_property(TEST cae_s3_assim APPEND PROPERTY
    ENVIRONMENT "CAE_S3_TOOL=$<TARGET_FILE:cae_s3_tool>")

  # The same import STRIPED: three concurrent 1 MiB ranged GETs for the 3 MB
  # object, checked chunk by chunk against the seeded bytes.
  add_test(NAME cae_s3_assim_striped COMMAND cae_s3_assim)
  set_tests_properties(cae_s3_assim_striped PROPERTIES
    LABELS "cloud;cae;s3;msan_skip"
    TIMEOUT 300
    ENVIRONMENT "CLIO_WITH_RUNTIME=1;CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/clio_config.yaml;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10501;CAE_S3_TOOL=$<TARGET_FILE:cae_s3_tool>;CAE_S3_STREAMS=3;CAE_S3_PART_MB=1")

  install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/s3_assim/s3_assim_omni.yaml
    DESTINATION share/clio_cae/test/s3_assim
  )
endif()

#------------------------------------------------------------------------------
# Test: GCS (gs://) Assimilation (Conditional, self-skips without GCS_ENDPOINT)
#------------------------------------------------------------------------------
# Seeds an object into GCS (fake-gcs-server / real GCS) via google-cloud-cpp,
# imports it through ParseOmni, and verifies the bytes landed in CTE. Requires
# -DCAE_ENABLE_GCS=ON; self-skips at runtime unless GCS_ENDPOINT is set.
#------------------------------------------------------------------------------
if(CAE_ENABLE_GCS)
  add_cae_unit_test(cae_gcs_assim
    ${CMAKE_CURRENT_SOURCE_DIR}/gcs_assim/test_gcs_assim.cc
    EXTRA_LIBS google-cloud-cpp::storage
  )
  set_tests_properties(cae_gcs_assim PROPERTIES LABELS "cloud;cae;gcs;msan_skip")

  install(FILES
    ${CMAKE_CURRENT_SOURCE_DIR}/gcs_assim/gcs_assim_omni.yaml
    DESTINATION share/clio_cae/test/gcs_assim
  )
endif()

#------------------------------------------------------------------------------
# Test 5: Globus Transfer Integration (Conditional) - REMOVED
#------------------------------------------------------------------------------
# Globus integration testing has been moved to integration tests only
# due to the complexity of OAuth2 authentication and collection-specific scopes.
# See test/integration/globus_matsci/ for Globus integration testing.
#------------------------------------------------------------------------------

#------------------------------------------------------------------------------
# Custom CTest Configuration
#------------------------------------------------------------------------------

# Create test labels for selective execution
# Skip under MSan: CAE tests use uninstrumented HDF5/yaml-cpp/ZMQ deps and
# the clio_run runtime which involves shared memory and forked processes.
set_tests_properties(cae_binary_assim PROPERTIES LABELS "core;cae;basic;msan_skip")
set_tests_properties(cae_range_assim PROPERTIES LABELS "core;cae;advanced;msan_skip")
set_tests_properties(cae_error_handling PROPERTIES LABELS "core;cae;validation;msan_skip")

#------------------------------------------------------------------------------
# Test 6: ExportData Tests
#------------------------------------------------------------------------------
# Tests the ExportData feature (inverse of assimilation):
# - ExportDataTask struct: default ctor, emplace ctor, Copy, Aggregate,
#   SerializeIn, SerializeOut
# - Runtime paths: empty tag, binary success/roundtrip, binary bad path,
#   HDF5 success (if enabled) or HDF5-not-compiled, HDF5 bad path
# - Autogen core_lib_exec.cc kExportData cases exercised via AsyncExportData
#
# NOTE: All ExportData tests are consolidated into two CTest targets (task and
# runtime) to avoid starting the CLIO Runtime runtime multiple times on the same
# port (which causes TIME_WAIT failures for subsequent processes).
#------------------------------------------------------------------------------
add_executable(test_export_data
  ${CMAKE_CURRENT_SOURCE_DIR}/test_export_data.cc
)

target_include_directories(test_export_data
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}

)

target_link_libraries(test_export_data
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

if(HDF5_ENABLED)
  target_compile_definitions(test_export_data PRIVATE CLIO_CAE_ENABLE_HDF5)
  target_link_libraries(test_export_data PRIVATE ${HDF5_LIBRARIES})
  target_include_directories(test_export_data PRIVATE ${HDF5_INCLUDE_DIRS})
endif()

install(TARGETS test_export_data DESTINATION bin)

# Register as two CTest targets: task struct tests and runtime integration tests.
# Each target runs all its test cases in a single process (one runtime startup),
# avoiding port 9413 TIME_WAIT conflicts that arise from repeated restarts.
add_test(NAME cae_exportdata_task
  COMMAND test_export_data "[cae][export][task]")
add_test(NAME cae_exportdata_runtime
  COMMAND test_export_data "[cae][export][runtime]")

set_tests_properties(
  cae_exportdata_task
  cae_exportdata_runtime
  PROPERTIES
    TIMEOUT 300
    LABELS "coverage;cae;export;msan_skip"
    ENVIRONMENT "CLIO_WITH_RUNTIME=1;CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/clio_config.yaml;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500"
)

#------------------------------------------------------------------------------
# Test 7: CAE -> CTE Interceptor Integration Test
#------------------------------------------------------------------------------
# Brings up CAE at pool 512.0 (CTE entrypoint) with next_pool_id 513.0,
# CTE core at 513.0. Validates that CLIO_CTE_CLIENT->{GetOrCreateTag,
# PutBlob, GetBlob} flow through the CAE interceptor and round-trip
# correctly. See GitHub issue #467.
#------------------------------------------------------------------------------
add_executable(test_cae_cte_interceptor
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_cte_interceptor.cc
)

target_include_directories(test_cae_cte_interceptor
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_cae_cte_interceptor
  PRIVATE
    clio_cae_core_client
    clio_cae_core_runtime
    clio_cte_core_client
    clio_cte_core_runtime
    clio::run::admin_runtime
    clio::run::admin_client
    clio::run::bdev_runtime
    clio::run::bdev_client
    clio::run::cxx
    ctp::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

# Copy compose config next to binary so the test can find it via __FILE__.
add_custom_command(TARGET test_cae_cte_interceptor POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_cte_interceptor_config.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/test_cae_cte_interceptor_config.yaml
)

install(TARGETS test_cae_cte_interceptor DESTINATION bin)

add_test(NAME cae_interceptor_roundtrip
    COMMAND test_cae_cte_interceptor)

set_tests_properties(
    cae_interceptor_roundtrip
    PROPERTIES
        TIMEOUT 180
        LABELS "cae;interceptor;integration;msan_skip"
        RESOURCE_LOCK "clio_runtime"
)

#------------------------------------------------------------------------------
# Test 7b: summarizer dispatch + semantic-search forward (no Ollama)
#------------------------------------------------------------------------------
# Exercises the summarizer-side dispatch that runs before any LLM call (tag
# name resolution, FindLabelMatch incl. its regex_error catch, the matching +
# no-match paths, prompt resolution/chunking, and the graceful OllamaGenerate
# failure) plus the SemanticSearch forward through the interposition default.
# The label_endpoint is a dead port, so unlike the Ollama-gated summarization
# tests this one needs no live model.
#------------------------------------------------------------------------------
add_executable(test_summarizer_dispatch
  ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_dispatch.cc
)

target_include_directories(test_summarizer_dispatch
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_summarizer_dispatch
  PRIVATE
    clio_cae_core_client
    clio_cae_core_runtime
    clio_cae_summarizer_client
    clio_cae_summarizer_runtime
    clio_cte_core_client
    clio_cte_core_runtime
    clio::run::admin_runtime
    clio::run::admin_client
    clio::run::bdev_runtime
    clio::run::bdev_client
    clio::run::cxx
    ctp::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

add_custom_command(TARGET test_summarizer_dispatch POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_dispatch_config.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/test_summarizer_dispatch_config.yaml
)

install(TARGETS test_summarizer_dispatch DESTINATION bin)

add_test(NAME summarizer_dispatch COMMAND test_summarizer_dispatch)

set_tests_properties(
    summarizer_dispatch
    PROPERTIES
        TIMEOUT 180
        # Labeled "cae" so the CI coverage `cae` phase (`ctest -L cae`) runs it
        # and counts its coverage. Also labeled "integration" so the macOS and
        # default runs (`ctest -LE integration`) SKIP it: like the interceptor
        # and string-assim tests it drives the CAE->CTE forward GetBlob path,
        # which hangs on the macOS loopback data path (issue #504). `-L cae`
        # ignores the integration exclusion, so coverage is unaffected.
        LABELS "coverage;cae;summarizer;labeling;dispatch;integration;msan_skip"
        RESOURCE_LOCK "clio_runtime"
)

#------------------------------------------------------------------------------
# Test 7c: summarizer summarize-and-store (no Ollama)
#------------------------------------------------------------------------------
# The SUCCESS half of the summarization path — prompt the model, then write the
# response back as `{name}_label`. Tests 8 & 9 cover it only with a live Ollama,
# so on a machine without a model it had no coverage at all. Here an in-process
# HTTP stub answers like Ollama, so the whole path runs hermetically.
#
# Gated on CAE_SUMMARIZATION_ENABLED for the same reason as the label-client
# test below: without libcurl, OllamaGenerate compiles to a stub that always
# fails, so no summary is ever produced and the whole point of this test is
# unreachable. (Windows CI has no libcurl; summarizer_dispatch still covers
# the interposition there, since it EXPECTS inference to fail.)
#------------------------------------------------------------------------------
if(CAE_SUMMARIZATION_ENABLED)
add_executable(test_summarizer_store
  ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_store.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/summarizer_http_stub.cc
)

target_include_directories(test_summarizer_store
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_summarizer_store
  PRIVATE
    clio_cae_core_client
    clio_cae_core_runtime
    clio_cae_summarizer_client
    clio_cae_summarizer_runtime
    clio_cte_core_client
    clio_cte_core_runtime
    clio::run::admin_runtime
    clio::run::admin_client
    clio::run::bdev_runtime
    clio::run::bdev_client
    clio::run::cxx
    ctp::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

if(WIN32)
  # The in-process HTTP stub uses Winsock directly.
  target_link_libraries(test_summarizer_store PRIVATE ws2_32)
endif()

add_custom_command(TARGET test_summarizer_store POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_store_config.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/test_summarizer_store_config.yaml
)

install(TARGETS test_summarizer_store DESTINATION bin)

add_test(NAME summarizer_store COMMAND test_summarizer_store)

set_tests_properties(
    summarizer_store
    PROPERTIES
        TIMEOUT 180
        # Same labeling rationale as summarizer_dispatch: "cae" keeps it in the
        # CI coverage phase, "integration" keeps it out of the macOS/default
        # runs that cannot drive the forward GetBlob path (issue #504).
        LABELS "coverage;cae;summarizer;store;integration;msan_skip"
        RESOURCE_LOCK "clio_runtime"
)
endif()  # CAE_SUMMARIZATION_ENABLED

# Tests 8 & 9 (LLM labeling + semantic search) require a running Ollama
# service, so they are gated behind CLIO_CAE_ENABLE_SUMMARY (OFF by default) —
# otherwise they would always be registered and fail on machines without Ollama.
if(CLIO_CAE_ENABLE_SUMMARY)

#------------------------------------------------------------------------------
# Test 8: Summarizer Transparent Labeling Integration Test (local Ollama)
#------------------------------------------------------------------------------
# Brings up the summarizer chimod with label_matches pointing at a local
# Ollama instance (127.0.0.1:11434, gemma3:1b). Verifies that a PutBlob whose
# tag+blob name matches the rule produces a `{name}_label` blob with non-empty
# contents. CAE_LABEL_TEST_SKIP=1 short-circuits the test for environments
# without Ollama.
#------------------------------------------------------------------------------
add_executable(test_summarizer_labeling
  ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_labeling.cc
)

target_include_directories(test_summarizer_labeling
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_summarizer_labeling
  PRIVATE
    clio_cae_core_client
    clio_cae_core_runtime
    clio_cae_summarizer_client
    clio_cae_summarizer_runtime
    clio_cte_core_client
    clio_cte_core_runtime
    clio::run::admin_runtime
    clio::run::admin_client
    clio::run::bdev_runtime
    clio::run::bdev_client
    clio::run::cxx
    ctp::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

add_custom_command(TARGET test_summarizer_labeling POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_labeling_config.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/test_summarizer_labeling_config.yaml
)

install(TARGETS test_summarizer_labeling DESTINATION bin)

add_test(NAME summarizer_labeling_ollama
    COMMAND test_summarizer_labeling)

# 5-min timeout — gemma3:1b on CPU is usually under 10s but cold-start
# weights can take longer. msan_skip because libcurl/openssl aren't
# instrumented and we don't run a real LLM under MSan anyway.
set_tests_properties(
    summarizer_labeling_ollama
    PROPERTIES
        TIMEOUT 300
        LABELS "cae;summarizer;labeling;ollama;integration;msan_skip"
        RESOURCE_LOCK "clio_runtime"
)

#------------------------------------------------------------------------------
# Test 9: summarizer labels 10 docs; CTE SemanticSearch returns top-5
#------------------------------------------------------------------------------
# Puts 10 short documents through the CAE core -> summarizer -> indexer chain
# (auto-summarized via local Ollama), then exercises the SemanticSearch API:
# BM25-ranked top-5 results for a natural-language query. Validates the full
# transparent-summarization → keyword-search pipeline.
#------------------------------------------------------------------------------
add_executable(test_summarizer_semantic_search
  ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_semantic_search.cc
)

target_include_directories(test_summarizer_semantic_search
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_summarizer_semantic_search
  PRIVATE
    clio_cae_core_client
    clio_cae_core_runtime
    clio_cae_summarizer_client
    clio_cae_summarizer_runtime
    clio_cte_core_client
    clio_cte_core_runtime
    clio::run::admin_runtime
    clio::run::admin_client
    clio::run::bdev_runtime
    clio::run::bdev_client
    clio::run::cxx
    ctp::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

add_custom_command(TARGET test_summarizer_semantic_search POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_semantic_search_config.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/test_summarizer_semantic_search_config.yaml
)

install(TARGETS test_summarizer_semantic_search DESTINATION bin)

add_test(NAME summarizer_semantic_search
    COMMAND test_summarizer_semantic_search)

# 10 sequential Ollama inferences + a server-side BM25 sweep — give
# this enough wall budget for cold-start model load on slower CI.
set_tests_properties(
    summarizer_semantic_search
    PROPERTIES
        TIMEOUT 600
        LABELS "cae;summarizer;cte;bm25;semantic-search;ollama;integration;msan_skip"
        RESOURCE_LOCK "clio_runtime"
)

endif()  # CLIO_CAE_ENABLE_SUMMARY

#------------------------------------------------------------------------------
# Test 10: StringDataAssimilator (string:: src + src_data payload)
#------------------------------------------------------------------------------
# Self-contained kServer test: brings up CAE (400.0) and CTE (512.0) as
# peer pools and exercises the new in-memory assimilator path that the
# agentic loop uses to push generated bytes directly into Clio without
# touching the filesystem.
#------------------------------------------------------------------------------
add_executable(test_cae_string_assim
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_string_assim.cc
)

target_include_directories(test_cae_string_assim
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_cae_string_assim
  PRIVATE
    clio_cae_core_client
    clio_cae_core_runtime
    clio_cte_core_client
    clio_cte_core_runtime
    clio::run::admin_runtime
    clio::run::admin_client
    clio::run::bdev_runtime
    clio::run::bdev_client
    clio::run::cxx
    ctp::cxx
    ctp::configure
    ${CMAKE_THREAD_LIBS_INIT}
)

add_custom_command(TARGET test_cae_string_assim POST_BUILD
  COMMAND ${CMAKE_COMMAND} -E copy_if_different
    ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_string_assim_config.yaml
    ${CMAKE_CURRENT_BINARY_DIR}/test_cae_string_assim_config.yaml
)

install(TARGETS test_cae_string_assim DESTINATION bin)

add_test(NAME cae_string_assim
    COMMAND test_cae_string_assim)

set_tests_properties(
    cae_string_assim
    PROPERTIES
        TIMEOUT 180
        LABELS "cae;string-assim;integration;msan_skip"
        RESOURCE_LOCK "clio_runtime"
)

#------------------------------------------------------------------------------
# CLIO_FORCE_NET stress variants (one per non-Ollama CAE task-path binary)
#------------------------------------------------------------------------------
# Route every non-Local task through the loopback run-to-run network path so the
# serialize/send/recv/aggregate path is exercised for all CAE assimilation task
# types on a single node. Ollama-gated tests (labeling, semantic_search) are
# excluded because they require a live LLM endpoint.
clio_add_force_net_test(NAME cae_exportdata_force_net
    COMMAND test_export_data
    ENVIRONMENT "CLIO_WITH_RUNTIME=1;CLIO_SERVER_CONF=${CMAKE_CURRENT_SOURCE_DIR}/clio_config.yaml;LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500")
clio_add_force_net_test(NAME cae_comprehensive_force_net
    COMMAND test_cae_comprehensive
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500")
clio_add_force_net_test(NAME cae_string_assim_force_net
    COMMAND test_cae_string_assim
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH};CLIO_BIND_ADDR=127.0.0.1;CLIO_PORT=10500")

# The force-net helper only sets "msan_skip"; add "cae" so these variants are
# picked up by the CI coverage phase's `ctest -L cae` selection alongside the
# rest of the CAE suite. clio_add_force_net_test() is a no-op on Apple (the
# loopback data path hangs there, issue #504), so these tests only exist on
# non-Apple platforms — guard the set_property to match.
if(NOT APPLE)
  set_property(TEST cae_exportdata_force_net cae_comprehensive_force_net
               cae_string_assim_force_net APPEND PROPERTY LABELS "cae")
endif()

#------------------------------------------------------------------------------
# Test Summary Target
#------------------------------------------------------------------------------
# Custom target to run all tests with verbose output
add_custom_target(run_unit_tests
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --verbose
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  COMMENT "Running all CAE unit tests with verbose output"
  USES_TERMINAL
)

# Custom target to run only core tests
add_custom_target(run_core_tests
  COMMAND ${CMAKE_CTEST_COMMAND} --output-on-failure --verbose -L core
  WORKING_DIRECTORY ${CMAKE_BINARY_DIR}
  COMMENT "Running core CAE unit tests"
  USES_TERMINAL
)

#------------------------------------------------------------------------------
# Print Configuration Summary
#------------------------------------------------------------------------------
message(STATUS "")
message(STATUS "CAE Unit Tests Configuration:")
message(STATUS "  Binary Assimilation Test: ENABLED")
message(STATUS "  Range Transfer Test:      ENABLED")
message(STATUS "  Error Handling Test:      ENABLED")
message(STATUS "  ExportData Tests:         ENABLED")
if(HDF5_ENABLED)
  message(STATUS "  HDF5 Format Test:         ENABLED")
  message(STATUS "  ExportData HDF5 Tests:    ENABLED")
else()
  message(STATUS "  HDF5 Format Test:         DISABLED (set -DCLIO_CORE_ENABLE_HDF5=ON to enable)")
  message(STATUS "  ExportData HDF5 Tests:    ENABLED (tests not-compiled path)")
endif()
message(STATUS "")
message(STATUS "Run tests with:")
message(STATUS "  make test                 - Run all tests")
message(STATUS "  make run_unit_tests       - Run all tests with verbose output")
message(STATUS "  make run_core_tests       - Run only core tests")
message(STATUS "  ctest -L core             - Run tests with 'core' label")
if(HDF5_ENABLED)
  message(STATUS "  ctest -L hdf5             - Run tests with 'hdf5' label")
endif()
message(STATUS "")

# ------------------------------------------------------------------------------
# Summarizer label client (Ollama HTTP) unit tests — uses an in-process HTTP
# fixture. Without libcurl OllamaGenerate is a stub that always fails, so the
# success paths can't pass; only build/register the test when summarization is
# enabled (CAE_SUMMARIZATION_ENABLED is set in context-assimilation-engine/CMakeLists.txt).
# ------------------------------------------------------------------------------
if(CAE_SUMMARIZATION_ENABLED)
  add_executable(test_summarizer_label_client
    ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_label_client.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/summarizer_http_stub.cc
  )

  target_include_directories(test_summarizer_label_client
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )

  target_link_libraries(test_summarizer_label_client
    PRIVATE
      clio_cae_summarizer_runtime
      clio_cae_summarizer_client
      clio_cte_core_client
      clio::run::admin_runtime
      clio::run::bdev_runtime
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )

  if(WIN32)
    # The in-process HTTP fixture uses Winsock directly.
    target_link_libraries(test_summarizer_label_client PRIVATE ws2_32)
  endif()

  add_test(NAME summarizer_label_client_all COMMAND test_summarizer_label_client)
  # msan_skip: the label client drives HTTP through the uninstrumented
  # libcurl.so (and poll() over its sockets) and prints counts through
  # SimpleTest::print_summary (uninstrumented libstdc++ ostream). All reported
  # reads originate in third-party libraries MSan cannot instrument.
  set_tests_properties(summarizer_label_client_all PROPERTIES
    TIMEOUT 60
    LABELS "cae;summarizer;msan_skip"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
  )

  install(TARGETS test_summarizer_label_client DESTINATION bin)

  #----------------------------------------------------------------------------
  # GenerateSummary (chunk-and-concatenate) tests — stub server, no runtime.
  #----------------------------------------------------------------------------
  # The partial-failure and multi-chunk-join semantics that only a live model
  # could reach before. Same libcurl gate as the label-client test above (the
  # loop calls OllamaGenerate), but NO "integration" label: it needs no runtime,
  # so it stays in the default/PR coverage phase.
  #----------------------------------------------------------------------------
  add_executable(test_summarizer_inference
    ${CMAKE_CURRENT_SOURCE_DIR}/test_summarizer_inference.cc
    ${CMAKE_CURRENT_SOURCE_DIR}/summarizer_http_stub.cc
  )

  target_include_directories(test_summarizer_inference
    PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
  )

  target_link_libraries(test_summarizer_inference
    PRIVATE
      clio_cae_summarizer_runtime
      clio_cae_summarizer_client
      clio_cte_core_client
      clio::run::admin_runtime
      clio::run::bdev_runtime
      ctp::cxx
      ${CMAKE_THREAD_LIBS_INIT}
  )

  if(WIN32)
    target_link_libraries(test_summarizer_inference PRIVATE ws2_32)
  endif()

  add_test(NAME summarizer_inference COMMAND test_summarizer_inference)
  # msan_skip for the same reason as the label client: HTTP through an
  # uninstrumented libcurl.
  set_tests_properties(summarizer_inference PROPERTIES
    TIMEOUT 120
    LABELS "coverage;cae;summarizer;inference;msan_skip"
    ENVIRONMENT "LD_LIBRARY_PATH=${CMAKE_BINARY_DIR}/bin:$ENV{LD_LIBRARY_PATH}"
  )

  install(TARGETS test_summarizer_inference DESTINATION bin)
endif()

# PageMap (pagify): unified page numbering, incl. partial and mixed pages.
#------------------------------------------------------------------------------
add_executable(test_page_map
  ${CMAKE_CURRENT_SOURCE_DIR}/test_page_map.cc
)

target_include_directories(test_page_map
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_page_map
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_page_map DESTINATION bin)

add_test(NAME cae_page_map COMMAND test_page_map)
set_tests_properties(cae_page_map PROPERTIES
  TIMEOUT 60
  LABELS "coverage;cae;pagemap"
)

#------------------------------------------------------------------------------
# Pagify: page-number -> blob slices -> constructed page
#------------------------------------------------------------------------------
add_executable(test_pagify
  ${CMAKE_CURRENT_SOURCE_DIR}/test_pagify.cc
)

target_include_directories(test_pagify
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_pagify
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_pagify DESTINATION bin)

add_test(NAME cae_pagify COMMAND test_pagify)
set_tests_properties(cae_pagify PROPERTIES
  TIMEOUT 60
  LABELS "coverage;cae;pagemap;pagify"
)

#------------------------------------------------------------------------------
# pagify through the CAE's CTE interceptor (end to end)
#------------------------------------------------------------------------------
add_executable(test_cae_pagify
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_pagify.cc
)

target_include_directories(test_cae_pagify
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_cae_pagify
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_cae_pagify DESTINATION bin)

add_test(NAME cae_pagify_interpose COMMAND test_cae_pagify)
set_tests_properties(cae_pagify_interpose PROPERTIES
  TIMEOUT 120
  LABELS "coverage;cae;pagify;interpose"
)
#------------------------------------------------------------------------------
# By-reference (zero-copy) assimilation: CTE misses served from the file
#------------------------------------------------------------------------------
add_executable(test_cae_reference
  ${CMAKE_CURRENT_SOURCE_DIR}/test_cae_reference.cc
)

target_include_directories(test_cae_reference
  PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CMAKE_SOURCE_DIR}/context-runtime/test
)

target_link_libraries(test_cae_reference
  PRIVATE
    clio_cae_core_client
    clio_cte_core_client
    clio::run::cxx
    ctp::cxx
    ${CMAKE_THREAD_LIBS_INIT}
)

install(TARGETS test_cae_reference DESTINATION bin)

add_test(NAME cae_reference COMMAND test_cae_reference)
set_tests_properties(cae_reference PROPERTIES
  TIMEOUT 120
  LABELS "coverage;cae;reference;onfault"
)
#------------------------------------------------------------------------------
# ChunkedDatasetWriter (.h5 export) tests
#------------------------------------------------------------------------------
# The HDF5-writing half of ExportData: reconstructing a kvhdf5 dataset (a __meta
# description + its chunk blobs) as a real N-D chunked HDF5 dataset.
#
# Deliberately NOT built with add_cae_unit_test(): that helper links the CLIO
# client libraries and runs the test against a live runtime (CLIO_WITH_RUNTIME=1).
# ChunkedDatasetWriter touches no CLIO types at all -- it takes a chunk name and
# its bytes -- so this test needs only libhdf5 and stays fast and hermetic. That
# separation is the whole point of factory/hdf5_export.h: inside the ExportData coroutine
# these mechanics could not be tested without a runtime, a server, and a GPU.
#------------------------------------------------------------------------------
if(HDF5_ENABLED)
  add_executable(cae_hdf5_export_test
    ${CMAKE_CURRENT_SOURCE_DIR}/hdf5_export/test_hdf5_export.cc
  )

  target_include_directories(cae_hdf5_export_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include                       # clio_cae/core/factory/hdf5_export.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../context-transfer-engine/adapter/kvhdf5/include  # kvhdf5/meta_blob.h
    ${HDF5_INCLUDE_DIRS}
  )

  target_link_libraries(cae_hdf5_export_test PRIVATE ${HDF5_LIBRARIES})

  set_target_properties(cae_hdf5_export_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )

  add_test(NAME cae_hdf5_export COMMAND cae_hdf5_export_test)
  set_tests_properties(cae_hdf5_export PROPERTIES TIMEOUT 60 LABELS "cae;hdf5")

  install(TARGETS cae_hdf5_export_test DESTINATION bin)
endif()

#------------------------------------------------------------------------------
# ExportData integration test (.h5 export against a live runtime, no GPU)
#------------------------------------------------------------------------------
# Exercises the Runtime::ExportData task coroutine end to end: seed a tag with a
# __meta blob + chunk blobs via host CTE PutBlob, export it to .h5, and read the
# file back. Uses add_cae_unit_test so it runs against a spawned runtime
# (CLIO_WITH_RUNTIME=1). Needs a GPU nowhere -- the store format is identical no
# matter who wrote the blobs.
#------------------------------------------------------------------------------
if(HDF5_ENABLED)
  add_cae_unit_test(cae_export_data
    ${CMAKE_CURRENT_SOURCE_DIR}/export_data/test_export_data.cc
    EXTRA_LIBS ${HDF5_LIBRARIES}
    EXTRA_INCLUDES
      ${HDF5_INCLUDE_DIRS}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../../context-transfer-engine/adapter/kvhdf5/include
  )
  set_tests_properties(cae_export_data PROPERTIES LABELS "cae;hdf5")
endif()

#------------------------------------------------------------------------------
# ChunkedDatasetReader (.h5 import) tests
#------------------------------------------------------------------------------
# The HDF5-reading half of ImportData: turning a real HDF5 dataset into the
# kvhdf5 store form (a __meta description + one raw chunk per coordinate). Like
# the export writer test, this touches NO CLIO types -- it builds .h5 files and
# reads them back -- so it needs only libhdf5 and stays fast and hermetic,
# instead of running against a live runtime with add_cae_unit_test().
#------------------------------------------------------------------------------
if(HDF5_ENABLED)
  add_executable(cae_hdf5_import_test
    ${CMAKE_CURRENT_SOURCE_DIR}/hdf5_import/test_hdf5_import.cc
  )

  target_include_directories(cae_hdf5_import_test PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}/../../core/include                       # clio_cae/core/factory/hdf5_import.h
    ${CMAKE_CURRENT_SOURCE_DIR}/../../../context-transfer-engine/adapter/kvhdf5/include  # kvhdf5/meta_blob.h
    ${HDF5_INCLUDE_DIRS}
  )

  target_link_libraries(cae_hdf5_import_test PRIVATE ${HDF5_LIBRARIES})

  set_target_properties(cae_hdf5_import_test PROPERTIES
    CXX_STANDARD 20
    CXX_STANDARD_REQUIRED ON
  )

  add_test(NAME cae_hdf5_import COMMAND cae_hdf5_import_test)
  set_tests_properties(cae_hdf5_import PROPERTIES TIMEOUT 60 LABELS "cae;hdf5")

  install(TARGETS cae_hdf5_import_test DESTINATION bin)
endif()

#------------------------------------------------------------------------------
# ImportData integration test (.h5 import against a live runtime, no GPU)
#------------------------------------------------------------------------------
# Exercises the Runtime::ImportData task coroutine end to end: build a .h5,
# import it, and read the tag's blobs back from CTE. Also runs the full
# store -> file -> store round trip through ExportData + ImportData. Needs a GPU
# nowhere -- the store format is identical no matter who wrote the blobs.
#------------------------------------------------------------------------------
if(HDF5_ENABLED)
  add_cae_unit_test(cae_import_data
    ${CMAKE_CURRENT_SOURCE_DIR}/import_data/test_import_data.cc
    EXTRA_LIBS ${HDF5_LIBRARIES}
    EXTRA_INCLUDES
      ${HDF5_INCLUDE_DIRS}
      ${CMAKE_CURRENT_SOURCE_DIR}/../../../context-transfer-engine/adapter/kvhdf5/include
  )
  set_tests_properties(cae_import_data PROPERTIES LABELS "cae;hdf5")
endif()
