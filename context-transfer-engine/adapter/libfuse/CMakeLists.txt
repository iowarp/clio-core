# Find FUSE3.
#   Linux:   libfuse3, discovered via pkg-config.
#   Windows: WinFsp ships a FUSE3-compatible header (inc/fuse3/fuse.h) and an
#            import library (lib/winfsp-x64.lib) but NO pkg-config file, so
#            locate it directly. Default install dir is "%ProgramFiles(x86)%\
#            WinFsp"; override with -DWINFSP_ROOT=... if installed elsewhere.
# Both branches set FUSE3_FOUND, FUSE3_INCLUDEDIR and FUSE3_LIBRARIES so the
# target wiring below is identical on either platform.
if(WIN32)
  if(NOT WINFSP_ROOT)
    set(WINFSP_ROOT "$ENV{ProgramFiles\(x86\)}/WinFsp")
  endif()
  find_path(FUSE3_INCLUDEDIR
    NAMES fuse3/fuse.h
    HINTS "${WINFSP_ROOT}/inc")
  if(CMAKE_SIZEOF_VOID_P EQUAL 8)
    set(_winfsp_lib_names winfsp-x64)
  else()
    set(_winfsp_lib_names winfsp-x86)
  endif()
  find_library(FUSE3_LIBRARIES
    NAMES ${_winfsp_lib_names} winfsp
    HINTS "${WINFSP_ROOT}/lib")
  if(FUSE3_INCLUDEDIR AND FUSE3_LIBRARIES)
    set(FUSE3_FOUND TRUE)
    set(FUSE3_VERSION "WinFsp")
  endif()
else()
  find_package(PkgConfig REQUIRED)
  pkg_check_modules(FUSE3 QUIET fuse3)
endif()

if(NOT FUSE3_FOUND)
  if(WIN32)
    message(WARNING "WinFsp not found. FUSE adapter will not be built.")
    message(STATUS "Install WinFsp (https://winfsp.dev) or pass -DWINFSP_ROOT=<dir>")
  else()
    message(WARNING "FUSE3 not found. FUSE adapter will not be built.")
    message(STATUS "To install FUSE3: sudo apt install libfuse3-dev")
  endif()
  return()
endif()

message(STATUS "Found FUSE3: ${FUSE3_VERSION}")

# Export the discovery results for the fuse test dir (processed after this
# one). test_fuse_ops previously re-probed with pkg-config, which silently
# skipped the suite on Windows (WinFsp has no .pc file) and macOS setups
# where only these hand-found paths exist (#903).
set(CLIO_FUSE3_FOUND TRUE CACHE INTERNAL "FUSE3 backend located (adapter/libfuse)")
set(CLIO_FUSE3_INCLUDEDIR "${FUSE3_INCLUDEDIR}" CACHE INTERNAL "")
set(CLIO_FUSE3_INCLUDE_DIRS "${FUSE3_INCLUDE_DIRS}" CACHE INTERNAL "")
set(CLIO_FUSE3_LIBRARY_DIRS "${FUSE3_LIBRARY_DIRS}" CACHE INTERNAL "")
set(CLIO_FUSE3_LIBRARIES "${FUSE3_LIBRARIES}" CACHE INTERNAL "")

# clio_fuse (#1518): one front end for every filesystem chimod. It links no
# filesystem module: GenericFs loads the client of whichever chimod runs the
# pool (CLIO_FS_POOL), and every operation goes through that client.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(clio_fuse clio_fuse.cc)
  target_include_directories(clio_fuse PRIVATE
      ${FUSE3_INCLUDE_DIRS}
      ${FUSE3_INCLUDEDIR})
  target_link_directories(clio_fuse PRIVATE ${FUSE3_LIBRARY_DIRS})
  target_link_libraries(clio_fuse
      ${FUSE3_LIBRARIES}
      clio_cte_generic_fs
      ctp::cxx)
  install(TARGETS clio_fuse RUNTIME DESTINATION bin)
  install(TARGETS clio_fuse COMPONENT pip_package RUNTIME DESTINATION bin)
endif()

add_executable(clio_cte_fuse
    fuse_cte.cc       # FUSE operation callbacks (unit-tested, coverage-tracked)
    fuse_cte_main.cc  # process entry / mount glue (coverage-excluded)
    fuse_single_fs.cc)  # CLIO_FS_BACKEND=single_fs: low-level session

target_compile_definitions(clio_cte_fuse PRIVATE
    FUSE_USE_VERSION=35
    CLIO_CTE_FUSE_ENABLED)

target_include_directories(clio_cte_fuse PRIVATE
    ${CMAKE_CURRENT_SOURCE_DIR}
    ${CLIO_CTE_ROOT}
    ${CMAKE_SOURCE_DIR}/context-transfer-engine/filesystem/include
    ${FUSE3_INCLUDE_DIRS}
    ${FUSE3_INCLUDEDIR})  # parent of include/fuse3 so
                          # `#include <fuse3/fuse.h>` resolves

target_link_directories(clio_cte_fuse PRIVATE ${FUSE3_LIBRARY_DIRS})
target_link_libraries(clio_cte_fuse
    ${FUSE3_LIBRARIES}
    clio_cte_single_fs          # CLIO_FS_BACKEND=single_fs: in-process namespace
    clio_cte_filesystem_client  # the FUSE adapter now delegates to the chimod
    clio_cte_core_client
    clio_cte_replication_client  # FlushTagTask, for the async-replication
                                 # fsync durability barrier (header-only use;
                                 # no replication pool required at runtime)
    clio_cte_stream_client       # deferred O_APPEND (StreamClient)
    ctp::cxx)

# CLIO_FS_BACKEND=shm_single: single_fs with its file data path through the
# shm write-through cache (shm_singlefs library).
if(TARGET clio_cte_shm_singlefs AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(clio_cte_fuse PRIVATE fuse_shm_single.cc)
  target_compile_definitions(clio_cte_fuse PRIVATE CLIO_CTE_FUSE_SHM_SINGLE)
  target_link_libraries(clio_cte_fuse clio_cte_shm_singlefs)
endif()

# CLIO_FS_BACKEND=hash: the hash_fs module behind the low-level API, the
# kernel caching under hash_fs daemon leases (Linux only, like single_fs).
if(TARGET clio_cte_hash_fs_client AND CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(clio_cte_fuse PRIVATE fuse_hash.cc)
  target_compile_definitions(clio_cte_fuse PRIVATE CLIO_CTE_FUSE_HASH)
  target_link_libraries(clio_cte_fuse clio_cte_hash_fs_client)
endif()

# CLIO_FS_BACKEND=shm_hash: the hash backend with its file data path in the
# daemon, through the shm write-through cache (shm_hashfs library).
if(TARGET clio_cte_shm_hashfs_client AND TARGET clio_cte_hash_fs_client AND
   CMAKE_SYSTEM_NAME STREQUAL "Linux")
  target_sources(clio_cte_fuse PRIVATE fuse_shm_hash.cc)
  target_compile_definitions(clio_cte_fuse PRIVATE CLIO_CTE_FUSE_SHM_HASH)
  target_link_libraries(clio_cte_fuse clio_cte_shm_hashfs_client)
endif()

# EXPERIMENTAL low-level adapter (issue #1007 follow-up): same delegated
# operations, low-level session — attrs ride in create/lookup replies and
# readdirplus, eliminating the per-create GETATTR round trips.
#
# Linux-only, and the guard has to SAY Linux: macFUSE's low-level API diverges
# from libfuse's (different fuse_reply_entry/attr/create/statfs shapes, no
# fuse_add_direntry_plus, struct fuse_darwin_attr in place of struct stat), so
# a `NOT WIN32` guard silently opted macOS in and broke that build.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
  add_executable(clio_cte_fuse_ll
      fuse_cte.cc
      fuse_cte_ll.cc)
  target_compile_definitions(clio_cte_fuse_ll PRIVATE
      FUSE_USE_VERSION=35
      CLIO_CTE_FUSE_ENABLED)
  target_include_directories(clio_cte_fuse_ll PRIVATE
      ${CMAKE_CURRENT_SOURCE_DIR}
      ${CLIO_CTE_ROOT}
      ${CMAKE_SOURCE_DIR}/context-transfer-engine/filesystem/include
      ${FUSE3_INCLUDE_DIRS}
      ${FUSE3_INCLUDEDIR})
  target_link_directories(clio_cte_fuse_ll PRIVATE ${FUSE3_LIBRARY_DIRS})
  target_link_libraries(clio_cte_fuse_ll
      ${FUSE3_LIBRARIES}
      clio_cte_filesystem_client
      clio_cte_core_client
      clio_cte_replication_client
      clio_cte_stream_client
      ctp::cxx)
endif()

install(TARGETS clio_cte_fuse
    RUNTIME DESTINATION bin)
# Also ship in the pip wheel: scikit-build-core installs only COMPONENT
# pip_package, so without this second rule the wheel's clio_cte_fuse
# console script points at a binary that is not there (#899).
install(TARGETS clio_cte_fuse
    COMPONENT pip_package
    RUNTIME DESTINATION bin)
