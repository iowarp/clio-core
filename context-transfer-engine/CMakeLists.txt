cmake_minimum_required(VERSION 3.20)
project(content_transfer_engine)

# Set root directory for this component
set(CLIO_CTE_ROOT ${CMAKE_CURRENT_SOURCE_DIR})

# Note: CLIO_CTE_ENABLE_COMPRESS is defined in root CMakeLists.txt
# It controls both compressor chimod building and CTP compression support

# Python bindings are controlled by CLIO_CORE_ENABLE_PYTHON in root CMakeLists.txt
# CTE_ENABLE_ASAN is set by root CMakeLists.txt

# C++ standard, compile commands, RPATH, ASAN, and output directories are all set by root CMakeLists.txt

# CTE_ENABLE_CMAKE_DOTENV is set by root CMakeLists.txt
# DOTENV handling is done by root CMakeLists.txt

# CMake modules and ChiMod utilities are now provided by ClioCoreCommon.cmake
# All find_package calls are handled by root CMakeLists.txt
# Targets clio::run::cxx, clio_admin_client, etc. are already available

# Python bindings configuration
# nanobind is configured by root CMakeLists.txt when CLIO_CORE_ENABLE_PYTHON=ON
# No local nanobind setup needed - use the root configuration
if(CLIO_CORE_ENABLE_PYTHON)
  if(NOT COMMAND nanobind_add_module)
    message(WARNING "CLIO_CORE_ENABLE_PYTHON is ON but nanobind_add_module command not found. Python bindings may fail.")
  else()
    message(STATUS "Python bindings available - nanobind configured by root CMakeLists.txt")
  endif()
endif()

message(STATUS "Found Clio framework - building full ChiMod implementation")

# Ensure CUDA language is enabled in this directory scope so that chimod
# subdirectories (core, compressor) can use add_cuda_library when
# CLIO_CORE_ENABLE_CUDA is ON.  enable_language() is idempotent; the
# architecture and flag variables set by wrp_core_enable_cuda() in
# context-transport-primitives are already in the CMake cache.
if(CLIO_CORE_ENABLE_CUDA)
    enable_language(CUDA)
endif()

# Add the core ChiMod
add_subdirectory(core)

# Add the compressor ChiMod (optional - only if compression is enabled)
if(CLIO_CTE_ENABLE_COMPRESS)
    message(STATUS "CTE: Compression enabled - building compressor chimod")
    add_subdirectory(compressor)
else()
    message(STATUS "CTE: Compression disabled - skipping compressor chimod (use -DCLIO_CTE_ENABLE_COMPRESS=ON to enable)")
endif()

# Stream chimod -- byte-stream layer with deferred append pipeline
option(CLIO_CTE_ENABLE_STREAM "Build the stream chimod" ON)
if(CLIO_CTE_ENABLE_STREAM)
    message(STATUS "CTE: building stream chimod")
    add_subdirectory(stream)
else()
    message(STATUS "CTE: stream chimod disabled (use -DCLIO_CTE_ENABLE_STREAM=ON)")
endif()

# GenericFs (#1509) -- the filesystem interface every filesystem module's
# client implements, and the client the I/O interceptors link. Built before
# the filesystem modules, whose clients derive from it.
add_subdirectory(generic_fs)

# single_fs -- the one-node filesystem namespace the FUSE daemon runs
# in-process (a library over the CTE core; CLIO_FS_BACKEND=single_fs)
option(CLIO_CTE_ENABLE_SINGLE_FS "Build the single_fs library" ON)
if(CLIO_CTE_ENABLE_SINGLE_FS)
    message(STATUS "CTE: building single_fs")
    add_subdirectory(single_fs)
else()
    message(STATUS "CTE: single_fs disabled (use -DCLIO_CTE_ENABLE_SINGLE_FS=ON)")
endif()

# shm_singlefs -- single_fs with its file data path in the client process,
# through the shared-memory write-through cache (CLIO_FS_BACKEND=shm_single)
option(CLIO_CTE_ENABLE_SHM_SINGLEFS "Build the shm_singlefs library" ON)
if(CLIO_CTE_ENABLE_SHM_SINGLEFS AND CLIO_CTE_ENABLE_SINGLE_FS)
    message(STATUS "CTE: building shm_singlefs")
    add_subdirectory(shm_singlefs)
else()
    message(STATUS "CTE: shm_singlefs disabled (needs CLIO_CTE_ENABLE_SINGLE_FS)")
endif()

# hash_fs chimod -- the distributed namespace (a copy of filesystem being
# moved to the single_fs model; filesystem/hash.md section 8)
option(CLIO_CTE_ENABLE_HASH_FS "Build the hash_fs chimod" ON)
if(CLIO_CTE_ENABLE_HASH_FS)
    message(STATUS "CTE: building hash_fs chimod")
    add_subdirectory(hash_fs)
else()
    message(STATUS "CTE: hash_fs chimod disabled (use -DCLIO_CTE_ENABLE_HASH_FS=ON)")
endif()

# shm_hashfs -- hash_fs with the file data path in the client process,
# through the shared-memory write-through cache (CLIO_FS_BACKEND=shm_hash)
option(CLIO_CTE_ENABLE_SHM_HASHFS "Build the shm_hashfs library" ON)
if(CLIO_CTE_ENABLE_SHM_HASHFS AND CLIO_CTE_ENABLE_HASH_FS)
    message(STATUS "CTE: building shm_hashfs")
    add_subdirectory(shm_hashfs)
else()
    message(STATUS "CTE: shm_hashfs disabled (needs CLIO_CTE_ENABLE_HASH_FS)")
endif()

# Add the filesystem ChiMod (a filesystem interface over the CTE; the I/O
# interceptors delegate to it). Default OFF while scaffolding (#552) so the
# in-progress chimod can't break the default build; flip ON to develop it.
option(CLIO_CTE_ENABLE_FILESYSTEM "Build the filesystem chimod (WIP, #552)" OFF)
# The interceptor adapters (libfuse, POSIX, STDIO, MPI-IO) now delegate to the
# filesystem chimod (#552), so they require the chimod to be built. Force it on
# whenever any of them is enabled.
if((CLIO_CTE_ENABLE_FUSE_ADAPTER OR CLIO_CTE_ENABLE_POSIX_ADAPTER OR
    CLIO_CTE_ENABLE_STDIO_ADAPTER OR CLIO_CTE_ENABLE_MPIIO_ADAPTER OR
    CLIO_CTE_ENABLE_VFD)
   AND NOT CLIO_CTE_ENABLE_FILESYSTEM)
    message(STATUS "CTE: enabling filesystem chimod (required by the I/O adapters)")
    set(CLIO_CTE_ENABLE_FILESYSTEM ON CACHE BOOL
        "Build the filesystem chimod (WIP, #552)" FORCE)
endif()
if(CLIO_CTE_ENABLE_FILESYSTEM)
    if(NOT TARGET clio_cte_stream_runtime)
        message(FATAL_ERROR "The filesystem chimod requires the stream chimod "
                            "(-DCLIO_CTE_ENABLE_STREAM=ON)")
    endif()
    message(STATUS "CTE: building filesystem chimod")
    add_subdirectory(filesystem)
else()
    message(STATUS "CTE: filesystem chimod disabled (use -DCLIO_CTE_ENABLE_FILESYSTEM=ON)")
endif()

# Add the replication ChiMod (issue #886) — policy layer over the CTE core's
# blob replicas (ReplicateBlob / FlushTag). Small and dependency-free, so it
# builds by default; OFF only trims build time.
option(CLIO_CTE_ENABLE_REPLICATION "Build the replication chimod (#886)" ON)
if(CLIO_CTE_ENABLE_REPLICATION)
    message(STATUS "CTE: building replication chimod")
    add_subdirectory(replication)
else()
    message(STATUS "CTE: replication chimod disabled (use -DCLIO_CTE_ENABLE_REPLICATION=ON)")
endif()

# Add the cache ChiMod (issue #886) — write-back node-local uncompressed
# copies at the top of the interposition chain. Small and dependency-free.
option(CLIO_CTE_ENABLE_CACHE "Build the cache chimod (#886)" ON)
if(CLIO_CTE_ENABLE_CACHE)
    message(STATUS "CTE: building cache chimod")
    add_subdirectory(cache)
else()
    message(STATUS "CTE: cache chimod disabled (use -DCLIO_CTE_ENABLE_CACHE=ON)")
endif()

# Shared-memory write-through cache: the top of the CTE chain. Clients write
# and read blobs in its segment directly; it aggregates the logged ranges
# into MultiPutBlob tasks down the chain (core_shm_cache_writethru/DESIGN.md).
option(CLIO_CTE_ENABLE_SHM_WTC "Build the shm write-through cache chimod" ON)
if(CLIO_CTE_ENABLE_SHM_WTC)
    message(STATUS "CTE: building core_shm_cache_writethru chimod")
    add_subdirectory(core_shm_cache_writethru)
else()
    message(STATUS "CTE: core_shm_cache_writethru chimod disabled")
endif()

# Policy-named caches over a volatile and a persistent CTE core.
# Both share cache_base/.
option(CLIO_CTE_ENABLE_POLICY_CACHES
       "Build the write-through and write-back cache chimods" ON)
if(CLIO_CTE_ENABLE_POLICY_CACHES)
    message(STATUS "CTE: building core_persist_write_thru and core_persist_write_back chimods")
    add_subdirectory(core_persist_write_thru)
    add_subdirectory(core_persist_write_back)
else()
    message(STATUS "CTE: policy cache chimods disabled")
endif()

# Checkpoint chimod -- the fault handler behind vector.Copy's lazy copies.
option(CLIO_CTE_ENABLE_CHECKPOINT "Build the checkpoint chimod" ON)
if(CLIO_CTE_ENABLE_CHECKPOINT)
    message(STATUS "CTE: building checkpoint chimod")
    add_subdirectory(checkpoint)
else()
    message(STATUS "CTE: checkpoint chimod disabled")
endif()

# Add the indexer ChiMod (issue #905) — owns the SemanticSearch index as an
# interposer above the CTE core. Small and dependency-free.
option(CLIO_CTE_ENABLE_INDEXER "Build the indexer chimod (#905)" ON)
if(CLIO_CTE_ENABLE_INDEXER)
    message(STATUS "CTE: building indexer chimod")
    add_subdirectory(indexer)
else()
    message(STATUS "CTE: indexer chimod disabled (use -DCLIO_CTE_ENABLE_INDEXER=ON)")
endif()

# Data reorganizer (policy: prefetch / tiering) -- split out of the core (#738).
# Drives the core over Local tasks; never on the data path. Always built: the
# default config composes it and the reorganizer tests link it.
add_subdirectory(data_reorganizer)

# Add the bdev ChiMod (when it exists)
# add_subdirectory(chimods/bdev)

# Add adapters
add_subdirectory(adapter)

# Add UVM (GPU virtual memory manager) -- requires CUDA
add_subdirectory(uvm)

# Enable testing
# CTest is included by root CMakeLists.txt
include(CTest)

# Add tests if enabled
# Tests are controlled by CLIO_CORE_ENABLE_TESTS in root CMakeLists.txt
if(CLIO_CORE_ENABLE_TESTS)
  add_subdirectory(test)
  message(STATUS "CTE tests enabled - added test subdirectory")
endif()

# Add wrapper components (includes Python bindings if enabled)
add_subdirectory(wrapper)

# Add benchmarks if enabled
# Benchmarks are controlled by CLIO_CORE_ENABLE_BENCHMARKS
if(CLIO_CORE_ENABLE_BENCHMARKS)
  add_subdirectory(benchmark)
  message(STATUS "CTE benchmarks enabled - added benchmark subdirectory")
endif()

message(STATUS "CTE Core and Bdev ChiMods configured for compilation")

if(CLIO_CORE_ENABLE_JARVIS)
    jarvis_repo_add(${CLIO_CTE_ROOT}/test/jarvis_clio_core)
endif()
