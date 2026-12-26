/* * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * *
 * Fixed-width types for the filesystem client's descriptor layer.
 *
 * The descriptor layer makes no system calls, so it needs no platform code:
 * offsets and byte counts are 64-bit on every platform (FsOff, FsSsize; not
 * off_t, which is 32-bit on MSVC), and what does differ by platform (user
 * ids, the O_SYNC / O_DSYNC flags) comes from ctp::SystemInfo.
 * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * * */

#ifndef CLIO_CTE_HASH_FS_POSIX_COMPAT_H_
#define CLIO_CTE_HASH_FS_POSIX_COMPAT_H_

#include <fcntl.h>

#include <cerrno>
#include <cstdint>

/* MSVC's errno.h has no "Host is down" (Linux's value). */
#if defined(_WIN32) && !defined(EHOSTDOWN)
#define EHOSTDOWN 112
#endif

namespace clio::cte::hash_fs {

/** 64-bit file offset for the descriptor API. Deliberately not off_t: MSVC's
 * is 32 bits, and on POSIX this is the same width as off_t already, so callers
 * on either platform pass their native type unchanged. */
using FsOff = int64_t;

/** Byte count / error return for the descriptor API, mirroring ssize_t. */
using FsSsize = int64_t;

}  // namespace clio::cte::hash_fs

#endif  // CLIO_CTE_HASH_FS_POSIX_COMPAT_H_
