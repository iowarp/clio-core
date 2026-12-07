#!/usr/bin/env bash
# Reproducible, unprivileged build of DAOS for the IO500 comparison.
#
# The Ares hosts are Ubuntu 22.04 (glibc 2.35, gcc 11.4) but lack most -dev
# packages and we have no root.  So the build runs inside an Ubuntu 22.04
# apptainer sandbox (created with --fakeroot so apt-get works).  Because the
# container distro == host distro, the resulting binaries run natively on the
# hosts; the two runtime libraries the hosts lack (capstone, protobuf-c) are
# copied into the install tree.  Third-party deps (argobots, mercury,
# libfabric, isa-l, spdk, pmdk, protobuf-c, libfuse 3.16) are built by DAOS'
# own `scons --build-deps=yes`.
#
# Usage:  ssh <compute-node> /path/to/build.sh      (never on the head node)
#
# Output: $DAOS_PREFIX (NFS, visible on all nodes), default
#         /mnt/common/llogan/builds/daos/install
set -euo pipefail

DAOS_VERSION=${DAOS_VERSION:-v2.6.5}
DAOS_ROOT=${DAOS_ROOT:-/mnt/common/llogan/builds/daos}
DAOS_PREFIX=${DAOS_PREFIX:-$DAOS_ROOT/install}
GO_ROOT=${GO_ROOT:-/mnt/common/llogan/builds/go1.24.8}
APPTAINER=${APPTAINER:-/home/llogan/apptainer/usr/bin/apptainer}
# Node-local scratch for the sandbox and the scons build tree (not /tmp).
WORK=${WORK:-/mnt/nvme/$USER/daos_build}
JOBS=${JOBS:-$(nproc)}
SRC_NFS=$DAOS_ROOT/src/daos-${DAOS_VERSION#v}

APT_PKGS="autoconf automake build-essential cmake curl git ca-certificates kmod
 libaio-dev libboost-dev libcapstone-dev libcmocka-dev libcunit1-dev
 libdaxctl-dev libfuse3-dev fuse3 libhwloc-dev libibverbs-dev libjson-c-dev
 liblz4-dev libndctl-dev libnuma-dev libpci-dev libprotobuf-c-dev
 librdmacm-dev libssl-dev libtool-bin libunwind-dev libyaml-dev locales
 numactl patchelf pciutils pkg-config python3-dev python3-venv python3-pip
 uuid-dev yasm nasm ninja-build libipmctl-dev file"

# ---------------------------------------------------------------- container
if [[ "${1:-}" == "--in-container" ]]; then
  export HOME=$WORK/home TMPDIR=$WORK/tmp
  export PATH=$GO_ROOT/bin:$WORK/venv/bin:$PATH GOROOT=$GO_ROOT
  export GOPATH=$WORK/gopath GOCACHE=$WORK/gocache GOTOOLCHAIN=local
  mkdir -p "$HOME" "$TMPDIR"
  if [[ ! -x $WORK/venv/bin/scons ]]; then
    python3 -m venv "$WORK/venv"
    "$WORK/venv/bin/pip" install -q scons meson ninja distro pyelftools
  fi
  cd "$WORK/src"
  scons --jobs "$JOBS" --build-deps=yes --config=force \
    PREFIX="$DAOS_PREFIX" TARGET_TYPE=release BUILD_TYPE=release \
    WARNING_LEVEL=warning install
  # Runtime libs present in the container but absent on some hosts
  # (ares-comp-17 runs 22.04.2 without libndctl/libdaxctl).
  for l in libcapstone.so.4 libprotobuf-c.so.1 libipmctl.so.5 libcunit.so.1 \
           libndctl.so.6 libdaxctl.so.1; do
    p=$(ldconfig -p | awk -v l="$l" '$1==l {print $NF; exit}')
    [[ -n $p ]] && cp -L "$p" "$DAOS_PREFIX/lib64/" && patchelf --set-rpath '$ORIGIN' "$DAOS_PREFIX/lib64/$l"
  done
  # pmdk libs (no RUNPATH) need libndctl/libdaxctl; executables' RUNPATH does
  # not apply to transitive deps, so point pmdk at the bundled copies.
  for f in "$DAOS_PREFIX"/prereq/release/pmdk/lib/libpmem*.so.*.* \
           "$DAOS_PREFIX"/prereq/release/pmdk/lib/pmdk_debug/libpmem*.so.*.*; do
    [[ -f $f && ! -L $f ]] || continue
    patchelf --set-rpath "\$ORIGIN:$DAOS_PREFIX/lib64" "$f"
  done
  # libfuse built by --build-deps installs a non-setuid fusermount3 in its
  # bindir; libfuse execs <bindir>/fusermount3 before PATH, so remove it so
  # dfuse falls back to the host's setuid /usr/bin/fusermount3.
  find "$DAOS_PREFIX" -name 'fusermount3' -type f -delete
  echo "BUILD OK: $DAOS_PREFIX"
  exit 0
fi

# --------------------------------------------------------------------- host
case "$(hostname -s)" in ares) echo "refusing to build on the head node" >&2; exit 1;; esac
export APPTAINER_CACHEDIR=$WORK/cache APPTAINER_TMPDIR=$WORK/tmp TMPDIR=$WORK/tmp
mkdir -p "$WORK/cache" "$WORK/tmp" "$WORK/work" "$DAOS_ROOT/src"

# 1. Source (pinned tag, with submodules) on NFS.
if [[ ! -d $SRC_NFS/.git ]]; then
  git clone -q --depth 1 --branch "$DAOS_VERSION" --recurse-submodules \
    --shallow-submodules https://github.com/daos-stack/daos.git "$SRC_NFS"
fi
# 2. Ubuntu 22.04 sandbox with build deps.
if [[ ! -f $WORK/u2204/.deps_ok ]]; then
  [[ -d $WORK/u2204 ]] || "$APPTAINER" build --fakeroot --sandbox "$WORK/u2204" docker://ubuntu:22.04
  "$APPTAINER" exec --fakeroot --writable --no-home "$WORK/u2204" bash -c \
    "export DEBIAN_FRONTEND=noninteractive; apt-get update -q && \
     apt-get install -y -q --no-install-recommends $APT_PKGS"
  touch "$WORK/u2204/.deps_ok"
fi
# 3. Build tree on node-local disk (scons builds in-tree under build/).
# Anchored excludes: an unanchored "build/" would also drop src/control/build.
rsync -a --delete --exclude /build/ --exclude /.sconf_temp/ --exclude /install/ \
  "$SRC_NFS/" "$WORK/src/"
# Local patches (unprivileged no-hugepage SPDK mode, see README).
for p in "$(dirname "$(readlink -f "$0")")"/patches/*.patch; do
  git -C "$WORK/src" apply --reverse --check "$p" 2>/dev/null || git -C "$WORK/src" apply "$p"
done
mkdir -p "$DAOS_PREFIX"
cp "$0" "$WORK/build_in_container.sh"
# --contain + --workdir: container /tmp is $WORK/work, not the host /tmp.
"$APPTAINER" exec --contain --workdir "$WORK/work" --no-home \
  --bind /mnt/common/llogan,"$WORK" \
  --env DAOS_VERSION="$DAOS_VERSION",DAOS_ROOT="$DAOS_ROOT",DAOS_PREFIX="$DAOS_PREFIX",GO_ROOT="$GO_ROOT",WORK="$WORK",JOBS="$JOBS" \
  "$WORK/u2204" bash "$WORK/build_in_container.sh" --in-container
# 4. Smoke: binaries resolve all libs on the host.
missing=$(for b in "$DAOS_PREFIX"/bin/{daos_engine,daos_server,daos_server_helper,daos_agent,dfuse,dmg,daos}; do
  ldd "$b" 2>/dev/null | grep 'not found' || true; done | sort -u)
if [[ -n $missing ]]; then echo "unresolved libs on host:"; echo "$missing"; exit 1; fi
"$DAOS_PREFIX/bin/daos_server" version
echo "DAOS $DAOS_VERSION installed at $DAOS_PREFIX"
