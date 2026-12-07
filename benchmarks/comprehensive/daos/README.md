# DAOS leg of the IO500 comparison (unprivileged)

DAOS **v2.6.5** on Ares, built and run with no root/sudo anywhere. Every node
runs one engine and is also a client (dfuse mount).

| file | purpose |
|---|---|
| `build.sh` | reproducible build into `/mnt/common/llogan/builds/daos/install` (NFS) |
| `deploy.sh <hdd\|nvme> <mountpoint> <host...>` | start servers/engines/agents, format, create pool + POSIX container, mount dfuse everywhere; prints `READY` |
| `teardown.sh <host...>` | unmount, stop everything, delete `/mnt/{hdd,nvme}/$USER/daos`; idempotent, exits 1 if anything is left |
| `smoke.sh <dev> <mnt> <ppn> <host...>` | IOR + mdtest smoke through `mpirun_hosts`, plus the bytes written to the device |
| `patches/*.patch` | two env-gated source patches (below), applied by `build.sh` |

```bash
ssh ares-comp-14 .../daos/build.sh                      # cold build: tens of minutes; incremental: ~3 min
./deploy.sh nvme /mnt/nvme/$USER/daos_mnt ares-comp-14 ares-comp-15 ares-comp-17
./smoke.sh  nvme /mnt/nvme/$USER/daos_mnt 8 ares-comp-14 ares-comp-15 ares-comp-17
./teardown.sh ares-comp-14 ares-comp-15 ares-comp-17
```
`deploy.sh` and `teardown.sh` only ssh to the hosts and run light `dmg`/`daos`
commands, but run them from one of the allocated nodes anyway.

## Build

* The hosts are Ubuntu 22.04 (glibc 2.35, gcc 11.4) but lack the `-dev`
  packages, and there is no root. `build.sh` creates an **Ubuntu 22.04 apptainer
  sandbox** (`apptainer build --fakeroot --sandbox`, then `apt-get install` of
  the DAOS dependency list from `utils/scripts/install-ubuntu.sh`) on node-local
  disk (`/mnt/nvme/$USER/daos_build`). It then runs DAOS's own
  `scons --build-deps=yes ... install` inside it (`--contain`, so nothing touches
  the host `/tmp`). Go 1.24.8 comes from `/mnt/common/llogan/builds/go1.24.8`;
  scons/meson/pyelftools come from a pip venv.
* Container distro = host distro, so the binaries **run natively on the hosts**
  (no container at runtime). The few runtime libs that some hosts lack
  (`libcapstone`, `libprotobuf-c`, `libipmctl`, `libcunit`, plus `libndctl` and
  `libdaxctl`, which ares-comp-17 (22.04.2) lacks) are copied into
  `install/lib64`, and the pmdk libs get a RUNPATH to them. `build.sh` ends by
  checking `ldd` of the main binaries; all of them resolve on 14/15/17.
* Third-party versions are pinned by DAOS's `utils/build.config`: argobots
  1.2, mercury 2.4.1, libfabric 1.22.0, SPDK 22.01.2 (DPDK 21.11), pmdk
  2.1.3, isa-l 2.30.0, isa-l_crypto 2.24.0, protobuf-c 1.3.3, libfuse 3.16.2.
  The libfuse build's non-setuid `fusermount3` is deleted, so dfuse falls back
  to the host's setuid `/usr/bin/fusermount3`.

## How the privilege obstacles were solved

| obstacle | solution |
|---|---|
| `ram` SCM tier needs a tmpfs mount; `daos_server_helper` needs euid 0 | `daos_server` runs under `unshare -Urm` (unprivileged user + mount namespace, we are "root" there). The helper's tmpfs mount works, and the mount is private to the namespace and disappears with it. The network namespace is the host's, so the engine binds `enp47s0np0` directly. |
| SPDK/DPDK wants hugepages (host has 0; `/dev/hugepages` is root-only); `disable_hugepages: true` is **rejected** whenever a bdev tier exists, including `class: file` | **patch 0001**. In the engine (`bio_xstream.c`), `DAOS_SPDK_NO_HUGE=1` runs DPDK with `--no-huge --legacy-mem --no-shconf --no-pci --iova-mode=va` and `-m <mem_size>`. DMA memory is then a lazily backed memfd. `--legacy-mem` also stops SPDK adding `--match-allocations`, which DPDK rejects with `--no-huge`. The control plane (`server_utils.go`) uses `DAOS_NOHUGE_DMA_MB=<MB>` to skip NVMe/hugepage prepare and to hand the engine `mem_size=<MB>`. The helper's SPDK init for format/scan (`nvme_control.c`) gets the same no-hugepage options. Every change is inert unless the env var is set. |
| `/var/run/dpdk` not writable | `--no-shconf` (DPDK skips runtime-dir errors) |
| vfio / VMD / IOMMU | `disable_vfio: true`, `disable_vmd: true`; emulated NVMe only |
| TLS certificates | `transport_config: {allow_insecure: true}` |
| `dmg pool create --size=N%` does an SCM scan that execs `ipmctl` (PMem tooling) | explicit per-engine `--scm-size/--nvme-size` |
| **ares-comp-17's clock is ~76 s behind and not NTP-synced.** DAOS's hybrid logical clock rejects any message more than 1 s ahead (`DER_HLC_SYNC`, so pool create fails). | **patch 0002** (`gurt/hlc.c`). The optional `D_HLC_CLOCK_OFFSET_NS` corrects the node's `CLOCK_REALTIME` for the HLC only. `deploy.sh` measures each host's offset to the first host (best of 5 ssh round trips, about ms precision), corrects only offsets > 100 ms, and exports the value to that host's engine (via `env_pass_through`), agent, dfuse and tools. The 1 s epsilon itself is unchanged. |

No `sudo`, setuid binaries of our own, or capabilities are used. The only
setuid program involved is the system `fusermount3`.

## Runtime layout and configuration (defaults)

Per host, everything lives under `D=/mnt/<dev>/$USER/daos/` (node-local; no
`/tmp`): `cfg/`, `log/`, `run/{server,agent}` (dRPC sockets), `ctlmeta/`
(control-plane metadata), `scm/` (tmpfs, visible only inside the server's
namespace) and `bdev/daos-bdev0`.

| setting | value |
|---|---|
| engines | 1 per host, `targets: 8`, `nr_xs_helpers: 0`, `pinned_numa_node: 0` (the NIC's socket: 8 target cores + 2 system cores = the 10 physical cores of NUMA 0; NUMA 1 stays free for IO500 ranks) |
| fabric | `provider: ofi+tcp` (libfabric tcp, RDM without rxm, the 2.6 default) on `enp47s0np0` (172.25.0.0/16), engine port 31416; control plane port 10001 on the same IPs; agent `fabric_ifaces` pinned to `enp47s0np0` |
| access points | first 3 hosts (1 if fewer than 3) |
| metadata mode | `MD_MODE=ssd` (default): **MD-on-SSD**. The bdev has roles `wal, meta, data`, so metadata is persisted to the device (WAL + checkpoints) and cached in the tmpfs. `MD_MODE=ram`: classic layout where the tmpfs is emulated PMem; metadata only in DRAM and **not durable**; bulk data still on the device. |
| SCM / ram tier | `SCM_GB=4` GiB tmpfs per engine (DRAM). Pool uses `SCM_GB-1` GiB (ssd) or `SCM_GB-2` (ram; the 1 GiB pool-service rdb also lives there). |
| emulated NVMe | `class: file`, `BDEV_GB=70` GiB file on `/mnt/<dev>`, opened by SPDK's AIO bdev with **O_DIRECT** (verified via `/proc/<engine>/fdinfo`: flags `0140002`), so there is no host page cache on the server side. DAOS fallocates the whole file at format. `deploy.sh` checks for `BDEV_GB+5` GiB free. |
| SPDK DMA memory | `DMA_MB=2048` (DAOS's minimum is 256 MB/target), anonymous memfd, touched lazily |
| pool | `bench`, ssd mode: per engine `SCM_GB-1` meta + `95% BDEV - 3*meta - 3` GiB data (WAL = 2x meta and the rdb are carved from the same file). Defaults give 3 GiB + 54 GiB/engine, 162 GiB data over 3 nodes. Properties `rd_fac:0, space_rb:0`. |
| container | `posix`, `--type=POSIX --oclass=SX --properties=rd_fac:0` (no replication/EC; files and dirs striped over all 24 targets; 1 MiB chunk) |
| dfuse | defaults (2.6.5): caching on, write-back data cache, data cache timeout 10 min, attr/dentry/negative-dentry timeouts 1 s (dirs 5 s), dfuse read-ahead on, thread count = cores. Mounted with `--mountpoint=<mnt> --pool=bench --cont=posix` (`DFUSE_OPTS` to override, e.g. `--disable-caching`). |

### DRAM per node (measured)
| component | SCM_GB=4 (default) | SCM_GB=6 |
|---|---|---|
| tmpfs ram tier (fully committed at pool create) | 4.0 GB | 5.3-6.0 GB |
| SPDK DMA memfd (touched; cap `DMA_MB`=2 GiB) | 0.36 GB idle, 0.77 GB after smoke | 0.7-0.95 GB |
| engine anonymous heap (targets, mercury/ofi buffers, VOS caches) | 3.4-3.6 GB | 3.5 GB |
| dfuse + agent + server | ~0.15 GB | ~0.15 GB |
| **total** | **7.9 GB idle, ~8.5 GB after smoke** | **~9.6-10 GB** |

No hugepages are reserved. Raise `SCM_GB` for metadata-heavy runs (more files)
at the cost of DRAM. A pool whose metadata tier fills returns `ENOSPC`.

## Smoke tests (3 nodes x 8 ranks = 24 ranks, dfuse, IOR 3.3.0)

`ior -a POSIX -w -r -e -C -F -t 1m -b 1g` (24 GiB total, reads reordered to
another node) and `mdtest -n 1000 -u` (24k files). The first three rows used
`SCM_GB=6` (the default before the DRAM budget was tightened); the last row is
the current default. Logs: `/mnt/common/llogan/builds/daos/smoke_*.log`.

| run | IOR write MiB/s | IOR read MiB/s | mdtest create / stat / read / remove (files/s) | dir create / remove |
|---|---|---|---|---|
| nvme, MD-on-SSD | **2516** | **2155** | 9804 / 11658 / 11099 / 3816 | 18471 / 1657 |
| hdd, MD-on-SSD | **252** | **65** | 5538 / 11921 / 12431 / 174 | 9084 / 194 |
| hdd, `MD_MODE=ram` | 246 | 58 | 10194 / 12104 / 11120 / 4522 | 19128 / 1688 |
| nvme, MD-on-SSD, `SCM_GB=4` (current default; repeat run) | **2721** | **2114** | 9446 / 11694 / 11465 / 3563 | 18395 / 1634 |

Data really lands on the device. The `/proc/diskstats` write deltas on the
device backing `/mnt/<dev>` during the IOR phase were 8 / 8 / 7 GiB (nvme)
and 8 / 8 / 8 GiB (hdd) on comp-14 / 15 / 17, i.e. the 24 GiB written. The bdev
files show 71 GiB allocated (`du`) because DAOS fallocates them up front, so
`du` alone proves nothing. Use the diskstats delta in `smoke.sh`.

Deploy time (until `READY`): about 30 s on nvme and 27-75 s on hdd (the 70 GiB
fallocate is slower). Teardown takes about 3 s. The sequence deploy, smoke,
teardown was repeated on both devices and in both metadata modes, and
`teardown.sh` verified each time that no processes, mounts or
`/mnt/*/$USER/daos` remained.

## Caveats affecting fairness

* **Emulated NVMe**, not SPDK user-space NVMe. Engines do AIO+O_DIRECT on a
  file on xfs, so DAOS's kernel-bypass storage path is not exercised. This
  probably understates DAOS on nvme compared with a production deployment.
* **No hugepages** (`--no-huge`). DMA buffers are normal 4 KiB pages. That is
  fine for AIO, but it is not DAOS's tested configuration.
* **HDD**: DAOS is designed for SSDs. On HDD, single-stream I/O through dfuse
  is seek-bound: a `dd` with 1 MiB blocks got 12.9 MB/s write and 10.4 MB/s
  read (MD-on-SSD). Device reads averaged 63 KiB (the HDD queue caps requests
  at 256 KiB). Reads are slow in both metadata modes (65 vs 58 MiB/s in IOR),
  so the cause is the data layout and seeks, not the WAL. Metadata *removal*
  on HDD is about 25x slower with MD-on-SSD (WAL/checkpoint traffic on the
  disk) than in `MD_MODE=ram`.
* **Metadata durability differs by mode.** `MD_MODE=ssd` (default) is fully
  persistent and comparable to the other systems. `MD_MODE=ram` keeps
  metadata in DRAM only, which flatters metadata rates. If you use it, report
  it as such.
* **Clock correction on comp-17** (patch 0002). It is needed only because that
  node's clock is unsynced. It shifts the HLC only, not the OS clock. Any other
  node with > 100 ms skew is corrected the same way, and the deploy log prints
  each correction.
* **CPU**: the engine is pinned to NUMA 0 (10 cores). IO500 ranks and dfuse
  share the node. dfuse's thread count defaults to all cores.
* dfuse caching is on (DAOS default). With `ior -C`, reads come from another
  node, so the client page cache does not serve them. Same-node re-reads
  within 10 min can come from the page cache.
* `libpil4dfs` / `libioil` interception libraries were built
  (`install/lib64/libpil4dfs.so`, `libioil.so`) but **not validated**. The primary
  path is dfuse.
* The `ior` and `mdtest` in spack have no DFS backend (`-a DFS`), so only the
  POSIX/dfuse path was measured.

## Limitations / notes

* Ports 10001 (control) and 31416-31424 (fabric) must be free on the hosts.
* Only one DAOS system per host at a time (teardown kills all of `$USER`'s
  DAOS processes on the given hosts).
* `MD_MODE=ram` metadata is lost when engines stop. Pools never survive
  teardown anyway, because teardown deletes everything.
* The build sandbox and build tree stay at `/mnt/nvme/$USER/daos_build` on the
  build node (3.4 GB). Delete it when not rebuilding; `build.sh` recreates it.
