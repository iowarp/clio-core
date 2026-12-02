# Node lists for the comprehensive benchmark on Ares. Source this file.
# KV (YCSB) ran on the debug-partition nodes comp-04..08 first.
# IO500 runs on every node that has NVMe + SSD + HDD, enough free space for
# the per-node dataset budget, and an NTP-synchronized clock:
# Excluded: comp-16/26 (no HDD), comp-10/19/31 (NVMe nearly full with other
# users' data), comp-17 (clock unsynchronized, 76 s behind: IOR/mdtest time
# phases with each node's wall clock, so it inflated every phase), comp-03
# (another user's job), comp-08 (still running the last KV leg at launch).
KV_HOSTS="ares-comp-04 ares-comp-05 ares-comp-06 ares-comp-07 ares-comp-08"
FS_HOSTS="ares-comp-04 ares-comp-05 ares-comp-06 ares-comp-07 ares-comp-11 ares-comp-12 ares-comp-13 ares-comp-14 ares-comp-15 ares-comp-18 ares-comp-20 ares-comp-21 ares-comp-22 ares-comp-23 ares-comp-25 ares-comp-27 ares-comp-28 ares-comp-29 ares-comp-30 ares-comp-32"
ALL_HOSTS="ares-comp-04 ares-comp-05 ares-comp-06 ares-comp-07 ares-comp-08 ares-comp-10 ares-comp-11 ares-comp-12 ares-comp-13 ares-comp-14 ares-comp-15 ares-comp-16 ares-comp-17 ares-comp-18 ares-comp-19 ares-comp-20 ares-comp-21 ares-comp-22 ares-comp-23 ares-comp-25 ares-comp-26 ares-comp-27 ares-comp-28 ares-comp-29 ares-comp-30 ares-comp-31 ares-comp-32"
