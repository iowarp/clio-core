# Delta to-do (Accio paper, HPDC 2027) — prompt for a Claude Code session on NCSA Delta

You are working on Delta (account `bekn-delta-cpu` / GPU nodes as before) in `/u/rpawar/clio-core-ssc`,
branch `ssc-system1-dev`. Read `context-transfer-engine/benchmark/ssc/delta/README.md` and `delta/env.sh` first;
the Delta workspace is `ssc_work/` (results in `ssc_work/results/grid/`).

## Rules
- Do not commit or push. Do not edit a script that a queued or running job uses: copy it instead.
- Do not add new mechanisms (lookups, overrides, fallbacks, online checks) to Accio or the SSC. The frozen SSC is v13.
- Stop only processes and jobs you started, by job or process ID (no `pkill -f`).
- Report every number with how it was measured; report failures plainly.

## 0. Update the code (needs the Aurora commit first)
1. `git pull` the branch (it must contain the indexer fix in `context-transfer-engine/indexer/src/indexer_runtime.cc`
   and `wrapper/python/core_bindings.cc`). Rebuild with `sbatch ssc_work/build.sbatch`.
2. Check the fix: run `test_indexer_ops` and `test_indexer_restart` from `build/bin`; all must pass.

## 1. Save the November grids (no compute)
Copy, do not move: `ssc_work/results/grid/grid_16g*.jsonl`, `grid_16gp*.jsonl`, `grid_L4gp*.jsonl` (and any `parts*`
folders they were merged from) into `ssc_work/results/grid_nov/`. Make `grid_nov.tar.gz` of that folder for transfer
to Aurora. These grids predate the indexer fix: their indexer-on cells are invalid, index-off cells are fine.

## 2. Same-period re-measure of the large setups (main compute)
Setups: **16 GB DRAM + 48 GB NVMe (16g)**, **16 GB DRAM + Lustre (16gp)**, **4 GB DRAM + Lustre (L4gp)**,
`SSC_SCALE=large`, the 11 WfCommons phases, all 24 compositions, 3 repeats, fixed runtime.
- Order per phase: repeat 1 of all 24 compositions in shuffled order, then repeat 2, then repeat 3
  (so every composition of a phase is measured in the same period). One `run_grid.py ... --repeat 1 --only <composition>`
  per run, one output file per run, resumable (skip files that exist), claims with atomic `mkdir`.
- New output folders `ssc_work/results/grid/parts_<setup>st/`; never overwrite the November files.
- Base the job on copies of `cpu_grid16p.sbatch` (new names). Keep the Lustre load bounded as before (at most 8 tasks).
- A run with `failed_puts > 0` goes to `failed_<setup>st/` and is measured again later.
- When a setup is complete, merge its runs into `grid_<setup>_v2.jsonl` (median of 3 per cell) with a copy of
  `merge_grid16p.sh`, and report: per phase, the best composition and default/best.

## 3. Decisions and scoring with gemma (after step 2, per setup)
- Serve `google/gemma-4-31B` (instruction-tuned) on the A100 node with Ollama or vLLM, **thinking off**.
- Offline replay with `ablate_ssc.py --app wf --experience wf --seeds 101-110` on each new grid, variants:
  `v13@<model>` (full SSC) and `v13x@<model>` (experience-free), plus the baselines `guards` (default + declared indexer)
  and the best fixed stack with hindsight. Score time-weighted slowdown vs. the best composition per window and the
  share of decisions within 25% of the best.
- Also run the same model with **no SSC** (`none` variant), thinking off and on, for the context-vs-model comparison.

## 4. Live paired runs on the 16 GB + NVMe node (after step 2's 16g grid)
The Aurora live pairs tie with the default, partly because shared Lustre is noisy; Delta nodes are exclusive.
- Pairs on one exclusive node, back to back: Accio (`e2e_x.py`, gemma-4-31B thinking off, full SSC v13 from the new
  16g grid) vs. the default with the declared indexer (policy `declared`), same schedule.
- Schedules 301, 302, 303 x 3 repeats (9 pairs); `--no-search-charge`, as on Aurora.
- Report per pair: total time of each, default/Accio, per-phase difference, decision time (median, p95).

## 5. Experience from the wrong node (inference only)
On the 16g and L4gp grids, make three runs of `v13@gemma`: experience from this Delta grid (normal), experience
from an Aurora grid (copy `grid_a16gp_v2.jsonl` / `grid_a4gp_v2.jsonl` from Aurora; build the SSC from that grid but
score on the Delta grid), and no experience (`v13x`). This tests that the node's own measurements are what help.
Needs a small option to give the SSC a different grid than the scorer: write it in a copy of `ablate_ssc.py` and
report the change.

## 6. Local GPU vs. CPU decisions
On one node, run the same 10 seeds of `v13@gemma` with the model on the A100 and on the node's CPU (Ollama CPU mode,
cores not used by the storage runtime). Report decision time (median, p95) and whether the decisions are identical;
if they differ, the slowdown of each.

## 7. Extension grid on NVMe: more codecs and replication (ask the user before starting)
The code is in `benchmark/ssc_x/` (separate from `benchmark/ssc/`):
- codecs none, lz4, zstd, zlib, brotli, lzma, bzip2 (`compose.CODECS`); replication none/async/sync
  (`compose.REPLICATION_MODES`, one local replica on the second tier).
- Replication is asked only for phases declared durable (`durability` starting with "important" in
  `controller.DECLARED`: ep_map, kg_vcf, sk_realign, sk_gvcf). A durable window in DRAM without a replica gets a
  synchronous one (the same rule makes the fair default "DRAM + sync replica").
- Measure on demand: run the decisions first with `ssc_x/ablate_ssc.py` on the 16g grid; it writes
  `<out>.needed` (setup and phase per line) for chosen setups the grid lacks. Measure those, plus the durable default
  and one-axis variants of the default (each codec alone; async and sync replica alone), 3 repeats, same-period order,
  with `ssc_x/run_grid.py --only <setup>`. Merge, then re-score.
- First run a 1-node check that every codec and both replication modes work (`ssc_x/aurora/check_ext.pbs` shows the
  set; adapt it to Slurm).

## Report back
A short table per setup: default/best, Accio (v13, v13x)/best, % within 25%, hindsight stack/best, no-SSC/best,
runs measured, runs with lost writes; the live pairs (step 4); the wrong-node test (step 5); GPU vs. CPU (step 6);
the extension results if run (step 7); plus the paths of the merged grids and the tarball.
