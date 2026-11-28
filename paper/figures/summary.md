# SSC results (Delta, A100 node)


## Offline: 0.5 GB DRAM, app app3

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.979 | [0.975, 0.984] | 1.044x | [1.034, 1.054] | 10 | 364 | 1.03 | 1.36 | 38 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.979 | [0.975, 0.984] | 1.044x | [1.034, 1.054] | 10 | 364 | 0.90 | 1.19 | 33 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.974 | [0.966, 0.980] | 1.028x | [1.021, 1.036] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.974 | [0.966, 0.980] | 1.028x | [1.021, 1.036] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| SSC lookup, no model `wknn10` | 0.955 | [0.944, 0.967] | 1.085x | [1.063, 1.106] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (llama3.1-8B) `v10@llama3.1:8b` | 0.955 | [0.944, 0.967] | 1.085x | [1.063, 1.106] | 10 | 364 | 0.94 | 1.25 | 35 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.952 | [0.940, 0.965] | 1.088x | [1.064, 1.111] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.952 | [0.940, 0.964] | 1.089x | [1.065, 1.112] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| ng_v10@qwen3:4b `ng_v10@qwen3:4b` | 0.950 | [0.940, 0.960] | 1.096x | [1.077, 1.115] | 10 | 364 | 0.99 | 1.28 | 36 | 0 | 0 |
| S1 + SSC (qwen3-4B) `v10@qwen3:4b` | 0.950 | [0.940, 0.960] | 1.096x | [1.077, 1.115] | 10 | 364 | 0.31 | 0.56 | 13 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.895 | [0.802, 0.969] | 1.240x | [1.058, 1.489] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.883 | [0.863, 0.904] | 1.223x | [1.176, 1.270] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Fixed guess `const` | 0.863 | [0.848, 0.876] | 1.569x | [1.414, 1.750] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.858 | [0.798, 0.913] | 1.541x | [1.253, 1.918] | 10 | 364 | 0.00 | 0.00 | 0 | 42 | 42 |
| Expert rules `rules` | 0.737 | [0.696, 0.773] | 2.078x | [1.866, 2.310] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Explore each stack, then exploit `explore-first` | 0.595 | [0.574, 0.615] | 2.144x | [1.956, 2.376] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.592 | [0.573, 0.611] | 2.150x | [1.962, 2.379] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2, no SSC (qwen3-4B think) `none@qwen3:4b+think` | 0.555 | [0.446, 0.667] | 2.480x | [2.125, 3.028] | 5 | 177 | 44.57 | 46.87 | 1566 | 34 | 0 |
| S1 + SSC without node experience (qwen3-4B) `v10x@qwen3:4b` | 0.550 | [0.519, 0.584] | 2.944x | [2.531, 3.426] | 10 | 364 | 0.98 | 1.27 | 36 | 1 | 0 |
| S1, no SSC (llama3.1-8B) `none@llama3.1:8b` | 0.221 | [0.189, 0.251] | 5.158x | [4.695, 5.665] | 10 | 364 | 1.01 | 1.27 | 37 | 136 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.221 | [0.189, 0.251] | 5.158x | [4.695, 5.665] | 10 | 364 | 1.20 | 1.51 | 44 | 136 | 0 |

paired on 5 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b+think`: score +0.394 [+0.303, +0.502]; mean latency 0.35 s vs 44.24 s (125x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b`: score +0.728 [+0.697, +0.761]; mean latency 0.35 s vs 1.22 s (3x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `rulesh`: score -0.003 [-0.005, -0.000]; mean latency 0.35 s vs 0.00 s (0x faster)

## Offline: 0.5 GB DRAM, app mix

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SSC lookup, no model `wknn10` | 0.859 | [0.820, 0.901] | 1.481x | [1.320, 1.649] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.854 | [0.815, 0.896] | 1.528x | [1.362, 1.700] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.828 | [0.791, 0.866] | 1.565x | [1.403, 1.735] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.821 | [0.782, 0.863] | 1.378x | [1.260, 1.503] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.803 | [0.708, 0.886] | 1.449x | [1.196, 1.820] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Fixed guess `const` | 0.801 | [0.781, 0.822] | 2.151x | [1.840, 2.440] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.789 | [0.743, 0.834] | 1.329x | [1.247, 1.419] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.789 | [0.743, 0.834] | 1.329x | [1.247, 1.419] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules `rules` | 0.619 | [0.570, 0.671] | 2.377x | [2.063, 2.674] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.549 | [0.477, 0.646] | 3.120x | [2.358, 3.912] | 10 | 367 | 0.00 | 0.00 | 0 | 121 | 121 |
| Explore each stack, then exploit `explore-first` | 0.546 | [0.499, 0.592] | 2.708x | [2.293, 3.213] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.545 | [0.498, 0.589] | 2.712x | [2.302, 3.214] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |

## Offline: 0.5 GB DRAM, app wf

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.987 | [0.985, 0.990] | 1.024x | [1.019, 1.029] | 10 | 364 | 1.03 | 1.32 | 38 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.987 | [0.985, 0.990] | 1.024x | [1.019, 1.029] | 10 | 364 | 0.94 | 1.24 | 35 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.982 | [0.972, 0.990] | 1.019x | [1.010, 1.030] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.982 | [0.972, 0.990] | 1.019x | [1.010, 1.030] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.963 | [0.952, 0.974] | 1.070x | [1.055, 1.086] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| SSC lookup, no model `wknn10` | 0.963 | [0.952, 0.974] | 1.071x | [1.056, 1.087] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.948 | [0.927, 0.967] | 1.092x | [1.070, 1.117] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Fixed guess `const` | 0.867 | [0.841, 0.892] | 1.535x | [1.404, 1.670] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.811 | [0.738, 0.874] | 1.558x | [1.370, 1.791] | 10 | 364 | 0.00 | 0.00 | 0 | 61 | 61 |
| Expert rules `rules` | 0.708 | [0.661, 0.758] | 2.213x | [2.008, 2.444] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2, no SSC (qwen3-4B think) `none@qwen3:4b+think` | 0.674 | [0.674, 0.674] | 2.027x | [2.027, 2.027] | 1 | 30 | 13.82 | 15.19 | 415 | 0 | 0 |
| S1 + SSC without node experience (qwen3-4B) `v10x@qwen3:4b` | 0.426 | [0.365, 0.493] | 3.500x | [3.142, 3.936] | 10 | 364 | 1.02 | 1.28 | 37 | 61 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.263 | [0.230, 0.300] | 4.725x | [4.128, 5.323] | 10 | 364 | 1.29 | 1.57 | 47 | 92 | 0 |

## Offline: 0.5 GB DRAM + parallel FS, app wf

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Guards only `guards` | 0.927 | [0.898, 0.955] | 1.294x | [1.170, 1.433] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules `rules` | 0.920 | [0.906, 0.933] | 1.778x | [1.641, 1.946] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.915 | [0.879, 0.949] | 1.359x | [1.200, 1.557] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| SSC lookup, no model `wknn10` | 0.910 | [0.885, 0.932] | 1.341x | [1.233, 1.470] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.895 | [0.875, 0.915] | 1.393x | [1.290, 1.504] | 10 | 364 | 1.12 | 1.40 | 41 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.895 | [0.875, 0.915] | 1.393x | [1.290, 1.504] | 10 | 364 | 0.96 | 1.28 | 36 | 0 | 0 |
| Fixed guess `const` | 0.889 | [0.864, 0.910] | 1.637x | [1.485, 1.819] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.887 | [0.844, 0.930] | 1.294x | [1.170, 1.433] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.887 | [0.844, 0.930] | 1.294x | [1.170, 1.433] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.716 | [0.598, 0.820] | 2.355x | [1.755, 3.252] | 10 | 364 | 0.00 | 0.00 | 0 | 61 | 61 |
| S1 + SSC without node experience (qwen3-4B) `v10x@qwen3:4b` | 0.383 | [0.356, 0.413] | 7.711x | [6.191, 9.496] | 10 | 364 | 1.06 | 1.32 | 39 | 85 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.321 | [0.282, 0.359] | 8.091x | [6.921, 9.365] | 10 | 364 | 1.31 | 1.57 | 48 | 65 | 0 |

## Offline: 1 GB DRAM, app app2

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SSC lookup, no model `wknn10` | 0.999 | [0.999, 0.999] | 1.030x | [1.024, 1.037] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (qwen3-4B) `v10@qwen3:4b` | 0.999 | [0.999, 0.999] | 1.030x | [1.024, 1.037] | 10 | 369 | 1.01 | 1.32 | 38 | 0 | 0 |
| S1 + SSC (llama3.1-8B) `v10@llama3.1:8b` | 0.999 | [0.999, 0.999] | 1.030x | [1.024, 1.037] | 10 | 369 | 0.90 | 1.27 | 36 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.999 | [0.999, 0.999] | 1.030x | [1.024, 1.037] | 10 | 369 | 1.01 | 1.31 | 37 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.999 | [0.999, 0.999] | 1.030x | [1.024, 1.037] | 10 | 369 | 0.89 | 1.21 | 34 | 0 | 0 |
| Fixed guess `const` | 0.969 | [0.966, 0.972] | 1.061x | [1.055, 1.067] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.945 | [0.940, 0.951] | 1.061x | [1.055, 1.067] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.943 | [0.837, 1.000] | 1.127x | [1.000, 1.405] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.916 | [0.903, 0.929] | 1.528x | [1.444, 1.617] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules `rules` | 0.896 | [0.884, 0.907] | 1.610x | [1.530, 1.691] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.885 | [0.872, 0.898] | 1.621x | [1.533, 1.716] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2, no SSC (qwen3-4B think) `none@qwen3:4b+think` | 0.795 | [0.769, 0.820] | 1.356x | [1.309, 1.403] | 2 | 77 | 42.54 | 45.71 | 1647 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.744 | [0.713, 0.775] | 1.528x | [1.444, 1.617] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.715 | [0.674, 0.761] | 1.683x | [1.539, 1.838] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.649 | [0.603, 0.694] | 2.186x | [1.954, 2.447] | 10 | 369 | 0.00 | 0.00 | 0 | 119 | 119 |
| Explore each stack, then exploit `explore-first` | 0.527 | [0.496, 0.560] | 2.643x | [2.439, 2.856] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.502 | [0.485, 0.519] | 2.734x | [2.585, 2.899] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.498 | [0.466, 0.533] | 4.819x | [4.683, 4.964] | 10 | 369 | 1.25 | 1.56 | 47 | 146 | 0 |
| S1, no SSC (llama3.1-8B) `none@llama3.1:8b` | 0.498 | [0.466, 0.533] | 4.819x | [4.683, 4.964] | 10 | 369 | 1.10 | 1.44 | 42 | 146 | 0 |

paired on 2 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b+think`: score +0.204 [+0.178, +0.230]; mean latency 1.03 s vs 42.78 s (41x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b`: score +0.501 [+0.465, +0.533]; mean latency 1.04 s vs 1.27 s (1x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `rulesh`: score +0.114 [+0.101, +0.127]; mean latency 1.04 s vs 0.00 s (0x faster)

## Offline: 1 GB DRAM, app app3

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SSC lookup, no model `wknn10` | 1.000 | [1.000, 1.000] | 1.000x | [1.000, 1.000] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 1.000 | [1.000, 1.000] | 1.003x | [1.001, 1.004] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.998 | [0.998, 0.999] | 1.006x | [1.004, 1.008] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (llama3.1-8B) `v10@llama3.1:8b` | 0.998 | [0.998, 0.998] | 1.004x | [1.003, 1.005] | 10 | 364 | 0.93 | 1.21 | 34 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.998 | [0.998, 0.998] | 1.004x | [1.003, 1.005] | 10 | 364 | 0.99 | 1.27 | 37 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.998 | [0.998, 0.998] | 1.004x | [1.003, 1.005] | 10 | 364 | 0.89 | 1.15 | 33 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.997 | [0.996, 0.999] | 1.003x | [1.001, 1.004] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.997 | [0.996, 0.999] | 1.003x | [1.001, 1.004] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (qwen3-4B) `v10@qwen3:4b` | 0.997 | [0.996, 0.997] | 1.006x | [1.005, 1.008] | 10 | 364 | 0.39 | 0.68 | 15 | 0 | 0 |
| Fixed guess `const` | 0.906 | [0.885, 0.926] | 1.165x | [1.130, 1.204] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.901 | [0.884, 0.921] | 1.218x | [1.159, 1.281] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.898 | [0.806, 0.970] | 1.237x | [1.057, 1.482] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.885 | [0.822, 0.945] | 1.506x | [1.216, 1.885] | 10 | 364 | 0.00 | 0.00 | 0 | 42 | 42 |
| Expert rules `rules` | 0.829 | [0.809, 0.849] | 1.920x | [1.724, 2.131] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2, no SSC (qwen3-4B think) `none@qwen3:4b+think` | 0.709 | [0.685, 0.731] | 2.325x | [2.076, 2.629] | 10 | 364 | 15.12 | 45.81 | 944 | 0 | 0 |
| UCB1 exploration `ucb` | 0.617 | [0.596, 0.638] | 2.089x | [1.900, 2.314] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Explore each stack, then exploit `explore-first` | 0.617 | [0.591, 0.642] | 2.094x | [1.892, 2.344] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC without node experience (qwen3-4B) `v10x@qwen3:4b` | 0.591 | [0.555, 0.629] | 2.869x | [2.436, 3.399] | 10 | 364 | 0.40 | 0.66 | 16 | 0 | 0 |
| S1, no SSC (llama3.1-8B) `none@llama3.1:8b` | 0.345 | [0.291, 0.407] | 3.620x | [3.412, 3.840] | 10 | 364 | 1.09 | 1.30 | 39 | 123 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.345 | [0.291, 0.407] | 3.620x | [3.412, 3.840] | 10 | 364 | 1.27 | 1.59 | 47 | 123 | 0 |

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b+think`: score +0.288 [+0.266, +0.312]; mean latency 0.42 s vs 25.95 s (61x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b`: score +0.651 [+0.589, +0.706]; mean latency 0.42 s vs 1.29 s (3x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `rulesh`: score -0.002 [-0.002, -0.001]; mean latency 0.42 s vs 0.00 s (0x faster)

## Offline: 1 GB DRAM, app gs

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Guards only `guards` | 0.996 | [0.995, 0.996] | 1.044x | [1.036, 1.053] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.992 | [0.990, 0.993] | 1.082x | [1.068, 1.099] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| SSC lookup, no model `wknn10` | 0.991 | [0.989, 0.993] | 1.068x | [1.053, 1.081] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2 + SSC (qwen3-4B think) `v10@qwen3:4b+think` | 0.991 | [0.989, 0.992] | 1.094x | [1.078, 1.109] | 5 | 185 | 80.94 | 114.36 | 3138 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.986 | [0.983, 0.989] | 1.134x | [1.109, 1.156] | 10 | 368 | 1.11 | 1.47 | 41 | 0 | 0 |
| S1 + SSC (llama3.1-8B) `v10@llama3.1:8b` | 0.977 | [0.976, 0.978] | 1.198x | [1.180, 1.217] | 10 | 368 | 0.97 | 1.28 | 38 | 0 | 0 |
| v10@qwen3:14b `v10@qwen3:14b` | 0.977 | [0.976, 0.978] | 1.198x | [1.180, 1.217] | 10 | 368 | 1.06 | 1.50 | 42 | 0 | 0 |
| ng_v10@llama3.1:8b `ng_v10@llama3.1:8b` | 0.977 | [0.976, 0.978] | 1.198x | [1.180, 1.217] | 10 | 368 | 0.89 | 1.21 | 34 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.977 | [0.976, 0.978] | 1.198x | [1.180, 1.217] | 10 | 368 | 0.94 | 1.24 | 35 | 0 | 0 |
| Fixed guess `const` | 0.976 | [0.975, 0.978] | 1.199x | [1.181, 1.217] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2, no SSC (qwen3-4B think) `none@qwen3:4b+think` | 0.966 | [0.964, 0.969] | 1.192x | [1.180, 1.205] | 10 | 368 | 45.42 | 48.45 | 1672 | 0 | 0 |
| v10@qwen3:1.7b `v10@qwen3:1.7b` | 0.962 | [0.957, 0.967] | 1.220x | [1.184, 1.267] | 10 | 368 | 0.83 | 1.26 | 34 | 0 | 0 |
| S1 + SSC (qwen3-4B) `v10@qwen3:4b` | 0.953 | [0.948, 0.959] | 1.380x | [1.310, 1.454] | 10 | 368 | 1.10 | 1.40 | 42 | 0 | 0 |
| ng_v10@qwen3:4b `ng_v10@qwen3:4b` | 0.953 | [0.948, 0.959] | 1.380x | [1.310, 1.454] | 10 | 368 | 1.00 | 1.30 | 38 | 0 | 0 |
| v10@qwen3:8b `v10@qwen3:8b` | 0.937 | [0.924, 0.949] | 1.562x | [1.412, 1.732] | 10 | 368 | 1.07 | 1.42 | 42 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.916 | [0.825, 0.989] | 1.179x | [1.012, 1.411] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.864 | [0.848, 0.882] | 1.278x | [1.229, 1.327] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.856 | [0.829, 0.888] | 1.203x | [1.152, 1.249] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.856 | [0.829, 0.888] | 1.203x | [1.152, 1.249] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| none@qwen3:1.7b `none@qwen3:1.7b` | 0.783 | [0.746, 0.823] | 1.934x | [1.787, 2.103] | 10 | 368 | 0.88 | 1.17 | 34 | 52 | 0 |
| none@qwen3:14b `none@qwen3:14b` | 0.742 | [0.694, 0.792] | 2.558x | [2.153, 3.026] | 10 | 368 | 1.30 | 1.58 | 49 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.715 | [0.670, 0.759] | 1.557x | [1.437, 1.683] | 10 | 368 | 0.00 | 0.00 | 0 | 52 | 52 |
| Expert rules `rules` | 0.663 | [0.615, 0.714] | 1.733x | [1.635, 1.843] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Explore each stack, then exploit `explore-first` | 0.546 | [0.519, 0.571] | 2.460x | [2.284, 2.650] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.545 | [0.520, 0.569] | 2.463x | [2.288, 2.652] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.350 | [0.299, 0.399] | 5.551x | [4.853, 6.416] | 10 | 368 | 1.31 | 1.66 | 49 | 159 | 0 |
| S1, no SSC (llama3.1-8B) `none@llama3.1:8b` | 0.350 | [0.299, 0.399] | 5.551x | [4.853, 6.416] | 10 | 368 | 1.20 | 1.49 | 46 | 159 | 0 |
| none@qwen3:8b `none@qwen3:8b` | 0.350 | [0.299, 0.399] | 5.551x | [4.853, 6.416] | 10 | 368 | 1.24 | 1.56 | 49 | 159 | 0 |
| ng_none@qwen3:4b `ng_none@qwen3:4b` | 0.350 | [0.299, 0.399] | 5.551x | [4.853, 6.416] | 10 | 368 | 1.25 | 1.55 | 47 | 159 | 0 |
| S2, no SSC (qwen3-14B think) `none@qwen3:14b+think` | 0.283 | [0.242, 0.325] | 6.603x | [5.037, 8.723] | 5 | 185 | 32.72 | 35.77 | 1226 | 98 | 0 |

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b+think`: score -0.013 [-0.022, -0.005]; mean latency 1.14 s vs 45.42 s (40x faster)

paired on 5 shared schedules, `v10@qwen3:4b` minus `none@qwen3:14b+think`: score +0.667 [+0.627, +0.708]; mean latency 1.17 s vs 33.12 s (28x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b`: score +0.604 [+0.551, +0.658]; mean latency 1.14 s vs 1.34 s (1x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `rulesh`: score -0.038 [-0.044, -0.033]; mean latency 1.14 s vs 0.00 s (0x faster)

## Offline: 1 GB DRAM, app mix

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SSC lookup, no model `wknn10` | 0.998 | [0.998, 0.999] | 1.026x | [1.018, 1.033] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Fixed guess `const` | 0.962 | [0.944, 0.977] | 1.090x | [1.060, 1.126] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.954 | [0.941, 0.969] | 1.266x | [1.185, 1.347] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.944 | [0.931, 0.956] | 1.305x | [1.229, 1.384] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.865 | [0.755, 0.958] | 1.321x | [1.076, 1.697] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.843 | [0.805, 0.883] | 1.221x | [1.159, 1.283] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.790 | [0.754, 0.833] | 1.507x | [1.357, 1.668] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.769 | [0.715, 0.825] | 1.419x | [1.298, 1.549] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules `rules` | 0.702 | [0.644, 0.755] | 2.186x | [1.923, 2.435] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.564 | [0.494, 0.659] | 3.008x | [2.283, 3.761] | 10 | 367 | 0.00 | 0.00 | 0 | 121 | 121 |
| Explore each stack, then exploit `explore-first` | 0.557 | [0.516, 0.596] | 2.641x | [2.260, 3.116] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.556 | [0.515, 0.593] | 2.647x | [2.268, 3.123] | 10 | 367 | 0.00 | 0.00 | 0 | 0 | 0 |

## Offline: 1 GB DRAM, app wf

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SSC lookup, no model `wknn10` | 0.990 | [0.986, 0.994] | 1.029x | [1.017, 1.039] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.990 | [0.986, 0.994] | 1.029x | [1.017, 1.039] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| v12d@qwen3:14b `v12d@qwen3:14b` | 0.990 | [0.986, 0.993] | 1.033x | [1.023, 1.042] | 10 | 364 | 1.19 | 1.59 | 44 | 0 | 0 |
| v12d@qwen3:8b `v12d@qwen3:8b` | 0.990 | [0.986, 0.993] | 1.033x | [1.023, 1.042] | 10 | 364 | 0.90 | 1.16 | 35 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.990 | [0.985, 0.994] | 1.036x | [1.020, 1.050] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.989 | [0.985, 0.993] | 1.031x | [1.022, 1.040] | 10 | 364 | 1.00 | 1.31 | 37 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.989 | [0.985, 0.993] | 1.031x | [1.022, 1.040] | 10 | 364 | 0.89 | 1.20 | 33 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.974 | [0.964, 0.984] | 1.029x | [1.017, 1.039] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.974 | [0.964, 0.984] | 1.029x | [1.017, 1.039] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| v12d@qwen3:1.7b `v12d@qwen3:1.7b` | 0.910 | [0.871, 0.945] | 1.252x | [1.140, 1.397] | 10 | 364 | 1.12 | 1.47 | 42 | 0 | 0 |
| Fixed guess `const` | 0.909 | [0.891, 0.927] | 1.203x | [1.171, 1.237] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.890 | [0.877, 0.904] | 1.200x | [1.156, 1.245] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.811 | [0.730, 0.882] | 1.610x | [1.376, 1.903] | 10 | 364 | 0.00 | 0.00 | 0 | 61 | 61 |
| Expert rules `rules` | 0.799 | [0.772, 0.825] | 2.106x | [1.889, 2.351] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.748 | [0.661, 0.833] | 1.663x | [1.397, 1.994] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S2, no SSC (qwen3-4B think) `none@qwen3:4b+think` | 0.689 | [0.663, 0.713] | 2.469x | [2.289, 2.715] | 5 | 178 | 15.68 | 49.54 | 1039 | 4 | 0 |
| none@qwen3:1.7b `none@qwen3:1.7b` | 0.680 | [0.644, 0.723] | 2.364x | [2.131, 2.630] | 10 | 364 | 0.94 | 1.18 | 35 | 0 | 0 |
| Explore each stack, then exploit `explore-first` | 0.618 | [0.586, 0.648] | 2.099x | [1.920, 2.304] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.618 | [0.586, 0.648] | 2.099x | [1.921, 2.305] | 10 | 364 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC without node experience (qwen3-4B) `v10x@qwen3:4b` | 0.484 | [0.437, 0.534] | 3.502x | [3.150, 3.923] | 10 | 364 | 1.03 | 1.32 | 39 | 0 | 0 |
| none@qwen3:14b `none@qwen3:14b` | 0.462 | [0.420, 0.498] | 3.515x | [3.150, 3.961] | 10 | 364 | 1.35 | 1.60 | 50 | 44 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.323 | [0.296, 0.351] | 4.370x | [3.917, 4.969] | 10 | 364 | 1.26 | 1.55 | 46 | 132 | 0 |
| none@qwen3:8b `none@qwen3:8b` | 0.323 | [0.296, 0.351] | 4.370x | [3.917, 4.969] | 10 | 364 | 1.04 | 1.31 | 38 | 132 | 0 |

## Offline: 4 GB DRAM, app app2

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| SSC lookup, no model `wknn10` | 0.971 | [0.967, 0.975] | 1.360x | [1.307, 1.417] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Guards only `guards` | 0.971 | [0.967, 0.975] | 1.360x | [1.307, 1.417] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.942 | [0.831, 1.000] | 1.132x | [1.000, 1.435] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Fixed guess `const` | 0.929 | [0.922, 0.936] | 1.151x | [1.134, 1.166] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.909 | [0.903, 0.914] | 1.104x | [1.097, 1.111] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules `rules` | 0.902 | [0.895, 0.909] | 1.577x | [1.524, 1.630] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (llama3.1-8B) `v10@llama3.1:8b` | 0.901 | [0.893, 0.909] | 1.528x | [1.460, 1.602] | 10 | 369 | 0.88 | 1.21 | 35 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.901 | [0.893, 0.909] | 1.528x | [1.460, 1.602] | 10 | 369 | 1.08 | 1.41 | 40 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.901 | [0.893, 0.909] | 1.528x | [1.460, 1.602] | 10 | 369 | 0.90 | 1.25 | 34 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.900 | [0.893, 0.908] | 1.565x | [1.503, 1.632] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (qwen3-4B) `v10@qwen3:4b` | 0.895 | [0.888, 0.902] | 1.714x | [1.653, 1.771] | 10 | 369 | 1.01 | 1.36 | 39 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.788 | [0.763, 0.814] | 1.360x | [1.307, 1.417] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.737 | [0.709, 0.769] | 1.581x | [1.473, 1.707] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.655 | [0.608, 0.701] | 2.575x | [2.241, 2.965] | 10 | 369 | 0.00 | 0.00 | 0 | 119 | 119 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.509 | [0.475, 0.546] | 5.403x | [5.201, 5.595] | 10 | 369 | 1.22 | 1.57 | 46 | 146 | 0 |
| S1, no SSC (llama3.1-8B) `none@llama3.1:8b` | 0.509 | [0.475, 0.546] | 5.403x | [5.201, 5.595] | 10 | 369 | 1.10 | 1.43 | 46 | 146 | 0 |
| Explore each stack, then exploit `explore-first` | 0.507 | [0.476, 0.539] | 2.819x | [2.618, 3.040] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.483 | [0.464, 0.501] | 2.921x | [2.768, 3.093] | 10 | 369 | 0.00 | 0.00 | 0 | 0 | 0 |

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b`: score +0.386 [+0.356, +0.414]; mean latency 1.05 s vs 1.25 s (1x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `rulesh`: score -0.005 [-0.007, -0.004]; mean latency 1.05 s vs 0.00 s (0x faster)

## Offline: 4 GB DRAM, app gs

| arm | score | 95% CI | slowdown vs best (geomean) | 95% CI | seeds | windows | latency med (s) | p95 (s) | stall per schedule (s) | zero-score windows | violations |
|---|---|---|---|---|---|---|---|---|---|---|---|
| Fixed guess `const` | 0.994 | [0.992, 0.995] | 1.096x | [1.073, 1.122] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules + capacity codec `rulesh` | 0.991 | [0.989, 0.993] | 1.042x | [1.033, 1.052] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (llama3.1-8B) `v10@llama3.1:8b` | 0.989 | [0.987, 0.991] | 1.103x | [1.082, 1.123] | 10 | 368 | 0.90 | 1.25 | 35 | 0 | 0 |
| S1 + SSC v12d (qwen3-4B) `v12d@qwen3:4b` | 0.989 | [0.987, 0.991] | 1.103x | [1.082, 1.123] | 10 | 368 | 1.03 | 1.32 | 38 | 0 | 0 |
| S1 + SSC v12d (llama3.1-8B) `v12d@llama3.1:8b` | 0.989 | [0.987, 0.991] | 1.103x | [1.082, 1.123] | 10 | 368 | 0.94 | 1.29 | 35 | 0 | 0 |
| Guards only `guards` | 0.985 | [0.983, 0.987] | 1.102x | [1.092, 1.111] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| SSC lookup, no model `wknn10` | 0.983 | [0.981, 0.985] | 1.172x | [1.153, 1.190] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1 + SSC (qwen3-4B) `v10@qwen3:4b` | 0.974 | [0.967, 0.982] | 1.267x | [1.183, 1.356] | 10 | 368 | 1.02 | 1.35 | 39 | 0 | 0 |
| Best fixed stack (hand-tuned, hindsight) `fixed-best` | 0.920 | [0.900, 0.939] | 1.096x | [1.073, 1.122] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack + declared indexer `fixed-default-idx` | 0.912 | [0.904, 0.920] | 1.102x | [1.092, 1.111] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Exploration kept across runs `explore-warm` | 0.903 | [0.788, 1.000] | 1.238x | [1.000, 1.587] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| epsilon-greedy exploration `egreedy` | 0.806 | [0.783, 0.826] | 1.399x | [1.347, 1.459] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Expert rules `rules` | 0.795 | [0.771, 0.820] | 2.151x | [1.985, 2.310] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| Default stack (as shipped) `fixed-default` | 0.771 | [0.729, 0.819] | 1.496x | [1.344, 1.644] | 10 | 368 | 0.00 | 0.00 | 0 | 52 | 52 |
| Explore each stack, then exploit `explore-first` | 0.442 | [0.423, 0.462] | 3.326x | [3.164, 3.514] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| UCB1 exploration `ucb` | 0.442 | [0.423, 0.462] | 3.326x | [3.166, 3.515] | 10 | 368 | 0.00 | 0.00 | 0 | 0 | 0 |
| S1, no SSC (qwen3-4B) `none@qwen3:4b` | 0.336 | [0.267, 0.399] | 8.114x | [6.978, 9.484] | 10 | 368 | 1.24 | 1.57 | 47 | 228 | 0 |
| S1, no SSC (llama3.1-8B) `none@llama3.1:8b` | 0.336 | [0.267, 0.399] | 8.114x | [6.978, 9.484] | 10 | 368 | 1.12 | 1.40 | 42 | 228 | 0 |

paired on 10 shared schedules, `v10@qwen3:4b` minus `none@qwen3:4b`: score +0.638 [+0.578, +0.704]; mean latency 1.05 s vs 1.27 s (1x faster)

paired on 10 shared schedules, `v10@qwen3:4b` minus `rulesh`: score -0.017 [-0.023, -0.010]; mean latency 1.05 s vs 0.00 s (0x faster)

## Noise sensitivity (slowdown vs best, geomean; ground truth from one grid repeat)

| node, app | arm | median of 3 | repeat 0 | repeat 1 | repeat 2 |
|---|---|---|---|---|---|
| 05g, app3 | `v10@qwen3:4b` | 1.096x | 1.092x | 1.100x | 1.107x |
| 05g, app3 | `v10@llama3.1:8b` | 1.085x | 1.078x | 1.084x | 1.108x |
| 05g, app3 | `none@qwen3:4b+think` | 2.480x | 2.092x | 2.559x | 2.834x |
| 05g, app3 | `none@qwen3:4b` | 5.158x | 5.664x | 3.970x | 5.682x |
| 05g, app3 | `rulesh` | 1.088x | 1.095x | 1.101x | 1.092x |
| 05g, app3 | `guards` | 1.089x | 1.099x | 1.106x | 1.067x |
| 05g, mix | `rulesh` | 1.565x | 1.635x | 1.561x | 1.418x |
| 05g, mix | `guards` | 1.528x | 1.597x | 1.531x | 1.384x |
| 05g, wf | `none@qwen3:4b+think` | 2.027x | 2.133x | 2.036x | 1.964x |
| 05g, wf | `none@qwen3:4b` | 4.725x | 5.099x | 4.003x | 4.974x |
| 05g, wf | `rulesh` | 1.092x | 1.085x | 1.103x | 1.090x |
| 05g, wf | `guards` | 1.070x | 1.091x | 1.081x | 1.060x |
| 05gp, wf | `none@qwen3:4b` | 8.091x | 7.834x | 8.485x | 7.877x |
| 05gp, wf | `rulesh` | 1.359x | 1.268x | 1.312x | 1.355x |
| 05gp, wf | `guards` | 1.294x | 1.262x | 1.283x | 1.292x |
| 1g, app2 | `v10@qwen3:4b` | 1.030x | 1.031x | 1.416x | 1.000x |
| 1g, app2 | `v10@llama3.1:8b` | 1.030x | 1.031x | 1.416x | 1.000x |
| 1g, app2 | `none@qwen3:4b+think` | 1.356x | 2.891x | 1.910x | 1.037x |
| 1g, app2 | `none@qwen3:4b` | 4.819x | 6.698x | 4.480x | 4.786x |
| 1g, app2 | `rulesh` | 1.621x | 1.788x | 1.137x | 1.609x |
| 1g, app2 | `guards` | 1.528x | 1.633x | 1.070x | 1.522x |
| 1g, app3 | `v10@qwen3:4b` | 1.006x | 1.006x | 1.199x | 1.003x |
| 1g, app3 | `v10@llama3.1:8b` | 1.004x | 1.003x | 1.196x | 1.003x |
| 1g, app3 | `none@qwen3:4b+think` | 2.325x | 2.483x | 2.160x | 1.944x |
| 1g, app3 | `none@qwen3:4b` | 3.620x | 4.227x | 2.895x | 4.326x |
| 1g, app3 | `rulesh` | 1.006x | 1.005x | 1.186x | 1.018x |
| 1g, app3 | `guards` | 1.003x | 1.003x | 1.181x | 1.015x |
| 1g, gs | `v10@qwen3:4b` | 1.380x | 1.298x | 1.393x | 1.364x |
| 1g, gs | `v10@llama3.1:8b` | 1.198x | 1.061x | 1.229x | 1.165x |
| 1g, gs | `none@qwen3:4b+think` | 1.192x | 3.078x | 1.243x | 1.194x |
| 1g, gs | `none@qwen3:4b` | 5.551x | 4.759x | 7.397x | 5.278x |
| 1g, gs | `rulesh` | 1.082x | 1.007x | 1.108x | 1.085x |
| 1g, gs | `guards` | 1.044x | 1.002x | 1.095x | 1.041x |
| 1g, mix | `rulesh` | 1.305x | 1.332x | 1.363x | 1.330x |
| 1g, mix | `guards` | 1.266x | 1.292x | 1.332x | 1.288x |
| 1g, wf | `none@qwen3:4b+think` | 2.469x | 2.605x | 2.377x | 2.133x |
| 1g, wf | `none@qwen3:4b` | 4.370x | 4.462x | 3.562x | 5.267x |
| 1g, wf | `rulesh` | 1.036x | 1.048x | 1.212x | 1.043x |
| 1g, wf | `guards` | 1.029x | 1.067x | 1.199x | 1.037x |
| 4g, app2 | `v10@qwen3:4b` | 1.714x | 1.285x | 1.754x | 1.726x |
| 4g, app2 | `v10@llama3.1:8b` | 1.528x | 1.149x | 1.624x | 1.530x |
| 4g, app2 | `none@qwen3:4b` | 5.403x | 11.669x | 5.154x | 5.360x |
| 4g, app2 | `rulesh` | 1.565x | 1.149x | 1.644x | 1.571x |
| 4g, app2 | `guards` | 1.360x | 1.000x | 1.428x | 1.365x |
| 4g, gs | `v10@qwen3:4b` | 1.267x | 1.512x | 1.299x | 1.172x |
| 4g, gs | `v10@llama3.1:8b` | 1.103x | 1.263x | 1.135x | 1.025x |
| 4g, gs | `none@qwen3:4b` | 8.114x | 6.695x | 11.404x | 6.641x |
| 4g, gs | `rulesh` | 1.042x | 1.171x | 1.042x | 1.079x |
| 4g, gs | `guards` | 1.102x | 1.358x | 1.101x | 1.134x |

## Live: 1g_app3

| arm | total (s) | 95% CI | I/O | recompose | decision stall | schedules | lost puts | search misses |
|---|---|---|---|---|---|---|---|---|
| Oracle (knows the future) | 90 | [67, 113] | 90 | 0.4 | 0.0 | 2 | 0 | 0 |
| Best fixed stack (hindsight) | 109 | [63, 151] | 109 | 0.0 | 0.0 | 3 | 0 | 0 |
| Expert rules | 110 | [76, 143] | 109 | 0.8 | 0.0 | 2 | 0 | 0 |
| S1, no SSC (qwen3-4B) | 198 | [140, 256] | 150 | 4.2 | 43.5 | 2 | 0 | 0 |
| S2, no SSC (qwen3-4B think) | 1598 | [1598, 1598] | 141 | 0.1 | 1456.8 | 1 | 0 | 0 |
| S2, no SSC, async | 140 | [140, 140] | 140 | 0.2 | 0.0 | 1 | 0 | 0 |
| S1 + SSC (llama3.1-8B) | 145 | [107, 183] | 103 | 2.6 | 39.2 | 2 | 0 | 0 |
| S1 + SSC v10 (qwen3-4B) | 137 | [105, 170] | 95 | 2.7 | 39.9 | 2 | 0 | 0 |
| S1 + SSC v10, async | 109 | [89, 130] | 106 | 3.2 | 0.0 | 2 | 0 | 0 |

## Live: 1g_wf

| arm | total (s) | 95% CI | I/O | recompose | decision stall | schedules | lost puts | search misses |
|---|---|---|---|---|---|---|---|---|
| Oracle (knows the future) | 38 | [38, 38] | 38 | 0.3 | 0.0 | 1 | 0 | 0 |
| Default stack, as shipped | 15 | [15, 15] | 15 | 0.0 | 0.0 | 1 | 0 | 10 |
| Best fixed stack (hindsight) | 24 | [24, 24] | 24 | 0.0 | 0.0 | 1 | 0 | 0 |
| Expert rules | 61 | [61, 61] | 60 | 0.9 | 0.0 | 1 | 0 | 0 |
| S1, no SSC (qwen3-4B) | 211 | [211, 211] | 129 | 1.9 | 80.1 | 1 | 0 | 0 |
| S2, no SSC (qwen3-4B think) | 2249 | [2249, 2249] | 44 | 0.1 | 2205.3 | 1 | 0 | 0 |
| S2, no SSC, async | 49 | [49, 49] | 49 | 0.5 | 0.0 | 1 | 0 | 0 |
