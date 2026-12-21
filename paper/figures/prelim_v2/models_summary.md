# Model figures, grid a4gp_v2, seeds 101-103 (PRELIMINARY)

default: 1.70x

| model | setting | slowdown | n | median s | p90 s |
|---|---|---|---|---|---|
| gemma-4-31B | SSC, think off | 1.56 | 111 | 0.4 | 0.5 |
| gemma-4-31B | SSC, think on | 1.56 | 111 | 10.5 | 12.0 |
| gemma-4-31B | no SSC, think off | 4.01 | 111 | 0.6 | 0.7 |
| gemma-4-31B | no SSC, think on | 5.10 | 111 | 21.9 | 31.2 |
| nemotron-3-super (120B) | SSC, think off | 1.31 | 111 | 0.8 | 0.9 |
| nemotron-3-super (120B) | SSC, think on | 1.98 | 111 | 12.9 | 23.7 |
| nemotron-3-super (120B) | no SSC, think off | 2.27 | 111 | 1.0 | 1.1 |
| nemotron-3-super (120B) | no SSC, think on | 2.81 | 111 | 6.9 | 9.5 |
| nemotron-3-ultra (~500B) | no SSC, think off | 2.27 | 111 | 3.4 | 4.8 |
| nemotron-3-ultra (~500B) | no SSC, think on | 2.51 | 111 | 9.9 | 21.0 |
| gemma-31B | GPU | 1.56 | 111 | 0.4 | 0.5 |
| gemma-31B | CPU | 1.55 | 111 | 3.6 | 14.1 |
| nemotron-super | GPU | 1.31 | 111 | 0.8 | 0.9 |
| nemotron-super | CPU | 1.21 | 111 | 2.4 | 15.0 |
| gemma-26B-A4B | CPU | 1.58 | 111 | 1.1 | 4.0 |
| gemma-31B, think on | GPU | 1.56 | 111 | 10.5 | 12.0 |
| nemotron-super, think on | GPU | 1.98 | 111 | 12.9 | 23.7 |
