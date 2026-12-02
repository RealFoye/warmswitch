| policy | switch TTFT p50 (ms) | switch TTFT mean (ms) | switch TTFT max (ms) | same-model TTFT mean (ms) | warm-up tokens | of which used | total prefill tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 287 | 410 | 4751 | 154 | 0 | 0 | 24878 |
| all | 89 | 117 | 486 | 165 | 23454 | 16751 | 31581 |
| predict | 99 | 192 | 3841 | 130 | 17358 | 14599 | 27636 |

Switch steps pooled over seeds [0, 1, 2] (24 steps per trace); token counts are means per trace; CPU, 4 threads.
