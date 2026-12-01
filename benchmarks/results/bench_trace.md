| policy | switch TTFT p50 (ms) | switch TTFT mean (ms) | switch TTFT max (ms) | same-model TTFT mean (ms) | warm-up tokens | of which used | total prefill tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| cold | 398 | 586 | 7152 | 211 | 0 | 0 | 25744 |
| all | 177 | 196 | 493 | 201 | 23454 | 16751 | 32447 |
| predict | 182 | 315 | 6919 | 200 | 17358 | 14599 | 28502 |

Switch steps pooled over seeds [0, 1, 2] (24 steps per trace); token counts are means per trace; CPU, 4 threads.
