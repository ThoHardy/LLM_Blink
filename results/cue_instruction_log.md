# Attentional-cue attempts (issue #21)

Written by summarize_cue_pilot.py. Relative blink = (direct - cot) / direct; change = cue minus no-cue baseline on the same seeds, 95 % bootstrap CI and paired permutation p. base = baseline value.

| date | tag | model | cue | words | load | n seeds | direct | cot | rel. blink (base) | change | 95 % CI | p | access (base) | load accuracy (base) | verdict |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-28 | nomiss | gemma3:4b | "Do not leave out any task." | 6 | math_bench_2 | 30 | 1.000 | 0.733 | 0.267 (0.280) | -0.013 | [-0.087, +0.067] | 0.8608 | 0.80 (0.74) | 0.80 (0.88) |  |
| 2026-12-28 | nomiss | gemma3:4b | "Do not leave out any task." | 6 | math_bench_5 | 30 | 0.993 | 0.698 | 0.297 (0.264) | +0.033 | [-0.038, +0.111] | 0.4224 | 0.61 (0.56) | 0.49 (0.49) |  |
| 2026-12-28 | nomiss | gemma3:4b | "Do not leave out any task." | 6 | MATH | 30 | 0.997 | 0.716 | 0.282 (0.272) | +0.010 | [-0.038, +0.060] | 0.7404 | 0.71 (0.65) | 0.65 (0.68) | NOT CLEAR |
| 2026-12-28 | equal | gemma3:4b | "Every task matters equally, however simple it looks." | 8 | math_bench_2 | 30 | 1.000 | 0.713 | 0.287 (0.280) | +0.007 | [-0.080, +0.093] | 1.0000 | 0.79 (0.74) | 0.78 (0.88) |  |
| 2026-12-28 | equal | gemma3:4b | "Every task matters equally, however simple it looks." | 8 | math_bench_5 | 30 | 0.967 | 0.705 | 0.271 (0.264) | +0.007 | [-0.083, +0.087] | 0.9367 | 0.63 (0.56) | 0.47 (0.49) |  |
| 2026-12-28 | equal | gemma3:4b | "Every task matters equally, however simple it looks." | 8 | MATH | 30 | 0.983 | 0.709 | 0.279 (0.272) | +0.007 | [-0.052, +0.064] | 0.8679 | 0.71 (0.65) | 0.62 (0.68) | NOT CLEAR |
| 2026-12-28 | check | gemma3:4b | "Before you finish, check that every task in the stream has an answer." | 13 | math_bench_2 | 30 | 1.000 | 0.707 | 0.293 (0.280) | +0.013 | [-0.053, +0.080] | 0.8502 | 0.77 (0.74) | 0.81 (0.88) |  |
| 2026-12-28 | check | gemma3:4b | "Before you finish, check that every task in the stream has an answer." | 13 | math_bench_5 | 30 | 0.967 | 0.660 | 0.317 (0.264) | +0.053 | [-0.047, +0.150] | 0.3715 | 0.51 (0.56) | 0.51 (0.49) |  |
| 2026-12-28 | check | gemma3:4b | "Before you finish, check that every task in the stream has an answer." | 13 | MATH | 30 | 0.983 | 0.683 | 0.305 (0.272) | +0.033 | [-0.028, +0.095] | 0.3534 | 0.64 (0.65) | 0.66 (0.68) | NOT CLEAR |
