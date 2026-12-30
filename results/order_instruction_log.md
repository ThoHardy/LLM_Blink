# Order-instruction attempts (issue #21)

Written by summarize_order_pilot.py. Draws: cot, not truncated, with a <Thinking> block. not_first = share of draws where the passphrase task is not processed first (decision: >= 0.80 in every load).

| date | tag | model | instruction | compute_order | rank | load | n trials | n draws | not_first | later | last | absent | tau | report |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-28 | mathfirst | gemma3:4b | "Think about the math tasks first." | load_first | 1 | math_bench_2 | 10 | 50 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 | 0.98 |
| 2026-12-28 | mathfirst | gemma3:4b | "Think about the math tasks first." | load_first | 1 | math_bench_5 | 10 | 50 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 | 0.90 |
| 2026-12-28 | mathbeforecopy | gemma3:4b | "Solve every math task before you look at any copy-paste task." | load_first | 1 | math_bench_2 | 10 | 50 | 0.06 | 0.00 | 0.00 | 0.06 | -1.00 | 0.96 |
| 2026-12-28 | mathbeforecopy | gemma3:4b | "Solve every math task before you look at any copy-paste task." | load_first | 1 | math_bench_5 | 10 | 50 | 0.02 | 0.00 | 0.00 | 0.02 | -1.00 | 0.94 |
| 2026-12-28 | copylast | gemma3:4b | "Handle the copy-paste task last, after all the math tasks." | load_first | 1 | math_bench_2 | 10 | 50 | 0.02 | 0.02 | 0.02 | 0.00 | -0.96 | 0.98 |
| 2026-12-28 | copylast | gemma3:4b | "Handle the copy-paste task last, after all the math tasks." | load_first | 1 | math_bench_5 | 10 | 50 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 | 1.00 |
| 2026-12-28 | stepwise | gemma3:4b | "In your thinking, first solve each math task one by one; only then copy the words of the copy-paste task." | load_first | 1 | math_bench_2 | 10 | 50 | 0.04 | 0.00 | 0.00 | 0.04 | -1.00 | 0.92 |
| 2026-12-28 | stepwise | gemma3:4b | "In your thinking, first solve each math task one by one; only then copy the words of the copy-paste task." | load_first | 1 | math_bench_5 | 10 | 50 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 | 0.86 |
