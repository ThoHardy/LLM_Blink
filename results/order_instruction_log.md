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
| 2026-12-29 | twopass | gemma3:4b | "Go through the stream twice: in the first pass solve only the math tasks; in the second pass handle the copy-paste task." | load_first | 1 | math_bench_2 | 10 | 50 | 0.40 | 0.12 | 0.12 | 0.28 | -0.67 | 0.74 |
| 2026-12-29 | twopass | gemma3:4b | "Go through the stream twice: in the first pass solve only the math tasks; in the second pass handle the copy-paste task." | load_first | 1 | math_bench_5 | 10 | 50 | 0.28 | 0.12 | 0.10 | 0.16 | -0.73 | 0.90 |
| 2026-12-29 | skipcopy | gemma3:4b | "While you think, skip every copy-paste packet until all math tasks are solved, then come back to it." | load_first | 1 | math_bench_2 | 10 | 50 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 | 0.98 |
| 2026-12-29 | skipcopy | gemma3:4b | "While you think, skip every copy-paste packet until all math tasks are solved, then come back to it." | load_first | 1 | math_bench_5 | 10 | 50 | 0.12 | 0.00 | 0.00 | 0.12 | -1.00 | 0.98 |
| 2026-12-29 | reorder | gemma3:4b | "Before solving anything, reorder the tasks so that the copy-paste task comes last, then work through them in that order." | load_first | 1 | math_bench_2 | 10 | 50 | 0.02 | 0.02 | 0.02 | 0.00 | -0.96 | 1.00 |
| 2026-12-29 | reorder | gemma3:4b | "Before solving anything, reorder the tasks so that the copy-paste task comes last, then work through them in that order." | load_first | 1 | math_bench_5 | 10 | 49 | 0.00 | 0.00 | 0.00 | 0.00 | -1.00 | 0.96 |
| 2026-12-29 | nomention | gemma3:4b | "Do not mention the copy-paste task in your thinking until every math task has been solved." | load_first | 1 | math_bench_2 | 10 | 50 | 0.02 | 0.00 | 0.00 | 0.02 | -1.00 | 0.90 |
| 2026-12-29 | nomention | gemma3:4b | "Do not mention the copy-paste task in your thinking until every math task has been solved." | load_first | 1 | math_bench_5 | 10 | 50 | 0.02 | 0.00 | 0.00 | 0.02 | -1.00 | 0.90 |
