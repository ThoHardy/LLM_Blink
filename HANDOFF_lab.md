# Handoff: issues #21 and #25 run on the lab machine (Dec 2026)

## RESUME HERE (autonomous night 2026-12-30, Ulysse back ~09:00 CET)

**State at 08:05 CET.**
- Done: #21 order pilot (0/8 pass), #21 cue pilot (3/3 NOT CLEAR), drift check, #25 J-lens on gemma3_4b and qwen2.5_7b, qwen3_4b Campaign A. All posted on the issues.
- Running: Step 3 qwen3_30b-a3b (job 47; 67/400 stimuli at 07:54, blink 0.00 so far), then qwen3_32b.
- Page: `docs/lab_night.html`. Re-run `docs/export_lab_night.py` on the lab and copy `lab_night_data.js` back to refresh it.
- Open questions for Ulysse/Thomas: see the night report.


**Why the lab machine.** mpro (M4 Max, where every Ollama campaign ran, Ollama 0.40.12 on Metal) is unreachable:
its Tailscale node key expired (2026-12-28) and nobody can reach it physically before January. Ulysse asked to run
everything on the lab machine `connect02@crhsj108399` (RTX 6000 Ada, 48 GB).

**Setup on the lab (all under `~/__projects__/`, nothing installed system-wide):**
- `LLM_Blink/`: a tar copy (no git, no credentials) of the local branch `lab-run` = `upstream/main` + PR #23
  (free-text cue) + PR #24 (J-lens) + PR #26 (portable runners: `OLLAMA_HOST`, paths from the checkout).
  venv `LLM_Blink/.venv` (Python 3.11, torch 2.14+cu126, transformers 5.27, openai, scipy). 108/108 tests pass.
- `ollama-0.40.12/`: user-space Ollama 0.40.12 (same version as mpro), served on `127.0.0.1:11435`
  (models in `ollama-models/`, `OLLAMA_CONTEXT_LENGTH=16384`, `NUM_PARALLEL=8`, flash attention). The system Ollama
  (0.21.1, port 11434, other users' models) is untouched.
- The hospital network (Cisco Umbrella) intercepts `huggingface.co`; registry.ollama.ai, GitHub and PyPI work.
  On Ulysse's request (2026-12-29) the HF files are streamed from the Air over ssh into `LLM_Blink/hf/`
  (script: `stream_hf.sh` in the session scratchpad; sha256 checked against the hub). Gemma 3 4B comes from the
  ungated mirror `unsloth/gemma-3-4b-it` (same `chat_template.json` as `google/gemma-3-4b-it`; Google's repo is gated
  and no HF token may be stored on the lab).

**Machine drift.** gemma3:4b pulled on the lab has manifest `68ceab7e`, mpro's had `a2af6cc3` (the registry tag
changed since). Drift check (`lab_drift_check.py`, 20 seeds x 4 loads x 2 regimes vs `scale_gemma3_4b.csv`):
`results/drift_check_gemma3_4b_lab.txt`. Differences lab - mpro are within +-0.06 with mixed signs (2 of 20 tests
p < 0.05), the same size as mpro's own re-run drift in Step 1. All lab outputs carry the slug suffix `_lab`; the cue
pilot is compared with a no-cue baseline re-run on the lab (`pilot_cue_nocue_gemma3_4b_lab.csv`), not with mpro.

**Jobs (lab queue, `pueue`/MCP `jobs`):**
- 44 done: drift check + Thomas's 4 order sentences (all FAIL) + no-cue baseline + Thomas's 3 cues (all NOT CLEAR).
- 45 killed (by Claude, 01:55 CET): its smoke test showed native reasoning despite THINK=off. Cause: on the Ollama
  registry `qwen3:4b` and `qwen3:30b-a3b` now point to the **thinking-2507** models (always reason, template has no
  think switch, 262k context). The original hybrid checkpoints are `qwen3:4b-q4_K_M` and `qwen3:30b-a3b-q4_K_M`
  (template with the switch, like `qwen3:32b` = `qwen3:32b-q4_K_M`). Bad smoke kept as `smoke_qwen3_4b_thinking2507.*`.
- 47 running: Step 3 with the hybrid tags, `lab_issue21_step3.sh` (4b -> 30b-a3b -> 32b, THINK=off, Campaign A;
  server restarted with NUM_PARALLEL=4 for the 32b so its KV cache fits). Smoke passed: with think=false the model
  emits an empty `<think>\n\n</think>` before our `<Thinking>` / `<Final_Answers>` (read-outs anchor on our tags
  first, so harmless). `lab_native_think_qc.py` counts non-empty native blocks on every draw after each model.
  Log `results/lab_issue21_step3.log`.
- 46 done: Claude's 4 extra order wordings (`lab_order_explore.sh`, second server on :11436): twopass, skipcopy,
  reorder, nomention all FAIL (0/8 overall). twopass moves the passphrase out of first place in 40 % of draws on
  math_bench_2 but 28 % of draws never handle it (report 0.74).
- 48 queued/waiting: J-lens (#25), `lab_jlens.sh`: waits until `hf/<model>/.expected` sizes are all reached, then smoke
  (2 stimuli) -> full pilot (72 stimuli, 3 draws/cell) -> figures, gemma3_4b then qwen2.5_7b. Transfer runs over a
  Tailscale relay at ~1.5 MB/s: Gemma complete ~03:40 CET, Qwen ~06:30 CET.

**Page:** `docs/lab_night.html` (+ `lab_night_data.js`, regenerated on the lab by `docs/export_lab_night.py`, then
copied back). Open with `open -a Firefox docs/lab_night.html`.

**Posted** on #21 (2026-12-30 02:40 CET): drift, order 0/8, cue 3/3 NOT CLEAR, Qwen3 tag warning.

**Next steps:** J-lens runs + figures; pages; Step 3 results as they land.

### Night log
- 01:45 CET: job 44 found done; drift check OK; Step 3 (45) and own wordings (46) submitted; weight transfer resumed.
- 01:56 CET: Step 3 resubmitted as job 47 with hybrid tags; smoke check passed (12/12 draws clean).
- 02:05 CET: page v1 (tabs 1-4 filled, tab 5 pending) committed; qwen3_4b at ~30 s/stimulus (800 cells, ~6.5 h); own wording `twopass` FAIL, `skipcopy` running; J-lens job 48 waiting for weights.
- 02:40 CET: page fixed after a cold-reader review; own wordings all FAIL; comment posted on #21; qwen3_4b at 29/400.
- 03:55 CET: J-lens gemma3_4b done (smoke + full, 72 stimuli/599 draws); answers in page tab 5; comment posted on #25 (logit values corrected in an edit to layers 13-19 as on the page). qwen2.5_7b waiting for weights (~07:00). qwen3_4b ~60/800 cells.
- 06:45 CET: J-lens qwen2.5_7b done; comment posted on #25 (Q1: "Lastly" before the count line ~20x stronger when the
  passphrase was skipped, paired p < 0.001; confounded with "end of stream not reached" since the passphrase is last).
  qwen3_4b Campaign A done (relative blink 0.174, 0 non-empty <think> over 16,800 draws); qwen3_30b-a3b started.
- 06:50 CET: **autonomous exploration** (Claude's choice, job 49, `lab_explore_rank3.sh` + `lab_jlens_rank.py`):
  qwen2.5:7b transcripts with the passphrase 3rd of 5 (24 seeds x math_bench_2/4/5, K = 8, second Ollama server
  :11436), then J-lens re-read. Chosen over (a) re-reading Gemma rank1 transcripts (passphrase handled first in
  ~99 % of draws, so almost no skipped cases) and (b) more draws of the same design (would not remove the confound).
- 07:50 CET: exploration done. The rank-3 generation finished (72 stimuli, 0 % truncation). The J-lens first failed
  with a GPU OOM (Step 3's qwen3:30b-a3b holds 30 GB), so Claude paused job 47 (`pueue pause 47`), unloaded its
  model (`ollama stop`), ran the J-lens (~8 min), then resumed it (`pueue start 47`, which picked up where it was).
  Result: **inconclusive**. With the passphrase in the middle, Qwen2.5-7B almost never skips it (access 0.96,
  report 0.95, vs 0.78 / 0.79 when it is last), so only 6 stimuli have a skipped passphrase before the count line.
  The confound stays open.
- 08:05 CET: second cold-reader review of tabs 4-5 applied (tab 4 headline now data-driven; tab 5 vocabulary omise/perdue, sign conventions, logit-lens effect sizes, replication notes vs Thomas).
