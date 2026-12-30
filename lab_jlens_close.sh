#!/bin/zsh
# Issue #25 follow-up (Thomas, 2026-12-30): re-run both J-lens pilots with cot_close / fa_close, same arguments
# as lab_jlens.sh, into new files. Step 3 (job 47, Ollama :11435) holds ~30 GB of GPU, so it is paused and
# its model unloaded for the ~20 min of re-reading, then resumed (it picks up where it was).
cd ${0:A:h}/..
B=LLM_Blink; R=$B/results; H=$B/hf; PY=$B/.venv/bin/python; LOG=$R/lab_jlens_close.log
export HF_HUB_OFFLINE=1
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
pueue pause 47 >/dev/null 2>&1; sleep 20
OLLAMA_HOST=127.0.0.1:11435 $HOME/__projects__/ollama-0.40.12/bin/ollama stop qwen3:30b-a3b-q4_K_M >/dev/null 2>&1; sleep 5
say "step 3 paused, GPU $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
$PY -B $B/jlens_pilot.py --hf-model $H/gemma-3-4b-it --slug gemma3_4b --lens $H/lens/gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt \
  --n-stimuli 72 --per-cell 3 --out $R/jlens_close_gemma3_4b.csv >> $LOG 2>&1 && say "gemma3_4b done" || say "gemma3_4b FAILED"
$PY -B $B/jlens_pilot.py --hf-model $H/Qwen2.5-7B-Instruct --slug qwen2.5_7b --lens $H/lens/qwen2.5-7b-it/jlens/Salesforce-wikitext/Qwen2.5-7B-Instruct_jacobian_lens.pt \
  --n-stimuli 72 --per-cell 3 --out $R/jlens_close_qwen2.5_7b.csv >> $LOG 2>&1 && say "qwen2.5_7b done" || say "qwen2.5_7b FAILED"
pueue start 47 >/dev/null 2>&1; say "step 3 resumed"
$PY -B $B/jlens_close_compare.py $R/jlens_close_gemma3_4b.csv 13 19 > $R/jlens_close_compare_gemma3_4b.txt 2>&1
$PY -B $B/jlens_close_compare.py $R/jlens_close_qwen2.5_7b.csv 10 16 > $R/jlens_close_compare_qwen2.5_7b.txt 2>&1
for f in gemma3_4b qwen2.5_7b; do $PY -B $B/plot_jlens_pilot.py $R/jlens_close_$f.csv >> $LOG 2>&1; done
say "=== ALL DONE ==="
