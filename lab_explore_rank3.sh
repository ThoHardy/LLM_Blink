#!/bin/zsh
# Autonomous exploration (Claude, 2026-12-30), follow-up of issue #25: is the J-lens "Lastly" signal before
# "I found N tasks" about the skipped passphrase, or about the end of the stream not being reached?
# 1. Generate qwen2.5:7b CoT transcripts with the passphrase 3rd of 5 tasks (Campaign A protocol otherwise:
#    loads math_bench_2/4/5, T = 1, max 8192 tokens), 24 seeds per load, K = 8 full resamples, on a second
#    Ollama 0.40.12 server (:11436) so that Step 3 (:11435) keeps running.
# 2. Stop that server, then re-read them through the J-lens (lab_jlens_rank.py, 72 stimuli, 3 draws/cell).
# Outputs are named explore_rank3_* (not scale_*, so the campaign figures never pick them up).
cd ${0:A:h}/..
B=LLM_Blink; R=$B/results; H=$B/hf; LOG=$R/lab_explore_rank3.log; O=$HOME/__projects__/ollama-0.40.12/bin/ollama
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
retry(){ for t in {1..10}; do "$@" && return 0; say "crashed (try $t), resuming in 30s"; sleep 30; done; return 1; }
export OLLAMA_HOST=127.0.0.1:11436
( cd $HOME/__projects__/ollama-0.40.12 && OLLAMA_MODELS=$HOME/__projects__/ollama-models OLLAMA_NUM_PARALLEL=8 \
  OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=16384 \
  setsid nohup ./bin/ollama serve >> $HOME/__projects__/ollama-models/serve_11436.log 2>&1 < /dev/null & )
sleep 8
$O pull qwen2.5:7b >/dev/null 2>&1 && say "pulled qwen2.5:7b: $($O list | grep '^qwen2.5:7b ')"
OUT=$R/explore_rank3_qwen2.5_7b_lab.csv
say "=== generate ==="
retry $B/.venv/bin/python3 -B $B/probe_pilot.py --model qwen2.5:7b \
  --loads math_bench_2 math_bench_4 math_bench_5 --regimes cot --n-tasks 5 --n-seeds 24 \
  --resample-full 8 --report-forks 0 --access on --base-temp 1.0 --budget none --max-new-tokens 8192 \
  --n-workers 16 --keep-logs --passphrase-rank 3 --out $OUT >> $R/explore_rank3_qwen2.5_7b_lab.log 2>&1
J="${OUT%.csv}.samples.jsonl"; [ -s "$J" ] && gzip -c "$J" >> "$J.gz" && rm "$J"
pid=$(ss -ltnp 2>/dev/null | grep ':11436 ' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); [ -n "$pid" ] && kill $pid
say "=== generated; J-lens ==="
export HF_HUB_OFFLINE=1
$B/.venv/bin/python -B $B/lab_jlens_rank.py --samples $J.gz --passphrase-rank 3 \
  --hf-model $H/Qwen2.5-7B-Instruct --slug explore_rank3_qwen2.5_7b \
  --lens $H/lens/qwen2.5-7b-it/jlens/Salesforce-wikitext/Qwen2.5-7B-Instruct_jacobian_lens.pt \
  --loads math_bench_2 math_bench_4 math_bench_5 --n-stimuli 72 --per-cell 3 >> $LOG 2>&1 || { say "J-lens FAILED"; exit 1; }
$B/.venv/bin/python -B $B/plot_jlens_pilot.py $R/jlens_explore_rank3_qwen2.5_7b.csv >> $LOG 2>&1
say "=== ALL DONE ==="
