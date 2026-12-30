#!/bin/zsh
# Issue #21 Step 3 on the lab machine: MoE vs dense, Qwen3 hybrid checkpoints, THINK=off,
# Tags: on the registry `qwen3:4b` and `qwen3:30b-a3b` now point to the thinking-2507 models (always reason,
# no think switch; found 2026-12-30). The original hybrid checkpoints are the explicit q4_K_M tags below
# (template with the think switch, same as qwen3:32b = qwen3:32b-q4_K_M).
# Campaign A main task (run_family_model.sh). User-space Ollama 0.40.12 on 127.0.0.1:11435.
# The server is restarted per model: qwen3:32b runs with OLLAMA_NUM_PARALLEL=4 so that its
# f16 KV cache (8 x 16k tokens ~ 34 GB) plus weights (~20 GB) do not spill out of the 48 GB GPU
# (parallelism changes speed only, not the sampled distribution).
# Resumable: re-running skips completed cells.
export OLLAMA_HOST=127.0.0.1:11435
cd ${0:A:h}/..                     # folder containing LLM_Blink/
B=LLM_Blink; R=$B/results; LOG=$R/lab_issue21_step3.log
O=$HOME/__projects__/ollama-0.40.12/bin/ollama
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
retry(){ for t in {1..10}; do "$@" && return 0; say "crashed (try $t): $*, resuming in 30s"; sleep 30; done; return 1; }
serve(){ # $1 = OLLAMA_NUM_PARALLEL
  pid=$(ss -ltnp 2>/dev/null | grep ':11435 ' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2)
  [ -n "$pid" ] && kill $pid && sleep 5
  ( cd $HOME/__projects__/ollama-0.40.12 && OLLAMA_MODELS=$HOME/__projects__/ollama-models OLLAMA_NUM_PARALLEL=$1 \
    OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=16384 \
    setsid nohup ./bin/ollama serve >> $HOME/__projects__/ollama-models/serve.log 2>&1 < /dev/null & )
  sleep 8; say "ollama serve restarted, NUM_PARALLEL=$1"
}

: > $R/qwen3_ollama_show.txt
for m in qwen3:4b-q4_K_M qwen3:30b-a3b-q4_K_M qwen3:32b; do
  { echo "===== $m"; $O list | grep "^$m "; $O show $m; $O show --template $m | grep -c -i think | sed 's/^/template lines mentioning think: /'; } >> $R/qwen3_ollama_show.txt 2>&1
done

serve 8
say "=== smoke qwen3:4b ==="
$B/.venv/bin/python3 -B $B/probe_pilot.py --model qwen3:4b-q4_K_M --think off \
  --loads trivial math_bench_4 --regimes cot direct --n-tasks 5 --n-seeds 1 \
  --resample-full 2 --report-forks 0 --access on --base-temp 1.0 --budget none \
  --max-new-tokens 8192 --keep-logs --out $R/smoke_qwen3_4b.csv >> $R/smoke_qwen3_4b.log 2>&1 || { say "smoke failed"; exit 1; }
J=$R/smoke_qwen3_4b.samples.jsonl
$B/.venv/bin/python3 -B $B/lab_native_think_qc.py $J --strict >> $LOG 2>&1 || { say "smoke check FAILED: native reasoning leaks, stopping"; exit 1; }
gzip -f $J
say "smoke check passed (no non-empty <think>; CoT opens with <Thinking>, Direct with <Final_Answers>)"

for pair in "qwen3:4b-q4_K_M qwen3_4b 8" "qwen3:30b-a3b-q4_K_M qwen3_30b-a3b 8" "qwen3:32b qwen3_32b 4"; do
  set -- ${=pair}
  [ "$3" != 8 ] && serve $3
  say "=== $1 -> $2 start ==="
  retry env THINK=off $B/run_family_model.sh $1 $2 || { say "$2 failed"; exit 1; }
  $B/.venv/bin/python3 -B $B/lab_native_think_qc.py $R/scale_$2.samples.jsonl.gz >> $LOG 2>&1
  say "=== $2 done ==="
done
serve 8
say "=== ALL DONE ==="
