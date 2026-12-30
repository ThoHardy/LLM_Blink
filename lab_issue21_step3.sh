#!/bin/zsh
# Issue #21 Step 3 on the lab machine: MoE vs dense, Qwen3 hybrid checkpoints, THINK=off,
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
for m in qwen3:4b qwen3:30b-a3b qwen3:32b; do
  { echo "===== $m"; $O list | grep "^$m "; $O show $m; $O show --template $m | grep -c -i think | sed 's/^/template lines mentioning think: /'; } >> $R/qwen3_ollama_show.txt 2>&1
done

serve 8
say "=== smoke qwen3:4b ==="
$B/.venv/bin/python3 -B $B/probe_pilot.py --model qwen3:4b --think off \
  --loads trivial math_bench_4 --regimes cot direct --n-tasks 5 --n-seeds 1 \
  --resample-full 2 --report-forks 0 --access on --base-temp 1.0 --budget none \
  --max-new-tokens 8192 --keep-logs --out $R/smoke_qwen3_4b.csv >> $R/smoke_qwen3_4b.log 2>&1 || { say "smoke failed"; exit 1; }
J=$R/smoke_qwen3_4b.samples.jsonl
$B/.venv/bin/python3 - $J <<'EOF' >> $LOG 2>&1 || { say "smoke check FAILED: native reasoning leaks, stopping"; exit 1; }
import json, sys
bad = 0
for d in map(json.loads, open(sys.argv[1])):
    for s in [d["base"], *d["samples"]]:
        t = s.lstrip()
        ok = ("<think>" not in t) and t.startswith("<Thinking>" if d["regime"] == "cot" else "<Final_Answers>")
        bad += not ok
        print(d["regime"], d["t1_load"], "ok" if ok else "BAD", repr(t[:80]))
sys.exit(bad > 0)
EOF
gzip -f $J
say "smoke check passed (CoT starts with <Thinking>, Direct with <Final_Answers>, no <think>)"

for pair in "qwen3:4b qwen3_4b 8" "qwen3:30b-a3b qwen3_30b-a3b 8" "qwen3:32b qwen3_32b 4"; do
  set -- ${=pair}
  [ "$3" != 8 ] && serve $3
  say "=== $1 -> $2 start ==="
  retry env THINK=off $B/run_family_model.sh $1 $2 || { say "$2 failed"; exit 1; }
  say "=== $2 done ==="
done
serve 8
say "=== ALL DONE ==="
