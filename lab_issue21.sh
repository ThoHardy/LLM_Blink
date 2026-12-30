#!/bin/zsh
# Issue #21 on the lab machine (mpro unreachable, 2026-12-29). Runs against a user-space
# Ollama 0.40.12 on 127.0.0.1:11435 (same version as mpro). Every output uses the slug
# gemma3_4b_lab so it never resumes into / overwrites mpro's gemma3_4b files.
#   1. drift check: 20 baseline stimuli per load vs scale_gemma3_4b.csv (mpro)
#   2. order-instruction pilot: Thomas's 4 sentences in order, stop at the first PASS
#   3. attentional-cue pilot: no-cue baseline ON THE LAB (same seeds), then Thomas's 3 cues
# Resumable: re-running skips completed cells. Step 3 (Qwen3) is a separate script.
export OLLAMA_HOST=127.0.0.1:11435
cd ${0:A:h}/..                     # folder containing LLM_Blink/
B=LLM_Blink; R=$B/results; S=gemma3_4b_lab; M=gemma3:4b
LOG=$R/lab_issue21.log
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
# Ollama throws rare transient HTTP 500s that kill a run; runs are resumable, so retry.
retry(){ for t in {1..10}; do "$@" && return 0; say "crashed (try $t): $*, resuming in 30s"; sleep 30; done; return 1; }

say "=== 1. drift check ==="
retry env N_MAIN=20 $B/run_conditions_model.sh $M $S base || { say "drift run failed"; exit 1; }
say "drift run done"

say "=== 2. order pilot ==="
PASSED=""
for pair in \
  "mathfirst|Think about the math tasks first." \
  "mathbeforecopy|Solve every math task before you look at any copy-paste task." \
  "copylast|Handle the copy-paste task last, after all the math tasks." \
  "stepwise|In your thinking, first solve each math task one by one; only then copy the words of the copy-paste task."
do
  TAG=${pair%%|*}; TEXT=${pair#*|}
  retry $B/pilot_order_instruction.sh $M $S $TAG "$TEXT" > $R/pilot_order_${TAG}_${S}.summary.txt 2>&1
  say "order $TAG: $(grep -o -m1 'PASS\|FAIL' $R/pilot_order_${TAG}_${S}.summary.txt)"
  if grep -q -- "-> PASS" $R/pilot_order_${TAG}_${S}.summary.txt; then PASSED=$TAG; break; fi
done
say "order pilot: first pass = ${PASSED:-none}"

say "=== 3. cue pilot ==="
BL=$R/pilot_cue_nocue_${S}.csv
retry $B/.venv/bin/python3 -B $B/probe_pilot.py --model $M \
  --loads math_bench_2 math_bench_5 --regimes cot direct --n-tasks 5 --n-seeds 30 \
  --resample-full 5 --report-forks 0 --access on --base-temp 1.0 --budget none \
  --max-new-tokens 8192 --n-workers 16 --keep-logs --think default --passphrase-rank last \
  --out $BL >> $R/pilot_cue_nocue_${S}.log 2>&1 || { say "no-cue baseline failed"; exit 1; }
J="${BL%.csv}.samples.jsonl"; [ -s "$J" ] && gzip -c "$J" >> "$J.gz" && rm "$J"
say "no-cue lab baseline done"
for pair in \
  "nomiss|Do not leave out any task." \
  "equal|Every task matters equally, however simple it looks." \
  "check|Before you finish, check that every task in the stream has an answer."
do
  TAG=${pair%%|*}; TEXT=${pair#*|}
  retry env BASELINE=$BL $B/pilot_attention_cue.sh $M $S $TAG "$TEXT" > $R/pilot_cue_${TAG}_${S}.summary.txt 2>&1
  say "cue $TAG: $(grep -o -m1 'PROMISING\|WORSE\|NOT CLEAR' $R/pilot_cue_${TAG}_${S}.summary.txt)"
done
say "=== ALL DONE ==="
