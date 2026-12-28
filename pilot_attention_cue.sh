#!/bin/zsh
# Attentional-cue pilot (issue #21): try ONE free-text cue on the main task,
# compare it with the no-cue campaign on the same seeds, and append the attempt
# to results/cue_instruction_log.md.
#
# Usage:  pilot_attention_cue.sh <ollama-model> <out-slug> <tag> "<sentence>"
#   e.g.  pilot_attention_cue.sh gemma3:4b gemma3_4b nomiss "Do not leave out any task."
#
# The sentence closes the rules, where --attention-cue puts its fixed sentence.
# Defaults: passphrase last, loads math_bench_2 math_bench_5, cot + direct,
# 30 seeds, 5 full resamples. Env: RANK, LOADS, N_SEEDS, K, THINK,
# BASELINE (default results/scale_<slug>.csv).
# Writes results/pilot_cue_<tag>_<slug>.csv (+ .samples.jsonl.gz, _excerpts.md).
# Use a NEW tag for every new sentence. Resumable: re-running continues.
set -e
MODEL="$1"; SLUG="$2"; TAG="$3"; TEXT="$4"
if [[ -z "$MODEL" || -z "$SLUG" || -z "$TAG" || -z "$TEXT" ]]; then
  echo "usage: $0 <model> <slug> <tag> \"<sentence>\""; exit 2; fi
RANK=${RANK:-last}
LOADS=${LOADS:-"math_bench_2 math_bench_5"}
N_SEEDS=${N_SEEDS:-30}
K=${K:-5}
THINK=${THINK:-default}
cd /Users/ulysse/__projects__
PY=/Users/ulysse/__projects__/LLM_Blink/.venv/bin/python3
export PATH="/opt/homebrew/bin:$PATH"
R=LLM_Blink/results
BASELINE=${BASELINE:-$R/scale_${SLUG}.csv}
OUT="$R/pilot_cue_${TAG}_${SLUG}.csv"
echo "===== $TAG: \"$TEXT\" on $MODEL -> $OUT  START $(date) ====="
$PY -B LLM_Blink/probe_pilot.py --model "$MODEL" \
  --loads ${=LOADS} --regimes cot direct \
  --n-tasks 5 --n-seeds $N_SEEDS \
  --resample-full $K --report-forks 0 --access on \
  --base-temp 1.0 --budget none --max-new-tokens 8192 \
  --n-workers 16 --keep-logs --think $THINK \
  --passphrase-rank $RANK --cue-instruction "$TEXT" \
  --out "$OUT" >> "$R/pilot_cue_${TAG}_${SLUG}.log" 2>&1
J="${OUT%.csv}.samples.jsonl"
if [ -s "$J" ]; then gzip -c "$J" >> "$J.gz" && rm "$J"; else rm -f "$J"; fi
$PY -B LLM_Blink/summarize_cue_pilot.py "$OUT" --tag "$TAG" --baseline "$BASELINE"
echo "===== $TAG  DONE $(date) ====="
