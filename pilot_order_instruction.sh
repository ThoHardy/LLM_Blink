#!/bin/zsh
# Order-instruction pilot (issue #21): try ONE free-text order sentence, then
# summarise it and append the attempt to results/order_instruction_log.md.
#
# Usage:  pilot_order_instruction.sh <ollama-model> <out-slug> <tag> "<sentence>" [compute_order]
#   e.g.  pilot_order_instruction.sh gemma3:4b gemma3_4b mathfirst "Think about the math tasks first."
#
# The sentence replaces the fixed --compute-order sentence in the rules, at the
# same place. compute_order (default load_first) sets the worked example's order
# and the order_tau reference: keep load_first for "math before copy" sentences.
# Defaults follow the issue: passphrase rank 1, loads math_bench_2 math_bench_5,
# cot only, 10 seeds, 5 full resamples. Env: RANK, LOADS, N_SEEDS, K, THINK.
# Writes results/pilot_order_<tag>_<slug>.csv (+ .samples.jsonl.gz, _excerpts.md).
# Use a NEW tag for every new sentence (the summary separates sentences anyway).
set -e
MODEL="$1"; SLUG="$2"; TAG="$3"; TEXT="$4"; ORDER="${5:-load_first}"
if [[ -z "$MODEL" || -z "$SLUG" || -z "$TAG" || -z "$TEXT" ]]; then
  echo "usage: $0 <model> <slug> <tag> \"<sentence>\" [compute_order]"; exit 2; fi
RANK=${RANK:-1}
LOADS=${LOADS:-"math_bench_2 math_bench_5"}
N_SEEDS=${N_SEEDS:-10}
K=${K:-5}
THINK=${THINK:-default}
REPO=${0:A:h}                      # this checkout (was hard-coded to mpro)
cd ${REPO:h}
PY=${PY:-$REPO/.venv/bin/python3}
export PATH="/opt/homebrew/bin:$PATH"
R=LLM_Blink/results
OUT="$R/pilot_order_${TAG}_${SLUG}.csv"
echo "===== $TAG: \"$TEXT\" ($ORDER) on $MODEL -> $OUT  START $(date) ====="
$PY -B LLM_Blink/probe_pilot.py --model "$MODEL" \
  --loads ${=LOADS} --regimes cot \
  --n-tasks 5 --n-seeds $N_SEEDS \
  --resample-full $K --report-forks 0 --access on \
  --base-temp 1.0 --budget none --max-new-tokens 8192 \
  --n-workers 16 --keep-logs --think $THINK \
  --passphrase-rank $RANK --compute-order "$ORDER" --order-instruction "$TEXT" \
  --out "$OUT" >> "$R/pilot_order_${TAG}_${SLUG}.log" 2>&1
J="${OUT%.csv}.samples.jsonl"
if [ -s "$J" ]; then gzip -c "$J" >> "$J.gz" && rm "$J"; else rm -f "$J"; fi
$PY -B LLM_Blink/summarize_order_pilot.py "$OUT" --tag "$TAG"
echo "===== $TAG  DONE $(date) ====="
