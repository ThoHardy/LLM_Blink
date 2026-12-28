#!/bin/zsh
# Order / target-kind conditions (2026-10-21) for ONE model, Campaign-A protocol.
# Writes one CSV per condition: results/cond_<condition>_<slug>.csv (NOT scale_*,
# so make_scale_figures.py keeps reading the baseline campaign only).
#
# Usage:  run_conditions_model.sh <ollama-model> <out-slug> [condition ...]
#   e.g.  run_conditions_model.sh qwen2.5:3b qwen2.5_3b
#         run_conditions_model.sh qwen2.5:3b qwen2.5_3b rank1 digits
# Conditions: base cue rank1 rank1_loadfirst loadfirst digits trivmath   (N_MAIN seeds)
#             rank1_exPF rank1_loadfirst_exPF                             (N_CTRL seeds)
#   base = the Campaign-A main task (needed when the model has no scale_*.csv yet)
#             rank1_order  (N_MAIN seeds; needs ORDER_TEXT and ORDER_TAG, see below)
# Env: N_MAIN (100), N_CTRL (30), THINK=off for thinking-capable models (Qwen3).
#      ORDER_TEXT = free-text order sentence that passed pilot_order_instruction.sh,
#      ORDER_TAG = its tag; rank1_order writes results/cond_rank1_order_<tag>_<slug>.csv.
#             cue_text     (N_MAIN seeds; needs CUE_TEXT and CUE_TAG)
#      CUE_TEXT = free-text attentional cue kept after pilot_attention_cue.sh,
#      CUE_TAG = its tag; cue_text writes results/cond_cue_text_<tag>_<slug>.csv.
#
# Resumable: probe_pilot skips completed cells, so re-running continues.
set -e
MODEL="$1"; SLUG="$2"; shift 2 || true
if [[ -z "$MODEL" || -z "$SLUG" ]]; then echo "usage: $0 <model> <slug> [condition ...]"; exit 2; fi
CONDS=("$@")
(( ${#CONDS} )) || CONDS=(base cue rank1 rank1_loadfirst loadfirst digits trivmath rank1_exPF rank1_loadfirst_exPF)
N_MAIN=${N_MAIN:-100}
N_CTRL=${N_CTRL:-30}
THINK=${THINK:-default}
cd /Users/ulysse/__projects__
PY=/Users/ulysse/__projects__/LLM_Blink/.venv/bin/python3
export PATH="/opt/homebrew/bin:$PATH"
R=LLM_Blink/results
LOADS="trivial math_bench_2 math_bench_4 math_bench_5"

for C in $CONDS; do
  case $C in
    base)                 FLAGS=(); N=$N_MAIN ;;
    cue)                  FLAGS=(--attention-cue); N=$N_MAIN ;;
    loadfirst)            FLAGS=(--compute-order load_first); N=$N_MAIN ;;
    rank1)                FLAGS=(--passphrase-rank 1); N=$N_MAIN ;;
    rank1_loadfirst)      FLAGS=(--passphrase-rank 1 --compute-order load_first); N=$N_MAIN ;;
    digits)               FLAGS=(--target-kind digits); N=$N_MAIN ;;
    trivmath)             FLAGS=(--target-kind trivial_math); N=$N_MAIN ;;
    rank1_exPF)           FLAGS=(--passphrase-rank 1 --example-order passphrase_first); N=$N_CTRL ;;
    rank1_loadfirst_exPF) FLAGS=(--passphrase-rank 1 --compute-order load_first --example-order passphrase_first); N=$N_CTRL ;;
    rank1_order)
      if [[ -z "$ORDER_TEXT" || -z "$ORDER_TAG" ]]; then echo "rank1_order needs ORDER_TEXT and ORDER_TAG"; exit 2; fi
      FLAGS=(--passphrase-rank 1 --compute-order load_first --order-instruction "$ORDER_TEXT"); N=$N_MAIN ;;
    cue_text)
      if [[ -z "$CUE_TEXT" || -z "$CUE_TAG" ]]; then echo "cue_text needs CUE_TEXT and CUE_TAG"; exit 2; fi
      FLAGS=(--cue-instruction "$CUE_TEXT"); N=$N_MAIN ;;
    *) echo "unknown condition $C"; exit 2 ;;
  esac
  CN=$C; [[ $C == rank1_order ]] && CN="rank1_order_${ORDER_TAG}"
  [[ $C == cue_text ]] && CN="cue_text_${CUE_TAG}"
  OUT="$R/cond_${CN}_${SLUG}.csv"
  echo "===== $C: $MODEL -> $OUT  START $(date) ====="
  $PY -B LLM_Blink/probe_pilot.py --model "$MODEL" \
    --loads ${=LOADS} --regimes cot direct \
    --n-tasks 5 --n-seeds $N \
    --resample-full 20 --report-forks 0 --access on \
    --base-temp 1.0 --budget none --max-new-tokens 8192 \
    --n-workers 16 --keep-logs --think $THINK ${FLAGS[@]} \
    --out "$OUT" >> "$R/conditions_${CN}_${SLUG}.log" 2>&1
  J="${OUT%.csv}.samples.jsonl"   # append, never replace (re-runs keep the archive)
  if [ -s "$J" ]; then gzip -c "$J" >> "$J.gz" && rm "$J"; else rm -f "$J"; fi
  echo "===== $C: $MODEL  DONE $(date) ====="
done
