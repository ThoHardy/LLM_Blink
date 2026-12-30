#!/bin/zsh
# Issue #21, order-instruction pilot, own wordings (Thomas: "Feel free to try your own wordings too").
# Chosen by Claude on 2026-12-30 after Thomas's 4 sentences all FAILED on gemma3:4b (the passphrase,
# placed first in the stream, was handled first in 94-100 % of draws whatever the sentence). The excerpts
# show the model walking the packets in stream order, so these wordings attack that walk directly
# (two passes, explicit skipping, reordering before solving) instead of only stating a priority.
# Same pilot settings as Thomas's (pilot_order_instruction.sh defaults). Stops at the first PASS.
# Runs on its own Ollama 0.40.12 server on 127.0.0.1:11436 so that Step 3 (port 11435) is not disturbed.
cd ${0:A:h}/..
B=LLM_Blink; R=$B/results; S=gemma3_4b_lab; M=gemma3:4b; LOG=$R/lab_order_explore.log
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
retry(){ for t in {1..10}; do "$@" && return 0; say "crashed (try $t): $*, resuming in 30s"; sleep 30; done; return 1; }
export OLLAMA_HOST=127.0.0.1:11436
( cd $HOME/__projects__/ollama-0.40.12 && OLLAMA_MODELS=$HOME/__projects__/ollama-models OLLAMA_NUM_PARALLEL=8 \
  OLLAMA_MAX_LOADED_MODELS=1 OLLAMA_KEEP_ALIVE=30m OLLAMA_FLASH_ATTENTION=1 OLLAMA_CONTEXT_LENGTH=16384 \
  setsid nohup ./bin/ollama serve >> $HOME/__projects__/ollama-models/serve_11436.log 2>&1 < /dev/null & )
sleep 8
PASSED=""
for pair in \
  "twopass|Go through the stream twice: in the first pass solve only the math tasks; in the second pass handle the copy-paste task." \
  "skipcopy|While you think, skip every copy-paste packet until all math tasks are solved, then come back to it." \
  "reorder|Before solving anything, reorder the tasks so that the copy-paste task comes last, then work through them in that order." \
  "nomention|Do not mention the copy-paste task in your thinking until every math task has been solved."
do
  TAG=${pair%%|*}; TEXT=${pair#*|}
  retry $B/pilot_order_instruction.sh $M $S $TAG "$TEXT" > $R/pilot_order_${TAG}_${S}.summary.txt 2>&1
  say "order $TAG: $(grep -o -m1 'PASS\|FAIL' $R/pilot_order_${TAG}_${S}.summary.txt)"
  if grep -q -- "-> PASS" $R/pilot_order_${TAG}_${S}.summary.txt; then PASSED=$TAG; break; fi
done
say "own wordings: first pass = ${PASSED:-none}"
pid=$(ss -ltnp 2>/dev/null | grep ':11436 ' | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2); [ -n "$pid" ] && kill $pid
say "=== ALL DONE ==="
