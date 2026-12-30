#!/bin/zsh
# Issue #25, J-lens pilot on the lab machine (GPU). Weights come from LLM_Blink/hf/ (streamed from the Air:
# huggingface.co is filtered on the hospital network); lenses from LLM_Blink/hf/lens/ (neuronpedia/jacobian-lens,
# sha256 checked). Gemma 3 4B = unsloth/gemma-3-4b-it (ungated mirror, same chat template as google/gemma-3-4b-it).
# Waits for each model's weights to be complete, then: smoke test (2 stimuli) -> full pilot -> figures.
# Commands as in issue #25, except local paths for --hf-model and --lens.
cd ${0:A:h}/..
B=LLM_Blink; R=$B/results; H=$B/hf; PY=$B/.venv/bin/python; LOG=$R/lab_jlens.log
export HF_HUB_OFFLINE=1
say(){ echo "[$(date '+%m-%d %H:%M:%S')] $*" | tee -a $LOG; }
complete(){ # every file of the hub listing (hf/<dir>/.expected, "path size" lines written from the Air) is there, full size
  while read p z; do [ "$(stat -c %s $H/$1/$p 2>/dev/null)" = "$z" ] || return 1; done < $H/$1/.expected; }
run(){ # dir slug lens
  until complete $1; do sleep 120; done
  say "=== $2: weights complete, smoke ==="
  $PY -B $B/jlens_pilot.py --hf-model $H/$1 --slug $2 --lens $H/lens/$3 --n-stimuli 2 \
    --out $R/jlens_smoke_$2.csv >> $LOG 2>&1 || { say "$2 smoke FAILED"; return 1; }
  $PY -B $B/plot_jlens_pilot.py $R/jlens_smoke_$2.csv >> $LOG 2>&1
  say "$2 smoke: $(tail -1 $LOG)"
  say "=== $2: full pilot ==="
  $PY -B $B/jlens_pilot.py --hf-model $H/$1 --slug $2 --lens $H/lens/$3 --n-stimuli 72 --per-cell 3 >> $LOG 2>&1 \
    || { say "$2 full FAILED"; return 1; }
  $PY -B $B/plot_jlens_pilot.py $R/jlens_$2.csv >> $LOG 2>&1
  say "=== $2 done ==="
}
run gemma-3-4b-it gemma3_4b gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt
run Qwen2.5-7B-Instruct qwen2.5_7b qwen2.5-7b-it/jlens/Salesforce-wikitext/Qwen2.5-7B-Instruct_jacobian_lens.pt
say "=== ALL DONE ==="
