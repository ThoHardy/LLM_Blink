"""Native-reasoning QC for Qwen3 runs with --think off (issue #21 Step 3, lab machine).

With think=false, Ollama's hybrid Qwen3 template makes the model emit an EMPTY native block
"<think>\\n\\n</think>\\n\\n" before our scaffold when the assistant turn is prefilled; that is harmless
(the read-outs anchor on <Thinking> / <Final_Answers> first). What must not happen is real native reasoning:
a NON-EMPTY <think> block. Counts, over every base draw and resample, the draws with non-empty native
reasoning and the draws whose scaffold opener is missing (<Thinking> for cot, <Final_Answers> for direct).
--strict: exit 1 if any draw has non-empty native reasoning or a missing opener (smoke test).
"""
import gzip, json, re, sys

path, strict = sys.argv[1], "--strict" in sys.argv
NATIVE = re.compile(r"<think>(.*?)(</think>|$)", re.S)
op = gzip.open if path.endswith(".gz") else open
n = native = noopen = 0
with op(path, "rt") as f:
    for d in map(json.loads, f):
        for s in [d["base"], *d["samples"]]:
            n += 1
            m = NATIVE.search(s)
            nat = bool(m and m.group(1).strip())
            body = NATIVE.sub("", s, count=1).lstrip() if m else s.lstrip()
            opener = "<Thinking>" if d["regime"] == "cot" else "<Final_Answers>"
            miss = not body.startswith(opener)
            native += nat; noopen += miss
            if strict:
                print(d["regime"], d["t1_load"], "NATIVE" if nat else "", "NO-OPENER" if miss else "", repr(s[:70]))
print(f"native-think QC {path}: {n} draws, {native} with non-empty <think>, {noopen} without the scaffold opener")
sys.exit(1 if strict and (native or noopen) else 0)
