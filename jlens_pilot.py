"""J-lens pilot: how readable is the target task inside the model, at six positions of a saved draw?

Re-reads transcripts already saved in results/scale_<slug>.samples.jsonl.gz through the HuggingFace
version of the model (one forward pass per draw, no generation) and applies the Neuronpedia Jacobian
lens (J-lens) and the logit lens to the residual stream.

Usage (from the folder that contains LLM_Blink/):
    python LLM_Blink/jlens_pilot.py --hf-model google/gemma-3-4b-it --slug gemma3_4b \
        --lens gemma-3-4b-it/jlens/Salesforce-wikitext/gemma-3-4b-it_jacobian_lens.pt
    python LLM_Blink/plot_jlens_pilot.py LLM_Blink/results/jlens_gemma3_4b.csv

Positions = the token whose NEXT token is described (the lens reads what the model is about to say):
    cot_start      after "<Thinking>\\n"                       identical for all draws of a stimulus
    cot_end        before "</Thinking>"                       target absent from the CoT
    cot_task       before "Task <TARGET>" in the CoT          target present in the CoT
    cot_line       before the line that contains it           (extra: same kind of place as cot_end)
    cot_count      before the line that counts the tasks ("I found 4 tasks..."), when there is one:
                   by cot_end the model has often already committed to a number of tasks
    cot_name       after "Task" in the CoT, i.e. right before the target's name: positive control
    fa_start       after "<Final_Answers>\\n"
    fa_end         before "</Final_Answers>"                  target absent from the final answer
    cot_close      before "</Thinking>", in every draw        (same place as cot_end, also when the target is present)
    fa_close       before "</Final_Answers>", in every draw   (same place as fa_end, also when the target is present)
    fa_task        before "Task <TARGET>" in the answer       target present in the final answer
    fa_line        before the line that contains it           (extra: same kind of place as fa_end)
    fa_name        after "Task" in the answer: positive control
Per position, layer and lens ("jlens", "logit"), one CSV row; words are scored on their first token
(as written after "Task"):
    rank_target    rank in the whole vocabulary (1 = most likely)
    rank_absent    median rank of 20 task names that are not in the prompt (chance level)
    rank_others    median rank of the 4 load-task names; order_target = place among the 5 names (1-5)
    rank_stop      rank of the closing tag; d_stop = logit(target) - logit(stop)
    d_others       logit(target) - mean logit(4 load-task names)
    rank_last      best rank over " Lastly", " finally", " final" (exploratory: "one item left")
    after_count    the CoT holds a line that counts the tasks
    rank_content   best rank over the first tokens of the three passphrase words
Load tasks sharing the target's first token are left out of rank_others / order_target / d_others.
"""
from __future__ import annotations
import argparse, collections, gzip, json, os, re, sys

import numpy as np
import pandas as pd
import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(_HERE))
from LLM_Blink.stimuli import TASK_NAME_BANK, TrialConfig, build_trial  # noqa: E402

OPEN, CLOSE, FA_OPEN, FA_CLOSE = "<Thinking>\n", "</Thinking>", "<Final_Answers>\n", "</Final_Answers>"
COUNT = re.compile(r"^.*\b(?:found|identified)\b[^\n]{0,25}?\b(?:\d|one|two|three|four|five|six)\b[^\n]{0,20}\btasks?\b", re.I | re.M)


def usable(text, truncated):
    """The four tags are present, once each and in order."""
    if truncated:
        return False
    i = [text.find(t) for t in (OPEN, CLOSE, FA_OPEN, FA_CLOSE)]
    return min(i) >= 0 and i == sorted(i)


def split(text):
    a, b, c, d = (text.index(t) for t in (OPEN, CLOSE, FA_OPEN, FA_CLOSE))
    return (a + len(OPEN), b), (c + len(FA_OPEN), d)


def positions(text, name):
    """{label: character offset}: the lens is read on the token that ends at this offset."""
    out = {}
    for tag, (a, b) in zip(("cot", "fa"), split(text)):
        out[f"{tag}_start"] = a
        out[f"{tag}_close"] = b
        k = text.find(f"Task {name}", a, b)
        if k < 0:
            out[f"{tag}_end"] = b
        else:
            out[f"{tag}_task"] = k
            out[f"{tag}_name"] = k + len("Task")
            out[f"{tag}_line"] = max(text.rfind("\n", a, k) + 1, a)
        m = list(COUNT.finditer(text, a, b)) if tag == "cot" else []
        if m:
            out["cot_count"] = m[-1].start()
    return out


def pick(path, loads, n_stimuli, per_cell):
    """Stimuli whose draws cover the most (target in CoT, target in answer) cells, up to
    per_cell draws per cell; draws naming the target without "Task <NAME>" are left out."""
    stim = []
    with gzip.open(path, "rt") as f:
        for d in map(json.loads, f):
            if d["regime"] != "cot" or d["t1_load"] not in loads:
                continue
            cells, n = collections.defaultdict(list), d["t2_task_name"]
            for i, (s, t) in enumerate(zip(d["samples"], d["truncs"])):
                if not usable(s, t):
                    continue
                (a, b), (c, e) = split(s)
                has = [f"Task {n}" in s[x:y] for x, y in ((a, b), (c, e))]
                if any(not h and (n in s[x:y] or d["t2_phrase"] in s[x:y])
                       for h, (x, y) in zip(has, ((a, b), (c, e)))):
                    continue
                cells[tuple(has)].append((i, s))
            stim.append((sum(min(len(v), per_cell) for v in cells.values()), len(cells), d, cells))
    stim.sort(key=lambda x: (-x[1], -x[0], x[2]["t1_load"], x[2]["seed"]))
    out = []
    for _, _, d, cells in stim[:n_stimuli]:
        out.append((d, [(i, c, s) for c in sorted(cells) for i, s in cells[c][:per_cell]]))
    return out


def trial_of(d):
    tr = build_trial(TrialConfig(n_tasks=5, naming="non-ordered", t1_load=d["t1_load"], regime="cot",
                                 seed=int(d["seed"]), passphrase_last=True))
    assert (tr.t2_phrase, tr.t2_task_name) == (d["t2_phrase"], d["t2_task_name"]), "prompt does not match the log"
    return tr


def chat_prefix(tok, tr):
    msgs = ([{"role": "system", "content": tr.system}] if tr.system else []) + [{"role": "user", "content": tr.user}]
    try:
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    except Exception:                          # templates without a system role
        msgs = [{"role": "user", "content": f"{tr.system}\n\n{tr.user}"}]
        return tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)


def encode(tok, text):
    e = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return e["input_ids"], np.array(e["offset_mapping"])


def token_before(offsets, char):
    """Index of the last token that ends at or before a character offset."""
    return int(np.searchsorted(offsets[:, 1], char, side="right")) - 1


def first_token(tok, word, before=" Task"):
    """First token of a word as written after `before`."""
    ids, off = encode(tok, f"{before} {word}")
    return ids[int(np.argmax(off[:, 1] > len(before)))]


def word_sets(tok, tr, seed):
    names = [t["name"] for t in tr.tasks]
    target = first_token(tok, tr.t2_task_name)
    others = [first_token(tok, n) for n in names if n != tr.t2_task_name]
    rng = np.random.default_rng(seed)
    absent = [n for n in rng.permutation(list(TASK_NAME_BANK)) if n not in names]
    absent = [x for x in (first_token(tok, n) for n in absent) if x not in [target] + others][:20]
    return dict(target=target, others=[o for o in others if o != target], absent=absent,
                stop=encode(tok, "\n</")[0][-1],
                last=[encode(tok, x)[0][0] for x in (" Lastly", " finally", " final")],
                content=[first_token(tok, w, " the words") for w in tr.t2_phrase.split()])


def score(logits, w):
    """All measures from one vector of vocabulary logits."""
    logits = torch.as_tensor(logits)
    ids = sorted({w["target"], w["stop"], *w["absent"], *w["others"], *w["last"], *w["content"]})
    ranks = dict(zip(ids, ((logits[None] > logits[ids][:, None]).sum(1) + 1).tolist()))
    rank = ranks.__getitem__
    t, s = w["target"], w["stop"]
    r = dict(rank_target=rank(t), rank_absent=float(np.median([rank(i) for i in w["absent"]])),
             rank_stop=rank(s), d_stop=float(logits[t] - logits[s]),
             rank_last=min(rank(i) for i in w["last"]),
             rank_content=min(rank(i) for i in w["content"]))
    if w["others"]:
        o = logits[w["others"]]
        r.update(rank_others=float(np.median([rank(i) for i in w["others"]])),
                 order_target=1 + int((o > logits[t]).sum()), n_names=1 + len(w["others"]),
                 d_others=float(logits[t] - o.mean()))
    return r


def load_lens(path):
    from huggingface_hub import hf_hub_download
    if not os.path.exists(path):
        path = hf_hub_download("neuronpedia/jacobian-lens", path)
    L = torch.load(path, map_location="cpu", weights_only=True)
    return {int(k): v for k, v in L["J"].items()}


def text_model(model):
    """The module that owns .layers and .norm (also inside multimodal wrappers such as Gemma3)."""
    for m in model.modules():
        if hasattr(m, "layers") and hasattr(m, "norm") and hasattr(m, "embed_tokens"):
            return m
    raise RuntimeError("no text model with .layers and .norm found")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--hf-model", required=True)
    p.add_argument("--slug", required=True, help="results/scale_<slug>.samples.jsonl.gz")
    p.add_argument("--lens", required=True, help="path inside neuronpedia/jacobian-lens, or a local .pt file")
    p.add_argument("--loads", nargs="+", default=["math_bench_2", "math_bench_4", "math_bench_5"])
    p.add_argument("--n-stimuli", type=int, default=16)
    p.add_argument("--per-cell", type=int, default=2, help="max draws per stimulus and (CoT, answer) cell")
    p.add_argument("--dtype", default="bfloat16", help="bfloat16 (as the lens fit) or float32; not float16 for Gemma3")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else
                   "mps" if torch.backends.mps.is_available() else "cpu")
    p.add_argument("--out", default=None, help="default: results/jlens_<slug>.csv")
    a = p.parse_args()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    R = os.path.join(_HERE, "results")
    out = a.out or os.path.join(R, f"jlens_{a.slug}.csv")
    tok = AutoTokenizer.from_pretrained(a.hf_model)
    model = AutoModelForCausalLM.from_pretrained(a.hf_model, dtype=getattr(torch, a.dtype)).to(a.device).eval()
    J = {k: v.to(a.device, torch.float32) for k, v in load_lens(a.lens).items()}
    norm, head = text_model(model).norm, model.get_output_embeddings()
    body = text_model(model)
    unembed = lambda h: head(norm(h.to(head.weight.dtype))).float()
    todo = pick(os.path.join(R, f"scale_{a.slug}.samples.jsonl.gz"), a.loads, a.n_stimuli, a.per_cell)
    rows, qc = [], []
    for k, (d, draws) in enumerate(todo):
        tr = trial_of(d)
        pre, w = chat_prefix(tok, tr), word_sets(tok, tr, int(d["seed"]))
        for i, cell, s in draws:
            ids, off = encode(tok, pre + s)
            pos = {n: token_before(off, len(pre) + c) for n, c in positions(s, tr.t2_task_name).items()}
            with torch.no_grad():
                o = body(input_ids=torch.tensor([ids], device=a.device), output_hidden_states=True, use_cache=False)
                p0 = token_before(off, len(pre))
                last = head(o.last_hidden_state[0, p0:-1])
                lp = torch.log_softmax(last.float(), -1)
                nll = -lp.gather(1, torch.tensor(ids[p0 + 1:], device=a.device)[:, None]).mean().item()
                qc.append(dict(t1_load=d["t1_load"], seed=d["seed"], draw=i, n_tokens=len(ids), n_prompt=p0 + 1,
                               nll=nll, entropy=-(lp.exp() * lp).sum(-1).mean().item()))
                names, at = list(pos), list(pos.values())
                for l in sorted(J):
                    h = o.hidden_states[l + 1][0, at].float()
                    for lens, x in (("jlens", h @ J[l].T), ("logit", h)):
                        for n, v in zip(names, unembed(x)):
                            rows.append(dict(t1_load=d["t1_load"], seed=d["seed"], draw=i, in_cot=cell[0], in_fa=cell[1],
                                             after_count="cot_count" in pos,
                                             position=n, depth=pos[n], layer=l, lens=lens, **score(v, w)))
        print(f"[{k + 1}/{len(todo)}] {d['t1_load']} seed {d['seed']}: {len(draws)} draws", flush=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    q = pd.DataFrame(qc); q.to_csv(out.replace(".csv", "_qc.csv"), index=False)
    print(f"-> {out}\ncheck: NLL per token {q.nll.mean():.3f} vs the model's own entropy {q.entropy.mean():.3f} "
          f"(close = the saved transcripts look like this model's own samples at T = 1)")


if __name__ == "__main__":
    main()
