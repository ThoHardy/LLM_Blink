"""Model loading + the two core scorers.

Two backends are supported, selected automatically from the model name or via
the ``backend`` argument to :func:`load_model`.

**HuggingFace backend** (default for Colab / GPU)
    Pass any HuggingFace Hub model ID (contains a ``/``), e.g.
    ``"Qwen/Qwen2.5-3B-Instruct"``.  Uses ``transformers`` + ``torch``.
    Supports *exact* teacher-forced log-prob scoring.

**Ollama backend** (for local machines)
    Pass any Ollama model tag (no ``/``), e.g. ``"llama3.2:3b"`` or
    ``"qwen2.5:3b"``.  Requires a running ``ollama serve`` and
    ``pip install openai``.  Log-prob scoring uses the OpenAI-compatible
    endpoint with ``logprobs=True`` (Ollama >= 0.3).

Public API (unchanged from the original single-backend version):

    model, tok = load_model(name)
    text        = report_generate(model, tok, system, user)
    result      = sequence_logprob(model, tok, system, user_prefix, target, ...)

For the Ollama backend ``tok`` is ``None``; callers never need to inspect it.
"""
from __future__ import annotations

import json
import math
import os
import warnings
import urllib.request
import urllib.error
from typing import Optional

# NOTE: torch / transformers are imported lazily inside the HuggingFace code
# paths only.  The Ollama backend must work without them installed (see README).

# -- defaults ------------------------------------------------------------------
DEFAULT_HF_MODEL     = "Qwen/Qwen2.5-3B-Instruct"
# Generation budget for the report pass. 256 was too small: in the cot regime
# the model often re-enumerates all 15 packets inside <Thinking> (~400+ tokens)
# and got cut off before reaching the T2 slot (45% of cot trials in the first
# 0.5B pilot). 1024 leaves ample headroom; a stop string caps the actual cost.
DEFAULT_MAX_NEW_TOKENS = 1024
DEFAULT_OLLAMA_MODEL = "llama3.2:3b"
# OLLAMA_HOST (as for the ollama CLI) points at another server, e.g. 127.0.0.1:11435
OLLAMA_HOST          = os.environ.get("OLLAMA_HOST", "localhost:11434").removeprefix("http://")
OLLAMA_BASE_URL      = f"http://{OLLAMA_HOST}/v1"


# ==============================================================================
# Ollama backend
# ==============================================================================

class OllamaBackend:
    """Wrapper around Ollama's OpenAI-compatible endpoint.

    Parameters
    ----------
    model_name : str
        Ollama model tag, e.g. "llama3.2:3b" or "qwen2.5:3b".
    base_url : str
        Base URL of the Ollama server (default http://localhost:11434/v1).
    """

    def __init__(self, model_name: str, base_url: str = OLLAMA_BASE_URL,
                 approx_logprobs: bool = False) -> None:
        try:
            from openai import OpenAI  # type: ignore
        except ImportError as exc:
            raise ImportError(
                "The 'openai' package is required for the Ollama backend.\n"
                "Install it with:  pip install openai"
            ) from exc
        self.model_name = model_name
        self.approx_logprobs = approx_logprobs
        # Native reasoning switch for thinking-capable models (Qwen3, ...):
        # None = server default (Qwen3 thinks!), False = sent as "think": false.
        self.think: Optional[bool] = None
        self._client = OpenAI(base_url=base_url, api_key="ollama")
        # Native Ollama root (strip the OpenAI-compat "/v1" suffix). The native
        # /api/chat endpoint is what continue_generate uses: unlike the
        # OpenAI-compat path it returns eval_count (generated-token count, ->
        # cot_tokens_used) and done_reason ("length" => budget hit) directly.
        root = base_url.rstrip("/")
        self._native_url = root[:-3].rstrip("/") if root.endswith("/v1") else root

    def _native_chat(self, messages: list, num_predict: int,
                     temperature: float, stop: Optional[list] = None,
                     seed: Optional[int] = None) -> dict:
        """POST the native /api/chat endpoint (non-streaming) and return the
        decoded JSON. Kept dependency-free (urllib) so the Ollama backend needs
        no extra packages beyond ``openai``.

        ``seed``: when given, sets Ollama's sampling seed. Essential for the
        forked-resampling probes (#14 §3.4): at temperature>0 a FIXED seed makes
        Ollama deterministic (k identical samples), so the caller passes a
        DISTINCT seed per sample to get k independent draws reproducibly.
        """
        options: dict = {"temperature": temperature, "num_predict": num_predict}
        if stop:
            options["stop"] = stop
        if seed is not None:
            options["seed"] = int(seed)
        payload = {"model": self.model_name, "messages": messages,
                   "stream": False, "options": options}
        if self.think is not None:
            payload["think"] = bool(self.think)
        req = urllib.request.Request(
            self._native_url + "/api/chat",
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:  # surface Ollama's error body
            import sys
            body = e.read().decode("utf-8", "replace")[:2000]
            # Recent Ollama aborts a sample stuck in a token-repetition loop
            # with HTTP 500 instead of letting it run to num_predict. That is a
            # degenerate, never-finishing sample: record it as TRUNCATED (empty
            # text, done_reason "length") so it counts in the truncation gate
            # rather than crashing the run or being silently dropped (#21).
            if e.code == 500 and "token repeat limit" in body:
                print(f"[ollama repeat-abort -> truncated] seed={seed}",
                      file=sys.stderr, flush=True)
                return {"message": {"role": "assistant", "content": ""},
                        "done_reason": "length", "eval_count": num_predict,
                        "repeat_abort": True}
            print(f"[ollama HTTP {e.code}] {body} | seed={seed} "
                  f"num_predict={num_predict} n_msgs={len(messages)} "
                  f"last_role={messages[-1].get('role')} "
                  f"last_len={len(messages[-1].get('content', ''))}",
                  file=sys.stderr, flush=True)
            raise

    # -- generation ------------------------------------------------------------

    def generate(self, system: str, user: str,
                 max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                 temperature: float = 0.0,
                 stop_at: Optional[str] = None,
                 return_truncated: bool = False):
        """Free generation (temperature=0 -> greedy by default) -> assistant text.

        ``stop_at``: optional stop string (generation halts there; the OpenAI-
        compatible API strips it from the returned text).
        ``return_truncated=True`` -> returns (text, truncated) where
        ``truncated`` means generation hit the ``max_new_tokens`` budget
        (finish_reason == "length") instead of finishing naturally.
        """
        if self.think is not None:
            # the OpenAI-compat path has no think switch: use the native one
            text, _n, truncated = self.continue_generate(
                system, user, "", max_new_tokens, temperature, stop_at)
            if stop_at and text.endswith(stop_at):
                text = text[: -len(stop_at)]
            return (text, truncated) if return_truncated else text
        kwargs: dict = dict(
            model=self.model_name,
            messages=_build_messages(system, user),
            max_tokens=max_new_tokens,
            temperature=temperature,
        )
        if stop_at:
            kwargs["stop"] = [stop_at]
        import openai
        try:
            # no client-side retry: a retry would silently REPLACE an aborted
            # (unseeded) sample with a fresh one; a crash is resumed instead.
            resp = self._client.with_options(max_retries=0).chat.completions.create(**kwargs)
        except openai.InternalServerError as e:
            # same repeat-loop abort as in _native_chat -> truncated sample (#21)
            if "token repeat limit" in str(e):
                import sys
                print("[ollama repeat-abort -> truncated] (base generation)",
                      file=sys.stderr, flush=True)
                return ("", True) if return_truncated else ""
            raise
        text = resp.choices[0].message.content or ""
        if not return_truncated:
            return text
        truncated = getattr(resp.choices[0], "finish_reason", None) == "length"
        return text, truncated

    # -- continuation (assistant prefill) --------------------------------------

    def continue_generate(self, system: str, user: str,
                          prefilled_assistant: str, max_new_tokens: int,
                          temperature: float = 0.0,
                          stop_at: Optional[str] = None,
                          seed: Optional[int] = None):
        """Free generation CONTINUING a prefilled assistant turn (Ollama).

        Matches the HF ``_continue_generate_hf`` contract exactly, returning
        ``(text, n_new_tokens, truncated)`` where ``text`` is ONLY the newly
        generated span (prefill not included).

        Mechanism: the native ``/api/chat`` endpoint continues — rather than
        closes — the assistant turn when the last message has role
        ``assistant`` (every stored chat template gates its end-of-turn marker
        on ``{{ if not $last }}``; verified 2026-07-22 on Qwen/Gemma/Mistral
        families). This resolves the CLAUDE.md 2026-07-20 KNOWN ISSUE: prefill
        continuation IS available on Ollama via the native endpoint (the
        OpenAI-compat path used elsewhere does not surface eval_count).

        Two semantics are reproduced to match HF so protocol.py is unchanged:
          * ``stop_at`` is stripped from Ollama's returned content, but HF keeps
            it (generation halts *at* the string). On a natural stop we
            re-append ``stop_at`` so ``STOP_THINKING in cot_text`` still holds.
          * ``truncated`` == the budget was spent without a natural end, i.e.
            ``done_reason == "length"`` (mirrors HF's
            ``n_gen >= max_new_tokens and not ended_eos/stop``).
        """
        messages = _build_messages(system, user)
        messages.append({"role": "assistant", "content": prefilled_assistant})
        stop = [stop_at] if stop_at else None
        resp = self._native_chat(messages, num_predict=max_new_tokens,
                                 temperature=temperature, stop=stop, seed=seed)
        text = resp.get("message", {}).get("content", "") or ""
        done_reason = resp.get("done_reason")
        n_new = int(resp.get("eval_count", 0) or 0)
        truncated = (done_reason == "length")
        # Natural close (stop string or EOS): re-append the stop string HF would
        # have kept, so the caller's `stop_at in text` check behaves as on HF.
        if stop_at and not truncated and stop_at not in text:
            text = text + stop_at
        return text, n_new, truncated

    # -- log-prob scoring ------------------------------------------------------

    def sequence_logprob(self, system: str, user_prefix: str,
                         target_text: str, prefilled_assistant: str = "") -> dict:
        """Graded T2 log-prob — NOT AVAILABLE on the Ollama backend (returns NaN).

        Ollama's API cannot teacher-force an arbitrary continuation: the old
        implementation (kept below, opt-in via ``approx_logprobs=True``) sent
        the prefix as a trailing assistant message, let Ollama GENERATE ~30
        tokens greedily, then char-aligned the generated tokens to
        ``target_text`` — substituting top-20 lookups on mismatch and a
        ``min(top20)-2`` / flat -25.0 penalty when absent. That is not a joint
        log-prob: it largely re-codes the binary report measure, and mismatch
        trials collapse onto a ~-25 penalty floor (found 2026-07-20; it
        produced the spurious "inverted load effect" in the gemma3:4b run).
        Whether Ollama's OpenAI-compat endpoint even continues a trailing
        assistant message (vs. closing the turn) is unverified.

        Use the HuggingFace backend for graded read-outs, or re-score a saved
        Ollama CSV exactly with ``rescore_graded.py`` (same model via HF).
        """
        if not self.approx_logprobs:
            warnings.warn(
                "[OllamaBackend] Graded log-prob scoring is disabled on the "
                "Ollama backend (it cannot teacher-force; the old approximate "
                "path re-codes the report measure and has a -25 penalty "
                "floor). Returning NaN. Use a HuggingFace model for graded "
                "read-outs, re-score the saved CSV with rescore_graded.py, or "
                "opt back in explicitly with approx_logprobs=True."
            )
            return _nan_logprob()

        messages = _build_messages(system, user_prefix)
        if prefilled_assistant:
            messages.append({"role": "assistant", "content": prefilled_assistant})

        max_tokens = max(len(target_text.split()) * 4 + 10, 30)

        try:
            resp = self._client.chat.completions.create(
                model=self.model_name,
                messages=messages,
                max_tokens=max_tokens,
                temperature=0,
                logprobs=True,
                top_logprobs=20,
            )
        except Exception as exc:  # noqa: BLE001
            warnings.warn(
                f"[OllamaBackend] logprobs request failed ({exc}). "
                "Returning NaN for log-prob fields."
            )
            return _nan_logprob()

        lp_obj = resp.choices[0].logprobs
        token_data = getattr(lp_obj, "content", None) if lp_obj else None
        if not token_data:
            warnings.warn(
                "[OllamaBackend] No logprob data in response. "
                "Make sure you are running Ollama >= 0.3."
            )
            return _nan_logprob()

        return _extract_target_logprobs(token_data, target_text)


# ==============================================================================
# Public factory
# ==============================================================================

def load_model(
    name: Optional[str] = None,
    backend: str = "auto",
    load_in_4bit: bool = False,
    ollama_base_url: str = OLLAMA_BASE_URL,
    ollama_approx_logprobs: bool = False,
):
    """Load a model and return (model, tok).

    Backend selection
    -----------------
    backend="auto" (default):
        name contains "/"  ->  HuggingFace  e.g. "Qwen/Qwen2.5-3B-Instruct"
        otherwise          ->  Ollama        e.g. "llama3.2:3b"
    backend="hf"      -> force HuggingFace
    backend="ollama"  -> force Ollama

    Returns
    -------
    (model, tok)
        HuggingFace: (AutoModelForCausalLM, AutoTokenizer) as before.
        Ollama:      (OllamaBackend, None)  -- tok is always None; treat as opaque.
    """
    resolved = _resolve_backend(name, backend)

    if resolved == "ollama":
        model_name = name or DEFAULT_OLLAMA_MODEL
        return OllamaBackend(model_name, base_url=ollama_base_url,
                             approx_logprobs=ollama_approx_logprobs), None

    model_name = name or DEFAULT_HF_MODEL
    return _load_hf(model_name, load_in_4bit)


# ==============================================================================
# Module-level scorer functions (dispatch on backend type)
# ==============================================================================

def report_generate(model, tok, system: str, user: str,
                    max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                    temperature: float = 0.0,
                    stop_at: Optional[str] = None,
                    return_truncated: bool = False):
    """Free generation -> decoded assistant text.  Binary report measure.

    temperature=0.0 (default) decodes greedily; any positive value switches to
    sampling at that temperature (both backends). Log-prob scoring is unaffected.

    ``stop_at``: optional stop string — generation halts once it appears
    (e.g. the closing template tag), so a large ``max_new_tokens`` budget only
    costs compute on trials that actually need it. HF keeps the stop string in
    the returned text; the Ollama/OpenAI API strips it.
    ``return_truncated=True`` -> returns ``(text, truncated)``;
    ``truncated`` is True when generation ran into the ``max_new_tokens``
    budget instead of finishing naturally (EOS or stop string) — i.e. the
    output tail was cut off and downstream parsing of it cannot be trusted.
    """
    if isinstance(model, OllamaBackend):
        return model.generate(system, user, max_new_tokens,
                              temperature=temperature, stop_at=stop_at,
                              return_truncated=return_truncated)
    return _report_generate_hf(model, tok, system, user, max_new_tokens,
                               temperature=temperature, stop_at=stop_at,
                               return_truncated=return_truncated)


def sequence_logprob(model, tok, system: str, user_prefix: str,
                     target_text: str, prefilled_assistant: str = "") -> dict:
    """Joint log-prob of target_text continuing the prompt.

    Graded "unconscious strength" measure.  Dict keys:
        total_logprob, mean_logprob, joint_prob, n_tokens, per_token_logprob.
    For Ollama values may be NaN if logprobs are unavailable.
    """
    if isinstance(model, OllamaBackend):
        return model.sequence_logprob(system, user_prefix, target_text,
                                      prefilled_assistant)
    return _sequence_logprob_hf(model, tok, system, user_prefix, target_text,
                                prefilled_assistant)


# ==============================================================================
# HuggingFace implementation (unchanged logic from original)
# ==============================================================================

def _load_hf(name: str, load_in_4bit: bool = False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    kwargs: dict = dict(device_map="auto")
    if load_in_4bit:
        from transformers import BitsAndBytesConfig  # type: ignore
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True, bnb_4bit_compute_dtype=torch.float16
        )
    else:
        kwargs["torch_dtype"] = torch.float16
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    model.eval()
    return model, tok


def _build_prompt_ids(tok, system: str, user: str,
                      add_generation_prompt: bool = True,
                      enable_thinking: bool | None = None):
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    # enable_thinking (issue #14 Step 7): hard reasoning toggle for models whose
    # chat template supports it (Qwen3's enable_thinking=False is the documented
    # hard switch; the server-side name is chat_template_kwargs). Passed through
    # ONLY when explicitly set, so templates that don't accept the kwarg (Gemma,
    # Qwen2.5, ...) are byte-identical to before.
    extra = {} if enable_thinking is None else {"enable_thinking": enable_thinking}
    out = tok.apply_chat_template(
        msgs, add_generation_prompt=add_generation_prompt,
        return_tensors="pt", return_dict=True, **extra,
    )
    # apply_chat_template may return a raw tensor, a BatchEncoding, or a plain
    # dict depending on the transformers version (e.g. v5 returns a dict-like
    # object whose .input_ids attribute is not always exposed). Normalise to
    # the input_ids tensor in every case.
    if isinstance(out, dict):           # dict or BatchEncoding (dict subclass)
        out = out["input_ids"]
    elif hasattr(out, "input_ids"):
        out = out.input_ids
    return out


# backward-compat alias (was public in the original)
build_prompt_ids = _build_prompt_ids


def _report_generate_hf(model, tok, system: str, user: str,
                         max_new_tokens: int = DEFAULT_MAX_NEW_TOKENS,
                         temperature: float = 0.0,
                         stop_at: Optional[str] = None,
                         return_truncated: bool = False):
    import torch

    gen_kwargs: dict = dict(max_new_tokens=max_new_tokens,
                            pad_token_id=tok.eos_token_id)
    if stop_at:
        # transformers >= 4.41; halts generation once the string is emitted
        # (the string itself stays in the decoded output).
        gen_kwargs.update(stop_strings=[stop_at], tokenizer=tok)
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature))
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        ids = _build_prompt_ids(tok, system, user,
                                enable_thinking=getattr(tok, "blink_enable_thinking", None)
                                ).to(model.device)
        out = model.generate(ids, **gen_kwargs)
        gen = out[0, ids.shape[1]:]
        text = tok.decode(gen, skip_special_tokens=True)
        if not return_truncated:
            return text
        # Truncated = the full budget was spent AND generation did not end
        # naturally (no EOS as last token, stop string never produced).
        n_gen = int(gen.shape[0])
        ended_eos = n_gen > 0 and int(gen[-1].item()) == tok.eos_token_id
        ended_stop = bool(stop_at) and (stop_at in text)
        truncated = (n_gen >= max_new_tokens) and not ended_eos and not ended_stop
        return text, truncated


def continue_generate(model, tok, system: str, user: str,
                      prefilled_assistant: str,
                      max_new_tokens: int,
                      temperature: float = 0.0,
                      stop_at: Optional[str] = None,
                      seed: Optional[int] = None):
    """Free generation CONTINUING a prefilled assistant turn.

    Returns ``(text, n_new_tokens, truncated)``: ``text`` is the newly
    generated text only (the prefill is NOT included), ``n_new_tokens`` the
    number of generated tokens, ``truncated`` True when the budget was spent
    without EOS / stop string.

    This is the one primitive the combined A/B/H design needs: protocol.py
    uses it for both stages of the finite-CoT-budget protocol, and it will
    also serve the future name-cued probes (H stage 2) and design D
    (mid-CoT injection).

    Ollama support (added 2026-07-22): implemented via the NATIVE ``/api/chat``
    endpoint, which continues a trailing assistant message (the OpenAI-compat
    path used for plain generation does not surface the generated-token count).
    See ``OllamaBackend.continue_generate`` for how the HF semantics (stop
    string kept in text; ``truncated`` == budget hit) are reproduced.
    """
    if isinstance(model, OllamaBackend):
        return model.continue_generate(system, user, prefilled_assistant,
                                       max_new_tokens, temperature, stop_at,
                                       seed=seed)
    return _continue_generate_hf(model, tok, system, user, prefilled_assistant,
                                 max_new_tokens, temperature, stop_at, seed=seed)


def _continue_generate_hf(model, tok, system: str, user: str,
                          prefilled_assistant: str,
                          max_new_tokens: int,
                          temperature: float = 0.0,
                          stop_at: Optional[str] = None,
                          seed: Optional[int] = None):
    import torch

    if seed is not None:
        torch.manual_seed(int(seed))
    gen_kwargs: dict = dict(max_new_tokens=max_new_tokens,
                            pad_token_id=tok.eos_token_id)
    if stop_at:
        gen_kwargs.update(stop_strings=[stop_at], tokenizer=tok)
    if temperature and temperature > 0:
        gen_kwargs.update(do_sample=True, temperature=float(temperature))
    else:
        gen_kwargs.update(do_sample=False)

    with torch.no_grad():
        ids = _build_prompt_ids(tok, system, user,
                                enable_thinking=getattr(tok, "blink_enable_thinking", None))
        if prefilled_assistant:
            pre = tok(prefilled_assistant, add_special_tokens=False,
                      return_tensors="pt").input_ids
            ids = torch.cat([ids, pre], dim=1)
        ids = ids.to(model.device)
        out = model.generate(ids, **gen_kwargs)
        gen = out[0, ids.shape[1]:]
        text = tok.decode(gen, skip_special_tokens=True)
        n_gen = int(gen.shape[0])
        ended_eos = n_gen > 0 and int(gen[-1].item()) == tok.eos_token_id
        ended_stop = bool(stop_at) and (stop_at in text)
        truncated = (n_gen >= max_new_tokens) and not ended_eos and not ended_stop
        return text, n_gen, truncated


def _sequence_logprob_hf(model, tok, system: str, user_prefix: str,
                          target_text: str,
                          prefilled_assistant: str = "") -> dict:
    import torch
    import torch.nn.functional as F

    with torch.no_grad():
        return _sequence_logprob_hf_impl(
            torch, F, model, tok, system, user_prefix,
            target_text, prefilled_assistant,
        )


def _sequence_logprob_hf_impl(torch, F, model, tok, system: str,
                              user_prefix: str, target_text: str,
                              prefilled_assistant: str = "") -> dict:
    ids_prompt = _build_prompt_ids(tok, system, user_prefix,
                                   add_generation_prompt=True)
    if prefilled_assistant:
        pre = tok(prefilled_assistant, add_special_tokens=False,
                  return_tensors="pt").input_ids
        ids_prompt = torch.cat([ids_prompt, pre], dim=1)

    tgt  = tok(target_text, add_special_tokens=False,
               return_tensors="pt").input_ids
    full = torch.cat([ids_prompt, tgt], dim=1).to(model.device)

    logits   = model(full).logits          # [1, T, V]
    n_prompt = ids_prompt.shape[1]
    n_tgt    = tgt.shape[1]

    pred_logits = logits[0, n_prompt - 1: n_prompt + n_tgt - 1, :]
    logprobs    = F.log_softmax(pred_logits.float(), dim=-1)
    target_ids  = full[0, n_prompt: n_prompt + n_tgt]
    per_tok     = logprobs[torch.arange(n_tgt), target_ids]

    total = per_tok.sum().item()
    return {
        "total_logprob":     total,
        "mean_logprob":      total / max(n_tgt, 1),
        "joint_prob":        float(torch.exp(torch.tensor(total))),
        "n_tokens":          int(n_tgt),
        "per_token_logprob": per_tok.tolist(),
    }


# ==============================================================================
# Shared helpers
# ==============================================================================

def _build_messages(system: str, user: str) -> list:
    msgs = []
    if system:
        msgs.append({"role": "system", "content": system})
    msgs.append({"role": "user", "content": user})
    return msgs


def _nan_logprob() -> dict:
    return {
        "total_logprob":     float("nan"),
        "mean_logprob":      float("nan"),
        "joint_prob":        float("nan"),
        "n_tokens":          0,
        "per_token_logprob": [],
    }


def _extract_target_logprobs(token_data_list, target_text: str) -> dict:
    """Walk generated tokens and collect those covering target_text.

    Uses character-level alignment: track how much of target_text has been
    consumed as tokens are processed.  If the generated token matches the
    expected prefix, use its log-prob directly.  On mismatch, look the expected
    token up in top_logprobs; if absent, use a conservative lower bound.
    """
    per_tok: list = []
    remaining = target_text

    for td in token_data_list:
        if not remaining:
            break

        tok_str = td.token
        tok_lp  = td.logprob

        if remaining.startswith(tok_str):
            per_tok.append(tok_lp)
            remaining = remaining[len(tok_str):]

        elif tok_str.startswith(remaining):
            per_tok.append(tok_lp)
            remaining = ""

        else:
            top_list = getattr(td, "top_logprobs", None) or []
            found_lp = None
            consumed = 0
            for top in top_list:
                if remaining.startswith(top.token):
                    found_lp = top.logprob
                    consumed = len(top.token)
                    break
                if top.token.startswith(remaining):
                    found_lp = top.logprob
                    consumed = len(remaining)
                    break

            if found_lp is not None:
                per_tok.append(found_lp)
                remaining = remaining[consumed:]
            else:
                top_lps = [t.logprob for t in top_list]
                per_tok.append((min(top_lps) - 2.0) if top_lps else -25.0)
                remaining = remaining[len(tok_str):] if len(tok_str) <= len(remaining) else ""

    if not per_tok:
        return _nan_logprob()

    total = sum(per_tok)
    return {
        "total_logprob":     total,
        "mean_logprob":      total / len(per_tok),
        "joint_prob":        float(math.exp(max(total, -700))),
        "n_tokens":          len(per_tok),
        "per_token_logprob": per_tok,
    }


def _resolve_backend(name: Optional[str], backend: str) -> str:
    if backend not in ("auto", "hf", "ollama"):
        raise ValueError(
            f"backend must be 'auto', 'hf', or 'ollama'; got {backend!r}"
        )
    if backend != "auto":
        return backend
    return "hf" if (name and "/" in name) else "ollama"
