"""Local Qwen3-0.6B backend with an exact, content-addressed completion cache.

Every completion is keyed by sha256(weights-id, chat messages, decoding parameters).
`mode="replay"` answers only from the cache (no torch needed), which is what makes
the full experiment grid reproducible on a CPU-only machine in minutes.
`mode="live"` runs the model and appends any new completion to the cache.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
import time
from pathlib import Path

BASE_REPO = "Qwen/Qwen3-0.6B"
BASE_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
SYSTEM_PROMPT = ("You are an expert SQLite repair agent. Output exactly one valid SQLite "
                 "SELECT query and nothing else.")
MAX_NEW_TOKENS = 256


class CacheMiss(RuntimeError):
    pass


def cache_key(weights_id, messages, max_new_tokens=MAX_NEW_TOKENS, sampling=None):
    """sampling=None means greedy decoding (the key format of the main grid is unchanged);
    otherwise a dict {"temperature", "top_p", "seed"} that becomes part of the key."""
    decoding = "greedy" if sampling is None else {"type": "sample", **sampling}
    payload = json.dumps({"weights": weights_id, "messages": messages,
                          "max_new_tokens": max_new_tokens, "decoding": decoding},
                         ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class LLM:
    """One set of weights (base model, optionally plus one LoRA adapter)."""

    def __init__(self, weights_id, base_dir=None, adapter_dir=None, cache_path=None,
                 mode="replay", device=None):
        if mode not in ("replay", "live"):
            raise ValueError("mode must be 'replay' or 'live'")
        self.weights_id = weights_id
        self.base_dir = base_dir
        self.adapter_dir = adapter_dir
        self.mode = mode
        self.device = device or os.environ.get("FP_DEVICE", "cuda")
        self.cache_path = Path(cache_path) if cache_path else None
        self.cache = {}
        self.lock = threading.Lock()
        self.stats = {"hits": 0, "misses": 0, "generated_tokens": 0, "gen_seconds": 0.0}
        self._bundle = None
        if self.cache_path and self.cache_path.exists():
            for line in self.cache_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    self.cache[row["key"]] = row

    # ------------------------------------------------------------------ model
    def _load(self):
        if self._bundle is not None:
            return self._bundle
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(self.base_dir, local_files_only=True,
                                            trust_remote_code=False)
        dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            self.base_dir, local_files_only=True, trust_remote_code=False,
            use_safetensors=True, torch_dtype=dtype)
        if self.adapter_dir:
            from peft import PeftModel
            model = PeftModel.from_pretrained(model, self.adapter_dir, is_trainable=False,
                                              local_files_only=True)
        model = model.to(self.device)
        model.eval()
        gc = getattr(model, "generation_config", None)
        if gc is not None:
            gc.temperature = None
            gc.top_p = None
            gc.top_k = None
        self._bundle = (tok, model)
        return self._bundle

    # --------------------------------------------------------------- generate
    def complete(self, user_content, max_new_tokens=MAX_NEW_TOKENS, sampling=None):
        messages = [{"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user_content}]
        key = cache_key(self.weights_id, messages, max_new_tokens, sampling)
        with self.lock:
            hit = self.cache.get(key)
            if hit is not None:
                self.stats["hits"] += 1
                return hit["text"], hit["tokens"]
            if self.mode == "replay":
                self.stats["misses"] += 1
                raise CacheMiss(f"No cached completion for weights={self.weights_id} key={key[:12]}")
            import torch

            tok, model = self._load()
            inputs = tok.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                             enable_thinking=False, return_tensors="pt").to(self.device)
            if sampling is None:
                gen_kw = {"do_sample": False}
            else:
                torch.manual_seed(int(sampling["seed"]))
                gen_kw = {"do_sample": True, "temperature": float(sampling["temperature"]),
                          "top_p": float(sampling["top_p"]), "top_k": 0}
            started = time.perf_counter()
            with torch.no_grad():
                out = model.generate(inputs, attention_mask=torch.ones_like(inputs),
                                     max_new_tokens=max_new_tokens,
                                     pad_token_id=tok.eos_token_id, **gen_kw)
            seconds = time.perf_counter() - started
            ids = out[0][inputs.shape[1]:].tolist()
            n_tokens = ids.index(tok.eos_token_id) + 1 if tok.eos_token_id in ids else len(ids)
            text = tok.decode(ids, skip_special_tokens=True).strip()
            row = {"key": key, "weights": self.weights_id, "base_repo": BASE_REPO,
                   "base_revision": BASE_REVISION, "messages": messages,
                   "decoding": sampling or "greedy", "text": text,
                   "tokens": int(n_tokens), "seconds": round(seconds, 4)}
            self.cache[key] = row
            self.stats["misses"] += 1
            self.stats["generated_tokens"] += int(n_tokens)
            self.stats["gen_seconds"] += seconds
            if self.cache_path:
                self.cache_path.parent.mkdir(parents=True, exist_ok=True)
                with self.cache_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            return text, int(n_tokens)
