"""Training helpers shared by training/train.py and training/build_cache.py: the frozen target, the token cache of
the regenerated data, token-budget micro-batches and anchor sampling.

Data: training/regen.py output (shard*.jsonl).  Each sample = chat prompt + regenerated response (+ <|im_end|> when the
response stopped naturally).  Anchors are sampled inside the response: the first token x_{a+1} is a response token, and
the K drafted tokens must fit before the end of the sample.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import time

import torch

from dspruce.chat import chat_ids


# ----------------------------------------------------------------------------- target
def load_target(path, device, attn_impl=None):
    """attn_impl: transformers attn_implementation (None = its default, sdpa; "flash_attention_2" needs flash-attn)."""
    import transformers as T

    last = None
    kw = {"attn_implementation": attn_impl} if attn_impl else {}
    for cls in ("AutoModelForCausalLM", "AutoModelForImageTextToText"):
        try:
            m = getattr(T, cls).from_pretrained(path, dtype=torch.bfloat16 if device.type == "cuda" else torch.float32,
                                                **kw)
            break
        except Exception as e:  # noqa: BLE001
            last = e
    else:
        raise RuntimeError(f"cannot load {path}: {last}")
    m.to(device).eval().requires_grad_(False)
    cfg = m.config.get_text_config() if hasattr(m.config, "get_text_config") else m.config
    return m, cfg


@torch.no_grad()
def target_forward(model, x, attn, layers):
    """x [B, L] -> concatenated hidden states of `layers` [B, L, n*d] and the final normed hidden [B, L, d]."""
    out = model.model(input_ids=x, attention_mask=attn, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    feats = torch.cat([hs[i] for i in layers], -1)
    return feats, out.last_hidden_state


# ----------------------------------------------------------------------------- data
def build_cache(data_dir, tok, path, max_len):
    """Tokenize regen shards once: flat int32 ids, int64 offsets, int32 response starts."""
    rows = []
    for f in sorted(glob.glob(os.path.join(data_dir, "shard*.jsonl"))):
        with open(f) as fh:
            for line in fh:
                try:
                    rows.append(json.loads(line))
                except Exception:  # noqa: BLE001
                    pass
    rows.sort(key=lambda r: r["idx"])
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    flat, offs, starts = [], [0], []
    resp_tok = tok([r["response"] for r in rows], add_special_tokens=False)["input_ids"]
    for r, resp in zip(rows, resp_tok):
        p = chat_ids(tok, r["messages"], r.get("thinking", False))   # same prompt mode as the regeneration
        ids = p + resp + ([eos] if r.get("finish_reason") == "stop" else [])
        ids = ids[:max_len]
        if len(ids) - len(p) < 4:
            continue
        flat.extend(ids)
        offs.append(len(flat))
        starts.append(len(p))
    cache = {"ids": torch.tensor(flat, dtype=torch.int32), "offs": torch.tensor(offs, dtype=torch.int64),
             "starts": torch.tensor(starts, dtype=torch.int32), "n_rows": len(rows)}
    torch.save(cache, path)
    return cache


def make_batches(lengths, idx, budget, seed, bucket=2048):
    """Token-budget micro-batches (padded to the longest sample), lengths sorted within shuffled buckets."""
    rng = random.Random(seed)
    idx = list(idx)
    rng.shuffle(idx)
    batches = []
    for b in range(0, len(idx), bucket):
        part = sorted(idx[b:b + bucket], key=lambda i: lengths[i])
        cur, mx = [], 0
        for i in part:
            L = lengths[i]
            if cur and max(mx, L) * (len(cur) + 1) > budget:
                batches.append(cur)
                cur, mx = [], 0
            cur.append(i)
            mx = max(mx, L)
        if cur:
            batches.append(cur)
    rng.shuffle(batches)
    return batches


def collate(cache, items, pad_id, device):
    ids, offs, starts = cache["ids"], cache["offs"], cache["starts"]
    seqs = [ids[offs[i]:offs[i + 1]].long() for i in items]
    L = max(len(s) for s in seqs)
    x = torch.full((len(seqs), L), pad_id, dtype=torch.long)
    attn = torch.zeros((len(seqs), L), dtype=torch.long)
    for b, s in enumerate(seqs):
        x[b, :len(s)] = s
        attn[b, :len(s)] = 1
    lens = torch.tensor([len(s) for s in seqs])
    st = torch.tensor([int(starts[i]) for i in items])
    return x.to(device), attn.to(device), lens, st


def sample_anchors(lens, starts, k, stride, max_anchors, gen, device):
    """Anchor a with x_{a+1} in the response (a >= start-1) and a+K+1 <= len-1; about one per `stride` tokens."""
    rows, ans = [], []
    for b, (L, s) in enumerate(zip(lens.tolist(), starts.tolist())):
        lo, hi = s - 1, L - k - 2
        n_valid = hi - lo + 1
        if n_valid <= 0:
            continue
        n = min(n_valid, max(1, math.ceil(n_valid / stride)))
        pick = torch.randperm(n_valid, generator=gen)[:n] + lo
        rows.append(torch.full((n,), b))
        ans.append(pick)
    if not rows:
        return None
    rows, ans = torch.cat(rows), torch.cat(ans)
    if len(rows) > max_anchors:
        keep = torch.randperm(len(rows), generator=gen)[:max_anchors]
        rows, ans = rows[keep], ans[keep]
    return rows.to(device), ans.to(device)


def phase_timer(on, device):
    """mark(name) records the time since the previous mark (cuda-synchronised) in mark.times; a no-op when off."""
    def sync():
        if device.type == "cuda":
            torch.cuda.synchronize(device)

    def mark(name):
        if not on:
            return
        sync()
        now = time.perf_counter()
        mark.times[name] = now - mark.last
        mark.last = now

    mark.times = {}
    if on:
        sync()
    mark.last = time.perf_counter()
    return mark

