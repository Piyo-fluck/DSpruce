"""Parallel token cache for training/train.py (same content as dspruce.train_utils.build_cache, many processes).

  python training/build_cache.py --data data/regen/qwen3-4b --target Qwen/Qwen3-4B [--max-len 4096] [--workers 16]
Writes <data>/tok_cache_<max_len>.pt atomically (tmp + rename).  --check N compares the first N rows with the
serial build_cache.  CPU only.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from multiprocessing import get_context

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

_TOK = None
_EOS = None
_MAXLEN = None


def _init(target, max_len):
    global _TOK, _EOS, _MAXLEN
    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    from transformers import AutoTokenizer
    _TOK = AutoTokenizer.from_pretrained(target)
    _EOS = _TOK.convert_tokens_to_ids("<|im_end|>")
    _MAXLEN = max_len


def _work(lines):
    from dspruce.chat import chat_ids
    rows = []
    for line in lines:
        try:
            rows.append(json.loads(line))
        except Exception:  # noqa: BLE001
            pass
    resp_tok = _TOK([r["response"] for r in rows], add_special_tokens=False)["input_ids"] if rows else []
    out = []
    for r, resp in zip(rows, resp_tok):
        p = chat_ids(_TOK, r["messages"], r.get("thinking", False))   # same prompt mode as the regeneration
        ids = (p + resp + ([_EOS] if r.get("finish_reason") == "stop" else []))[:_MAXLEN]
        keep = len(ids) - len(p) >= 4
        out.append((r["idx"], np.asarray(ids, dtype=np.int32) if keep else None, len(p)))
    return out


def _chunks(data_dir, size):
    for f in sorted(glob.glob(os.path.join(data_dir, "shard*.jsonl"))):
        buf = []
        with open(f) as fh:
            for line in fh:
                buf.append(line)
                if len(buf) == size:
                    yield buf
                    buf = []
        if buf:
            yield buf


def build(data_dir, target, max_len, workers, chunk=4000, limit_rows=0):
    t = time.time()
    res = []
    gen = _chunks(data_dir, chunk)
    if limit_rows:
        gen = (c for i, c in enumerate(gen) if i * chunk < limit_rows)
    with get_context("fork").Pool(workers, initializer=_init, initargs=(target, max_len)) as pool:
        for k, part in enumerate(pool.imap(_work, gen)):
            res += part
            if k % 50 == 0:
                print(json.dumps({"chunks": k + 1, "rows": len(res), "s": round(time.time() - t)}), flush=True)
    res.sort(key=lambda x: x[0])
    n_rows = len(res)
    kept = [(ids, s) for _, ids, s in res if ids is not None]
    lens = np.array([len(ids) for ids, _ in kept], dtype=np.int64)
    offs = np.zeros(len(kept) + 1, dtype=np.int64)
    np.cumsum(lens, out=offs[1:])
    flat = np.concatenate([ids for ids, _ in kept]) if kept else np.zeros(0, np.int32)
    import torch
    return {"ids": torch.from_numpy(flat), "offs": torch.from_numpy(offs),
            "starts": torch.tensor([s for _, s in kept], dtype=torch.int32), "n_rows": n_rows}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--target", required=True)
    ap.add_argument("--max-len", type=int, default=4096)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--check", type=int, default=0, help="only build the first N rows and compare with the serial build")
    args = ap.parse_args()
    import torch
    t = time.time()
    if args.check:
        import tempfile
        from transformers import AutoTokenizer
        import dspruce.train_utils
        par = build(args.data, args.target, args.max_len, args.workers, chunk=500, limit_rows=args.check)
        d = tempfile.mkdtemp()
        lines = []
        for f in sorted(glob.glob(os.path.join(args.data, "shard*.jsonl"))):
            with open(f) as fh:
                for i, line in zip(range(args.check), fh):
                    lines.append(line)
            break
        with open(os.path.join(d, "shard00.jsonl"), "w") as fh:
            fh.writelines(lines[:len(lines)])
        # the parallel build above read whole 500-row chunks of shard00 only up to `check` rows
        ser = dspruce.train_utils.build_cache(d, AutoTokenizer.from_pretrained(args.target), os.path.join(d, "c.pt"), args.max_len)
        same = all(torch.equal(par[k], ser[k]) for k in ("ids", "offs", "starts")) and par["n_rows"] == ser["n_rows"]
        print(json.dumps({"check_rows": ser["n_rows"], "identical": same, "s": round(time.time() - t)}))
        raise SystemExit(0 if same else 1)
    path = os.path.join(args.data, f"tok_cache_{args.max_len}.pt")
    cache = build(args.data, args.target, args.max_len, args.workers)
    torch.save(cache, path + ".tmp")
    os.replace(path + ".tmp", path)
    print(json.dumps({"event": "cache_built", "path": path, "n_rows": cache["n_rows"], "kept": len(cache["starts"]),
                      "tokens": int(cache["ids"].numel()), "seconds": round(time.time() - t)}), flush=True)


if __name__ == "__main__":
    main()
