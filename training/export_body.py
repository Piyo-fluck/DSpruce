"""Write a DFlash draft directory with the body trained by training/train.py --train-body (for the vLLM / SGLang
engines, which load the drafter as a DFlash model).

  python training/export_body.py --ckpt runs/qwen3-4b/final.pt --src z-lab/Qwen3-4B-DFlash-b16 \
      --out runs/qwen3-4b/draft_b32 --block-size 32
Every file of --src is copied except the weights; model.safetensors gets the checkpoint's body under exactly the
source's tensor names, shapes and dtype (fails on any difference in the set of names or shapes).
--block-size B (K=31: 32): config.json's block_size (top level and dflash_config, where present) set to B; the
weights do not depend on the block (DFlash's block is the query length of a draft pass).
"""
from __future__ import annotations

import argparse
import json
import os
import shutil

import torch
from safetensors import safe_open
from safetensors.torch import save_file


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--src", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--block-size", type=int, default=0, help="rewrite config.json's block_size (0: keep the source's)")
    args = ap.parse_args()
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    body = st.get("body")
    assert body is not None, f"{args.ckpt} holds no trained body"
    src_w = os.path.join(args.src, "model.safetensors")
    with safe_open(src_w, "pt") as f:
        names = list(f.keys())
        meta = {k: (tuple(f.get_slice(k).get_shape()), f.get_slice(k).get_dtype()) for k in names}
    missing, extra = set(names) - set(body), set(body) - set(names)
    assert not missing and not extra, (sorted(missing)[:5], sorted(extra)[:5])
    dt = {"BF16": torch.bfloat16, "F16": torch.float16, "F32": torch.float32}
    out = {}
    for k in names:
        shape, dtype = meta[k]
        v = body[k]
        assert tuple(v.shape) == shape, (k, tuple(v.shape), shape)
        out[k] = v.to(dt[dtype]).contiguous()
    os.makedirs(args.out, exist_ok=True)
    for fn in os.listdir(args.src):
        p = os.path.join(args.src, fn)
        if os.path.isfile(p) and not fn.endswith(".safetensors") and fn != "model.safetensors.index.json":
            shutil.copy2(p, os.path.join(args.out, fn))
    if args.block_size:
        cp = os.path.join(args.out, "config.json")
        with open(cp) as f:
            cfg = json.load(f)
        cfg["block_size"] = args.block_size
        if isinstance(cfg.get("dflash_config"), dict):
            cfg["dflash_config"]["block_size"] = args.block_size
        with open(cp, "w") as f:
            json.dump(cfg, f, indent=2)
        print(f"config.json block_size -> {args.block_size}")
    save_file(out, os.path.join(args.out, "model.safetensors"), metadata={"format": "pt"})
    print(f"exported {len(out)} tensors from {args.ckpt} (step {st.get('step')}) to {args.out}")


if __name__ == "__main__":
    main()
