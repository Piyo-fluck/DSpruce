"""Make a Hugging Face release folder of a DSpruce drafter from its training checkpoint.

  python tools/export_hf_release.py --ckpt runs/qwen3-4b/final.pt --draft runs/qwen3-4b/draft_b32 \
      --target Qwen/Qwen3-4B --base z-lab/Qwen3-4B-DFlash-b16 --out release/DSpruce-Qwen3-4B

The folder:
  model.safetensors, config.json (+ the base drafter's model code, where it ships some)
                             the DFlash backbone after joint training, bf16, from training/export_body.py's draft
                             directory (--draft, block size 32 for K = 31): the engines load it as a DFlash drafter
  dspruce/dspruce_head.safetensors
                             the DSpruce head, fp32 as trained (final.pt["head"]); the LM head E_out is the target's own
  dspruce/dspruce_config.json
                             head hyper-parameters, target, base drafter, training step
                             (in a subfolder: vLLM and SGLang load every top-level *.safetensors as the drafter's weights)
  NOTICE_DFLASH.txt          where the base drafter's files come from
  README.md                  the model card (--card, e.g. model_cards/DSpruce-Qwen3-4B.md)
dspruce.head.load_ckpt reads the folder as it reads final.pt, so every runtime of this repository accepts either (the
SGLang tables also take the folder as the draft model directory).  The optimizer state, the training arguments with
local paths and the pickle format are left out.
"""
import argparse
import hashlib
import json
import os
import shutil

import torch
from safetensors.torch import load_file, save_file


def md5(p):
    h = hashlib.md5()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True, help="training checkpoint (final.pt)")
    ap.add_argument("--draft", required=True, help="training/export_body.py output (the trained backbone)")
    ap.add_argument("--target", required=True, help="target model id, e.g. Qwen/Qwen3-4B")
    ap.add_argument("--base", required=True, help="base drafter id, e.g. z-lab/Qwen3-4B-DFlash-b16")
    ap.add_argument("--base-license", default="MIT License",
                    help="the base drafter's license (z-lab's Qwen3 DFlash: MIT License; Qwen3.5: Apache License 2.0)")
    ap.add_argument("--card", default=None, help="model card copied to <out>/README.md")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    hd = os.path.join(args.out, "dspruce")          # the head, apart from the engines' weight files
    os.makedirs(hd, exist_ok=True)
    ck = torch.load(args.ckpt, map_location="cpu", weights_only=False, mmap=True)
    a = ck["args"]
    assert ck.get("body") is not None, "expected a checkpoint trained with --train-body"

    head = {k: v.detach().contiguous().clone() for k, v in ck["head"].items()}
    save_file(head, os.path.join(hd, "dspruce_head.safetensors"), metadata={"format": "pt"})
    copied = []
    for f in sorted(os.listdir(args.draft)):
        if f.endswith((".json", ".py", ".safetensors")) and f != "DONE":
            shutil.copy2(os.path.join(args.draft, f), os.path.join(args.out, f))
            copied.append(f)
    with open(os.path.join(args.draft, "config.json")) as f:
        block = json.load(f).get("block_size")
    cfg = {
        "method": "DSpruce",
        "target_model": args.target,
        "base_drafter": args.base,
        "training": "joint (DFlash backbone and DSpruce head trained together)",
        "backbone_trained": True,
        "step": ck["step"],
        "epochs": a.get("epochs"),
        "rank_r": a["r"],
        "shortlist_M": a["m"],
        "block_size": block,
        "block_K": (block - 1) if block else None,
        "head_dtype": "float32",
        "backbone_dtype": "bfloat16",
        "head_tensors": {k: list(v.shape) for k, v in head.items()},
        "target_hidden_states_indices": ck["layers"],   # hidden_states index (0 = embeddings) = target_layer_ids + 1
        "tree_defaults": {"beam_B": 8},
        "loss": {"kl_topk": a.get("kl_topk"), "gamma": a.get("gamma")},
        "optim": {"head_lr": a.get("lr"), "body_lr": a.get("body_lr"), "warmup": a.get("warmup"),
                  "weight_decay": a.get("wd"), "clip": a.get("clip"), "seed": a.get("seed")},
    }
    with open(os.path.join(hd, "dspruce_config.json"), "w", encoding="utf-8") as f:
        f.write(json.dumps(cfg, indent=2) + "\n")
    with open(os.path.join(args.out, "NOTICE_DFLASH.txt"), "w", encoding="utf-8") as f:
        f.write(f"{', '.join(c for c in copied if c != 'model.safetensors')} are from {args.base} "
                f"(https://huggingface.co/{args.base}, {args.base_license}), with block_size set to {block}.\n"
                "model.safetensors has the same architecture with weights after joint training with the DSpruce head.\n")
    if args.card:
        shutil.copy2(args.card, os.path.join(args.out, "README.md"))

    # checks: the head round-trips exactly; the backbone equals the trained body in bf16
    h2 = load_file(os.path.join(hd, "dspruce_head.safetensors"))
    assert h2.keys() == head.keys() and all(torch.equal(h2[k], ck["head"][k]) for k in head), "head mismatch"
    b2 = load_file(os.path.join(args.out, "model.safetensors"))
    assert b2.keys() == ck["body"].keys(), "backbone keys"
    assert all(torch.equal(b2[k], ck["body"][k].to(torch.bfloat16)) for k in b2), "backbone != body.bf16"
    print(f"{args.out}: ok  head {sum(v.numel() for v in head.values()) / 1e6:.1f}M params; md5 model "
          f"{md5(os.path.join(args.out, 'model.safetensors'))}  head "
          f"{md5(os.path.join(hd, 'dspruce_head.safetensors'))}", flush=True)


if __name__ == "__main__":
    main()
