"""Tree builder 11 on Qwen3.5-4B (V = 248,320) for the Qwen3.5 SGLang path (dspruce_fc1: the batched builder at
batch 1).  Checks, on the Qwen3.5 LM head (tied embeddings) over random drafter states and the K=31 DSpruce head of
the checkpoint:
  trees  32 requests x budgets 31 / 63 (depths min(31, budget)): FusedTreeBuilder (impl 5) .build against
         BatchedFusedTreeBuilder (impl 11, TE 0 / TN 0 / SH 1 / warps auto) .build_into in dspruce_fc1's use: tokens and
         parents (in tree order) identical, required for PASS
  time   CUDA-graph replays (ms) of both builds at batch 1
  python tests/test_beam_q35.py <DSpruce Qwen3.5 checkpoint> <Qwen3.5 dir>
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspruce.serial import SerialDraft  # noqa: E402
from dspruce.head import corr_table_f32, head_from_state, load_ckpt  # noqa: E402
from beam_testlib import timed  # noqa: E402


def lm_head_q35(target):
    from safetensors import safe_open
    idx = json.load(open(os.path.join(target, "model.safetensors.index.json")))["weight_map"]
    want = "model.language_model.embed_tokens.weight"
    with safe_open(os.path.join(target, idx[want]), "pt") as f:
        return f.get_tensor(want)


def main():
    from dspruce.beam import FusedTreeBuilder
    from dspruce.beam_batch import BatchedFusedTreeBuilder
    ckpt, target = sys.argv[1:3]
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    E = lm_head_q35(target).to(dev, torch.bfloat16).contiguous()
    V, d = E.shape
    K = 31
    st = load_ckpt(ckpt)
    head = head_from_state("RF", d, V, K, st["args"], st["head"])
    head.load_state_dict(st["head"])
    head = head.to(dev, torch.bfloat16).eval()
    rf = SerialDraft(head, E, K, dev, graph=False)
    with torch.no_grad():
        rf.EU.copy_(corr_table_f32(head, E))                # as dspruce_fc1
    print(f"target {target}: V {V}, d {d}; head m {rf.m}, r {rf.r}", flush=True)
    os.environ.update(DSPRUCE_TE="0", DSPRUCE_TN="0", DSPRUCE_SH="1", DSPRUCE_WARPS="auto")
    ok = True
    for budget in (31, 63):
        Kt = min(K, budget)
        n = budget + 1
        os.environ["DSPRUCE_BEAM_IMPL"] = "5"
        f5 = FusedTreeBuilder(rf, Kt, V, dev, 8, budget)
        os.environ["DSPRUCE_BEAM_IMPL"] = "11"
        b11 = BatchedFusedTreeBuilder(rf, Kt, V, dev, 8, budget, 1)
        tbuf = torch.zeros(1, 3, n, dtype=torch.long, device=dev)
        same = 0
        for r in range(32):
            u = (torch.randn(Kt, d, device=dev, generator=g) * 2).to(torch.bfloat16)
            base = (u @ E.T).contiguous()
            root = torch.randint(0, V, (1,), device=dev, generator=g)
            os.environ["DSPRUCE_BEAM_IMPL"] = "5"
            tok5, par5, _, _, _ = f5.build(u, base, root.view(()))
            os.environ["DSPRUCE_BEAM_IMPL"] = "11"
            b11.build_into(u[None], base[None], root.view(1), tbuf)
            tok11, par11 = tbuf[0, 0, 1:], tbuf[0, 2, 1:] - 1
            same += bool(torch.equal(tok5.cpu(), tok11.cpu()) and torch.equal(par5.cpu(), par11.cpu()))
        ok &= same == 32
        u = (torch.randn(Kt, d, device=dev, generator=g) * 2).to(torch.bfloat16)
        base = (u @ E.T).contiguous()
        root = torch.randint(0, V, (1,), device=dev, generator=g)
        os.environ["DSPRUCE_BEAM_IMPL"] = "5"
        t5 = timed(lambda: f5.build(u, base, root.view(())))
        os.environ["DSPRUCE_BEAM_IMPL"] = "11"
        t11 = timed(lambda: b11.build_into(u[None], base[None], root.view(1), tbuf))
        print(f"  budget {budget}: identical trees {same}/32; build (ms, graph replays) impl 5 {t5:.3f}, impl 11 {t11:.3f}",
              flush=True)
    print("PASS q35 v11" if ok else "FAIL q35 v11", flush=True)


if __name__ == "__main__":
    main()
