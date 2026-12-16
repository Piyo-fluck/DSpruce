"""GPU check of beam_v3 (DSPRUCE_BEAM_IMPL=3, the HF tables' kernel): the version-3 beam kernel builds exactly the
trees of version 1 (tokens, parents, depths, scores; dspruce.beam.FusedTreeBuilder at the HF tables' budgets 16 / 64 / 128 / 256,
beam 8, and the chain, beam 1 x 31; dspruce.beam_batch.BatchedFusedTreeBuilder at batch 4), with the K=31 heads of
Qwen3-4B / Qwen3-8B and inputs from their LM heads, and how long a build takes (CUDA graph replay, so launch overhead
is excluded) for versions 1 and 3 at 8 warps.  The last line is the choice: version 3 only if every tree is identical
to version 1 and it is faster, else version 1.

  python tests/test_beam_impls.py <ckpt> <target dir> [<ckpt> <target dir> ...]
"""
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspruce.serial import SerialDraft  # noqa: E402
from dspruce.head import head_from_state, load_ckpt  # noqa: E402


def lm_head(target):
    from safetensors import safe_open
    idx = os.path.join(target, "model.safetensors.index.json")
    files = sorted(set(json.load(open(idx))["weight_map"].values())) if os.path.exists(idx) else ["model.safetensors"]
    cfg = json.load(open(os.path.join(target, "config.json")))
    want = "model.embed_tokens.weight" if cfg.get("tie_word_embeddings") else "lm_head.weight"
    for fn in files:
        with safe_open(os.path.join(target, fn), "pt") as f:
            if want in f.keys():
                return f.get_tensor(want)
    raise KeyError(want)


def make(impl, warps, cls, *a, **k):
    os.environ["DSPRUCE_BEAM_IMPL"], os.environ["DSPRUCE_WARPS"] = str(impl), str(warps)
    return cls(*a, **k), (impl, warps)


def timed(fn, reps=30):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(2):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(3):
        g.replay()
    torch.cuda.synchronize()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(reps):
        g.replay()
    e1.record()
    torch.cuda.synchronize()
    return e0.elapsed_time(e1) / reps


def main():
    from dspruce.beam import FusedTreeBuilder
    from dspruce.beam_batch import BatchedFusedTreeBuilder
    args = sys.argv[1:]
    dev = torch.device("cuda")
    variants = [(1, 8), (3, 8)]          # version 3 (top-k picks); 4 warps change version 1's own trees
    exact = {v: True for v in variants}
    times = {v: [] for v in variants}
    g = torch.Generator(device=dev).manual_seed(0)
    for ckpt, target in zip(args[::2], args[1::2]):
        E = lm_head(target).to(dev, torch.bfloat16)
        V, d = E.shape
        K = 31
        st = load_ckpt(ckpt)
        head = head_from_state("RF", d, V, K, st["args"], st["head"])
        head.load_state_dict(st["head"])
        rf = SerialDraft(head.to(dev, torch.bfloat16).eval(), E, K, dev, graph=False)
        name = os.path.basename(os.path.dirname(ckpt))
        for beam, budget in ((8, 16), (8, 64), (8, 128), (8, 256), (1, 31)):
            u = (torch.randn(4, K, d, device=dev, generator=g) * 2).to(torch.bfloat16)
            base = (u @ E.T).float()
            first = torch.randint(0, 150000, (4,), device=dev, generator=g)
            outs = {}
            for v in variants:
                bld, _ = make(v[0], v[1], FusedTreeBuilder, rf, K, V, dev, beam, budget)
                outs[v] = [tuple(x.clone() for x in bld.build(u[b], base[b], first[b])[:4]) for b in range(4)]
                times[v].append(timed(lambda: bld.build(u[0], base[0], first[0])))
            ref = outs[(1, 8)]
            for v in variants:
                same = all(all(torch.equal(a, b) for a, b in zip(x, y)) for x, y in zip(outs[v], ref))
                exact[v] &= same
            print(f"{name} beam {beam} nodes {budget}: " + "  ".join(
                f"v{v[0]}/w{v[1]} {times[v][-1]:.3f} ms{'' if all(all(torch.equal(a, b) for a, b in zip(x, y)) for x, y in zip(outs[v], ref)) else ' DIFFERENT'}"
                for v in variants), flush=True)
        # batched (SGLang): batch 4, the tree
        for beam, budget in ((8, 63), (1, 31)):
            u = (torch.randn(4, K, d, device=dev, generator=g) * 2).to(torch.bfloat16)
            base = (u @ E.T).to(torch.bfloat16)
            first = torch.randint(0, 150000, (4,), device=dev, generator=g)
            trees = {}
            for v in variants:
                bld, _ = make(v[0], v[1], BatchedFusedTreeBuilder, rf, K, V, dev, beam, budget, 4)
                t = torch.zeros(4, 3, budget + 1, dtype=torch.long, device=dev)
                bld.build_into(u, base, first, t)
                trees[v] = t.clone()
                times[v].append(timed(lambda: bld.build_into(u, base, first, t)))
            for v in variants:
                exact[v] &= torch.equal(trees[v], trees[(1, 8)])
            print(f"{name} batched x4 beam {beam} nodes {budget}: " + "  ".join(
                f"v{v[0]}/w{v[1]} {times[v][-1]:.3f} ms{'' if torch.equal(trees[v], trees[(1, 8)]) else ' DIFFERENT'}"
                for v in variants), flush=True)
    mean = {v: sum(t) / len(t) for v, t in times.items()}
    print("mean build time: " + "  ".join(f"v{v[0]}/w{v[1]} {mean[v]:.3f} ms exact={exact[v]}" for v in variants))
    ok = [v for v in variants if exact[v] and v[0] == 3 and mean[v] < mean[(1, 8)]]
    best = min(ok, key=lambda v: mean[v]) if ok else (1, 8)
    print(f"CHOICE impl={best[0]} warps={best[1]}")


if __name__ == "__main__":
    main()
