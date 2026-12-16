"""v4 (beam_v4: chain_fused technique, bf16 tables) against v3 (the HF tables' kernel): build time (CUDA graph replay)
and how often the trees agree (identical trees; node overlap = shared (depth, token, parent-token-path) nodes / N),
with the K=31 heads of Qwen3-4B / 8B and inputs from their LM heads.  v4 rounds differently (bf16 tables and state in
the correction product), so exact equality is not expected; the decoding check is the tau of real runs.

  python tests/beam_testlib.py <ckpt> <target dir> [<ckpt> <target dir>]
(also the helpers lm_head / timed of the other GPU tests)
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


def nodes(tok, par):
    """node -> its root path of tokens (a node's identity independent of the order)."""
    out, path = set(), {}
    for i in range(len(tok)):
        p = par[i]
        path[i] = (path[p] if p >= 0 else ()) + (tok[i],)
        out.add(path[i])
    return out


def main():
    from dspruce.beam import FusedTreeBuilder
    from dspruce.beam_batch import BatchedFusedTreeBuilder
    args = sys.argv[1:]
    dev = torch.device("cuda")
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
        for beam, budget in ((8, 64), (8, 128), (8, 256), (1, 31)):
            n = 16
            u = (torch.randn(n, K, d, device=dev, generator=g) * 2).to(torch.bfloat16)
            base = (u @ E.T).float()
            first = torch.randint(0, 150000, (n,), device=dev, generator=g)
            res, tm = {}, {}
            for impl in ("3", "4"):
                os.environ["DSPRUCE_BEAM_IMPL"] = impl
                bld = FusedTreeBuilder(rf, K, V, dev, beam, budget)
                res[impl] = [[x.tolist() for x in bld.build(u[b], base[b], first[b])[:2]] for b in range(n)]
                tm[impl] = timed(lambda: bld.build(u[0], base[0], first[0]))
            same = sum(a == b for a, b in zip(res["3"], res["4"]))
            ov = sum(len(nodes(*a) & nodes(*b)) / budget for a, b in zip(res["3"], res["4"])) / n
            print(f"{name} beam {beam} nodes {budget}: build v3 {tm['3']:.3f} ms  v4 {tm['4']:.3f} ms  "
                  f"identical trees {same}/{n}  node overlap {ov:.3f}", flush=True)
        for beam, budget in ((8, 63), (1, 31)):
            u = (torch.randn(4, K, d, device=dev, generator=g) * 2).to(torch.bfloat16)
            base = (u @ E.T).to(torch.bfloat16)
            first = torch.randint(0, 150000, (4,), device=dev, generator=g)
            tm = {}
            for impl in ("3", "4"):
                os.environ["DSPRUCE_BEAM_IMPL"] = impl
                bld = BatchedFusedTreeBuilder(rf, K, V, dev, beam, budget, 4)
                t = torch.zeros(4, 3, budget + 1, dtype=torch.long, device=dev)
                tm[impl] = timed(lambda: bld.build_into(u, base, first, t))
            print(f"{name} batched x4 beam {beam} nodes {budget}: v3 {tm['3']:.3f} ms  v4 {tm['4']:.3f} ms", flush=True)


if __name__ == "__main__":
    main()
