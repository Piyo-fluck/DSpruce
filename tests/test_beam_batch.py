"""GPU test: dspruce.beam_batch.BatchedFusedTreeBuilder == dspruce.beam.FusedTreeBuilder.build per request (tokens, depths,
parents exactly), eager and replayed from a CUDA graph on new inputs, with a real DSpruce head (K=31) and the target's
LM head.  Batches 1 / 3 / 8, beam 8 x 63 nodes (the tree) and beam 1 x 31 nodes (the chain).  Both builders run the
same version, DSPRUCE_BEAM_IMPL (default 1 here; 1, 3, 4 or 5, the versions both builders have).  Versions 7 / 8 / 11
are checked against version 5 by tests/test_beam_v11.py.

  python tests/test_beam_batch.py <DSpruce checkpoint> <Qwen3 target dir>
"""
import json
import os
import sys

import torch

os.environ.setdefault("DSPRUCE_BEAM_IMPL", "1")

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspruce.serial import SerialDraft  # noqa: E402
from dspruce.head import head_from_state, load_ckpt  # noqa: E402
from dspruce.beam import FusedTreeBuilder  # noqa: E402
from dspruce.beam_batch import BatchedFusedTreeBuilder  # noqa: E402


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


def main():
    ckpt, target = sys.argv[1:3]
    dev = torch.device("cuda")
    E = lm_head(target).to(dev, torch.bfloat16)
    V, d = E.shape
    K = 31
    st = load_ckpt(ckpt)
    head = head_from_state("RF", d, V, K, st["args"], st["head"])
    head.load_state_dict(st["head"])
    rf = SerialDraft(head.to(dev, torch.bfloat16).eval(), E, K, dev, graph=False)
    g = torch.Generator(device=dev).manual_seed(0)
    ok = True
    for beam, budget in ((8, 63), (1, 31)):
        ref = FusedTreeBuilder(rf, K, V, dev, beam, budget)
        bat = BatchedFusedTreeBuilder(rf, K, V, dev, beam, budget, max_bs=8)
        for bs in (1, 3, 8):
            def inputs():
                u = (torch.randn(bs, K, d, device=dev, generator=g) * 2).to(torch.bfloat16)
                base = (u @ E.T).to(torch.bfloat16)                       # as the draft's base logits
                first = torch.randint(0, 150000, (bs,), device=dev, generator=g)
                return u, base, first

            def reference(u, base, first):
                out = torch.zeros(bs, 3, budget + 1, dtype=torch.long, device=dev)
                for b in range(bs):
                    tk, pa, de, _, _ = ref.build(u[b], base[b].float(), first[b])
                    out[b, 0, 1:], out[b, 1, 1:], out[b, 2, 1:] = tk, de, pa + 1
                return out
            u, base, first = inputs()
            tree = torch.zeros(bs, 3, budget + 1, dtype=torch.long, device=dev)
            bat.build_into(u, base, first, tree)
            eager_ok = torch.equal(tree, reference(u, base, first))
            # CUDA graph: capture on static buffers, replay on new inputs
            su, sb, sf = u.clone(), base.clone(), first.clone()
            st_tree = torch.zeros_like(tree)
            s = torch.cuda.Stream()
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for _ in range(2):
                    bat.build_into(su, sb, sf, st_tree)
            torch.cuda.current_stream().wait_stream(s)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                bat.build_into(su, sb, sf, st_tree)
            u2, base2, first2 = inputs()
            su.copy_(u2)
            sb.copy_(base2)
            sf.copy_(first2)
            graph.replay()
            torch.cuda.synchronize()
            graph_ok = torch.equal(st_tree, reference(u2, base2, first2))
            ok &= eager_ok and graph_ok
            # timing: one batched build vs bs sequential builds
            for _ in range(3):
                graph.replay()
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
            for _ in range(20):
                graph.replay()
            e1.record()
            torch.cuda.synchronize()
            t_graph = e0.elapsed_time(e1) / 20
            e0.record()
            for _ in range(5):
                reference(u2, base2, first2)
            e1.record()
            torch.cuda.synchronize()
            t_seq = e0.elapsed_time(e1) / 5
            print(f"beam {beam} nodes {budget} bs {bs}: eager == per-request {eager_ok}, graph replay == per-request "
                  f"{graph_ok}; batched graph {t_graph:.3f} ms vs per-request eager loop {t_seq:.3f} ms", flush=True)
    print("ALL OK" if ok else "MISMATCH")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
