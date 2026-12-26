"""Vocabulary-size scaling (paper Table 12 left / Figure 3c): per-round time of the serial drafting part vs the
vocabulary size V, K = 31 (block 32), d = 2560, r = 256, M = 128, one request, random weights, CUDA graphs replayed (microseconds per round).  The base
logits [K, V] are an input (the body's output), not timed.  Rows:
  argmax      plain argmax of the K base-logit rows (no serial head), reference
  full_vocab  a serial head adding a full-vocabulary rank-r bias every step (the DSpark / Domino family, O(V r) per
              step): s_j = gated update from (previous token code, slot), bias = W s_j (V x r), draft = argmax(b_j + bias)
  chain       the DSpruce (chain), dspruce.serial.SerialDraft.chain (torch ops in one CUDA graph; the HF host-loop path)
  chain_beam1 the DSpruce (chain) as the tables run it: dspruce.beam.FusedTreeBuilder with beam 1 and K nodes (pipeg1)
  tree        the DSpruce construction, dspruce.beam.FusedTreeBuilder (beam 8, 64 nodes; the kernel version of
              $DSPRUCE_BEAM_IMPL: 3 = HF tables, 5 = vLLM tables; bf16 logits with 4 / 5, as vllm_tree)
  chain_fused the DSpruce (chain) as one Triton kernel (dspruce.chain_fused.rf_chain_fused; the vLLM path; needs vllm_chain)
  DSPRUCE_BEAM_IMPL=3 python eval/ablation/vocab_scaling.py [--vocabs 32768,65536,131072,151936,262144] --out <json>
"""
import argparse
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from dspruce.serial import SerialDraft  # noqa: E402
from dspruce.head import DSpruceHead  # noqa: E402
from dspruce.beam import FusedTreeBuilder  # noqa: E402


def graph_time(fn, n=200):
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(s)
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    for _ in range(10):
        g.replay()
    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize()
    a.record()
    for _ in range(n):
        g.replay()
    b.record()
    torch.cuda.synchronize()
    return a.elapsed_time(b) / n * 1000.0


class FullVocabHead:
    """Serial head with a full-vocabulary rank-r bias per step (synthetic weights)."""

    def __init__(self, V, d, K, r, dev):
        g = torch.Generator(device="cpu").manual_seed(1)
        self.code = (torch.randn(V, r, generator=g) * 0.02).to(dev, torch.bfloat16)
        self.Wu = (torch.randn(r, d, generator=g) * 0.02).to(dev, torch.bfloat16)
        self.Wg = (torch.randn(r, r, generator=g) * 0.05).to(dev, torch.bfloat16)
        self.Wo = (torch.randn(V, r, generator=g) * 0.02).to(dev, torch.bfloat16)
        self.K = K

    def __call__(self, u, base, first):
        hr = u.to(torch.bfloat16) @ self.Wu.T                                   # [K, r]
        s = torch.zeros(self.Wg.shape[0], device=u.device, dtype=torch.bfloat16)
        prev = first.view(1)
        out = []
        for j in range(self.K):
            x = self.code.index_select(0, prev)[0] + hr[j]
            a = torch.sigmoid(x @ self.Wg.T)
            s = a * s + (1 - a) * torch.tanh(x)
            z = base[j] + (self.Wo @ s).float()                                 # [V]: the full-vocabulary step
            prev = z.argmax().view(1)
            out.append(prev)
        return torch.cat(out)


def safe(fn):
    try:
        return round(graph_time(fn), 1)
    except Exception as e:  # noqa: BLE001
        return f"{type(e).__name__}: {str(e)[:120]}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vocabs", default="32768,65536,131072,151936,262144")
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--budget", type=int, default=64)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    dev = torch.device("cuda")
    d, K, r, M = 2560, 31, 256, 128
    print(json.dumps({"K": K, "d": d, "r": r, "M": M, "beam": args.beam, "budget": args.budget,
                      "DSPRUCE_BEAM_IMPL": os.environ.get("DSPRUCE_BEAM_IMPL", "3"),
                      "torch": torch.__version__, "gpu": torch.cuda.get_device_name()}), flush=True)
    rows = []
    for V in [int(v) for v in args.vocabs.split(",")]:
        torch.manual_seed(0)
        E = torch.randn(V, d, device=dev) * 0.02
        head = DSpruceHead("RF", d, V, K, r, M).to(dev)
        torch.nn.init.normal_(head.U.weight, std=0.05)
        rf = SerialDraft(head, E, K, dev, graph=False)
        tree = FusedTreeBuilder(rf, K, V, dev, args.beam, args.budget, graph=False)
        chain1 = FusedTreeBuilder(rf, K, V, dev, 1, K, graph=False)      # beam 1, K nodes: the chain of pipeg1 / vLLM tree
        fv = FullVocabHead(V, d, K, r, dev)
        u = torch.randn(K, d, device=dev)
        base = (u @ E.T).float() * 30
        # the builders' input as in each path: float32 logits (HF pipe; vLLM with builders 1-3), bf16 logits with the
        # builders 4 / 5 (vllm_tree: no float32 copy)
        tb = base.to(torch.bfloat16) if os.environ.get("DSPRUCE_BEAM_IMPL", "3") in ("4", "5") else base
        first = torch.randint(0, V, (), device=dev)
        zeros, tau0 = torch.zeros_like(base), torch.zeros((), device=dev)
        row = {"V": V,
               "argmax": safe(lambda: base.argmax(-1)),
               "full_vocab": safe(lambda: fv(u, base, first)),
               "chain": safe(lambda: rf.chain(u, base, zeros, tau0, first)),
               "chain_beam1": safe(lambda: chain1.build(u, tb, first)),
               "tree": safe(lambda: tree.build(u, tb, first))}
        try:
            from dspruce.chain_fused import rf_chain_fused
            from dspruce.vllm_chain import RFChain
            chain = RFChain(head.to(torch.bfloat16), E.to(torch.bfloat16))
            ub, bb = u.to(torch.bfloat16)[None], base.to(torch.bfloat16)[None]
            row["chain_fused"] = safe(lambda: rf_chain_fused(chain, ub, bb, first.view(1)))
        except Exception as e:  # noqa: BLE001  (vLLM env not available)
            row["chain_fused"] = f"n/a ({type(e).__name__}: {str(e)[:80]})"
        rows.append(row)
        print(json.dumps(row), flush=True)
        del E, head, rf, tree, fv
        torch.cuda.empty_cache()
    json.dump(rows, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
