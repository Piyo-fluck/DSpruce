"""Tree builder version 11 (beam_v11: the beam kernel on the B live rows) against version 5.
Inputs: the target's LM head over random drafter states, the K=31 DSpruce head of the checkpoint.
  trees    every variant (TE, TN, SH in {0, 1}; 4 / 8 warps) against version 5: batch 32 (32 requests) and batch 1,
           budgets 15 / 31 / 63; a variant passes with identical trees everywhere
  time     CUDA-graph replays (ms) of the beam kernel of every variant and of version 7 (version 8's kernel), batch
           1 / 4 / 16 / 32; the whole tree step of versions 8 and 11 (best variant)
  out      the fastest passing variant at batch 1, budget 63, as DSPRUCE_TE / DSPRUCE_TN / DSPRUCE_SH / DSPRUCE_WARPS lines in <env file>;
           "PASS v11" when there is one
  python tests/test_beam_v11.py <DSpruce checkpoint> <Qwen3 target dir> <env file>
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspruce.serial import SerialDraft  # noqa: E402
from dspruce.head import head_from_state, load_ckpt  # noqa: E402
from beam_testlib import lm_head, timed  # noqa: E402

VARIANTS = [(te, tn, sh, w) for te in (0, 1) for tn in (0, 1) for sh in (0, 1) for w in (4, 8)]


def vname(v):
    return f"te{v[0]}tn{v[1]}sh{v[2]}w{v[3]}"


def builder(rf, Kt, V, dev, budget, bs, impl, te=1, tn=0, sh=0, w=4):
    from dspruce.beam_batch import BatchedFusedTreeBuilder
    os.environ.update(DSPRUCE_BEAM_IMPL=impl, DSPRUCE_TE=str(te), DSPRUCE_TN=str(tn), DSPRUCE_SH=str(sh), DSPRUCE_WARPS=str(w))
    return BatchedFusedTreeBuilder(rf, Kt, V, dev, 8, budget, bs)


def main():
    from dspruce.beam_pre_v8 import beam_pre_v8
    from dspruce.beam_v7 import launch_v7
    from dspruce.beam_v11 import launch_v11
    ckpt, target, env_file = sys.argv[1:4]
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(0)
    E = lm_head(target).to(dev, torch.bfloat16).contiguous()
    V, d = E.shape
    K = 31
    st = load_ckpt(ckpt)
    head = head_from_state("RF", d, V, K, st["args"], st["head"])
    head.load_state_dict(st["head"])
    rf = SerialDraft(head.to(dev, torch.bfloat16).eval(), E, K, dev, graph=False)
    print(f"target {target}: V {V}, d {d}; head m {rf.m}, r {rf.r}", flush=True)
    u = (torch.randn(32, K, d, device=dev, generator=g) * 2).to(torch.bfloat16)
    base = torch.matmul(u, E.T)
    first = torch.randint(0, 150000, (32,), device=dev, generator=g)

    print("trees v11 vs v5", flush=True)
    good = {v: True for v in VARIANTS}
    for bs in (32, 1):
        for budget in (15, 31, 63):
            Kt = min(K, budget)
            uk, bk, fk = u[:bs, :Kt].contiguous(), base[:bs, :Kt].contiguous(), first[:bs].contiguous()
            t5 = torch.zeros(bs, 3, budget + 1, dtype=torch.long, device=dev)
            builder(rf, Kt, V, dev, budget, bs, "5").build_into(uk, bk, fk, t5)
            res = []
            for v in VARIANTS:
                tr = torch.zeros_like(t5)
                builder(rf, Kt, V, dev, budget, bs, "11", *v).build_into(uk, bk, fk, tr)
                same = sum(bool(torch.equal(t5[b, :, 1:], tr[b, :, 1:])) for b in range(bs))
                good[v] &= same == bs
                res.append(f"{vname(v)} {same}/{bs}")
            print(f"  bs {bs:2d} budget {budget:2d}: " + "  ".join(res), flush=True)

    print("time (ms, graph replays): beam kernel", flush=True)
    best = None
    for bs, budget in ((1, 63), (1, 31), (4, 63), (16, 15), (16, 7), (32, 15), (32, 7)):
        Kt = min(K, budget)
        uk, bk, fk = u[:bs, :Kt].contiguous(), base[:bs, :Kt].contiguous(), first[:bs].contiguous()
        b8 = builder(rf, Kt, V, dev, budget, bs, "8", w=8)
        t4, gi, b_sl, sl, o_val, o_idx, lse = beam_pre_v8(rf, uk, bk, b8.pre8)
        t = {"v7": timed(lambda: launch_v7(rf, t4, gi, b_sl, sl, o_val, o_idx, lse, fk, b8.c_tok, b8.c_C, b8.c_par,
                                            Kt, 8, b8.BP, 8, 0))}
        for v in VARIANTS:
            t[vname(v)] = timed(lambda: launch_v11(rf, t4, gi, b_sl, sl, o_val, o_idx, lse, fk, b8.c_tok,
                                                    b8.c_C, b8.c_par, b8.s_scr, Kt, 8, v[3], v[0], v[1], v[2]))
        if best is None:                                        # batch 1, budget 63
            ok = [v for v in VARIANTS if good[v]]
            best = min(ok, key=lambda v: t[vname(v)]) if ok else None
        print(f"  bs {bs:2d} budget {budget:2d}: " + "  ".join(f"{k} {x:.3f}" for k, x in t.items()), flush=True)
    print("time (ms, graph replays): whole tree step (LM head + build)", flush=True)
    for bs, budget in ((1, 63), (1, 31), (4, 63), (16, 15), (32, 15)):
        if best is None:
            break
        Kt = min(K, budget)
        uk, fk = u[:bs, :Kt].contiguous(), first[:bs].contiguous()
        bk = torch.empty(bs, Kt, V, dtype=torch.bfloat16, device=dev)
        a, c = uk.view(-1, d), bk.view(-1, V)
        tr = torch.zeros(bs, 3, budget + 1, dtype=torch.long, device=dev)
        b8 = builder(rf, Kt, V, dev, budget, bs, "8", w=8)
        b11 = builder(rf, Kt, V, dev, budget, bs, "11", *best)
        os.environ["DSPRUCE_BEAM_IMPL"] = "8"
        s8 = timed(lambda: (torch.matmul(a, E.T, out=c), b8.build_into(uk, bk, fk, tr)))
        os.environ["DSPRUCE_BEAM_IMPL"] = "11"
        s11 = timed(lambda: (torch.matmul(a, E.T, out=c), b11.build_into(uk, bk, fk, tr)))
        print(f"  bs {bs:2d} budget {budget:2d}: step_v8 {s8:.3f}  step_v11 {s11:.3f}", flush=True)
    passing = [vname(v) for v in VARIANTS if good[v]]
    print(f"variants with identical trees: {passing}", flush=True)
    if best is not None:
        with open(env_file, "w") as f:
            f.write(f"DSPRUCE_TE={best[0]}\nZTREE_TN={best[1]}\nZTREE_SH={best[2]}\nZTREE_WARPS={best[3]}\n")
        print(f"best at bs 1 / budget 63: {vname(best)} -> {env_file}", flush=True)
        print("PASS v11", flush=True)
    else:
        print("FAIL v11", flush=True)


if __name__ == "__main__":
    main()
