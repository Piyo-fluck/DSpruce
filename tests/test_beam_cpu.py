"""CPU check (TRITON_INTERPRET=1) that tree builder versions 7 and 11 build version 5's trees: small random heads (V 2000,
d 32, r 64, m 16), K 6 / 12, beam 8, budgets 7 / 15 / 40 / 63, batch 1 / 3, version 7 with prefetch on / off, version 11 with its defaults (TE 0, TN 0, SH 1) and with TE 1, TN 1,
SH 0; version 8's preprocessing against torch.topk / logsumexp.  The GPU checks with the
real heads are test_beam_v11.py and test_beam_batch.py.
  TRITON_INTERPRET=1 python tests/test_beam_cpu.py
"""
import os
import sys
import types

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from dspruce.beam_batch import BatchedFusedTreeBuilder  # noqa: E402


def fake_rf(V, d, r, m, gen):
    f = lambda *s: torch.randn(*s, generator=gen)  # noqa: E731
    return types.SimpleNamespace(m=m, r=r, codeG=f(V, r).contiguous(), codeI=f(V, r).contiguous(),
                                 EU=(f(V, r) * 0.3).contiguous(), Wh=f(r, d) * 0.1, bh=f(r), Wg_h=f(r, r) * 0.1,
                                 bg=f(r), Wi_h=f(r, r) * 0.1, bi=f(r))


def main():
    gen = torch.Generator().manual_seed(0)
    V, d, r, m = 2000, 32, 64, 16
    rf = fake_rf(V, d, r, m, gen)
    ok = True
    for K, budget in ((6, 7), (6, 15), (6, 40), (12, 63)):
        for bs in (1, 3):
            u = torch.randn(bs, K, d, generator=gen)
            base = torch.randn(bs, K, V, generator=gen) * 3
            first = torch.randint(0, V, (bs,), generator=gen)
            out = {}
            for key, impl, pf, te, tn, sh in (("51", "5", "1", "0", "0", "1"), ("71", "7", "1", "0", "0", "1"),
                                              ("70", "7", "0", "0", "0", "1"), ("81", "8", "1", "0", "0", "1"),
                                              ("110", "11", "0", "0", "0", "1"), ("111", "11", "0", "1", "1", "0")):
                os.environ.update(DSPRUCE_BEAM_IMPL=impl, DSPRUCE_PF=pf, DSPRUCE_TE=te, DSPRUCE_TN=tn, DSPRUCE_SH=sh)
                bld = BatchedFusedTreeBuilder(rf, K, V, "cpu", 8, budget, bs)
                tree = torch.zeros(bs, 3, budget + 1, dtype=torch.long)
                bld.build_into(u, base, first, tree)
                out[key] = tree.clone()
            for k in ("71", "70"):
                same = bool(torch.equal(out["51"][:, :, 1:], out[k][:, :, 1:]))
                ok &= same
                print(f"K {K:2d} budget {budget:2d} bs {bs}: v7 pf{k[1]} {'identical' if same else 'DIFFERENT'}",
                      flush=True)
                if not same:
                    print(out["51"][0], out[k][0], sep="\n")
            same8 = sum(bool(torch.equal(out["51"][b, :, 1:], out["81"][b, :, 1:])) for b in range(bs))
            for k, lab in (("110", "TE 0, TN 0, SH 1 (defaults)"), ("111", "TE 1, TN 1, SH 0")):
                same11 = bool(torch.equal(out["51"][:, :, 1:], out[k][:, :, 1:]))
                ok &= same11
                print(f"K {K:2d} budget {budget:2d} bs {bs}: v11 ({lab}) {'identical' if same11 else 'DIFFERENT'}",
                      flush=True)
            print(f"K {K:2d} budget {budget:2d} bs {bs}: v8 identical {same8}/{bs} (reported; log-sum-exp rounding)",
                  flush=True)
    # version 8's preprocessing against torch.topk / logsumexp, several blocks per row, with and without exact ties
    from dspruce.beam_pre_v8 import PreV8
    for V2, rnd in ((7000, False), (7000, True), (2000, True)):
        x = torch.randn(5, V2, generator=gen) * 3
        if rnd:
            x = (x * 2).round() / 2                                     # many exact ties
        p = PreV8(5, V2, m, "cpu")
        b_sl, sl, ov, oi, lo = p.run(x)
        ref = torch.topk(x, m + 1, -1)
        veq = bool(torch.equal(b_sl, ref.values[:, :m])) and bool(torch.equal(ov, ref.values[:, m]))
        bad = 0
        for r in range(5):
            a = set(sl[r].tolist()) | {int(oi[r])}
            bb = set(ref.indices[r].tolist())
            if a != bb and not all(float(x[r, i]) == float(ref.values[r, m]) for i in a ^ bb):
                bad += 1
        lse = torch.logsumexp(x, -1)
        d = (torch.logsumexp(ref.values[:, :m], -1) - lse).clamp(max=-1e-6)
        lerr = (lo - (lse + torch.log(-torch.expm1(d)))).abs().max().item()
        good = veq and bad == 0 and lerr < 1e-4 and int(p.cnt.abs().sum()) == 0
        ok &= good
        print(f"pre v8 V {V2} ties {rnd}: values equal {veq}, id sets beyond ties {bad}, log Z |diff| {lerr:.1e}, "
              f"counter reset {int(p.cnt.abs().sum()) == 0}: {'ok' if good else 'BAD'}", flush=True)
    print("PASS" if ok else "FAIL")


if __name__ == "__main__":
    main()
