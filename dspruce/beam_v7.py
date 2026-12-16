"""DSpruce tree builder, version 7: the same trees as version 5, cheaper per round at small batches.

In SGLang at batch 1 (budget 63) the draft stage dominates the round-time difference to MFD; the tree step alone was
about 0.9 ms with version 5.
Version 7 keeps the full-vocabulary head and version 5's arithmetic, and removes work around it:

  _beam_kernel_v7   version 4's beam kernel (one program per request) with
                    - the parents' states and tokens of the next beam taken from registers (a one-hot product for the
                      states, exact in fp32 'ieee'; a masked sum for the tokens) instead of the S_SCR / OUT_TOK round
                      trip through global memory and its two barriers per depth
                    - DSPRUCE_PF = 1 (off by default; slower): depth j + 1's beam-independent inputs (projections, shortlist ids, the gathered E U rows,
                      shortlist logits, off-shortlist best, log Z of the rest) loaded while depth j's picks run
  _select_kernel_v7 BatchedFusedTreeBuilder._select (about a dozen torch kernels) as one program per request: the
                    top-N candidates by (score, then shallower) as fp64 keys, ordered by depth then score, parents
                    mapped to tree positions

Same trees as version 5 up to candidates whose fp64 keys are exactly equal (torch.topk leaves their order open; here
the lower candidate index first).  The preprocessing (top-(m+1), log-sum-exp, projections) is version 5's.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _key(x, idx, n: tl.constexpr):
    """float x and index idx -> int64 key: larger x first, then the lower index (one max gives both)."""
    b = x.to(tl.int32, bitcast=True)
    k = b ^ ((b >> 31) & 0x7FFFFFFF)                    # order-preserving int32 of the float
    return (k.to(tl.int64) << 32) + (n - 1 - idx).to(tl.int64)


@triton.jit
def _unkey(key, n: tl.constexpr):
    k = (key >> 32).to(tl.int32)
    b = k ^ ((k >> 31) & 0x7FFFFFFF)
    return b.to(tl.float32, bitcast=True), (n - 1 - (key & 0xFFFFFFFF)).to(tl.int32)


@triton.jit
def _beam_kernel_v7(GI, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR,
                    K: tl.constexpr, B: tl.constexpr, BP: tl.constexpr, M: tl.constexpr, R: tl.constexpr,
                    PF: tl.constexpr):
    NEG = float("-inf")
    b = tl.program_id(0)                        # request b of the batch: its own inputs / outputs
    GI += b * K * 2 * R
    BSL += b * K * M
    SL += b * K * M
    OVAL += b * K
    OIDX += b * K
    LSEO += b * K
    FIRST += b
    OUT_TOK += b * K * B * B
    OUT_C += b * K * B * B
    OUT_PAR += b * K * B * B
    rb = tl.arange(0, BP)                       # beam rows (padded to BP >= 16 for tl.dot)
    rr = tl.arange(0, R)
    rm = tl.arange(0, M)
    cb = tl.arange(0, B)                        # children per entry
    live = rb < B
    fidx = rb[:, None] * B + cb[None, :]                                # [BP, B] flat child index
    first = tl.load(FIRST)
    tok = tl.zeros([BP], tl.int64) + first
    C = tl.where(rb == 0, 0.0, NEG)
    node = tl.full([BP], -1, tl.int64)
    s = tl.zeros([BP, R], tl.float32)
    # depth 0's beam-independent inputs (PF = 1: then each next depth's, loaded during the current depth's picks)
    gh = tl.load(GI + rr)
    ih = tl.load(GI + R + rr)
    slj = tl.load(SL + rm)
    ew = tl.load(EU + slj[:, None] * R + rr[None, :])
    bsl = tl.load(BSL + rm)
    oval = tl.load(OVAL)
    oidx = tl.load(OIDX)
    lseo = tl.load(LSEO)
    for j in range(K):
        if PF == 0:
            gh = tl.load(GI + j * 2 * R + rr)
            ih = tl.load(GI + j * 2 * R + R + rr)
            slj = tl.load(SL + j * M + rm)
            ew = tl.load(EU + slj[:, None] * R + rr[None, :])
            bsl = tl.load(BSL + j * M + rm)
            oval = tl.load(OVAL + j)
            oidx = tl.load(OIDX + j)
            lseo = tl.load(LSEO + j)
        cg = tl.load(CG + tok[:, None] * R + rr[None, :]).to(tl.float32)   # bf16 tables, fp32 math (as v4)
        ci = tl.load(CI + tok[:, None] * R + rr[None, :]).to(tl.float32)
        a = tl.sigmoid(cg + gh[None, :])
        s = a * s + (1.0 - a) * (2.0 * tl.sigmoid(2.0 * (ci + ih[None, :])) - 1.0)
        acc = tl.dot(s.to(tl.bfloat16), tl.trans(ew))                   # [BP, M], as v4
        vals = bsl[None, :] + acc
        if PF == 1:                                                     # depth j + 1's inputs (clamped at K - 1)
            jn = tl.minimum(j + 1, K - 1)
            gh = tl.load(GI + jn * 2 * R + rr)
            ih = tl.load(GI + jn * 2 * R + R + rr)
            slj = tl.load(SL + jn * M + rm)
            ew = tl.load(EU + slj[:, None] * R + rr[None, :])
            bsl_n = tl.load(BSL + jn * M + rm)
            oval_n = tl.load(OVAL + jn)
            oidx_n = tl.load(OIDX + jn)
            lseo_n = tl.load(LSEO + jn)
        mx = tl.maximum(tl.max(vals, 1), lseo)
        Z = mx + tl.log(tl.sum(tl.exp(vals - mx[:, None]), 1) + tl.exp(lseo - mx))
        lo = oval - Z                                                   # [BP] the off-shortlist candidate
        lk = _key(vals - Z[:, None], rm[None, :], M)                    # [BP, M]
        top = tl.topk(lk, B)                                            # [BP, B] (v3 / v4: B > 1)
        sv, si = _unkey(top, M)
        p = tl.sum((sv >= lo[:, None]).to(tl.int32), 1)
        sel_prev = (cb[None, :, None] - 1) == cb[None, None, :]
        sv_prev = tl.sum(tl.where(sel_prev, sv[:, None, :], 0.0), 2)
        si_prev = tl.sum(tl.where(sel_prev, si[:, None, :], 0), 2)
        t_sl = tl.load(SL + j * M + si)
        t_slp = tl.load(SL + j * M + si_prev)
        col = cb[None, :]
        ctop = tl.where(col < p[:, None], sv, tl.where(col == p[:, None], lo[:, None], sv_prev))
        ctok = tl.where(col < p[:, None], t_sl, tl.where(col == p[:, None], oidx, t_slp))
        child = tl.where(live[:, None], C[:, None] + ctop, NEG)        # [BP, B]
        base = j * B * B
        optr = base + fidx
        omask = live[:, None] & (cb[None, :] < B)
        tl.store(OUT_TOK + optr, ctok, mask=omask)
        tl.store(OUT_C + optr, child, mask=omask)
        tl.store(OUT_PAR + optr, node[:, None] + tl.zeros([BP, B], tl.int64), mask=omask)
        fk = tl.reshape(_key(child, fidx, BP * B), [BP * B])
        topf = tl.reshape(tl.topk(tl.reshape(fk, [1, BP * B]), B), [B])
        mvb, mib = _unkey(topf, BP * B)
        hit = rb[:, None] == cb[None, :]                                # [BP, B]
        nC = tl.where(rb < B, tl.sum(tl.where(hit, mvb[None, :], 0.0), 1), NEG)
        nf = tl.sum(tl.where(hit, mib[None, :], 0), 1)                  # [BP] flat child index of beam row t
        nrow = nf // B
        ncol = nf - nrow * B
        # v7: the next beam from registers.  Tokens: ctok[nrow, ncol]; states: s[nrow] as a one-hot product (each
        # output = 1 * s + sum of 0 * s: exact in fp32 'ieee'); no global round trip, no barriers
        pick = (rb[None, :, None] == nrow[:, None, None]) & (cb[None, None, :] == ncol[:, None, None])   # [BP, BP, B]
        tok = tl.sum(tl.sum(tl.where(pick, ctok[None, :, :], 0), 2), 1)
        oh = (rb[None, :] == nrow[:, None]).to(tl.float32)              # [BP, BP]
        s = tl.dot(oh, s, input_precision="ieee")
        C = nC
        node = (base + nf).to(tl.int64)
        if PF == 1:
            bsl = bsl_n
            oval = oval_n
            oidx = oidx_n
            lseo = lseo_n


@triton.jit
def _dkey(c, depth):
    """score c (fp32) and depth -> int64 key of the fp64 c - 1e-6 depth (version 5's selection key), order-preserving;
    not finite -> the key of -inf."""
    x = c.to(tl.float64) - depth.to(tl.float64) * 1e-6
    fin = (c == c) & (c != float("inf")) & (c != float("-inf"))
    x = tl.where(fin, x, float("-inf"))
    bits = x.to(tl.int64, bitcast=True)
    return bits ^ ((bits >> 63) & 0x7FFFFFFFFFFFFFFF)


@triton.jit
def _select_kernel_v7(CC, CTOK, CPAR, TREE, IDX, POS, NC: tl.constexpr, NCP: tl.constexpr, N: tl.constexpr,
                      NP: tl.constexpr, BB: tl.constexpr):
    b = tl.program_id(0)
    CC += b * NC
    CTOK += b * NC
    CPAR += b * NC
    POS += b * NC
    IDX += b * NP
    W: tl.constexpr = N + 1
    TREE += b * 3 * W
    i = tl.arange(0, NCP)
    valid = i < NC
    c = tl.load(CC + i, mask=valid, other=float("-inf"))
    k = _dkey(c, i // BB + 1)
    LOW = -9223372036854775807
    k = tl.where(valid, k, LOW)
    top = tl.reshape(tl.topk(tl.reshape(k, [1, NCP]), NP), [NP])        # the NP largest keys, largest first
    rn = tl.arange(0, NP)
    T = tl.sum(tl.where(rn == N - 1, top, 0), 0)                        # the N-th largest key
    gt = k > T
    eq = k == T
    ngt = tl.sum(gt.to(tl.int32), 0)
    eqr = tl.cumsum(eq.to(tl.int32), 0)                                 # exact ties at the N-th: lower index first
    sel = gt | (eq & (eqr <= N - ngt))
    cpos = tl.cumsum(sel.to(tl.int32), 0) - 1
    tl.store(IDX + cpos, i, mask=sel)
    tl.debug_barrier()
    ok = rn < N
    ix = tl.load(IDX + rn, mask=ok, other=0)                            # the N selected candidates
    cs = tl.load(CC + ix, mask=ok, other=float("-inf"))
    ds = ix // BB + 1
    ks = _dkey(cs, ds)
    # tree order: by depth, then by key (larger first), then the lower index (version 5: topk order, stable by depth)
    before = (ds[None, :] < ds[:, None]) | ((ds[None, :] == ds[:, None]) & (
        (ks[None, :] > ks[:, None]) | ((ks[None, :] == ks[:, None]) & (ix[None, :] < ix[:, None]))))
    before = before & ok[None, :]
    pos = tl.sum(before.to(tl.int32), 1)                                # [NP] position of selected candidate
    tl.store(POS + ix, pos, mask=ok)
    tl.debug_barrier()
    par = tl.load(CPAR + ix, mask=ok, other=-1)
    ppos = tl.load(POS + tl.maximum(par, 0), mask=ok & (par >= 0), other=-1)
    ppos = tl.where(par >= 0, ppos, -1)
    tk = tl.load(CTOK + ix, mask=ok, other=0)
    tl.store(TREE + 1 + pos, tk, mask=ok)
    tl.store(TREE + W + 1 + pos, ds.to(tl.int64), mask=ok)
    tl.store(TREE + 2 * W + 1 + pos, (ppos + 1).to(tl.int64), mask=ok)


def launch_v7(rf, t, gi, b_sl, sl, o_val, o_idx, lse_off, first, c_tok, c_C, c_par, K, B, BP, warps=8, pf=1):
    bs = gi.shape[0]
    _beam_kernel_v7[(bs,)](gi, b_sl, sl, o_val, o_idx, lse_off, t.EU, t.codeG, t.codeI, first, c_tok, c_C, c_par,
                           K=K, B=B, BP=BP, M=rf.m, R=rf.r, PF=pf, num_warps=warps)


def select_v7(c_tok, c_C, c_par, tree, idx_scr, pos_scr, K, B, N, warps=4):
    """c_* [bs, K B B] (the beam kernel's candidates), tree [bs, 3, 1 + N] (rows 0-2 from column 1 written),
    idx_scr [bs, NP] int32, pos_scr [bs, K B B] int32 scratch."""
    bs = tree.shape[0]
    nc = K * B * B
    assert tree.is_contiguous() and c_C.is_contiguous() and N <= nc
    _select_kernel_v7[(bs,)](c_C, c_tok, c_par, tree, idx_scr, pos_scr, NC=nc, NCP=triton.next_power_of_2(nc),
                             N=N, NP=triton.next_power_of_2(N), BB=B * B, num_warps=warps)
    return tree
