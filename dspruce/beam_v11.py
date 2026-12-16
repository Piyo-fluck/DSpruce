"""DSpruce tree builder, version 11: version 8 with the beam kernel on the B live beam rows only
(DSPRUCE_BEAM_IMPL=11; the preprocessing is version 8's, the selection kernel version 7's).

Nsight Compute on version 7's kernel (batch 1, budget 63): instruction-bound (one CTA, IPC 1.65, about 29k
warp instructions per depth, memory 0.4% busy); 28% of the instructions in tl.topk's bitonic network, 10% in sigmoid,
7% in the one-hot fp32 product; and every element-wise step ran on 16 rows for B = 8 beams (tl.dot needs 16).  Here:

  rows       the state, gathers, gates, shortlist logits, softmax, per-entry selection and next-beam selection on the
             B rows; only the shortlist product is padded: the B state rows interleaved with zero rows (tl.join) into
             one [2B, R] x [R, M] tensor-core product, the B real rows taken back (tl.split)
  SH = 0 / 1 the next beam's states: through a per-request scratch row block and one barrier (as versions 1-7) /
             a masked sum over the B candidate rows in registers (one non-zero term per output: exact)
  TE, TN     the two selections (0: tl.topk on int64 keys, 1: B rounds of max + lowest index)

Same arithmetic per element as version 7 (the shortlist product of each real row has the same operands and the same
reduction over R; the padding rows are zeros), so the same trees as version 7 (= version 5), checked by tests/test_beam_v11.py.
"""
from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _key(x, idx, n: tl.constexpr):
    b = x.to(tl.int32, bitcast=True)
    k = b ^ ((b >> 31) & 0x7FFFFFFF)
    return (k.to(tl.int64) << 32) + (n - 1 - idx).to(tl.int64)


@triton.jit
def _unkey(key, n: tl.constexpr):
    k = (key >> 32).to(tl.int32)
    b = k ^ ((k >> 31) & 0x7FFFFFFF)
    return b.to(tl.float32, bitcast=True), (n - 1 - (key & 0xFFFFFFFF)).to(tl.int32)


@triton.jit
def _beam_kernel_v11(GI, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR, S_SCR,
                     K: tl.constexpr, B: tl.constexpr, SROWS: tl.constexpr, M: tl.constexpr, R: tl.constexpr,
                     TE: tl.constexpr, TN: tl.constexpr, SH: tl.constexpr):
    NEG = float("-inf")
    b = tl.program_id(0)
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
    S_SCR += b * SROWS * R
    rb = tl.arange(0, B)                        # beam rows (no padding)
    rr = tl.arange(0, R)
    rm = tl.arange(0, M)
    cb = tl.arange(0, B)
    fidx = rb[:, None] * B + cb[None, :]                                # [B, B] flat child index
    first = tl.load(FIRST)
    tok = tl.zeros([B], tl.int64) + first
    C = tl.where(rb == 0, 0.0, NEG)
    node = tl.full([B], -1, tl.int64)
    s = tl.zeros([B, R], tl.float32)
    zpad = tl.zeros([B, R], tl.bfloat16)
    for j in range(K):
        gh = tl.load(GI + j * 2 * R + rr)
        ih = tl.load(GI + j * 2 * R + R + rr)
        slj = tl.load(SL + j * M + rm)
        ew = tl.load(EU + slj[:, None] * R + rr[None, :])              # [M, R] bf16
        bsl = tl.load(BSL + j * M + rm)
        oval = tl.load(OVAL + j)
        oidx = tl.load(OIDX + j)
        lseo = tl.load(LSEO + j)
        cg = tl.load(CG + tok[:, None] * R + rr[None, :]).to(tl.float32)
        ci = tl.load(CI + tok[:, None] * R + rr[None, :]).to(tl.float32)
        a = tl.sigmoid(cg + gh[None, :])
        s = a * s + (1.0 - a) * (2.0 * tl.sigmoid(2.0 * (ci + ih[None, :])) - 1.0)
        # the shortlist product on 2B rows: row 2i = beam row i, row 2i + 1 = zeros
        s2 = tl.reshape(tl.permute(tl.join(s.to(tl.bfloat16), zpad), (0, 2, 1)), [2 * B, R])
        acc2 = tl.dot(s2, tl.trans(ew))                                 # [2B, M]
        acc, _ = tl.split(tl.permute(tl.reshape(acc2, [B, 2, M]), (0, 2, 1)))
        vals = bsl[None, :] + acc                                       # [B, M]
        mx = tl.maximum(tl.max(vals, 1), lseo)
        Z = mx + tl.log(tl.sum(tl.exp(vals - mx[:, None]), 1) + tl.exp(lseo - mx))
        lo = oval - Z
        lv = vals - Z[:, None]
        col = cb[None, :]
        if TE == 0:
            lk = _key(lv, rm[None, :], M)
            top = tl.topk(lk, B)
            sv, si = _unkey(top, M)
            p = tl.sum((sv >= lo[:, None]).to(tl.int32), 1)
            sel_prev = (cb[None, :, None] - 1) == cb[None, None, :]
            sv_prev = tl.sum(tl.where(sel_prev, sv[:, None, :], 0.0), 2)
            si_prev = tl.sum(tl.where(sel_prev, si[:, None, :], 0), 2)
            t_sl = tl.load(SL + j * M + si)
            t_slp = tl.load(SL + j * M + si_prev)
            ctop = tl.where(col < p[:, None], sv, tl.where(col == p[:, None], lo[:, None], sv_prev))
            ctok = tl.where(col < p[:, None], t_sl, tl.where(col == p[:, None], oidx, t_slp))
        else:
            off_used = rb < 0
            ctop = tl.full([B, B], NEG, tl.float32)
            ctok = tl.zeros([B, B], tl.int64)
            rest = lv
            for t in tl.static_range(B):
                m1 = tl.max(rest, 1)
                i1 = tl.min(tl.where(rest == m1[:, None], rm[None, :], M), 1)
                take_off = (~off_used) & (lo > m1)
                t_in = tl.load(SL + j * M + i1)
                ctop = tl.where(col == t, tl.where(take_off, lo, m1)[:, None], ctop)
                ctok = tl.where(col == t, tl.where(take_off, oidx, t_in)[:, None], ctok)
                rest = tl.where((rm[None, :] == i1[:, None]) & (~take_off)[:, None], NEG, rest)
                off_used = off_used | take_off
        child = C[:, None] + ctop                                       # [B, B]
        base = j * B * B
        optr = base + fidx
        tl.store(OUT_TOK + optr, ctok)
        tl.store(OUT_C + optr, child)
        tl.store(OUT_PAR + optr, node[:, None] + tl.zeros([B, B], tl.int64))
        hit = rb[:, None] == cb[None, :]
        if TN == 0:
            fk = tl.reshape(_key(child, fidx, B * B), [B * B])
            topf = tl.reshape(tl.topk(tl.reshape(fk, [1, B * B]), B), [B])
            mvb, mib = _unkey(topf, B * B)
        else:
            mvb = tl.full([B], NEG, tl.float32)
            mib = tl.zeros([B], tl.int32)
            restc = child
            for t in tl.static_range(B):
                mv = tl.max(tl.max(restc, 1), 0)
                mi = tl.min(tl.min(tl.where(restc == mv, fidx, B * B), 1), 0)
                mvb = tl.where(cb == t, mv, mvb)
                mib = tl.where(cb == t, mi, mib)
                restc = tl.where(fidx == mi, NEG, restc)
        nC = tl.sum(tl.where(hit, mvb[None, :], 0.0), 1)               # [B]
        nf = tl.sum(tl.where(hit, mib[None, :], 0), 1)                  # [B] flat child index of beam row t
        nrow = nf // B
        ncol = nf - nrow * B
        pick = (rb[None, :, None] == nrow[:, None, None]) & (cb[None, None, :] == ncol[:, None, None])
        tok = tl.sum(tl.sum(tl.where(pick, ctok[None, :, :], 0), 2), 1)
        if SH == 0:
            tl.store(S_SCR + rb[:, None] * R + rr[None, :], s)
            tl.debug_barrier()
            s = tl.load(S_SCR + nrow[:, None] * R + rr[None, :])
            tl.debug_barrier()                                          # loads done before the next depth's store
        else:
            s = tl.sum(tl.where((rb[None, :] == nrow[:, None])[:, :, None], s[None, :, :], 0.0), 1)
        C = nC
        node = (base + nf).to(tl.int64)


def launch_v11(rf, t, gi, b_sl, sl, o_val, o_idx, lse_off, first, c_tok, c_C, c_par, s_scr, K, B, warps=4, te=1,
               tn=0, sh=0):
    bs = gi.shape[0]
    assert s_scr.is_contiguous() and s_scr.shape[1] >= B and s_scr.shape[2] == rf.r
    _beam_kernel_v11[(bs,)](gi, b_sl, sl, o_val, o_idx, lse_off, t.EU, t.codeG, t.codeI, first, c_tok, c_C, c_par,
                            s_scr, K=K, B=B, SROWS=s_scr.shape[1], M=rf.m, R=rf.r, TE=te, TN=tn, SH=sh,
                            num_warps=warps)
