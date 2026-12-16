"""DSpruce tree builder, version 4: beam_v3's tree with chain_fused's per-step
technique (the vLLM chain kernel: 0.21 ms per round against 1.05 ms for v3 at beam 8): bf16 tables (codeG, codeI,
E U), the gate / input projections folded into one matmul outside (A = W_{g,h} W_h2r, c), tanh via sigmoid, and the
shortlist correction as one bf16 tensor-core product over the full state (no state scratch round trip, no 4-chunk
fp32 dots); the per-entry / next-beam top-B by bitonic top-k as v3.  Rounding differs from v1 / v3 (bf16 tables and
state in the product), so trees can differ where candidates nearly tie; verification stays exact.
_beam_kernel_v4: one program per request (batch 1 for the HF / vLLM builders).
beam_pre_v5 (DSPRUCE_BEAM_IMPL=5): the per-round preprocessing over the vocabulary in two passes instead of ~5:
one top-(m + 1) of the bf16 base logits (the first m = the shortlist, the (m + 1)-th = the best entry off it, as
chain_fused) and one fp32 log-sum-exp per row read from bf16 (_row_lse_kernel, as vllm_tree_build); the log-sum-exp
off the shortlist is lse(row) + log(1 - exp(lse(shortlist) - lse(row))) (clamped at 1e-6 of the row's mass: it then
moves log Z by at most 1e-6).  No fp32 copy, scatter or argmax of the [K, V] logits.
"""
from __future__ import annotations

import os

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
def _beam_kernel_v4(GI, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR, S_SCR,
                 K: tl.constexpr, B: tl.constexpr, BP: tl.constexpr, M: tl.constexpr, R: tl.constexpr,
                 RC: tl.constexpr):
    NEG = float("-inf")
    b = tl.program_id(0)                        # request b of the batch: its own inputs / outputs / scratch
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
    S_SCR += b * BP * R
    LOW = -9223372036854775807                          # below every key
    rb = tl.arange(0, BP)                       # beam rows (padded to BP >= 16 for tl.dot)
    rr = tl.arange(0, R)
    rc = tl.arange(0, RC)
    rm = tl.arange(0, M)
    cb = tl.arange(0, B)                        # children per entry
    live = rb < B
    fidx = rb[:, None] * B + cb[None, :]                                # [BP, B] flat child index
    first = tl.load(FIRST)
    tok = tl.zeros([BP], tl.int64) + first
    C = tl.where(rb == 0, 0.0, NEG)
    node = tl.full([BP], -1, tl.int64)
    s = tl.zeros([BP, R], tl.float32)
    for j in range(K):
        gh = tl.load(GI + j * 2 * R + rr)                              # v4: folded projections (chain_fused)
        ih = tl.load(GI + j * 2 * R + R + rr)
        cg = tl.load(CG + tok[:, None] * R + rr[None, :]).to(tl.float32)   # v4: bf16 tables, fp32 math
        ci = tl.load(CI + tok[:, None] * R + rr[None, :]).to(tl.float32)
        a = tl.sigmoid(cg + gh[None, :])
        s = a * s + (1.0 - a) * (2.0 * tl.sigmoid(2.0 * (ci + ih[None, :])) - 1.0)   # tanh as in chain_fused
        tl.store(S_SCR + rb[:, None] * R + rr[None, :], s)              # (for the parents' reshuffle only)
        slj = tl.load(SL + j * M + rm)                                  # [M] token ids of the shortlist
        ew = tl.load(EU + slj[:, None] * R + rr[None, :])              # [M, R] bf16 rows of E U, one gather
        acc = tl.dot(s.to(tl.bfloat16), tl.trans(ew))                   # [BP, M], tensor cores, fp32 accumulate
        vals = tl.load(BSL + j * M + rm)[None, :] + acc                 # [BP, M] corrected shortlist logits
        oval = tl.load(OVAL + j)
        oidx = tl.load(OIDX + j)
        lseo = tl.load(LSEO + j)
        mx = tl.maximum(tl.max(vals, 1), lseo)
        Z = mx + tl.log(tl.sum(tl.exp(vals - mx[:, None]), 1) + tl.exp(lseo - mx))
        lo = oval - Z                                                   # [BP] the off-shortlist candidate
        lk = _key(vals - Z[:, None], rm[None, :], M)                    # [BP, M]
        # v3: the per-entry top-B in one bitonic top-k of the (unique) shortlist keys, then the off-shortlist
        # candidate merged in: version 1 takes it at the first pick t where lo > (t-th largest shortlist value), so
        # it lands at column p = #{t < B: value_t >= lo} and the shortlist picks after it shift by one column
        if B > 1:                                                       # Triton 3.7: no top-k with k = 1
            top = tl.topk(lk, B)                                            # [BP, B] keys, largest first
            sv, si = _unkey(top, M)
            p = tl.sum((sv >= lo[:, None]).to(tl.int32), 1)                 # [BP]
            sel_prev = (cb[None, :, None] - 1) == cb[None, None, :]         # [1, B, B]: column t <- column t - 1
            sv_prev = tl.sum(tl.where(sel_prev, sv[:, None, :], 0.0), 2)
            si_prev = tl.sum(tl.where(sel_prev, si[:, None, :], 0), 2)
            t_sl = tl.load(SL + j * M + si)
            t_slp = tl.load(SL + j * M + si_prev)
            col = cb[None, :]
            ctop = tl.where(col < p[:, None], sv, tl.where(col == p[:, None], lo[:, None], sv_prev))
            ctok = tl.where(col < p[:, None], t_sl, tl.where(col == p[:, None], oidx, t_slp))
        else:
            off_used = rb < 0
            ctop = tl.full([BP, B], NEG, tl.float32)
            ctok = tl.zeros([BP, B], tl.int64)
            for t in tl.static_range(B):                                # (B = 1: version 1's single pick)
                km = tl.max(lk, 1)
                m1, i1 = _unkey(km, M)
                take_off = (~off_used) & (lo > m1)
                t_in = tl.load(SL + j * M + i1)
                v = tl.where(take_off, lo, m1)
                tk = tl.where(take_off, oidx, t_in)
                ctop = tl.where(cb[None, :] == t, v[:, None], ctop)
                ctok = tl.where(cb[None, :] == t, tk[:, None], ctok)
                lk = tl.where((lk == km[:, None]) & (~take_off)[:, None], LOW, lk)
                off_used = off_used | take_off
        child = tl.where(live[:, None], C[:, None] + ctop, NEG)        # [BP, B]
        base = j * B * B
        optr = base + fidx
        omask = live[:, None] & (cb[None, :] < B)
        tl.store(OUT_TOK + optr, ctok, mask=omask)
        tl.store(OUT_C + optr, child, mask=omask)
        tl.store(OUT_PAR + optr, node[:, None] + tl.zeros([BP, B], tl.int64), mask=omask)
        fk = tl.reshape(_key(child, fidx, BP * B), [BP * B])
        # v3: the next beam in one bitonic top-k of the (unique) child keys; pick t -> beam row t (rows >= B: as v1)
        if B > 1:
            topf = tl.reshape(tl.topk(tl.reshape(fk, [1, BP * B]), B), [B])   # [B], largest first (2-D for Triton 3.7)
            mvb, mib = _unkey(topf, BP * B)
            hit = rb[:, None] == cb[None, :]                                # [BP, B]
            nC = tl.where(rb < B, tl.sum(tl.where(hit, mvb[None, :], 0.0), 1), NEG)
            nf = tl.sum(tl.where(hit, mib[None, :], 0), 1)
        else:
            nC = tl.full([BP], NEG, tl.float32)
            nf = tl.zeros([BP], tl.int32)
            for t in tl.static_range(B):                                # (B = 1: version 1's single pick)
                km = tl.max(fk, 0)
                mv, mi = _unkey(km, BP * B)
                nC = tl.where(rb == t, mv, nC)
                nf = tl.where(rb == t, mi, nf)
                fk = tl.where(fk == km, LOW, fk)
        tl.debug_barrier()                                              # OUT_TOK of this depth visible
        ntok = tl.load(OUT_TOK + base + nf)
        nrow = nf // B
        s = tl.load(S_SCR + nrow[:, None] * R + rr[None, :])            # the parents' states
        tl.debug_barrier()
        C = nC
        tok = ntok
        node = (base + nf).to(tl.int64)



@triton.jit
def _row_lse_kernel(X, OUT, V, sx, BV: tl.constexpr):
    """OUT[row] = log-sum-exp of X[row, :V] in fp32 (X bf16 or fp32); vllm_tree_build's kernel."""
    row = tl.program_id(0)
    rv = tl.arange(0, BV)
    m = tl.full([BV], float("-inf"), tl.float32)
    s = tl.zeros([BV], tl.float32)
    for c in range(0, V, BV):
        x = tl.load(X + row * sx + c + rv, mask=c + rv < V, other=float("-inf")).to(tl.float32)
        mn = tl.maximum(m, x)
        s = s * tl.exp(tl.where(mn == float("-inf"), 0.0, m - mn)) + tl.where(x == float("-inf"), 0.0, tl.exp(x - mn))
        m = mn
    mx = tl.max(m, axis=0)
    tot = tl.sum(s * tl.exp(tl.where(m == float("-inf"), float("-inf"), m - mx)), axis=0)
    tl.store(OUT + row, mx + tl.log(tot))


def row_lse(x):
    n, V = x.shape
    assert x.stride(1) == 1
    out = torch.empty(n, dtype=torch.float32, device=x.device)
    _row_lse_kernel[(n,)](x, out, V, x.stride(0), BV=4096, num_warps=8)
    return out


class TreeTablesV4:
    """bf16 tables and the folded projection, built once per head (as dspruce.chain_fused.FusedTables)."""

    def __init__(self, rf):
        self.codeG = rf.codeG.to(torch.bfloat16).contiguous()
        self.codeI = rf.codeI.to(torch.bfloat16).contiguous()
        self.EU = rf.EU.to(torch.bfloat16).contiguous()
        A_g, A_i = rf.Wg_h @ rf.Wh, rf.Wi_h @ rf.Wh
        c_g, c_i = rf.Wg_h @ rf.bh + rf.bg, rf.Wi_h @ rf.bh + rf.bi
        self.A = torch.cat([A_g, A_i], 0).contiguous()
        self.c = torch.cat([c_g, c_i], 0).contiguous()


def tables_v4(rf):
    t = getattr(rf, "_tables_v4", None)
    if t is None:
        t = rf._tables_v4 = TreeTablesV4(rf)
    return t


def beam_pre_v4(rf, u, base):
    """u [bs, K, d], base [bs, K, V] -> the kernel's per-depth inputs (shortlist, off-shortlist best, log-sum-exp of
    the rest, folded projections)."""
    t = tables_v4(rf)
    basef = base.float()
    sl = torch.topk(basef, rf.m, -1).indices
    b_sl = basef.gather(-1, sl)
    off = basef.scatter(-1, sl, float("-inf"))
    o_idx = off.argmax(-1)
    o_val = off.gather(-1, o_idx[..., None])[..., 0]
    lse_off = torch.logsumexp(off, -1)
    bs, K = u.shape[0], u.shape[1]
    gi = (u.reshape(bs * K, -1).float() @ t.A.T + t.c).reshape(bs, K, -1).contiguous()
    return t, gi, b_sl.contiguous(), sl.contiguous(), o_val.contiguous(), o_idx.contiguous(), lse_off.contiguous()


def beam_pre_v5(rf, u, base):
    """beam_pre_v4's outputs from two passes over the vocabulary (see the module note)."""
    t = tables_v4(rf)
    bs, K, V = base.shape
    m = rf.m
    flat = base.reshape(bs * K, V)
    if flat.stride(1) != 1:
        flat = flat.contiguous()
    top = torch.topk(flat, m + 1, -1)                                        # sorted: [:, m] = the best off the list
    vals = top.values.float()
    b_sl, sl = vals[:, :m].contiguous(), top.indices[:, :m].contiguous()
    o_val, o_idx = vals[:, m].contiguous(), top.indices[:, m].contiguous()
    lse_all = row_lse(flat)
    d = (torch.logsumexp(b_sl, -1) - lse_all).clamp(max=-1e-6)
    lse_off = lse_all + torch.log(-torch.expm1(d))
    gi = (u.reshape(bs * K, -1).float() @ t.A.T + t.c).reshape(bs, K, -1).contiguous()
    return (t, gi, b_sl.view(bs, K, m), sl.view(bs, K, m), o_val.view(bs, K), o_idx.view(bs, K),
            lse_off.view(bs, K).contiguous())


def launch_v4(rf, t, gi, b_sl, sl, o_val, o_idx, lse_off, first, c_tok, c_C, c_par, s_scr, K, B, BP, warps=8):
    bs = gi.shape[0]
    _beam_kernel_v4[(bs,)](gi, b_sl, sl, o_val, o_idx, lse_off, t.EU, t.codeG, t.codeI, first, c_tok, c_C, c_par,
                           s_scr, K=K, B=B, BP=BP, M=rf.m, R=rf.r, RC=64, num_warps=warps)
