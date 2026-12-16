"""The DSpruce serial chain (dspruce.vllm_chain.RFChain) as one Triton kernel: one program per request runs the K steps.

Outside the kernel, per round, only two operations:
  * top-(m+1) of the K base-logit rows (sorted): the first m are the shortlist S_j with their values, the (m+1)-th is
    the best entry off the shortlist (no copy / argmax over the vocabulary);
  * one matmul u @ A^T + c giving the state-dependent halves of the gate and input projections (A, c fold
    W_{g,h} W_h2r and the biases, precomputed once).
Inside, per step: gated state update (r), corr = (E U)[S_j] s with the m rows of E U read directly by token id,
the corrected shortlist max (lowest token index among equal maxima), the draft = that or the off-list best (ties to
the lower index), and the next step's code projections read directly by the draft's token id (codeG / codeI rows).
Tables codeG, codeI, E U are bf16 (fp32 math).  With U = 0 the drafts are exactly torch.argmax of the base logits
(plain greedy DFlash) unless more than m + 1 entries share the maximum.  Otherwise drafts can differ from
RFChain.draft_torch through rounding (bf16 tables, folded matmul) and the choice among exactly tied off-list entries;
verification keeps decoding exact regardless.  CUDA-graph capturable; runs under TRITON_INTERPRET=1 for tests.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _rf_chain_kernel(GI, TOPV, TOPI, FIRST, CODEG, CODEI, EU, OUT, BIG,
                     K: tl.constexpr, M: tl.constexpr, R: tl.constexpr, BM: tl.constexpr, BR: tl.constexpr):
    # BM: shortlist chunk (the m entries are processed BM at a time, so m may exceed what fits in registers)
    n = tl.program_id(0)
    rr = tl.arange(0, BR)
    rmask = rr < R
    s = tl.zeros([BR], tl.float32)
    tok = tl.load(FIRST + n).to(tl.int64)
    pg = tl.load(CODEG + tok * R + rr, mask=rmask, other=0.0).to(tl.float32)
    pi = tl.load(CODEI + tok * R + rr, mask=rmask, other=0.0).to(tl.float32)
    for j in tl.static_range(K):
        row = n * K + j
        gh = tl.load(GI + row * (2 * R) + rr, mask=rmask, other=0.0)
        ih = tl.load(GI + row * (2 * R) + R + rr, mask=rmask, other=0.0)
        a = tl.sigmoid(gh + pg)
        th = 2.0 * tl.sigmoid(2.0 * (ih + pi)) - 1.0                             # tanh
        s = a * s + (1.0 - a) * th
        best = float("-inf")
        i_in = BIG
        for c in tl.static_range(0, M, BM):
            mm = c + tl.arange(0, BM)
            mmask = mm < M
            sidx = tl.load(TOPI + row * (M + 1) + mm, mask=mmask, other=0).to(tl.int64)
            ew = tl.load(EU + sidx[:, None] * R + rr[None, :], mask=mmask[:, None] & rmask[None, :], other=0.0)
            corr = tl.sum(ew.to(tl.float32) * s[None, :], axis=1)
            val = tl.load(TOPV + row * (M + 1) + mm, mask=mmask, other=0.0).to(tl.float32) + corr
            val = tl.where(mmask, val, float("-inf"))
            cb = tl.max(val, axis=0)
            ci = tl.min(tl.where(mmask & (val == cb), sidx, BIG), axis=0)     # lowest token index among the maxima
            i_in = tl.where(cb > best, ci, tl.where(cb == best, tl.minimum(i_in, ci), i_in))
            best = tl.maximum(best, cb)
        offv = tl.load(TOPV + row * (M + 1) + M).to(tl.float32)
        offi = tl.load(TOPI + row * (M + 1) + M).to(tl.int64)
        take = (best > offv) | ((best == offv) & (i_in < offi))
        tok = tl.where(take, i_in, offi)
        tl.store(OUT + row, tok)
        pg = tl.load(CODEG + tok * R + rr, mask=rmask, other=0.0).to(tl.float32)
        pi = tl.load(CODEI + tok * R + rr, mask=rmask, other=0.0).to(tl.float32)


class FusedTables:
    """bf16 tables and the folded projection, built once from an RFChain."""

    def __init__(self, chain, dtype=torch.bfloat16):
        self.codeG = chain.codeG.to(dtype).contiguous()
        self.codeI = chain.codeI.to(dtype).contiguous()
        self.EU = chain.EU.to(dtype).contiguous()
        A_g, A_i = chain.Wg_h @ chain.Wh, chain.Wi_h @ chain.Wh                 # [r, d]
        c_g, c_i = chain.Wg_h @ chain.bh + chain.bg, chain.Wi_h @ chain.bh + chain.bi
        self.A = torch.cat([A_g, A_i], 0).contiguous()                          # [2r, d] fp32
        self.c = torch.cat([c_g, c_i], 0).contiguous()


def rf_chain_fused(chain, u, base, first):
    """Same contract as RFChain.draft_torch; base may stay in its own dtype (bf16 logits)."""
    t = getattr(chain, "_fused_tables", None)
    if t is None:
        t = chain._fused_tables = FusedTables(chain)
    N, K, V = base.shape
    M, R = chain.m, chain.r
    top = torch.topk(base, M + 1, -1)                                         # sorted: [..., M] = off-list best
    gi = (u.reshape(N * K, -1).float() @ t.A.T + t.c).contiguous()            # [N*K, 2r]
    out = torch.empty(N, K, dtype=torch.long, device=base.device)
    BR = triton.next_power_of_2(R)
    BM = min(triton.next_power_of_2(M), max(16, 32768 // BR))                 # chunk: at most 32K table elements
    _rf_chain_kernel[(N,)](gi, top.values.contiguous(), top.indices.contiguous(), first.contiguous(), t.codeG,
                           t.codeI, t.EU, out, V + 1, K=K, M=M, R=R, BM=BM, BR=BR, num_warps=8)
    return out
