"""DSpruce tree builder, version 8: version 7 with the per-round preprocessing over the vocabulary in four
small parallel kernels (DSPRUCE_BEAM_IMPL=8).

Version 5's preprocessing (beam_pre_v5) at batch 1 / budget 63 is about 0.15 ms: torch.topk(m + 1) over 31 rows of the
152K vocabulary, dspruce.beam_v4.row_lse (one program per row, 38 sequential chunks), and about ten torch kernels for the
slices, the log-sum-exp of the shortlist and the log Z of the rest.  Here every pass over the vocabulary runs on
(rows x blocks of 2048) programs:

  k1  grid (rows, blocks): the key (order-preserving value bits, then the lower token index; unique per entry) of the
      maximum of every chunk of CH = 32 entries, and the block's max / sum of exp
  k2  grid (rows): L = the (m+1)-th largest chunk-maximum key.  Exactly m + 1 chunks have a maximum >= L (keys are
      unique), so the m + 1 largest entries all have keys >= L and at most (m + 1) CH = 4128 entries do
  k3  grid (rows, blocks): the entries with key >= L compacted per row (an atomic counter per row; order fixed by k4)
  k4  grid (rows): one sort of the row's candidates (512 slots when they fit, typically, else 8192 >= 4128), the m + 1
      largest written as version 5's outputs (shortlist values / ids, the best entry off the shortlist), the row's
      log-sum-exp from k1's block partials, and log Z of the rest = lse + log(1 - exp(lse(shortlist) - lse)) clamped
      as beam_pre_v5; the counter reset for the next round
  projections: version 5's (u A^T + c)

Values equal torch.topk's exactly (bf16 logits read as fp32); exactly tied values are ordered lower token index first
(torch.topk leaves it open); the log-sum-exps are summed in a different order than version 5 (fp32 rounding), so
trees can differ from version 5's where two candidates' scores tie to within that rounding.  No host sync, fixed grids,
CUDA-graph capturable.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

CH = 32             # chunk of the chunk maxima
BA = 2048           # block of k1 / k3
CAP_S = 512         # k4's small sort (the usual case)
CAP_L = 8192        # k4's large sort: >= (m + 1) CH for m <= 255
LOW = -9223372036854775807


@triton.jit
def _key(x, idx, n):
    b = x.to(tl.int32, bitcast=True)
    k = b ^ ((b >> 31) & 0x7FFFFFFF)                    # order-preserving int32 of the float
    return (k.to(tl.int64) << 32) + (n - 1 - idx).to(tl.int64)


@triton.jit
def _k1(X, CMK, PM, PS, V, sx, NCM, NB, BA: tl.constexpr, CH: tl.constexpr):
    row = tl.program_id(0)
    b = tl.program_id(1)
    NC: tl.constexpr = BA // CH
    off = b * BA + tl.arange(0, NC)[:, None] * CH + tl.arange(0, CH)[None, :]            # [NC, CH]
    valid = off < V
    x = tl.load(X + row * sx + off, mask=valid, other=float("-inf")).to(tl.float32)
    k = tl.where(valid, _key(x, off, V), -9223372036854775807)
    ci = b * NC + tl.arange(0, NC)
    tl.store(CMK + row * NCM + ci, tl.max(k, axis=1), mask=ci < NCM)
    m = tl.max(tl.max(x, axis=1), axis=0)
    s = tl.sum(tl.sum(tl.where(x == float("-inf"), 0.0, tl.exp(x - m)), axis=1), axis=0)
    tl.store(PM + row * NB + b, m)
    tl.store(PS + row * NB + b, s)


@triton.jit
def _k2(CMK, LK, NCM, M1: tl.constexpr, BCM: tl.constexpr, TK: tl.constexpr):
    row = tl.program_id(0)
    rc = tl.arange(0, BCM)
    k = tl.load(CMK + row * NCM + rc, mask=rc < NCM, other=-9223372036854775807)
    top = tl.reshape(tl.topk(tl.reshape(k, [1, BCM]), TK), [TK])                         # largest first
    L = tl.sum(tl.where(tl.arange(0, TK) == M1 - 1, top, 0), axis=0)
    tl.store(LK + row, L)


@triton.jit
def _k3(X, LK, CNT, CAND, V, sx, BA: tl.constexpr, CAPL: tl.constexpr):
    row = tl.program_id(0)
    b = tl.program_id(1)
    off = b * BA + tl.arange(0, BA)
    valid = off < V
    x = tl.load(X + row * sx + off, mask=valid, other=float("-inf")).to(tl.float32)
    k = _key(x, off, V)
    keep = valid & (k >= tl.load(LK + row))
    n = tl.sum(keep.to(tl.int32), axis=0)
    if n > 0:
        base = tl.atomic_add(CNT + row, n)
        pos = base + tl.cumsum(keep.to(tl.int32), axis=0) - 1
        tl.store(CAND + row * CAPL + pos, k, mask=keep & (pos < CAPL))


@triton.jit
def _emit(CAND, row, cnt, BSL, SL, OV, OI, CAPL: tl.constexpr, CAPX: tl.constexpr, M: tl.constexpr, MP: tl.constexpr,
          V):
    """sort the row's first min(cnt, CAPX) candidate keys; write the m largest (values, ids) and the (m+1)-th; return
    the log-sum-exp of the m largest values."""
    rk = tl.arange(0, CAPX)
    keys = tl.load(CAND + row * CAPL + rk, mask=rk < cnt, other=-9223372036854775807)
    ks = tl.sort(keys, descending=True)
    kv = (ks >> 32).to(tl.int32)
    val = (kv ^ ((kv >> 31) & 0x7FFFFFFF)).to(tl.float32, bitcast=True)
    idx = V - 1 - (ks & 0xFFFFFFFF)
    tl.store(BSL + row * M + rk, val, mask=rk < M)
    tl.store(SL + row * M + rk, idx, mask=rk < M)
    tl.store(OV + row + rk * 0, val, mask=rk == M)
    tl.store(OI + row + rk * 0, idx, mask=rk == M)
    vm = tl.where(rk < M, val, float("-inf"))
    mx = tl.max(vm, axis=0)
    return mx + tl.log(tl.sum(tl.where(rk < M, tl.exp(vm - mx), 0.0), axis=0))


@triton.jit
def _k4(CAND, CNT, PM, PS, BSL, SL, OV, OI, LSEO, V, NB, CAPL: tl.constexpr, CAPS: tl.constexpr, M: tl.constexpr,
        BNB: tl.constexpr):
    row = tl.program_id(0)
    cnt = tl.load(CNT + row)
    if cnt <= CAPS:
        lse_sl = _emit(CAND, row, cnt, BSL, SL, OV, OI, CAPL, CAPS, M, M + 1, V)
    else:
        lse_sl = _emit(CAND, row, cnt, BSL, SL, OV, OI, CAPL, CAPL, M, M + 1, V)
    rb = tl.arange(0, BNB)
    pm = tl.load(PM + row * NB + rb, mask=rb < NB, other=float("-inf"))
    ps = tl.load(PS + row * NB + rb, mask=rb < NB, other=0.0)
    gm = tl.max(pm, axis=0)
    lse = gm + tl.log(tl.sum(tl.where(pm == float("-inf"), 0.0, ps * tl.exp(pm - gm)), axis=0))
    d = tl.minimum(lse_sl - lse, -1e-6)
    # expm1(d) for d < 0: series near 0 (relative error < 1e-12 for |d| < 0.01), exp(d) - 1 elsewhere
    em1 = tl.where(d > -0.01, d * (1.0 + d * (0.5 + d * (1.0 / 6.0 + d * (1.0 / 24.0 + d / 120.0)))), tl.exp(d) - 1.0)
    tl.store(LSEO + row, lse + tl.log(-em1))
    tl.store(CNT + row, 0)                                              # for the next round (graph replays)


class PreV8:
    """Scratch buffers for a fixed number of rows (allocated once, outside the graphs)."""

    def __init__(self, rows, V, m, device):
        assert (m + 1) * CH <= CAP_L and m + 1 <= 256
        self.rows, self.V, self.m = int(rows), int(V), int(m)
        self.NB = triton.cdiv(V, BA)
        self.NCM = triton.cdiv(V, CH)
        assert self.NCM >= m + 1
        dev = torch.device(device)
        n = self.rows
        self.cmk = torch.empty(n, self.NCM, dtype=torch.int64, device=dev)
        self.pm = torch.empty(n, self.NB, dtype=torch.float32, device=dev)
        self.ps = torch.empty(n, self.NB, dtype=torch.float32, device=dev)
        self.lk = torch.empty(n, dtype=torch.int64, device=dev)
        self.cnt = torch.zeros(n, dtype=torch.int32, device=dev)
        self.cand = torch.empty(n, CAP_L, dtype=torch.int64, device=dev)
        self.b_sl = torch.empty(n, m, dtype=torch.float32, device=dev)
        self.sl = torch.empty(n, m, dtype=torch.int64, device=dev)
        self.o_val = torch.empty(n, dtype=torch.float32, device=dev)
        self.o_idx = torch.empty(n, dtype=torch.int64, device=dev)
        self.lse_off = torch.empty(n, dtype=torch.float32, device=dev)

    def run(self, flat):
        """flat [n, V] logits (bf16 / fp32, unit stride along V), n <= rows -> views (b_sl [n, m], sl [n, m],
        o_val [n], o_idx [n], lse_off [n]) of the scratch."""
        n, V = flat.shape
        assert n <= self.rows and V == self.V and flat.stride(1) == 1
        m, sx = self.m, flat.stride(0)
        bcm = triton.next_power_of_2(self.NCM)
        _k1[(n, self.NB)](flat, self.cmk, self.pm, self.ps, V, sx, self.NCM, self.NB, BA=BA, CH=CH, num_warps=4)
        _k2[(n,)](self.cmk, self.lk, self.NCM, M1=m + 1, BCM=bcm, TK=triton.next_power_of_2(m + 1), num_warps=8)
        _k3[(n, self.NB)](flat, self.lk, self.cnt, self.cand, V, sx, BA=BA, CAPL=CAP_L, num_warps=4)
        _k4[(n,)](self.cand, self.cnt, self.pm, self.ps, self.b_sl, self.sl, self.o_val, self.o_idx, self.lse_off, V,
                  self.NB, CAPL=CAP_L, CAPS=CAP_S, M=m, BNB=triton.next_power_of_2(self.NB), num_warps=8)
        return self.b_sl[:n], self.sl[:n], self.o_val[:n], self.o_idx[:n], self.lse_off[:n]


def beam_pre_v8(rf, u, base, pre):
    """beam_pre_v5's outputs (see the module note) with pre = PreV8 of at least bs * K rows."""
    from dspruce.beam_v4 import tables_v4
    t = tables_v4(rf)
    bs, K, V = base.shape
    m = rf.m
    flat = base.reshape(bs * K, V)
    if flat.stride(1) != 1:
        flat = flat.contiguous()
    b_sl, sl, o_val, o_idx, lse_off = pre.run(flat)
    gi = (u.reshape(bs * K, -1).float() @ t.A.T + t.c).reshape(bs, K, -1).contiguous()
    return t, gi, b_sl.view(bs, K, m), sl.view(bs, K, m), o_val.view(bs, K), o_idx.view(bs, K), lse_off.view(bs, K)
