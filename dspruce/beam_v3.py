"""dspruce.beam._beam_kernel, version 3: the same tree, the two top-B selections of a depth done by Triton's
bitonic top-k instead of B rounds of (max over the CTA, remove).  In a vLLM profile the version-1 kernel took 1.22 ms
per round (K = 31, beam 8) against 0.21 ms for the chain (one pick per depth).  Every other line of a depth is version 1's.  Exactness: the keys are unique (value and
index packed), so the top-B keys and their order are version 1's; the off-shortlist candidate is merged at the column
where version 1 picks it (see the kernel).  Used only for beam > 1 (the chain keeps version 1); tests/test_beam_impls.py checks the
trees against version 1 on the GPU.
_beam_kernel_v3: one tree (dspruce.beam.FusedTreeBuilder, DSPRUCE_BEAM_IMPL=3); _beam_kernel_v3_b: one program per request
(dspruce.beam_batch.BatchedFusedTreeBuilder, DSPRUCE_BEAM_IMPL=3).
"""
from __future__ import annotations

import triton
import triton.language as tl
from triton.language.extra import libdevice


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
def _beam_kernel_v3(GH, IH, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR, S_SCR,
                 K: tl.constexpr, B: tl.constexpr, BP: tl.constexpr, M: tl.constexpr, R: tl.constexpr,
                 RC: tl.constexpr):
    NEG = float("-inf")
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
        gh = tl.load(GH + j * R + rr)
        ih = tl.load(IH + j * R + rr)
        cg = tl.load(CG + tok[:, None] * R + rr[None, :])
        ci = tl.load(CI + tok[:, None] * R + rr[None, :])
        a = tl.sigmoid(cg + gh[None, :])
        s = a * s + (1.0 - a) * libdevice.tanh(ci + ih[None, :])
        tl.store(S_SCR + rb[:, None] * R + rr[None, :], s)
        tl.debug_barrier()
        slj = tl.load(SL + j * M + rm)                                  # [M] token ids of the shortlist
        acc = tl.zeros([BP, M], tl.float32)
        for c in tl.static_range(R // RC):
            s_c = tl.load(S_SCR + rb[:, None] * R + c * RC + rc[None, :])                  # [BP, RC]
            e_c = tl.load(EU + slj[:, None] * R + c * RC + rc[None, :])                     # [M, RC]
            acc += tl.dot(s_c, tl.trans(e_c), input_precision="ieee")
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
        child = tl.where(live[:, None], C[:, None] + ctop, NEG)        # [BP, B]
        base = j * B * B
        optr = base + fidx
        omask = live[:, None] & (cb[None, :] < B)
        tl.store(OUT_TOK + optr, ctok, mask=omask)
        tl.store(OUT_C + optr, child, mask=omask)
        tl.store(OUT_PAR + optr, node[:, None] + tl.zeros([BP, B], tl.int64), mask=omask)
        fk = tl.reshape(_key(child, fidx, BP * B), [BP * B])
        # v3: the next beam in one bitonic top-k of the (unique) child keys; pick t -> beam row t (rows >= B: as v1)
        topf = tl.topk(fk, B)                                           # [B], largest first
        mvb, mib = _unkey(topf, BP * B)
        hit = rb[:, None] == cb[None, :]                                # [BP, B]
        nC = tl.where(rb < B, tl.sum(tl.where(hit, mvb[None, :], 0.0), 1), NEG)
        nf = tl.sum(tl.where(hit, mib[None, :], 0), 1)
        tl.debug_barrier()                                              # OUT_TOK of this depth visible
        ntok = tl.load(OUT_TOK + base + nf)
        nrow = nf // B
        s = tl.load(S_SCR + nrow[:, None] * R + rr[None, :])            # the parents' states
        tl.debug_barrier()
        C = nC
        tok = ntok
        node = (base + nf).to(tl.int64)



@triton.jit
def _beam_kernel_v3_b(GH, IH, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR, S_SCR,
                 K: tl.constexpr, B: tl.constexpr, BP: tl.constexpr, M: tl.constexpr, R: tl.constexpr,
                 RC: tl.constexpr):
    NEG = float("-inf")
    b = tl.program_id(0)                        # request b of the batch: its own inputs / outputs / scratch
    GH += b * K * R
    IH += b * K * R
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
        gh = tl.load(GH + j * R + rr)
        ih = tl.load(IH + j * R + rr)
        cg = tl.load(CG + tok[:, None] * R + rr[None, :])
        ci = tl.load(CI + tok[:, None] * R + rr[None, :])
        a = tl.sigmoid(cg + gh[None, :])
        s = a * s + (1.0 - a) * libdevice.tanh(ci + ih[None, :])
        tl.store(S_SCR + rb[:, None] * R + rr[None, :], s)
        tl.debug_barrier()
        slj = tl.load(SL + j * M + rm)                                  # [M] token ids of the shortlist
        acc = tl.zeros([BP, M], tl.float32)
        for c in tl.static_range(R // RC):
            s_c = tl.load(S_SCR + rb[:, None] * R + c * RC + rc[None, :])                  # [BP, RC]
            e_c = tl.load(EU + slj[:, None] * R + c * RC + rc[None, :])                     # [M, RC]
            acc += tl.dot(s_c, tl.trans(e_c), input_precision="ieee")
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
        child = tl.where(live[:, None], C[:, None] + ctop, NEG)        # [BP, B]
        base = j * B * B
        optr = base + fidx
        omask = live[:, None] & (cb[None, :] < B)
        tl.store(OUT_TOK + optr, ctok, mask=omask)
        tl.store(OUT_C + optr, child, mask=omask)
        tl.store(OUT_PAR + optr, node[:, None] + tl.zeros([BP, B], tl.int64), mask=omask)
        fk = tl.reshape(_key(child, fidx, BP * B), [BP * B])
        # v3: the next beam in one bitonic top-k of the (unique) child keys; pick t -> beam row t (rows >= B: as v1)
        topf = tl.topk(fk, B)                                           # [B], largest first
        mvb, mib = _unkey(topf, BP * B)
        hit = rb[:, None] == cb[None, :]                                # [BP, B]
        nC = tl.where(rb < B, tl.sum(tl.where(hit, mvb[None, :], 0.0), 1), NEG)
        nf = tl.sum(tl.where(hit, mib[None, :], 0), 1)
        tl.debug_barrier()                                              # OUT_TOK of this depth visible
        ntok = tl.load(OUT_TOK + base + nf)
        nrow = nf // B
        s = tl.load(S_SCR + nrow[:, None] * R + rr[None, :])            # the parents' states
        tl.debug_barrier()
        C = nC
        tok = ntok
        node = (base + nf).to(tl.int64)

