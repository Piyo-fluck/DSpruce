"""dspruce.tree.TreeBuilder.build (DSpruce's draft tree from one round's slot states and base logits) as one Triton
kernel, written like chain_fused.py: one program; the beam of 4 entries keeps its DSpruce head states in registers
(s0..s3); per depth, the shortlist rows E U[S_j] are read once and shared by the 4 entries (corr = rows . s_b), the
exact log q over the whole vocabulary comes from the shortlist values + the best off-shortlist entry + the
off-shortlist log-sum-exp, each entry proposes its 4 best children, and the 4 best of the 16 become the next beam
(state reshuffle by selection, no memory round trip).  The 16 candidates of every depth are written out; at the end
the `budget` best by cumulative log q (ties to the shallower node) are picked, ordered by depth, and the parents and
the ancestor matrix [N+1, N+1] (closure by repeated squaring) are written.

Outside the kernel, per round (fixed shapes, no host sync; all inside vLLM's drafter CUDA graph): top-(m+1) of the
K base-logit rows (bf16 or fp32 as given), the whole-vocabulary log-sum-exp (one Triton kernel, fp32), and the
head's state-independent projections (Gh, Ih [K, r]).  The head tables codeG / codeI / E U are read in bf16 (fp32
math), as chain_fused.py; ties go to the lower index.  A tree can differ from the torch build only where scores
(nearly) tie (bf16 tables, summation order); verification stays exact.  Runs under TRITON_INTERPRET=1.

  vllm_tree_build(rf, u [K, d], base [K, V] (bf16 / f32), first 0-d long, beam=4, budget)
    -> toks, parent, depth, score, anc   (views of persistent buffers)
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _row_lse_kernel(X, OUT, V, sx, BV: tl.constexpr):
    """OUT[row] = log-sum-exp of X[row, :V] in fp32 (X bf16 or fp32)."""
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


@triton.jit
def _advance(s, tok, gh, ih, CODEG, CODEI, rr, rmask, R: tl.constexpr):
    pg = tl.load(CODEG + tok * R + rr, mask=rmask, other=0.0).to(tl.float32)
    pi = tl.load(CODEI + tok * R + rr, mask=rmask, other=0.0).to(tl.float32)
    a = tl.sigmoid(pg + gh)
    th = 2.0 * tl.sigmoid(2.0 * (pi + ih)) - 1.0                                       # tanh
    return tl.where(rmask, a * s + (1.0 - a) * th, 0.0)


@triton.jit
def _pick(pe, s0, s1, s2, s3):
    return tl.where(pe == 0, s0, tl.where(pe == 1, s1, tl.where(pe == 2, s2, s3)))


@triton.jit(do_not_specialize=["K"])
def _tree_build_kernel(GI, TOPV, TOPI, LSEOFF, FIRST, CODEG, CODEI, EU, CTOK, CC, CPAR,
                       TOKS, PARENT, DEPTH, SCORE, ANC, K,
                       R: tl.constexpr, M: tl.constexpr, N: tl.constexpr, BR: tl.constexpr, MB: tl.constexpr,
                       NP: tl.constexpr, CP: tl.constexpr, LOGK: tl.constexpr):
    NEG = float("-inf")
    rr = tl.arange(0, BR)
    rmask = rr < R
    mm = tl.arange(0, MB)
    mk = mm < M
    rb = tl.arange(0, 4)                                       # beam entries
    rt = tl.arange(0, 4)                                       # children of an entry
    fb = rb[:, None] * 4 + rt[None, :]                         # flat child index within a depth [4, 4]
    first = tl.load(FIRST).to(tl.int64)
    TOK = tl.zeros([4], tl.int64) + first
    C = tl.where(rb == 0, 0.0, NEG)                            # depth 0: only the root is live
    NODE = tl.zeros([4], tl.int64) - 1
    s0 = tl.zeros([BR], tl.float32)
    s1 = tl.zeros([BR], tl.float32)
    s2 = tl.zeros([BR], tl.float32)
    s3 = tl.zeros([BR], tl.float32)
    for j in range(K):
        gh = tl.load(GI + j * (2 * R) + rr, mask=rmask, other=0.0)
        ih = tl.load(GI + j * (2 * R) + R + rr, mask=rmask, other=0.0)
        s0 = _advance(s0, tl.sum(tl.where(rb == 0, TOK, 0), axis=0), gh, ih, CODEG, CODEI, rr, rmask, R)
        s1 = _advance(s1, tl.sum(tl.where(rb == 1, TOK, 0), axis=0), gh, ih, CODEG, CODEI, rr, rmask, R)
        s2 = _advance(s2, tl.sum(tl.where(rb == 2, TOK, 0), axis=0), gh, ih, CODEG, CODEI, rr, rmask, R)
        s3 = _advance(s3, tl.sum(tl.where(rb == 3, TOK, 0), axis=0), gh, ih, CODEG, CODEI, rr, rmask, R)
        # the shortlist rows, read once for the 4 entries
        sidx = tl.load(TOPI + j * (M + 1) + mm, mask=mk, other=0).to(tl.int64)
        ew = tl.load(EU + sidx[:, None] * R + rr[None, :], mask=mk[:, None] & rmask[None, :], other=0.0).to(tl.float32)
        tv = tl.load(TOPV + j * (M + 1) + mm, mask=mk, other=0.0).to(tl.float32)
        v0 = tl.where(mk, tv + tl.sum(ew * s0[None, :], axis=1), NEG)
        v1 = tl.where(mk, tv + tl.sum(ew * s1[None, :], axis=1), NEG)
        v2 = tl.where(mk, tv + tl.sum(ew * s2[None, :], axis=1), NEG)
        v3 = tl.where(mk, tv + tl.sum(ew * s3[None, :], axis=1), NEG)
        Vt = tl.where(rb[:, None] == 0, v0[None, :], tl.where(rb[:, None] == 1, v1[None, :],
                      tl.where(rb[:, None] == 2, v2[None, :], v3[None, :])))      # [4, MB]
        offv = tl.load(TOPV + j * (M + 1) + M).to(tl.float32)                     # the best off-shortlist entry
        lse_off = tl.load(LSEOFF + j)
        zm = tl.maximum(tl.max(Vt, axis=1), lse_off)
        Z = zm + tl.log(tl.sum(tl.exp(Vt - zm[:, None]), axis=1) + tl.exp(lse_off - zm))
        # the 4 best children of every entry: shortlist columns, then the off-list best as column M (ties -> lower col)
        L = Vt
        offa = rb >= 0
        ctop = tl.zeros([4, 4], tl.float32)
        ccol = tl.zeros([4, 4], tl.int64)
        for t in tl.static_range(4):
            mx = tl.max(L, axis=1)
            am = tl.min(tl.where(L == mx[:, None], mm[None, :], MB), axis=1)
            tko = offa & (offv > mx)
            ctop = tl.where(rt[None, :] == t, tl.where(tko, offv, mx)[:, None], ctop)
            ccol = tl.where(rt[None, :] == t, tl.where(tko, M, am)[:, None].to(tl.int64), ccol)
            L = tl.where((mm[None, :] == am[:, None]) & (~tko)[:, None], NEG, L)
            offa = offa & (~tko)
        ccol = tl.minimum(ccol, M)                                                # (NaN guard: in range)
        ctok = tl.load(TOPI + j * (M + 1) + ccol).to(tl.int64)                   # [4, 4]
        cc = C[:, None] + (ctop - Z[:, None])
        tl.store(CTOK + j * 16 + fb, ctok)
        tl.store(CC + j * 16 + fb, cc)
        tl.store(CPAR + j * 16 + fb, NODE[:, None] + tl.zeros([4, 4], tl.int64))
        # next beam: the 4 best of the 16 children (ties -> lower flat index); states follow their parents
        taken = fb < 0
        nTOK = tl.zeros([4], tl.int64)
        nPE = tl.zeros([4], tl.int64)
        nC = tl.zeros([4], tl.float32)
        nNODE = tl.zeros([4], tl.int64)
        for t in tl.static_range(4):
            v = tl.where(taken, NEG, cc)
            mx = tl.max(tl.max(v, axis=1), axis=0)
            am = tl.min(tl.min(tl.where((~taken) & (v == mx), fb, 16), axis=1), axis=0)
            am = tl.minimum(am, 15)
            hit = fb == am
            taken = taken | hit
            nTOK = tl.where(rb == t, tl.sum(tl.sum(tl.where(hit, ctok, 0), axis=1), axis=0), nTOK)
            nPE = tl.where(rb == t, am // 4, nPE)
            nC = tl.where(rb == t, mx, nC)
            nNODE = tl.where(rb == t, j * 16 + am, nNODE)
        p0 = tl.sum(tl.where(rb == 0, nPE, 0), axis=0)
        p1 = tl.sum(tl.where(rb == 1, nPE, 0), axis=0)
        p2 = tl.sum(tl.where(rb == 2, nPE, 0), axis=0)
        p3 = tl.sum(tl.where(rb == 3, nPE, 0), axis=0)
        n0 = _pick(p0, s0, s1, s2, s3)
        n1 = _pick(p1, s0, s1, s2, s3)
        n2 = _pick(p2, s0, s1, s2, s3)
        n3 = _pick(p3, s0, s1, s2, s3)
        s0, s1, s2, s3 = n0, n1, n2, n3
        TOK, C, NODE = nTOK, nC, nNODE
    tl.debug_barrier()                                         # the candidates written above are read back below
    # the N best candidates by C (ties -> shallower; then lower index)
    cf = tl.arange(0, CP)
    nc = K * 16
    cval = tl.load(CC + cf, mask=cf < nc, other=NEG)
    cdep = (cf // 16 + 1).to(tl.float32)
    key = tl.where(cval > NEG, cval - cdep * 1e-6, NEG)
    tkn = cf < 0
    rn = tl.arange(0, NP)
    nmask = rn < N
    sel = tl.zeros([NP], tl.int64)
    for t in tl.static_range(N):
        v = tl.where(tkn, NEG, key)
        mx = tl.max(v, axis=0)
        am = tl.min(tl.where((~tkn) & (v == mx) & (cf < nc), cf, CP), axis=0)
        tkn = tkn | (cf == am)
        sel = tl.where(rn == t, tl.minimum(am, CP - 1), sel)
    dsel = sel // 16 + 1
    sk = tl.where(nmask, dsel * (N + 1) + rn, 1 << 30)
    pos = tl.sum(((sk[None, :] < sk[:, None]) & nmask[None, :]).to(tl.int64), axis=1)    # rank by (depth, order)
    cpar = tl.load(CPAR + sel, mask=nmask, other=-1)
    eq = (sel[None, :] == cpar[:, None]) & nmask[None, :]
    ppos = tl.sum(tl.where(eq, pos[None, :], 0), axis=1)
    has = tl.sum(eq.to(tl.int64), axis=1) > 0
    par = tl.where((cpar >= 0) & has, ppos, -1)
    tl.store(TOKS + pos, tl.load(CTOK + sel, mask=nmask, other=0), mask=nmask)
    tl.store(PARENT + pos, par, mask=nmask)
    tl.store(DEPTH + pos, dsel, mask=nmask)
    tl.store(SCORE + pos, tl.load(CC + sel, mask=nmask, other=0.0), mask=nmask)
    # ancestor matrix over [root, nodes]: (I + A)^(2^LOGK) clipped to 1, A[x, parent(x)] = 1 (paths <= K < 2^LOGK)
    xi = tl.arange(0, NP)
    q1 = ((pos[:, None] + 1) == xi[None, :]) & nmask[:, None]                            # [i, x]
    q2 = ((par[:, None] + 1) == xi[None, :]) & nmask[:, None]                            # [i, y]
    A = tl.dot(tl.trans(q1.to(tl.float32)), q2.to(tl.float32), input_precision="ieee")  # [x, y]
    anc = tl.minimum(A + (xi[:, None] == xi[None, :]).to(tl.float32), 1.0)
    for _ in tl.static_range(LOGK):
        anc = tl.minimum(tl.dot(anc, anc, input_precision="ieee"), 1.0)
    am_ = (xi[:, None] < N + 1) & (xi[None, :] < N + 1)
    tl.store(ANC + xi[:, None] * (N + 1) + xi[None, :], anc, mask=am_)


class _Bufs:
    def __init__(self, K, N, CP, device):
        f, i = torch.float32, torch.int64
        self.ctok = torch.zeros(CP, dtype=i, device=device)
        self.cc = torch.full((CP,), float("-inf"), dtype=f, device=device)
        self.cpar = torch.full((CP,), -1, dtype=i, device=device)
        self.toks = torch.zeros(N, dtype=i, device=device)
        self.parent = torch.zeros(N, dtype=i, device=device)
        self.depth = torch.zeros(N, dtype=i, device=device)
        self.score = torch.zeros(N, dtype=f, device=device)
        self.anc = torch.zeros(N + 1, N + 1, dtype=f, device=device)
        self.lse = torch.zeros(K, dtype=f, device=device)


def row_lse(base, out=None):
    """fp32 log-sum-exp of every row of base [K, V] (bf16 / fp32, rows may be strided)."""
    K, V = base.shape
    assert base.stride(1) == 1
    out = torch.empty(K, dtype=torch.float32, device=base.device) if out is None else out
    _row_lse_kernel[(K,)](base, out, V, base.stride(0), BV=4096, num_warps=8)
    return out


def vllm_tree_build(rf, u, base, first, beam=4, budget=31):
    """Same contract as dspruce.tree.TreeBuilder.build(u, base, first) with rf = the DSpruce head tables (dspruce.serial.SerialDraft).
    Returns views of persistent buffers (stable addresses for CUDA graphs)."""
    K, V = base.shape
    M, R, N = int(rf.m), int(rf.r), int(budget)
    assert int(beam) == 4, "the fused tree build is written for a beam of 4"
    BR = triton.next_power_of_2(R)
    MB = triton.next_power_of_2(M)
    NP = triton.next_power_of_2(N + 1)
    CP = triton.next_power_of_2(K * 16)
    LOGK = max(1, int(K).bit_length())                                         # 2^LOGK > K
    key = (K, N, M, R, base.device)
    bufs = getattr(rf, "_tree_fused_bufs", None)
    if bufs is None or bufs[0] != key:
        rf._tree_fused_bufs = bufs = (key, _Bufs(K, N, CP, base.device))
    b = bufs[1]
    tb = getattr(rf, "_tree_tables_bf16", None)
    if tb is None:                                                             # bf16 tables (fp32 math), as chain_fused
        tb = rf._tree_tables_bf16 = tuple(t.to(torch.bfloat16).contiguous() for t in (rf.codeG, rf.codeI, rf.EU))
    top = torch.topk(base, M + 1, -1)                                          # sorted: [..., M] = off-list best
    # off-shortlist log-sum-exp from the whole-vocabulary one and the shortlist's (no vocabulary-sized copy); when the
    # off mass is below fp32 resolution it comes out ~69 nats under (no effect on Z; the off-list best has its value)
    lse_all = row_lse(base, b.lse)
    tvals = top.values.float().contiguous()
    d = torch.logsumexp(tvals[:, :M], -1) - lse_all
    lse_off = lse_all + torch.log(torch.clamp(-torch.expm1(d), min=1e-30))     # [K]
    hr = u.float() @ rf.Wh.T + rf.bh
    gi = torch.cat([hr @ rf.Wg_h.T + rf.bg, hr @ rf.Wi_h.T + rf.bi], 1).contiguous()   # [K, 2r]
    f0 = first.reshape(1).to(torch.int64) if torch.is_tensor(first) else \
        torch.full((1,), int(first), dtype=torch.int64, device=base.device)
    _tree_build_kernel[(1,)](gi, tvals, top.indices.contiguous(), lse_off.contiguous(), f0,
                             tb[0], tb[1], tb[2], b.ctok, b.cc, b.cpar, b.toks, b.parent, b.depth, b.score, b.anc,
                             K, R=R, M=M, N=N, BR=BR, MB=MB, NP=NP, CP=CP, LOGK=LOGK, num_warps=8)
    return b.toks, b.parent, b.depth, b.score, b.anc
