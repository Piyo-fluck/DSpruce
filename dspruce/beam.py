"""TreeBuilder with the K-step beam loop in one Triton kernel (FusedTreeBuilder).

Same tree as dspruce.tree.TreeBuilder (DSpruce head): per depth j each of the B beam entries advances its head state
  a = sigmoid(codeG[tok] + Gh_j),  s = a s + (1 - a) tanh(codeI[tok] + Ih_j),
its corrected shortlist logits are b_sl_j + EU[sl_j] s and the off-shortlist candidate keeps o_val_j; log q over the
whole vocabulary uses Z = logsumexp(corrected shortlist, lse_off_j).  Each entry proposes its B best children (by
log q, the off-shortlist token competing as one more candidate), every child is a tree candidate with score C + log q,
and the B best children by score are the next beam (they carry their parent's state s).

In TreeBuilder this loop is ~40 small kernels per depth (1,300 per round, mostly launch and tail time).  Here one
program (one CTA) runs all K depths: the state of the B entries stays on chip, the shortlist corrections are a
[B, r] x [r, m] fp32 dot per depth with EU rows gathered by the shortlist ids, and the per-entry top-B / beam top-B are
B rounds of one max over int64 keys packing (score, index).  Ties go to the lower index (torch.topk does not promise an
order on ties; with float scores ties are rare).  The final top-N selection, ordering and ancestor matrix stay in torch
(the ancestor closure by 5 squarings instead of K products).

Kernel versions (DSPRUCE_BEAM_IMPL).  1 and 3 build the same trees (tests/test_beam_impls.py); 4 and 5 build the same
trees as each other, with bf16 rounding that can change near-tied candidates against 1 / 3 (verification stays exact):
  1  the kernel below (the reference; also used for chains, B = 1)
  3  beam_v3: the per-entry / beam selections with tl.topk (default; the HF tables)
  4  beam_v4: the chain_fused technique (bf16 tables, precomputed off-shortlist statistics)
  5  beam_v4 with the two-pass preprocessing over the logits (the vLLM tables)
DSPRUCE_WARPS: warps of the beam kernel (default 8).
"""
from __future__ import annotations

import os

import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

from dspruce.tree import TreeBuilder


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
def _beam_kernel(GH, IH, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR, S_SCR,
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
        off_used = rb < 0
        ctop = tl.full([BP, B], NEG, tl.float32)
        ctok = tl.zeros([BP, B], tl.int64)
        for t in tl.static_range(B):                                    # per-entry top-B over M + 1 candidates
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
        nC = tl.full([BP], NEG, tl.float32)
        nf = tl.zeros([BP], tl.int32)
        for t in tl.static_range(B):                                    # next beam: top-B children by score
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


class FusedTreeBuilder(TreeBuilder):
    def __init__(self, rf, K, V, device, beam=8, budget=128, graph=False, depth_bonus=0.0):
        super().__init__(rf, K, V, device, beam, budget, graph, depth_bonus)
        assert rf is not None and self.depth_bonus == 0.0
        B, dev = self.B, self.dev
        assert B & (B - 1) == 0 and rf.m & (rf.m - 1) == 0 and rf.r % 64 == 0
        self.BP = max(16, B)
        wv = os.environ.get("DSPRUCE_WARPS", "8")     # "auto" (the batched builder's setting) -> 8 here
        self.warps = 8 if wv == "auto" else int(wv)
        self.c_tok = torch.zeros(self.K * B * B, dtype=torch.long, device=dev)
        self.c_C = torch.zeros(self.K * B * B, dtype=torch.float32, device=dev)
        self.c_par = torch.zeros(self.K * B * B, dtype=torch.long, device=dev)
        self.s_scr = torch.zeros(self.BP, rf.r, dtype=torch.float32, device=dev)
        self.first_buf = torch.zeros(1, dtype=torch.long, device=dev)
        self.ar_n = torch.arange(self.N, device=dev)
        self.ar_n1 = torch.arange(self.N + 1, device=dev)
        self.eye = torch.eye(self.N + 1, device=dev)
        self.neg1 = torch.full((1,), -1, dtype=torch.long, device=dev)
        for name in ("codeG", "codeI", "EU"):
            assert getattr(rf, name).is_contiguous() and getattr(rf, name).dtype == torch.float32

    def build(self, u, base, first):
        K, B, N, dev, rf = self.K, self.B, self.N, self.dev, self.rf
        impl = os.environ.get("DSPRUCE_BEAM_IMPL", "3")
        if impl in ("4", "5"):                                     # version 4: the chain_fused technique;
            from dspruce.beam_v4 import beam_pre_v4, beam_pre_v5, launch_v4   # 5: + the two-pass preprocessing
            pre = beam_pre_v5 if impl == "5" else beam_pre_v4
            t, gi, b_sl4, sl4, o_val4, o_idx4, lse4 = pre(rf, u[None], base[None])
            self.first_buf.copy_(first.reshape(1))
            launch_v4(rf, t, gi, b_sl4, sl4, o_val4, o_idx4, lse4, self.first_buf, self.c_tok, self.c_C, self.c_par,
                      self.s_scr, K, B, self.BP, self.warps)
            return self._select()
        m = rf.m
        sl = torch.topk(base, m, -1).indices                                   # [K, m]
        b_sl = base.gather(-1, sl)
        off = base.scatter(-1, sl, float("-inf"))
        o_idx = off.argmax(-1)
        o_val = off.gather(-1, o_idx[:, None])[:, 0]
        lse_off = torch.logsumexp(off, -1)
        if getattr(rf, "restrict", False):     # ablation (notail): never draft the off-shortlist token (mass kept in Z)
            o_val = torch.full_like(o_val, float("-inf"))
        hr = u.float() @ rf.Wh.T + rf.bh
        Gh = (hr @ rf.Wg_h.T + rf.bg).contiguous()
        Ih = (hr @ rf.Wi_h.T + rf.bi).contiguous()
        self.first_buf.copy_(first.reshape(1))
        kern = _beam_kernel
        if impl == "3" and B > 1:                                       # version 3: beam_v3.py (top-k picks)
            from dspruce.beam_v3 import _beam_kernel_v3 as kern
        kern[(1,)](Gh, Ih, b_sl.contiguous(), sl.contiguous(), o_val.contiguous(), o_idx.contiguous(),
                           lse_off.contiguous(), rf.EU, rf.codeG, rf.codeI, self.first_buf,
                           self.c_tok, self.c_C, self.c_par, self.s_scr,
                           K=K, B=B, BP=self.BP, M=m, R=rf.r, RC=64, num_warps=self.warps)
        return self._select()

    def _select(self):
        K, B, N, dev = self.K, self.B, self.N, self.dev
        cand_tok, cand_C, cand_par = self.c_tok, self.c_C, self.c_par
        depth = self.depth_all
        key = cand_C.double() - depth.double() * 1e-6       # ties -> shallower first (float64: see dspruce.tree.TreeBuilder)
        key = torch.where(torch.isfinite(cand_C), key, torch.full_like(key, float("-inf")))
        _, sel = torch.topk(key, N)
        order = torch.argsort(depth[sel] * (N + 1) + self.ar_n, stable=True)
        sel = sel[order]
        pos_of = torch.full((cand_tok.numel(),), -1, dtype=torch.long, device=dev)
        pos_of[sel] = self.ar_n
        par_c = cand_par[sel]
        parent = torch.where(par_c >= 0, pos_of[par_c.clamp_min(0)], torch.full_like(par_c, -1))
        n = N + 1
        par = torch.cat([self.neg1, parent + 1])
        A = torch.zeros(n, n, device=dev)
        A.index_put_((self.ar_n1, par.clamp_min(0)), (par >= 0).float())
        anc = (self.eye + A).clamp_max(1.0)                                    # reach within 1 step
        for _ in range(max(1, (K - 1).bit_length())):                          # 2^5 = 32 > K = 31 steps
            anc = (anc @ anc).clamp_max(1.0)
        return cand_tok[sel], parent, depth[sel], cand_C[sel], anc
