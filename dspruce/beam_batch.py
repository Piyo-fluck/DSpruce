"""A batch of DSpruce trees in one launch, CUDA-graph safe: dspruce.beam.FusedTreeBuilder's tree for every request of a
decode batch (SGLang's DDTree worker, dspruce.sglang_tree).  The beam kernel is dspruce.beam._beam_kernel with one
program per request (its inputs, outputs and state scratch offset by the request index; the code of a program is
unchanged), and the torch steps before / after it (shortlist, off-shortlist candidate, log Z of the rest, the head's
state-independent projections; the top-N selection, depth ordering and parents) batched over the requests.  Same
trees as FusedTreeBuilder.build per request of the same version (tests/test_beam_batch.py, version 1), written in
MFD's DDTree layout [bs, 3, 1 + N] (row 0 tokens, row 1 depths, row 2 parents; index 0 = the root, parent -1; the
root token is filled in by MFD's verify-input kernel).  No host sync, fixed shapes: one capture per batch size.

Versions (DSPRUCE_BEAM_IMPL).  Two groups build the same trees within the group: 1 / 3 (fp32; tests/test_beam_impls.py)
and 4 / 5 / 7 / 8 / 11 (bf16 tables and state in the shortlist product; tests/test_beam_v11.py).  The groups' rounding
differs, so their trees can differ where candidates nearly tie; verification stays exact either way.
  1, 3, 4, 5  the batched forms of beam.FusedTreeBuilder's versions
  7           beam_v7: register-resident next beam and the top-N selection in one kernel (version 5's preprocessing)
  8           version 7 with the preprocessing in four parallel kernels (beam_pre_v8)
  11          version 8 with the beam kernel on the B live rows only (beam_v11; default, the SGLang tables)
  7, 8 and 11 need beam >= 2; at beam 1 (DSpruce (chain) in MFD's tree engine) version 5 runs instead, as in the paper.
Version 11's switches (defaults = the SGLang tables): DSPRUCE_TE / DSPRUCE_TN (0: tl.topk selections, 1: B rounds of
max; default 0 / 0), DSPRUCE_SH (state shuffle, 0: scratch + barrier, 1: masked sum; default 1) and DSPRUCE_WARPS
("auto" = 4 warps at batch <= 2, else 8; default auto).
"""
from __future__ import annotations

import os

import torch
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
def _beam_kernel_b(GH, IH, BSL, SL, OVAL, OIDX, LSEO, EU, CG, CI, FIRST, OUT_TOK, OUT_C, OUT_PAR, S_SCR,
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



class BatchedFusedTreeBuilder:
    def __init__(self, rf, K, V, device, beam, budget, max_bs):
        self.rf, self.K, self.V, self.B, self.N = rf, int(K), int(V), int(beam), int(budget)
        B, K, dev = self.B, self.K, torch.device(device)
        assert self.N <= K * B * B
        assert B & (B - 1) == 0 and rf.m & (rf.m - 1) == 0 and rf.r % 64 == 0
        for name in ("codeG", "codeI", "EU"):
            assert getattr(rf, name).is_contiguous() and getattr(rf, name).dtype == torch.float32
        self.dev, self.max_bs = dev, int(max_bs)
        self.BP = max(16, B)
        wv = os.environ.get("DSPRUCE_WARPS", "auto")                      # "auto": 4 at batch <= 2, else 8
        self.warps_auto = wv == "auto"
        self.warps = 8 if self.warps_auto else int(wv)
        nc = K * B * B
        self.c_tok = torch.zeros(self.max_bs, nc, dtype=torch.long, device=dev)
        self.c_C = torch.zeros(self.max_bs, nc, dtype=torch.float32, device=dev)
        self.c_par = torch.zeros(self.max_bs, nc, dtype=torch.long, device=dev)
        self.s_scr = torch.zeros(self.max_bs, self.BP, rf.r, dtype=torch.float32, device=dev)
        self.depth_all = torch.arange(1, K + 1, device=dev).repeat_interleave(B * B)          # [nc], 1..K
        self.ar_n = torch.arange(self.N, device=dev)
        # version 7 (beam_v7): register-resident next beam (DSPRUCE_PF = 1: with prefetch, slower) and the selection
        # in one kernel
        self.pf = int(os.environ.get("DSPRUCE_PF", "0"))
        self.sel_warps = int(os.environ.get("DSPRUCE_SEL_WARPS", "4"))
        self.idx_scr = torch.zeros(self.max_bs, triton.next_power_of_2(self.N), dtype=torch.int32, device=dev)
        self.pos_scr = torch.zeros(self.max_bs, nc, dtype=torch.int32, device=dev)
        # version 8 (beam_pre_v8): version 7 with the preprocessing in four parallel kernels
        self.pre8 = None
        if B > 1 and os.environ.get("DSPRUCE_BEAM_IMPL", "11") in ("8", "11"):
            from dspruce.beam_pre_v8 import PreV8
            self.pre8 = PreV8(self.max_bs * K, V, rf.m, dev)
        # version 11 (beam_v11): the beam kernel on the B live rows
        self.te = int(os.environ.get("DSPRUCE_TE", "0"))
        self.tn = int(os.environ.get("DSPRUCE_TN", "0"))
        self.sh = int(os.environ.get("DSPRUCE_SH", "1"))

    def build_into(self, u, base, first, tree):
        """u [bs, K, d], base [bs, K, V] (bf16 / fp32: the drafted positions' base logits), first [bs] long (the
        roots), tree [bs, 3, 1 + N] long (written: rows 0-2 from column 1; column 0 left as is)."""
        K, B, N, rf = self.K, self.B, self.N, self.rf
        bs, m = u.shape[0], rf.m
        impl = os.environ.get("DSPRUCE_BEAM_IMPL", "11")
        if B == 1 and impl in ("7", "8", "11"):   # versions 7 / 8 / 11 need B >= 2 (tl.topk of 1); B = 1 (the chain in
            impl = "5"                            # MFD's tree engine) runs version 5, as the paper's SGLang runs did
        if impl in ("7", "8", "11"):              # version 7: version 5's trees; 8, 11: + parallel preprocessing
            from dspruce.beam_v4 import beam_pre_v5
            from dspruce.beam_v7 import launch_v7, select_v7
            if impl in ("8", "11"):
                from dspruce.beam_pre_v8 import PreV8, beam_pre_v8
                if self.pre8 is None:
                    self.pre8 = PreV8(self.max_bs * K, self.V, rf.m, self.dev)
                t, gi, b_sl4, sl4, o_val4, o_idx4, lse4 = beam_pre_v8(rf, u, base, self.pre8)
            else:
                t, gi, b_sl4, sl4, o_val4, o_idx4, lse4 = beam_pre_v5(rf, u, base)
            first = first.reshape(bs).to(torch.long).contiguous()
            if impl == "11":
                from dspruce.beam_v11 import launch_v11
                launch_v11(rf, t, gi, b_sl4, sl4, o_val4, o_idx4, lse4, first, self.c_tok, self.c_C, self.c_par,
                           self.s_scr, K, B, (4 if bs <= 2 else 8) if self.warps_auto else self.warps,
                           self.te, self.tn, self.sh)
            else:
                launch_v7(rf, t, gi, b_sl4, sl4, o_val4, o_idx4, lse4, first, self.c_tok, self.c_C, self.c_par,
                          K, B, self.BP, self.warps, self.pf)
            return select_v7(self.c_tok, self.c_C, self.c_par, tree, self.idx_scr, self.pos_scr, K, B, N,
                             self.sel_warps)
        if impl in ("4", "5"):                    # version 4: the chain_fused technique; 5: two-pass preprocessing
            from dspruce.beam_v4 import beam_pre_v4, beam_pre_v5, launch_v4
            pre = {"4": beam_pre_v4, "5": beam_pre_v5}[impl]
            t, gi, b_sl4, sl4, o_val4, o_idx4, lse4 = pre(rf, u, base)
            first = first.reshape(bs).to(torch.long).contiguous()
            launch_v4(rf, t, gi, b_sl4, sl4, o_val4, o_idx4, lse4, first, self.c_tok, self.c_C, self.c_par,
                      self.s_scr, K, B, self.BP, self.warps)
            return self._select(bs, tree)
        basef = base.float()
        sl = torch.topk(basef, m, -1).indices                                   # [bs, K, m]
        b_sl = basef.gather(-1, sl)
        off = basef.scatter(-1, sl, float("-inf"))
        o_idx = off.argmax(-1)                                                  # [bs, K]
        o_val = off.gather(-1, o_idx[..., None])[..., 0]
        lse_off = torch.logsumexp(off, -1)
        hr = u.float() @ rf.Wh.T + rf.bh                                        # [bs, K, r]
        Gh = (hr @ rf.Wg_h.T + rf.bg).contiguous()
        Ih = (hr @ rf.Wi_h.T + rf.bi).contiguous()
        first = first.reshape(bs).to(torch.long).contiguous()
        kern = _beam_kernel_b
        if impl == "3" and B > 1:                                       # version 3: beam_v3.py (top-k picks)
            from dspruce.beam_v3 import _beam_kernel_v3_b as kern
        kern[(bs,)](Gh, Ih, b_sl.contiguous(), sl.contiguous(), o_val.contiguous(), o_idx.contiguous(),
                              lse_off.contiguous(), rf.EU, rf.codeG, rf.codeI, first,
                              self.c_tok, self.c_C, self.c_par, self.s_scr,
                              K=K, B=B, BP=self.BP, M=m, R=rf.r, RC=64, num_warps=self.warps)
        return self._select(bs, tree)

    def _select(self, bs, tree):
        K, B, N = self.K, self.B, self.N
        nc = K * B * B
        cand_tok, cand_C, cand_par = self.c_tok[:bs], self.c_C[:bs], self.c_par[:bs]
        depth = self.depth_all
        key = cand_C.double() - depth.double() * 1e-6          # ties -> shallower first (as FusedTreeBuilder.build)
        key = torch.where(torch.isfinite(cand_C), key, torch.full_like(key, float("-inf")))
        _, sel = torch.topk(key, N, -1)                                         # [bs, N]
        order = torch.argsort(depth[sel] * (N + 1) + self.ar_n, dim=-1, stable=True)
        sel = sel.gather(-1, order)                                             # by depth
        pos_of = torch.full((bs, nc), -1, dtype=torch.long, device=self.dev)
        pos_of.scatter_(-1, sel, self.ar_n.expand(bs, N).contiguous())
        par_c = cand_par.gather(-1, sel)
        parent = torch.where(par_c >= 0, pos_of.gather(-1, par_c.clamp_min(0)), torch.full_like(par_c, -1))
        tree[:, 0, 1:].copy_(cand_tok.gather(-1, sel))
        tree[:, 1, 1:].copy_(depth[sel])
        tree[:, 2, 1:].copy_(parent + 1)
        return tree
