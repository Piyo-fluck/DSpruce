"""The serial part of a DSpruce drafting round on the device (paper Sec. 4.2-4.3): SerialDraft.

The chain: d_1..d_K from the backbone's slot states u [K, d] and base logits b [K, V] with the head's recurrence, one host
sync per round (or none, inside a CUDA graph).  The head's tables are precomputed once: the code half of z_j folded
into per-token tables codeG / codeI ([V, r]), the correction table EU = E_out U ([V, r]), and the state-independent
projections of u.  Per step only the top-M shortlist rows are touched; the best entry off the shortlist and the log-sum-
exp of the rest are computed once for all K positions (Lemma 1), so a step costs O(M r) independent of V.
The tree builders (dspruce.tree, dspruce.beam*) read the same tables from a SerialDraft instance.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F


def gumbel_noise(u):
    return -torch.log((-torch.log(u.clamp_min(1e-20))).clamp_min(1e-20))


class SerialDraft:
    """The serial part of a drafting round for dspruce.head.DSpruceHead (kind P / RF) on the device, with at most one
    host sync per round.  Greedy drafts (tau = 0) or Gumbel-max drafts at temperature tau with the given noise.
    RF: the code half of z_j is folded into per-token tables, gate(z_j) = (codeN Wg_c^T)[x_{j-1}] + Wg_h hr_j + b_g
    (likewise inp); corr_j = (E_out U)[shortlist_j] s_j; and argmax over V = the better of the best corrected shortlist
    entry and the best entry off the shortlist (precomputed for all j at once), ties to the lower index as argmax.
    On CUDA the K-step chain is captured once as a CUDA graph with static input / output buffers."""

    def __init__(self, head, E_out, K, device, graph=True, m=None, restrict=False):
        """m: shortlist size at inference (default: the head's); restrict=True: drafts only from the shortlist (the
        best off-shortlist entry is never taken; an ablation of the full-vocabulary support)."""
        self.kind, self.K, self.V = head.kind, K, E_out.shape[0]
        self.restrict = bool(restrict)
        self.dev = torch.device(device)
        self.use_graph = graph and self.dev.type == "cuda"
        self.graph = None
        if self.kind == "RF":
            f = lambda t: t.detach().float()                                     # noqa: E731
            r = self.r = head.r
            self.m = int(m) if m else head.m
            codeN = F.normalize(f(head.code.weight), dim=-1) * (r ** 0.5)
            Wg, Wi = f(head.gate.weight), f(head.inp.weight)
            self.codeG, self.codeI = codeN @ Wg[:, :r].T, codeN @ Wi[:, :r].T     # [V, r]
            del codeN
            self.Wg_h, self.Wi_h = Wg[:, r:].contiguous(), Wi[:, r:].contiguous()
            self.bg, self.bi = f(head.gate.bias), f(head.inp.bias)
            self.Wh, self.bh = f(head.h2r.weight), f(head.h2r.bias)
            from dspruce.head import corr_table_f32
            self.EU = corr_table_f32(head, E_out)                                 # [V, r] (E_out U [+ W_res])

    def chain(self, u, base, noise, tau, first):
        """u [K, d], base [K, V] f32, noise [K, V] f32, tau 0-d f32, first 0-d long (all on the device) ->
        drafts [K] long, corr [K, m] f32 and shortlist [K, m] (RF; None for P).  No host sync."""
        zn = base + tau * noise
        if self.kind == "P":
            return zn.argmax(-1), None, None
        V = self.V
        sl = torch.topk(base, self.m, -1).indices                                # [K, m]
        off = zn.scatter(-1, sl, float("-inf"))
        o_idx = off.argmax(-1)
        o_val = off.gather(-1, o_idx[:, None])[:, 0]
        b_sl, n_sl = base.gather(-1, sl), noise.gather(-1, sl)
        hr = u.float() @ self.Wh.T + self.bh                                     # [K, r]
        Gh, Ih = hr @ self.Wg_h.T + self.bg, hr @ self.Wi_h.T + self.bi
        EUsl = self.EU[sl]                                                       # [K, m, r]
        s = hr.new_zeros(self.r)
        prev = first
        drafts, corrs = [], []
        for j in range(self.K):
            pv = prev.view(1)                                    # index_select: a 0-d index would sync (.item)
            a = torch.sigmoid(self.codeG.index_select(0, pv)[0] + Gh[j])
            s = a * s + (1 - a) * torch.tanh(self.codeI.index_select(0, pv)[0] + Ih[j])
            corr = EUsl[j] @ s                                                   # [m]
            v = (b_sl[j] + corr) + tau * n_sl[j]                                 # same order as the reference loop
            vmax = v.max()
            i_in = torch.where(v == vmax, sl[j], V).min()
            take = (vmax > o_val[j]) | ((vmax == o_val[j]) & (i_in < o_idx[j]))
            prev = i_in if self.restrict else torch.where(take, i_in, o_idx[j])
            drafts.append(prev)
            corrs.append(corr)
        return torch.stack(drafts), torch.stack(corrs), sl

    def __call__(self, u, base, first, tau, noise):
        """noise None (greedy) or [K, V].  Returns device tensors (graph outputs are overwritten by the next call)."""
        if not self.use_graph:
            f0 = first.reshape(()).to(self.dev) if torch.is_tensor(first) else torch.tensor(int(first), device=self.dev)
            return self.chain(u, base, torch.zeros_like(base) if noise is None else noise,
                              torch.tensor(float(tau), device=self.dev), f0)
        if self.graph is None:
            self._capture(u, base)
        self.u_in.copy_(u)
        self.base_in.copy_(base)
        if noise is not None:
            self.noise_in.copy_(noise)
            self.noise_zero = False
        elif not self.noise_zero:
            self.noise_in.zero_()
            self.noise_zero = True
        self.tau_in.fill_(float(tau))
        if torch.is_tensor(first):                                # a device tensor: no host sync
            self.first_in.copy_(first.reshape(()))
        else:
            self.first_in.fill_(int(first))
        self.graph.replay()
        return self.out

    def _capture(self, u, base):
        dev = self.dev
        self.u_in, self.base_in = u.clone(), base.clone()
        self.noise_in, self.noise_zero = torch.zeros_like(base), True
        self.tau_in = torch.zeros((), device=dev)
        self.first_in = torch.zeros((), dtype=torch.long, device=dev)
        args = (self.u_in, self.base_in, self.noise_in, self.tau_in, self.first_in)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                self.chain(*args)
        torch.cuda.current_stream().wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self.out = self.chain(*args)
        self.graph = g


