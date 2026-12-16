"""GPU-resident DSpruce decoding (dspruce.pipe.PipeDecoder) for hybrid Gated-DeltaNet targets (Qwen3.5 / Qwen3.6).

The verification of a hybrid target cannot flatten the tree into the recurrent state, so the target's Gated-DeltaNet
(GDN) layers verify the tree with MFD's exact tree kernels (MFD release inference/hf: qwen35_tree.py, tree_gdn_kernel.py,
used here unchanged: tree_prep = the short causal convolution over each node's parent-pointer window + SiLU + l2 norm,
tree_gdn = the gated delta rule restricted to ancestors from the committed state S0), and the commit after the accept
step is MFD's qwen35_tree.commit formula done on the GPU inside pipe's accept graph:

  S_e = exp(G_e) S0 + sum_{j on the accepted path} exp(G_e - G_j) k_j u_j^T,   conv state = the window of node e

(e = the deepest accepted node; the path is pipe's 32-slot path, its padding slots get weight 0).  The attention layers
use pipe's slot cache (only the attention layers are cached; the accept step moves their path entries) and pipe's
masks / grouped verification.  Differences to pipe, all in this file:

  HybridSlotCache   K/V buffers for the attention layers only (layer index -> buffer), the GDN states as two stacked
                    buffers R [L_gdn, 1, H, d_k, d_v] (fp32, as fla's chunk kernel returns them) and C [L_gdn, 1,
                    conv_dim, kernel], has_previous_state() = True (the verification always continues a state)
  _tree             also the ancestor matrix as int8 and every node's conv window (MFD's TreeContext.conv_index, here
                    from the parent pointers on the GPU)
  _verify           the GDN layers (patched once, install()) run _gdn_tree_forward while the decoder's context is
                    active: MFD's kernels on the static buffers, their u / k / G / x kept in static buffers for the commit
  _accept           the GDN commit, then pipe's accept (attention K/V of the attention layers only)
  prefill           SGLang-free native forward on a hybrid DynamicCache (the chunked GDN kernels), then its attention K/V
                    and GDN states are copied into the slot cache

Correctness: the host-loop reference (dspruce.tree.spec_generate_tree with qwen35_tree) and the AR outputs at T = 0.
"""
from __future__ import annotations

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache

from dspruce.pipe import PipeDecoder

_ACTIVE = None   # the HybridPipeDecoder whose verification forward is running


def _gdn_tree_forward(layer, hidden_states, dec):
    """MFD's qwen35_tree._tree_forward on the decoder's static buffers (same kernels and formulas)."""
    from tree_gdn_kernel import tree_gdn, tree_prep
    j = dec.gdn_j[layer.layer_idx]
    cache = dec.cache
    h = hidden_states[0]
    n, dtype = h.shape[0], h.dtype
    x = layer.in_proj_qkv(h)                                                   # [n, conv_dim], before the convolution
    q, k, v = tree_prep(x, cache.C[j, 0], dec.conv_index, layer.conv1d.weight.squeeze(1),
                        layer.num_k_heads, layer.num_v_heads, layer.head_k_dim)
    beta = layer.in_proj_b(h).float().sigmoid()
    g = -layer.A_log.float().exp() * F.softplus(layer.in_proj_a(h).float() + layer.dt_bias.float())
    G = dec.anc @ g                                                            # [n, H]: log decay along each root path
    u, o = tree_gdn(q, k, v, G, beta, cache.R[j, 0], dec.anc8)
    z = layer.in_proj_z(h).reshape(-1, layer.head_v_dim)
    core = layer.norm(o.reshape(-1, layer.head_v_dim).to(dtype), z)
    dec.st_u[j].copy_(u)
    dec.st_k[j].copy_(k)
    dec.st_G[j].copy_(G)
    dec.st_x[j].copy_(x)
    return layer.out_proj(core.reshape(1, n, -1))


def install(target) -> int:
    """Route the GDN layers through _gdn_tree_forward while a HybridPipeDecoder verifies (else: the forward as it was,
    e.g. MFD's qwen35_tree wrapper for MFD's own drafters, or the native one)."""
    count = 0
    for module in target.modules():
        if type(module).__name__ != "Qwen3_5GatedDeltaNet" or getattr(module, "_dspruce_patched", False):
            continue
        prev = module.forward

        def forward(hidden_states, cache_params=None, attention_mask=None, _prev=prev, _layer=module, **kwargs):
            if _ACTIVE is None:
                return _prev(hidden_states, cache_params=cache_params, attention_mask=attention_mask, **kwargs)
            return _gdn_tree_forward(_layer, hidden_states, _ACTIVE)

        module.forward = forward
        module._dspruce_patched = True
        count += 1
    return count


class HybridSlotCache(Cache):
    def __init__(self, tc, lmax, dtype, device):
        super().__init__(layers=[])
        types = list(tc.layer_types)
        self.attn = [i for i, t in enumerate(types) if t == "full_attention"]
        self.gdn = [i for i, t in enumerate(types) if t == "linear_attention"]
        self.attn_j = {i: j for j, i in enumerate(self.attn)}
        hd = getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads)
        self.KV = torch.zeros(2 * len(self.attn), tc.num_key_value_heads, lmax, hd, dtype=dtype, device=device)
        self.K = [self.KV[2 * j][None] for j in range(len(self.attn))]
        self.V = [self.KV[2 * j + 1][None] for j in range(len(self.attn))]
        nk, nv = tc.linear_num_key_heads, tc.linear_num_value_heads
        dk, dv, ker = tc.linear_key_head_dim, tc.linear_value_head_dim, tc.linear_conv_kernel_dim
        self.conv_dim = 2 * nk * dk + nv * dv
        self.R = torch.zeros(len(self.gdn), 1, nv, dk, dv, dtype=torch.float32, device=device)
        self.C = torch.zeros(len(self.gdn), 1, self.conv_dim, ker, dtype=dtype, device=device)
        self.slots, self.L = None, 0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        j = self.attn_j[layer_idx]
        self.K[j].index_copy_(2, self.slots, key_states)
        self.V[j].index_copy_(2, self.slots, value_states)
        return self.K[j][:, :, :self.L], self.V[j][:, :, :self.L]

    def get_seq_length(self, layer_idx=0):
        return self.L

    def has_previous_state(self, layer_idx=None):
        return True


class HybridPipeDecoder(PipeDecoder):
    def __init__(self, draft, target, beam, budget, lmax=16384, max_rounds=8192, fast=False, gqa=False):
        super().__init__(draft, target, beam, budget, lmax=lmax, max_rounds=max_rounds, fast=fast, gqa=gqa)
        tc = target.config
        dev, n1 = self.dev, self.N + 1
        dtype = next(target.parameters()).dtype
        self.cache = HybridSlotCache(tc, self.lmax, dtype, dev)                 # replaces pipe's all-layer cache
        torch.cuda.empty_cache()
        c = self.cache
        self.gdn_j = {i: j for j, i in enumerate(c.gdn)}
        Lg = len(c.gdn)
        nk, nv = tc.linear_num_key_heads, tc.linear_num_value_heads
        dk, dv = tc.linear_key_head_dim, tc.linear_value_head_dim
        self.ker = tc.linear_conv_kernel_dim
        self.rep = nv // nk
        self.anc8 = torch.zeros(n1, n1, dtype=torch.int8, device=dev)
        self.conv_index = torch.zeros(n1, self.ker, dtype=torch.int32, device=dev)
        self.st_u = torch.zeros(Lg, n1, nv, dv, dtype=torch.float32, device=dev)
        self.st_k = torch.zeros(Lg, n1, nk, dk, dtype=torch.bfloat16, device=dev)
        self.st_G = torch.zeros(Lg, n1, nv, dtype=torch.float32, device=dev)
        self.st_x = torch.zeros(Lg, n1, c.conv_dim, dtype=dtype, device=dev)
        n_patched = install(target)
        print(f"[pipe_hybrid] {len(c.attn)} attention layers (slot cache), {Lg} GDN layers (MFD tree kernels, "
              f"{n_patched} patched now), lmax {self.lmax}", flush=True)

    # ---------------------------------------------------------------- graph bodies
    def _tree(self):
        super()._tree()
        self.anc8.copy_((self.anc > 0).to(torch.int8))
        # conv window of node i, oldest first, as indices into [cached conv state (ker) ; nodes]:
        # newest first = node i, its parent, grandparent, ... (while inside the tree), then the cached inputs
        # ker-1, ker-2, ... (MFD's TreeContext; the root is node 0, parent -1)
        K, n1 = self.ker, self.N + 1
        node = self.ar_n1
        cols, p, m = [K + node], node, torch.ones(n1, dtype=torch.long, device=self.dev)
        inside = torch.ones(n1, dtype=torch.bool, device=self.dev)
        for t in range(1, K):
            p = torch.where(inside, self.par[p.clamp_min(0)], torch.full_like(p, -1))
            inside = inside & (p >= 0)
            m = m + inside.long()
            cols.append(torch.where(inside, K + p.clamp_min(0), (K - 1) - (t - m)))
        self.conv_index.copy_(torch.stack(cols[::-1], 1).to(torch.int32))

    def _gdn_commit(self):
        """qwen35_tree.commit for every GDN layer at once, from the accepted path (before the attention K/V move)."""
        S, c = self.S, self.cache
        match = (self.ids == self.choice[self.par.clamp_min(0)]) | (self.ar_n1 == 0)
        accm = (self.anc @ (~match).float()) == 0
        e = torch.argmax(torch.where(accm, self.dep, torch.full_like(self.dep, -1)))
        e1 = e.view(1)
        a = self.dep[e1].reshape(())
        slot = torch.where(self.anc[e1][0] > 0, self.dep, torch.full_like(self.dep, S))
        path = (torch.full((S + 1,), 0, dtype=torch.long, device=self.dev) + e).scatter(0, slot, self.ar_n1)[:S]
        valid = (self.ar_S <= a).float()                                                      # [S]
        u = self.st_u[:, path].transpose(1, 2)                                                # [Lg, H, S, dv]
        k = self.st_k[:, path].float().transpose(1, 2)                                        # [Lg, Hk, S, dk]
        if self.rep > 1:
            k = k.repeat_interleave(self.rep, dim=1)
        Gp = self.st_G[:, path].transpose(1, 2)                                               # [Lg, H, S]
        Ge = self.st_G.index_select(1, e1)[:, 0]                                              # [Lg, H]
        w = (Ge[..., None] - Gp).exp() * valid
        new = Ge.exp()[..., None, None] * c.R[:, 0] + (k * w[..., None]).transpose(-1, -2) @ u
        win = self.conv_index.index_select(0, e1)[0].long()                                   # [ker]
        src = torch.cat([c.C[:, 0], self.st_x.transpose(1, 2).to(c.C.dtype)], dim=-1)          # [Lg, conv_dim, ker + n1]
        conv_new = src.index_select(2, win)
        c.R[:, 0].copy_(new)
        c.C[:, 0].copy_(conv_new)

    def _accept(self):
        self._gdn_commit()
        super()._accept()

    def _verify(self, need):
        global _ACTIVE
        _ACTIVE = self
        try:
            return super()._verify(need)
        finally:
            _ACTIVE = None

    # ---------------------------------------------------------------- decoding
    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, stop_token_ids, temperature, stats=None, timing=None):
        """pipe's generate with the prefill on a hybrid DynamicCache (native chunked GDN kernels), copied into the
        slot cache; the rest is pipe's loop."""
        import time
        from transformers import DynamicCache
        from dspruce.zlab_chain import _extract, _sample

        def mark(key):
            if timing is not None and key not in timing:
                torch.cuda.synchronize()
                timing[key] = time.perf_counter()
        target, dev, c = self.target, self.dev, self.cache
        if self.graphs is None:
            self._capture()
        mark("start")
        n_in = int(input_ids.shape[1])
        max_length = n_in + int(max_new_tokens)
        assert max_length + 2 * self.S + self.N + 2 <= self.lmax, (n_in, max_new_tokens, self.lmax)
        stops = list(stop_token_ids) if stop_token_ids is not None else []
        assert len(stops) <= 4
        self.stop_ids.copy_(torch.tensor(stops + [-1] * (4 - len(stops)), dtype=torch.long))
        dc = DynamicCache(config=target.config)
        o = target(input_ids, position_ids=torch.arange(n_in, device=dev)[None], past_key_values=dc, use_cache=True,
                   logits_to_keep=1, output_hidden_states=True)
        for i in c.attn:
            j = c.attn_j[i]
            c.K[j][:, :, :n_in].copy_(dc.layers[i].keys)
            c.V[j][:, :, :n_in].copy_(dc.layers[i].values)
        for i in c.gdn:
            j = self.gdn_j[i]
            c.R[j].copy_(dc.layers[i].recurrent_states)
            c.C[j].copy_(dc.layers[i].conv_states)
        del dc
        c.L = n_in
        first = _sample(o.logits, temperature)[0, -1]
        feat = _extract(o.hidden_states, self.layer_ids)
        mark("prefill_end")
        self.out.fill_(self.mask_id)
        self.out[:n_in] = input_ids[0]
        self.out[n_in] = first
        self.anchor_pos.fill_(n_in)
        self.ctx_start.fill_(n_in)
        self.anchor_tok.copy_(first)
        self.round.zero_()
        self.stop.copy_(torch.isin(first.view(1), self.stop_ids).any().long())
        self.max_len.fill_(max_length)
        self.ctx_feat.zero_()
        self._prompt_ctx(feat, n_in)
        self.g_body[self._bucket(n_in + self.S)].replay()
        mark("decode_start")
        self.g_tree.replay()
        a_known, r = n_in, 0
        while True:
            o = self._verify(a_known + self.S + self.N + 1)
            self.choice.copy_(_sample(o.logits, temperature)[0])
            self.feat.copy_(_extract(o.hidden_states, self.layer_ids)[0])
            self.g_accept.replay()
            self.g_body[self._bucket(min(self.lmax, a_known + 3 * self.S))].replay()
            self.g_tree.replay()
            pb = self.pinned[r % 2]
            pb.copy_(self.info, non_blocking=True)
            self.events[r % 2].record()
            r += 1
            if r >= 2:
                self.events[r % 2].synchronize()
                a_known, stop = (int(x) for x in self.pinned[r % 2].tolist())
                if stop or r >= self.R - 1:
                    n_rounds = r - 1
                    break
        torch.cuda.synchronize()
        out = self.out[:a_known + 1][None]
        acc = self.acc_log[:n_rounds].tolist()
        out = out[:, :max_length]
        out = out[:, out[0] != self.mask_id]
        if stop_token_ids is not None:
            st = torch.tensor(stop_token_ids, device=dev)
            idx = torch.isin(out[0][n_in:], st).nonzero(as_tuple=True)[0]
            if idx.numel() > 0:
                out = out[:, :n_in + idx[0] + 1]
        if isinstance(stats, list):
            stats.extend(acc)
        mark("end")
        return out
