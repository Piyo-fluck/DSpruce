"""GPU-resident DSpruce decoding: the same algorithm as dspruce.tree.spec_generate_tree, without host syncs in the loop.

Why: in spec_generate_tree every round waits for the host (target choice -> Python tree walk -> KV crop -> drafter
launch), and the HF target forward is CPU-launch-bound, so the drafter's GPU work (~4.5 ms) and the host round trip
sit serially after verification.  Here everything after the target forward runs on the GPU in three CUDA graphs, with
fixed shapes, so the CPU starts launching the next verification right after one graph replay, and the drafter's GPU
kernels run in the GPU idle time of the CPU-bound verification.

Per round (r):
  verify   target(ids [N+1], positions, 4D tree mask) on a slot cache (SlotCache: KV written at GPU-given slots;
           returns the first L slots, L a host-side upper bound of the used length); target choice (_sample, as
           before) and the DFlash context features of all N+1 nodes are copied into static buffers.
  G_accept accepted nodes = nodes whose path matches the target's choices (anc @ mismatch == 0); the deepest is the
           end node e; the path is padded to 32 slots; tokens and the bonus are written to the output buffer; the
           target KV of the path is moved to slots anchor..anchor+31 (index_select + index_copy, all layers); the path's
           context features become the drafter's new context; anchor += a + 1.  Stop flags (stop token on the
           committed tokens, anchor >= max_length) are recorded.
  G_body   DFlash body with a static per-layer KV cache: the 32 context slots are written at ctx_start..+31, then the
           block [bonus, mask x 31] at anchor..+31 (over the context slots past the valid ones; the next round's
           context overwrites the block); the block attends to slots < anchor + 32 (context + itself, non-causal), as
           z-lab's body; lm_head on the 31 drafted positions.
  G_tree   dspruce.tree.TreeBuilder.build (beam tree, unchanged) and the next verification's ids, positions, cache slots and
           mask [N+1, Lmax] (past: slot < anchor; tree part: ancestors).
The host reads (anchor, stop) of round r-1 after launching round r (one round of lag), so at most one extra round is
run after a stop; its tokens lie after the stop point and are cut, so the output equals spec_generate_tree's.
"""
from __future__ import annotations

import time

import torch
import torch.nn.functional as F
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import rotate_half

from dspruce.zlab_chain import _extract, _sample
from dspruce.tree import TreeBuilder


class SlotCache(Cache):
    """Target KV cache with fixed buffers [1, H, Lmax, D] per layer.  update() writes the new keys/values at the slots
    in self.slots (a GPU tensor) and returns the first self.L slots (host int)."""

    def __init__(self, n_layers, kv_heads, head_dim, lmax, dtype, device):
        super().__init__(layers=[])
        # one buffer [2 * layers, H, Lmax, D] (K of layer l at 2l, V at 2l + 1): the accept step moves the path's
        # entries of all layers with one index_select + one index_copy
        self.KV = torch.zeros(2 * n_layers, kv_heads, lmax, head_dim, dtype=dtype, device=device)
        self.K = [self.KV[2 * l][None] for l in range(n_layers)]
        self.V = [self.KV[2 * l + 1][None] for l in range(n_layers)]
        self.slots, self.L = None, 0

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        self.K[layer_idx].index_copy_(2, self.slots, key_states)
        self.V[layer_idx].index_copy_(2, self.slots, value_states)
        return self.K[layer_idx][:, :, :self.L], self.V[layer_idx][:, :, :self.L]

    def get_seq_length(self, layer_idx=0):
        return self.L


def _rope(x, cos, sin):
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


# fast body: the elementwise chains of a DFlash layer as single fused kernels (Inductor, fixed shapes); the same
# formulas as Qwen3RMSNorm / RoPE / Qwen3MLP
def _rms_f(x, w, eps: float):
    xf = x.float()
    return w * (xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)).to(x.dtype)


def _add_rms_f(h, o, w, eps: float):
    h = h + o
    return h, _rms_f(h, w, eps)


def _norm_rope_f(t, w, eps: float, cos, sin, hd: int):
    """t [1, n, heads * hd] (a q or k projection) -> per-head RMSNorm, [1, heads, n, hd], RoPE."""
    x = _rms_f(t.view(1, t.shape[1], -1, hd), w, eps).transpose(1, 2)
    return x * cos[:, None] + rotate_half(x) * sin[:, None]


def _silu_mul_f(gu, inter: int):
    return F.silu(gu[..., :inter]) * gu[..., inter:]


def _zgqa_attention(module, query, key, value, attention_mask, dropout=0.0, scaling=None, **kwargs):
    """Target attention for the grouped verify (gqa=True): GQA without repeating K/V.  HF's sdpa path repeats K/V to
    all query heads whenever a mask is given (enable_gqa + a mask falls back to the math kernel), which writes and
    reads 4x the KV of the whole context per layer.  Here the query heads of one KV head become extra query rows:
    query [1, Hq, n, D] -> [1, Hkv, g n, D] (row r = j n + i: head h = kv g + j, node i), and attention_mask is the
    additive bias [1, 1, g n, L] whose rows repeat the tree mask g times (built in G_tree)."""
    b, hq, n, d = query.shape
    hk = key.shape[1]
    qg = query.reshape(b, hk, (hq // hk) * n, d)
    o = F.scaled_dot_product_attention(qg, key, value, attn_mask=attention_mask, scale=scaling)
    return o.reshape(b, hq, n, d).transpose(1, 2).contiguous(), None


_ZGQA = "dspruce_pipe_gqa"


def _register_zgqa():
    from transformers import AttentionInterface
    AttentionInterface.register(_ZGQA, _zgqa_attention)


_compiled = {}


def _fused(name):
    if name not in _compiled:
        fn = {"rms": _rms_f, "add_rms": _add_rms_f, "norm_rope": _norm_rope_f, "silu_mul": _silu_mul_f}[name]
        _compiled[name] = torch.compile(fn, dynamic=False, fullgraph=True)
    return _compiled[name]


class PipeDecoder:
    def __init__(self, draft, target, beam, budget, lmax=8192, max_rounds=4096, fast=False, gqa=False):
        """fast=True: the fused drafter (same algorithm): the beam loop of the tree in one Triton kernel
        (dspruce.beam.FusedTreeBuilder), the KV compaction of all layers in one copy, and a body with fused elementwise
        kernels (torch.compile) and stacked K/V and gate/up matmuls.
        gqa=True: the target verification attends without repeating K/V (_zgqa_attention; same masks and kernel), the
        attended length rounded up to 16 (no bias padding copy in SDPA).  Only the verification forward uses it (the
        target's attention implementation is switched for that call and restored)."""
        self.d, self.target = draft, target
        self.body = draft.body
        self.dev = target.device
        self.fast = bool(fast)
        self.gqa = bool(gqa)
        self.K, self.N, self.lmax, self.R = draft.K, int(budget), int(lmax), int(max_rounds)
        self.S = self.K + 1                                                    # 32 path / context slots
        if self.fast:
            from dspruce.beam import FusedTreeBuilder
            self.tree = FusedTreeBuilder(draft.rf, draft.K, draft.V, self.dev, beam, budget)
        else:
            self.tree = TreeBuilder(draft.rf, draft.K, draft.V, self.dev, beam, budget, graph=False)
        self.layer_ids = list(self.body.target_layer_ids)
        self.mask_id = int(draft.mask_token_id)
        tc = target.config
        dev, n1, S, L = self.dev, self.N + 1, self.S, self.lmax
        self.cache = SlotCache(tc.num_hidden_layers, tc.num_key_value_heads,
                               getattr(tc, "head_dim", tc.hidden_size // tc.num_attention_heads), L,
                               next(target.parameters()).dtype, dev)
        bc = self.body.config
        a0 = self.body.layers[0].self_attn
        self.dkv = [(torch.zeros(1, bc.num_key_value_heads, L, a0.head_dim, dtype=torch.bfloat16, device=dev),
                     torch.zeros(1, bc.num_key_value_heads, L, a0.head_dim, dtype=torch.bfloat16, device=dev))
                    for _ in self.body.layers]
        Fdim = len(self.layer_ids) * tc.hidden_size
        z = lambda *s, dt=torch.long: torch.zeros(*s, dtype=dt, device=dev)            # noqa: E731
        self.anchor_pos, self.anchor_tok, self.ctx_start, self.round = z(()), z(()), z(()), z(())
        self.stop, self.max_len = z(()), z(())
        self.stop_ids = torch.full((4,), -1, dtype=torch.long, device=dev)          # up to 4 stop ids, -1 = none
        self.info = z(2)                                                        # (anchor_pos, stop) for the host
        self.ctx_feat = z(S, Fdim, dt=torch.bfloat16)
        self.u = z(self.K, tc.hidden_size, dt=torch.bfloat16)
        self.base = z(self.K, draft.V, dt=torch.float32)
        self.ids, self.pos, self.cpos = z(n1), z(n1), z(n1)
        self.par, self.dep = z(n1), z(n1)
        self.anc = z(n1, n1, dt=torch.float32)
        self.mask = z(n1, L, dt=torch.bool)
        if self.gqa:
            self.G = tc.num_attention_heads // tc.num_key_value_heads
            self.gbias = z(1, 1, self.G * n1, L, dt=next(target.parameters()).dtype)       # rows: mask x G
            _register_zgqa()
        self.choice = z(n1)
        self.feat = z(n1, Fdim, dt=torch.bfloat16)
        self.out = z(L)
        self.acc_log = z(self.R)
        self.ar_S, self.ar_n1, self.ar_L = (torch.arange(k, device=dev) for k in (S, n1, L))
        self.masks31 = torch.full((self.K,), self.mask_id, dtype=torch.long, device=dev)
        self.pinned = [torch.zeros(2, dtype=torch.long).pin_memory() for _ in range(2)]
        self.events = [torch.cuda.Event() for _ in range(2)]
        self.graphs = None

    # ---------------------------------------------------------------- graph bodies (fixed shapes, no host sync)
    def _fast_weights(self):
        """Per layer: [k_proj; v_proj] and [gate_proj; up_proj] stacked (one matmul each)."""
        self.W_kv, self.W_gu = [], []
        for layer in self.body.layers:
            at, mlp = layer.self_attn, layer.mlp
            for lin in (at.q_proj, at.k_proj, at.v_proj, at.o_proj, mlp.gate_proj, mlp.up_proj, mlp.down_proj):
                assert lin.bias is None
            self.W_kv.append(torch.cat([at.k_proj.weight, at.v_proj.weight], 0).contiguous())
            self.W_gu.append(torch.cat([mlp.gate_proj.weight, mlp.up_proj.weight], 0).contiguous())

    def _body_fast(self, Lb):
        """_body with fused elementwise kernels and stacked K/V and gate/up matmuls (same formulas)."""
        body, emb, S = self.body, self.target.model.embed_tokens, self.S
        if not hasattr(self, "W_kv"):
            self._fast_weights()
        rms, add_rms, norm_rope, silu_mul = (_fused(k) for k in ("rms", "add_rms", "norm_rope", "silu_mul"))
        eps = body.norm.variance_epsilon
        th = rms(body.fc(self.ctx_feat[None]), body.hidden_norm.weight, eps)                # [1, S, d]
        pos_c = self.ctx_start + self.ar_S
        pos_n = self.anchor_pos + self.ar_S
        cos_c, sin_c = body.rotary_emb(th, pos_c[None])
        cos_n, sin_n = body.rotary_emb(th, pos_n[None])
        cos_cn, sin_cn = torch.cat([cos_c, cos_n], 1), torch.cat([sin_c, sin_n], 1)
        h = emb(torch.cat([self.anchor_tok.view(1), self.masks31]))[None]
        valid = (self.ar_L[:Lb] < self.anchor_pos + S).view(1, 1, 1, -1)
        layers = list(body.layers)
        x = rms(h, layers[0].input_layernorm.weight, eps)
        for i, (layer, (Kc, Vc)) in enumerate(zip(layers, self.dkv)):
            at = layer.self_attn
            hd = at.head_dim
            nk = Kc.shape[1] * hd
            q = norm_rope(at.q_proj(x), at.q_norm.weight, eps, cos_n, sin_n, hd)
            kv = F.linear(torch.cat([th, x], 1), self.W_kv[i])                              # [1, 2S, 2 nk]
            k = norm_rope(kv[..., :nk], at.k_norm.weight, eps, cos_cn, sin_cn, hd)
            v = kv[..., nk:].view(1, 2 * S, -1, hd).transpose(1, 2)
            Kc.index_copy_(2, pos_c, k[:, :, :S])
            Vc.index_copy_(2, pos_c, v[:, :, :S])
            Kc.index_copy_(2, pos_n, k[:, :, S:])
            Vc.index_copy_(2, pos_n, v[:, :, S:])
            g = q.shape[1] // Kc.shape[1]
            qg = q.reshape(1, Kc.shape[1], g * S, hd)
            o = F.scaled_dot_product_attention(qg, Kc[:, :, :Lb], Vc[:, :, :Lb], attn_mask=valid, scale=at.scaling)
            o = at.o_proj(o.reshape(1, q.shape[1], S, hd).transpose(1, 2).reshape(1, S, -1))
            h, x2 = add_rms(h, o, layer.post_attention_layernorm.weight, eps)
            mlp = layer.mlp
            m = mlp.down_proj(silu_mul(F.linear(x2, self.W_gu[i]), mlp.gate_proj.weight.shape[0]))
            w_next = layers[i + 1].input_layernorm.weight if i + 1 < len(layers) else body.norm.weight
            h, x = add_rms(h, m, w_next, eps)                    # after the last layer: x = body.norm(h)
        hs = x[:, 1:]
        self.u.copy_(hs[0])
        self.base.copy_(self.target.lm_head(hs)[0].float())

    def _body(self, Lb):
        """Lb: attended drafter-cache length (a captured bucket; the host picks one >= anchor + 32)."""
        if self.fast:
            return self._body_fast(Lb)
        body, emb = self.body, self.target.model.embed_tokens
        th = body.hidden_norm(body.fc(self.ctx_feat[None]))                           # [1, S, d]
        pos_c = self.ctx_start + self.ar_S
        pos_n = self.anchor_pos + self.ar_S
        cos_c, sin_c = body.rotary_emb(th, pos_c[None])
        cos_n, sin_n = body.rotary_emb(th, pos_n[None])
        h = emb(torch.cat([self.anchor_tok.view(1), self.masks31]))[None]            # [1, S, d]
        valid = (self.ar_L[:Lb] < self.anchor_pos + self.S).view(1, 1, 1, -1)   # context slots + the block's own
        S = self.S
        for layer, (Kc, Vc) in zip(body.layers, self.dkv):
            at = layer.self_attn
            hd = at.head_dim
            x = layer.input_layernorm(h)
            q = _rope(at.q_norm(at.q_proj(x).view(1, S, -1, hd)).transpose(1, 2), cos_n, sin_n)
            kc = _rope(at.k_norm(at.k_proj(th).view(1, S, -1, hd)).transpose(1, 2), cos_c, sin_c)
            vc = at.v_proj(th).view(1, S, -1, hd).transpose(1, 2)
            kn = _rope(at.k_norm(at.k_proj(x).view(1, S, -1, hd)).transpose(1, 2), cos_n, sin_n)
            vn = at.v_proj(x).view(1, S, -1, hd).transpose(1, 2)
            Kc.index_copy_(2, pos_c, kc)          # context: slots ctx_start..+31 (valid ones < anchor)
            Vc.index_copy_(2, pos_c, vc)
            Kc.index_copy_(2, pos_n, kn)          # block: slots anchor..+31 (overwritten by next round's context)
            Vc.index_copy_(2, pos_n, vn)
            # GQA without repeating K/V: the query heads of one KV head become extra query rows (mem-efficient kernel
            # with a broadcast mask; enable_gqa + a mask falls back to the math kernel over all Lmax slots)
            g = q.shape[1] // Kc.shape[1]
            qg = q.reshape(1, Kc.shape[1], g * self.S, hd)
            o = F.scaled_dot_product_attention(qg, Kc[:, :, :Lb], Vc[:, :, :Lb], attn_mask=valid, scale=at.scaling)
            o = o.reshape(1, q.shape[1], self.S, hd)
            h = h + at.o_proj(o.transpose(1, 2).reshape(1, self.S, -1))
            h = h + layer.mlp(layer.post_attention_layernorm(h))
        hs = body.norm(h)[:, 1:]                                                       # [1, K, d]
        self.u.copy_(hs[0])
        self.base.copy_(self.target.lm_head(hs)[0].float())

    def _tree(self):
        toks, parent, depth, _, anc = self.tree.build(self.u, self.base, self.anchor_tok)
        z1 = torch.zeros(1, dtype=torch.long, device=self.dev)
        dep = torch.cat([z1, depth])
        self.ids.copy_(torch.cat([self.anchor_tok.view(1), toks]))
        self.dep.copy_(dep)
        self.par.copy_(torch.cat([z1 - 1, parent + 1]))
        self.anc.copy_(anc)
        self.pos.copy_(self.anchor_pos + dep)
        self.cpos.copy_(self.anchor_pos + self.ar_n1)
        m = (self.ar_L < self.anchor_pos)[None].expand(self.N + 1, -1).clone()
        m.index_copy_(1, self.cpos, anc > 0)
        if self.gqa:
            bias = torch.zeros(m.shape, dtype=self.gbias.dtype, device=self.dev).masked_fill_(~m, float("-inf"))
            self.gbias.view(self.G, self.N + 1, self.lmax).copy_(bias[None].expand(self.G, -1, -1))
        else:
            self.mask.copy_(m)

    def _accept(self):
        S = self.S
        match = (self.ids == self.choice[self.par.clamp_min(0)]) | (self.ar_n1 == 0)
        accm = (self.anc @ (~match).float()) == 0                                       # whole path matches
        e = torch.argmax(torch.where(accm, self.dep, torch.full_like(self.dep, -1)))
        e1 = e.view(1)                                   # (indexing with a 0-d tensor would sync the host)
        a = self.dep[e1].reshape(())
        slot = torch.where(self.anc[e1][0] > 0, self.dep, torch.full_like(self.dep, S))
        path = torch.full((S + 1,), 0, dtype=torch.long, device=self.dev) + e
        path = path.scatter(0, slot, self.ar_n1)[:S]                                   # path[k] = node at depth k
        bonus = self.choice[e1].reshape(())
        ap = self.anchor_pos
        widx = ap + self.ar_S
        tp = self.ids[path]
        self.out.index_copy_(0, widx, tp)
        new_ap = ap + a + 1
        self.out.index_copy_(0, new_ap.view(1), bonus.view(1))
        live = (self.ar_S >= 1) & (self.ar_S <= a)
        hit = (torch.isin(tp, self.stop_ids) & live).any() | torch.isin(bonus.view(1), self.stop_ids).any()
        src = ap + path
        if self.fast:
            KV = self.cache.KV
            KV.index_copy_(2, widx, KV.index_select(2, src))
        else:
            for Kl, Vl in zip(self.cache.K, self.cache.V):
                Kl.index_copy_(2, widx, Kl.index_select(2, src))
                Vl.index_copy_(2, widx, Vl.index_select(2, src))
        self.ctx_feat.copy_(self.feat[path])
        self.acc_log.index_copy_(0, self.round.view(1), (a + 1).view(1))
        self.stop.copy_(self.stop | hit.long() | (new_ap >= self.max_len).long())
        self.ctx_start.copy_(ap)
        self.anchor_pos.copy_(new_ap)
        self.anchor_tok.copy_(bonus)
        self.round.add_(1)
        self.info.copy_(torch.stack([self.anchor_pos, self.stop]))

    def _capture(self):
        self.buckets = [b for b in (1024, 2048, 3072, 4096, 6144, 8192, 12288, 16384) if b < self.lmax] + [self.lmax]
        fns = [self._accept, self._tree] + [lambda b=b: self._body(b) for b in self.buckets]
        self.anchor_pos.fill_(64)
        self.ctx_start.fill_(32)
        self.max_len.fill_(self.lmax)
        side = torch.cuda.Stream()
        side.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(side):
            for _ in range(2):
                for f in fns:
                    self.anchor_pos.fill_(64)
                    self.ctx_start.fill_(32)
                    self.round.zero_()
                    f()
        torch.cuda.current_stream().wait_stream(side)
        graphs = []
        for f in fns:
            self.anchor_pos.fill_(64)
            self.ctx_start.fill_(32)
            self.round.zero_()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                f()
            graphs.append(g)
        self.g_accept, self.g_tree = graphs[0], graphs[1]
        self.g_body = dict(zip(self.buckets, graphs[2:]))
        self.graphs = graphs
        print(f"[pipe] CUDA graphs captured (body buckets {self.buckets})", flush=True)

    def _bucket(self, need):
        return next(b for b in self.buckets if b >= need)

    # ---------------------------------------------------------------- decoding
    def _prompt_ctx(self, feat, n):
        """Write the prompt's DFlash context K/V (positions 0..n-1) into the drafter cache (once per prompt)."""
        body = self.body
        th = body.hidden_norm(body.fc(feat))                                            # [1, n, d]
        cos, sin = body.rotary_emb(th, torch.arange(n, device=self.dev)[None])
        idx = torch.arange(n, device=self.dev)
        for layer, (Kc, Vc) in zip(body.layers, self.dkv):
            at = layer.self_attn
            kc = _rope(at.k_norm(at.k_proj(th).view(1, n, -1, at.head_dim)).transpose(1, 2), cos, sin)
            Kc.index_copy_(2, idx, kc)
            Vc.index_copy_(2, idx, at.v_proj(th).view(1, n, -1, at.head_dim).transpose(1, 2))

    def _verify(self, need):
        """Target forward on the current tree; need = host-side upper bound of the used cache length."""
        target, cache = self.target, self.cache
        if not self.gqa:
            cache.slots, cache.L = self.cpos, min(self.lmax, need)
            return target(self.ids[None], position_ids=self.pos[None],
                          attention_mask=self.mask[None, None, :, :cache.L],
                          past_key_values=cache, use_cache=True, output_hidden_states=True)
        cache.slots, cache.L = self.cpos, min(self.lmax, (need + 15) // 16 * 16)
        cfg = target.config
        impl = cfg._attn_implementation
        cfg._attn_implementation = _ZGQA
        try:
            return target(self.ids[None], position_ids=self.pos[None], attention_mask=self.gbias[..., :cache.L],
                          past_key_values=cache, use_cache=True, output_hidden_states=True)
        finally:
            cfg._attn_implementation = impl

    @torch.inference_mode()
    def generate(self, input_ids, max_new_tokens, stop_token_ids, temperature, stats=None, timing=None):
        def mark(key):
            if timing is not None and key not in timing:
                torch.cuda.synchronize()
                timing[key] = time.perf_counter()
        target, dev = self.target, self.dev
        if self.graphs is None:
            self._capture()
        mark("start")
        n_in = int(input_ids.shape[1])
        max_length = n_in + int(max_new_tokens)
        assert max_length + 2 * self.S + self.N + 2 <= self.lmax, (n_in, max_new_tokens, self.lmax)
        stops = list(stop_token_ids) if stop_token_ids is not None else []
        assert len(stops) <= 4
        self.stop_ids.copy_(torch.tensor(stops + [-1] * (4 - len(stops)), dtype=torch.long))
        cache = self.cache
        # prefill (eager, as z-lab)
        cache.slots, cache.L = torch.arange(n_in, device=dev), n_in
        causal = torch.ones(n_in, n_in, dtype=torch.bool, device=dev).tril()[None, None]
        o = target(input_ids, position_ids=torch.arange(n_in, device=dev)[None], attention_mask=causal,
                   past_key_values=cache, use_cache=True, logits_to_keep=1, output_hidden_states=True)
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
        self.g_body[self._bucket(n_in + self.S)].replay()                              # first drafter forward
        mark("decode_start")
        self.g_tree.replay()
        a_known, r = n_in, 0
        while True:
            o = self._verify(a_known + self.S + self.N + 1)
            self.choice.copy_(_sample(o.logits, temperature)[0])
            self.feat.copy_(_extract(o.hidden_states, self.layer_ids)[0])
            self.g_accept.replay()
            self.g_body[self._bucket(min(self.lmax, a_known + 3 * self.S))].replay()   # anchor <= a_known + 2S
            self.g_tree.replay()
            pb = self.pinned[r % 2]
            pb.copy_(self.info, non_blocking=True)
            self.events[r % 2].record()
            r += 1
            if r >= 2:
                self.events[r % 2].synchronize()                                        # round r-2 (0-based r-1)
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
