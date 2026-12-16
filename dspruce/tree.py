"""Tree drafting and tree verification inside z-lab's DFlash loop (HF), for the public DFlash body alone (rf=None,
a tree whose nodes are ranked by the product of the per-position distributions) and with the DSpruce head (rf=SerialDraft:
each branch carries its own head state, so every node's distribution is conditioned on the tokens of its own branch).

Tree construction (TreeBuilder, one CUDA graph, no host sync).  The body runs once per round, as in the chain: slot
states u_1..u_K and base logits b_1..b_K are shared by all branches.  A beam of width B walks the K depths; a beam
entry holds its token, its head state and the cumulative log-probability C of its prefix under the draft.  At depth
j each entry advances the head one step (RF: gated state update with its own predecessor token; the corrected logits
b_j + Delta_j live on the top-M shortlist of b_j plus the best off-shortlist token), and the exact log-probabilities
over the whole vocabulary come from the shortlist values and the precomputed off-shortlist log-sum-exp (no V-sized
work per step).  Each entry proposes its B best children (score C + log q); all children are tree candidates and the
B best become the next beam.  Finally the `budget` best candidates by C form the tree: since log q <= 0, a child never
scores above its parent (ties broken toward the shallower node), so the selection is always a tree containing the
root.  Without a head (rf=None) the children of every entry at depth j are the same top-B tokens of b_j.

Verification (spec_generate_tree, a copy of dspruce.zlab_chain.spec_generate_chain with the chain replaced by the tree).  The
target reads [root, tree nodes] in one pass with an ancestor mask and positions start + depth.  Walking from the root,
the target's token at the current node (argmax at T = 0, a sample at T > 0, drawn for all nodes at once) is looked up
among the node's children: if present the walk moves there, else that token is the bonus and the round ends.  The
output therefore always consists of the target's own tokens (exact at any temperature; equal to greedy AR at T = 0).
The target's KV cache keeps the accepted path (gathered in order) and DFlash's context features are the target hidden
states at the path's nodes.
"""
from __future__ import annotations

import time

import torch
from transformers import DynamicCache

from dspruce.zlab_chain import _extract, _sample


class TreeBuilder:
    """Builds a draft tree of `budget` nodes (+ the root) from one round's u [K, d] and base logits [K, V] f32."""

    def __init__(self, rf, K, V, device, beam=4, budget=31, graph=True, depth_bonus=0.0):
        self.rf, self.K, self.V, self.B, self.N = rf, int(K), int(V), int(beam), int(budget)
        self.depth_bonus = float(depth_bonus)        # added per depth to the final top-N key (DARTree pruned: -0.2)
        assert self.N <= self.K * self.B * self.B
        self.dev = torch.device(device)
        self.use_graph = graph and self.dev.type == "cuda"
        self.graph = None
        # built here, outside any capture (repeat_interleave computes its output size on the host)
        self.depth_all = torch.arange(1, self.K + 1, device=self.dev).repeat_interleave(self.B * self.B)
        self.C0 = torch.full((self.B,), float("-inf"), device=self.dev)      # beam scores at depth 0: only the root
        self.C0[0] = 0.0                                                        # (a host scalar write: not in a capture)

    def build(self, u, base, first):
        """-> tokens [N] long, parent [N] long (index into the returned nodes, -1 = root), depth [N] long (1..K),
        score [N] f32, anc [N+1, N+1] f32 (anc[i, k] = 1 if node k is node i or an ancestor of it; index 0 = root);
        nodes sorted by depth (parents before children).  Fixed shapes, no host sync."""
        K, B, dev = self.K, self.B, base.device
        rf = self.rf
        if rf is not None:
            m = rf.m
            sl = torch.topk(base, m, -1).indices                                   # [K, m]
            b_sl = base.gather(-1, sl)
            off = base.scatter(-1, sl, float("-inf"))
            o_idx = off.argmax(-1)                                                 # best off-shortlist token
            o_val = off.gather(-1, o_idx[:, None])[:, 0]
            lse_off = torch.logsumexp(off, -1)                                     # [K]
            hr = u.float() @ rf.Wh.T + rf.bh
            Gh, Ih = hr @ rf.Wg_h.T + rf.bg, hr @ rf.Wi_h.T + rf.bi                # [K, r]
            EUsl = rf.EU[sl]                                                       # [K, m, r]
            cand_tok = torch.cat([sl, o_idx[:, None]], 1)                          # [K, m+1]
        else:
            lq = torch.log_softmax(base, -1)
            top_lq, top_tok = torch.topk(lq, B, -1)                                # [K, B]
        # beam: B entries; at depth 0 only entry 0 (the root) is live
        tok = first.reshape(1).expand(B).clone()
        C = self.C0.clone()
        beam_node = torch.full((B,), -1, dtype=torch.long, device=dev)            # candidate index of each entry
        s = torch.zeros(B, rf.r, device=dev) if rf is not None else None
        all_tok, all_C, all_par = [], [], []
        for j in range(K):
            if rf is not None:
                a = torch.sigmoid(rf.codeG.index_select(0, tok) + Gh[j])
                s = a * s + (1 - a) * torch.tanh(rf.codeI.index_select(0, tok) + Ih[j])   # [B, r]
                vals = b_sl[j][None] + s @ EUsl[j].T                               # [B, m]
                logits = torch.cat([vals, o_val[j].expand(B, 1)], 1)               # [B, m+1]
                Z = torch.logsumexp(torch.cat([vals, lse_off[j].expand(B, 1)], 1), 1, keepdim=True)
                ctop, cidx = torch.topk(logits - Z, B, -1)                         # [B, B]
                ctok = cand_tok[j][cidx]
            else:
                ctop = top_lq[j][None].expand(B, B)
                ctok = top_tok[j][None].expand(B, B)
            child_C = C[:, None] + ctop                                            # [B, B]
            base_idx = j * B * B
            all_tok.append(ctok.reshape(-1))
            all_C.append(child_C.reshape(-1))
            all_par.append(beam_node[:, None].expand(B, B).reshape(-1))
            nb_C, nb = torch.topk(child_C.reshape(-1), B)                          # next beam
            par_entry = nb // B
            tok = ctok.reshape(-1)[nb]
            if rf is not None:
                s = s[par_entry]
            C = nb_C
            beam_node = base_idx + nb
        cand_tok = torch.cat(all_tok)                                              # [K*B*B]
        cand_C = torch.cat(all_C)
        cand_par = torch.cat(all_par)
        depth = self.depth_all
        # ties -> shallower first.  float64: a child's C never exceeds its parent's (log q <= 0), and in float32 the
        # 1e-6 depth term is below the spacing for |C| >= 16, so a parent and a child with equal C could get equal
        # keys and torch.topk could take the child alone; in float64 the parent's key is always strictly larger
        dd = depth.double()
        key = cand_C.double() + dd * self.depth_bonus - dd * 1e-6
        key = torch.where(torch.isfinite(cand_C), key, torch.full_like(key, float("-inf")))
        _, sel = torch.topk(key, self.N)
        order = torch.argsort(depth[sel] * (self.N + 1) + torch.arange(self.N, device=dev), stable=True)
        sel = sel[order]                                                           # by depth
        pos_of = torch.full((cand_tok.numel(),), -1, dtype=torch.long, device=dev)
        pos_of[sel] = torch.arange(self.N, device=dev)
        par_c = cand_par[sel]
        parent = torch.where(par_c >= 0, pos_of[par_c.clamp_min(0)], torch.full_like(par_c, -1))
        n = self.N + 1
        par = torch.cat([torch.full((1,), -1, dtype=torch.long, device=dev), parent + 1])     # over [root, nodes]
        A = torch.zeros(n, n, device=dev)
        A.index_put_((torch.arange(n, device=dev), par.clamp_min(0)), (par >= 0).float())    # A[i, parent(i)] = 1
        anc = torch.eye(n, device=dev)
        cur = anc
        for _ in range(K):                                                         # depth <= K
            cur = (A @ cur).clamp_max(1.0)
            anc = (anc + cur).clamp_max(1.0)
        return cand_tok[sel], parent, depth[sel], cand_C[sel], anc

    def __call__(self, u, base, first):
        if not self.use_graph:
            f0 = first.reshape(()).to(self.dev) if torch.is_tensor(first) else torch.tensor(int(first), device=self.dev)
            return self.build(u, base, f0)
        if self.graph is None:
            self.u_in, self.base_in = u.clone(), base.clone()
            self.first_in = torch.zeros((), dtype=torch.long, device=self.dev)
            try:
                side = torch.cuda.Stream()
                side.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(side):
                    for _ in range(2):
                        self.build(self.u_in, self.base_in, self.first_in)
                torch.cuda.current_stream().wait_stream(side)
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    self.out = self.build(self.u_in, self.base_in, self.first_in)
                self.graph = g
                ref = self.build(self.u_in, self.base_in, self.first_in)        # the graph must equal eager
                self.graph.replay()
                assert all(torch.equal(a, b) for a, b in zip(ref, self.out)), "tree graph != eager"
                print("[tree] CUDA graph captured", flush=True)
            except Exception as e:  # noqa: BLE001  (a failed capture leaves the CUDA RNG unusable: stop here)
                raise RuntimeError(f"[tree] CUDA graph capture failed: {type(e).__name__}: {e}") from e
        self.u_in.copy_(u)
        self.base_in.copy_(base)
        if torch.is_tensor(first):
            self.first_in.copy_(first.reshape(()))
        else:
            self.first_in.fill_(int(first))
        self.graph.replay()
        return self.out


def tree_mask(anc, past, dtype, device, eager):
    """4D mask [1, 1, N+1, past+N+1] for [root, nodes]: every query sees the whole past, itself and its ancestors."""
    n = anc.shape[0]
    allow = torch.cat([torch.ones(n, past, dtype=torch.bool, device=device), anc > 0], 1)
    if eager:
        m = torch.zeros(n, past + n, dtype=dtype, device=device)
        m.masked_fill_(~allow, torch.finfo(dtype).min)
        return m[None, None]
    return allow[None, None]


def _keep_path(cache, past, path):
    """Keep the past and the tree entries at `path` (indices into [root, nodes]) of every layer, in order: the path's
    entries (a few tokens) are written in place right after the past, then the cache is cropped (no copy of the past;
    index_select makes the source a new tensor before the overlapping write)."""
    idx = past + path
    end = past + path.numel()
    for layer in cache.layers:
        layer.keys[:, :, past:end].copy_(layer.keys.index_select(2, idx))
        layer.values[:, :, past:end].copy_(layer.values.index_select(2, idx))
    cache.crop(end)


@torch.inference_mode()
def spec_generate_tree(self, target, input_ids, mask_token_id, max_new_tokens, stop_token_ids, temperature, tree,
                       stats=None, timing=None):
    """z-lab's spec_generate with the block's chain replaced by a draft tree from `tree` (TreeBuilder).
    timing (dict): records perf_counter times "start", "prefill_end", "decode_start" (after the first round's drafter
    forward, as DARTree's TPOT) and "end", each after a cuda synchronize (only when given)."""
    def mark(key):
        if timing is not None and key not in timing:
            torch.cuda.synchronize()
            timing[key] = time.perf_counter()
    mark("start")
    self.eval()
    target.eval()
    num_input_tokens = input_ids.shape[1]
    max_length = num_input_tokens + max_new_tokens
    block_size = self.block_size
    dev = target.device
    output_ids = torch.full((1, max_length + block_size), mask_token_id, dtype=torch.long, device=dev)
    position_ids = torch.arange(output_ids.shape[1], device=dev).unsqueeze(0)
    # hybrid Gated-DeltaNet target (Qwen3.5): MFD's qwen35_tree verifies the tree exactly and commits the accepted path
    # (MFD release inference/hf, on the path in its harness), as in its ddtree_generate
    hybrid = "linear_attention" in (getattr(target.config, "layer_types", None) or [])
    if hybrid:
        import qwen35_tree
        from ddtree import compact_dynamic_cache
        qwen35_tree.install(target)
        kernel = qwen35_tree.conv_kernel(target)
        past_key_values_target = qwen35_tree.new_cache(target)
    else:
        past_key_values_target = DynamicCache()
    past_key_values_draft = DynamicCache()
    eager = getattr(target.config, "_attn_implementation", "sdpa") == "eager"
    dtype = next(target.parameters()).dtype

    output = target(input_ids, position_ids=position_ids[:, :num_input_tokens], past_key_values=past_key_values_target,
                    use_cache=True, logits_to_keep=1, output_hidden_states=True)
    output_ids[:, :num_input_tokens] = input_ids
    output_ids[:, num_input_tokens:num_input_tokens + 1] = _sample(output.logits, temperature)
    target_hidden = _extract(output.hidden_states, self.target_layer_ids)
    mark("prefill_end")

    start = input_ids.shape[1]
    while start < max_length:
        block_output_ids = output_ids[:, start: start + block_size].clone()
        noise_embedding = target.model.embed_tokens(block_output_ids)
        h = self(target_hidden=target_hidden, noise_embedding=noise_embedding,
                 position_ids=position_ids[:, past_key_values_draft.get_seq_length(): start + block_size],
                 past_key_values=past_key_values_draft, use_cache=True, is_causal=False)[:, -block_size + 1:, :]
        draft_logits = target.lm_head(h)
        past_key_values_draft.crop(start)
        mark("decode_start")
        root = block_output_ids[0, 0]
        toks, parent, depth, score, anc = tree(h[0], draft_logits[0].float(), root)
        ids = torch.cat([root.view(1), toks])[None]                                   # [1, N+1]
        pos = (start + torch.cat([torch.zeros(1, dtype=torch.long, device=dev), depth]))[None]
        mask = tree_mask(anc, start, dtype, dev, eager)
        if hybrid:
            with qwen35_tree.tree_verify([-1] + (parent + 1).tolist(), (anc > 0).cpu(), kernel, dev) as tree_ctx:
                output = target(ids, position_ids=pos, attention_mask=mask, past_key_values=past_key_values_target,
                                use_cache=True, output_hidden_states=True)
        else:
            output = target(ids, position_ids=pos, attention_mask=mask, past_key_values=past_key_values_target,
                            use_cache=True, output_hidden_states=True)
        choice = _sample(output.logits, temperature)[0]                               # target's token at every node
        ch, tk, pr = choice.tolist(), toks.tolist(), parent.tolist()                  # one host sync
        children = {}
        for i, p in enumerate(pr):
            children.setdefault(p + 1, {})[tk[i]] = i + 1
        path, cur = [0], 0
        while True:
            nxt = children.get(cur, {}).get(ch[cur])
            if nxt is None:
                break
            path.append(nxt)
            cur = nxt
        acceptance_length = len(path) - 1
        p_t = torch.tensor(path, device=dev)
        output_ids[:, start: start + acceptance_length + 1] = ids[:, p_t]
        output_ids[:, start + acceptance_length + 1] = ch[cur]
        if hybrid:
            qwen35_tree.commit(past_key_values_target, tree_ctx, path, start, compact_dynamic_cache)
        else:
            _keep_path(past_key_values_target, start, p_t)
        target_hidden = _extract(output.hidden_states, self.target_layer_ids).index_select(1, p_t)
        start += acceptance_length + 1
        if isinstance(stats, list):
            stats.append(acceptance_length + 1)
        elif stats is not None:                       # dict: accept lengths, the depth of the first non-best child on
            stats.setdefault("accept", []).append(acceptance_length + 1)    # the path (0 = all best), examples
            sc = score.tolist()
            first_alt = 0
            for k in range(1, len(path)):
                node = path[k] - 1
                sibs = [i for i, p in enumerate(pr) if p == pr[node]]
                if max(sc[i] for i in sibs) > sc[node]:
                    first_alt = k
                    break
            stats.setdefault("first_alt", []).append(first_alt)
            ex = stats.setdefault("examples", [])
            if first_alt and acceptance_length >= 8 and len(ex) < stats.get("max_examples", 3):
                node = path[first_alt] - 1
                best = max((i for i, p in enumerate(pr) if p == pr[node]), key=lambda i: sc[i])
                ex.append({"path": [tk[i - 1] for i in path[1:]], "bonus": ch[cur], "branch_depth": first_alt,
                           "best_child_at_branch": tk[best], "taken_child": tk[node], "root": int(ids[0, 0])})
        if stop_token_ids is not None and any(
                stop_token_id in output_ids[:, num_input_tokens:] for stop_token_id in stop_token_ids):
            break
    output_ids = output_ids[:, :max_length]
    output_ids = output_ids[:, output_ids[0] != mask_token_id]
    if stop_token_ids is not None:
        stop_token_ids = torch.tensor(stop_token_ids, device=output_ids.device)
        stop_token_indices = torch.isin(output_ids[0][num_input_tokens:], stop_token_ids).nonzero(as_tuple=True)[0]
        if stop_token_indices.numel() > 0:
            output_ids = output_ids[:, : num_input_tokens + stop_token_indices[0] + 1]
    mark("end")
    return output_ids
