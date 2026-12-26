"""DSpruce inside vLLM 0.34 (GPU model runner v1), batch size 1, WITH vLLM's CUDA graphs (the engine settings of the
vLLM chain table: no enforce_eager, FULL_AND_PIECEWISE).  The eager first version is vllm_tree.py.  Patches, in this
process (VLLM_ENABLE_V1_MULTIPROCESSING=0, eval_vllm.py --inproc --tree-head CKPT):

  * DFlashSpeculator.__init__ : the speculator is built with K = k_draft (the DFlash block - 1: 15 for the K=15
    release, 31 for K=31) while vLLM runs with num_speculative_tokens = N (the tree nodes: 31 / 64): the scheduler /
    runner verify 1 + N tokens per step.  install(ckpt, beam, budget, k_draft); eval_vllm.py --tree-beam / --tree-kdraft.
    Tree build: beam 4 = vllm_tree_build (the K = 15 drafter's kernel); other beams = dspruce.beam.FusedTreeBuilder (as the HF pipeg).
  * DFlashSpeculator._generate_draft : one body pass as before; the tree (dspruce.tree.TreeBuilder.build: fixed shapes, no host
    sync) is built from the K slot states and base logits INSIDE the speculator's FULL CUDA graph, like the chain head
    of vllm_chain.py, and written to static buffers (tokens [N], parents, depths, ancestor matrix [1+N, 1+N]).
  * DFlashSpeculator.propose : returns the N tree tokens; before the original propose, the rows of the target hidden
    states of the accepted path are moved to the front of the query (fixed-size gather; identity past the path).
  * GPUModelRunner.prepare_inputs / prepare_attn : on a verify step, after the KV slot mappings have been computed from
    the consecutive positions, the positions of the 1 + N query tokens become num_computed + depth (RoPE).  The FULL
    decode graph reads the same position buffer.
  * FlashAttentionImpl.forward (target layers, 1 + N query tokens): taken while the FULL decode graph of 1 + N tokens is
    captured (so every verify step replays it) and on eager verify steps.  FlashAttention over the past (paged cache,
    non-causal, LSE) merged with merge_attn_states (as vLLM's cascade attention) with the attention among the 1 + N tree
    tokens under the ancestor mask (static buffer).
  * RejectionSampler.__call__ (verify steps): the tree walk on the GPU, no host sync: the target's token at each node
    (argmax at T 0, a sample at T > 0); a node is accepted iff every node on its root path (itself included) carries
    the target's token at its parent; output = path tokens + bonus; the path's KV entries are moved to the consecutive
    slots of the step in every target layer (fixed size) and the positions reset.
Tokens per call: vLLM's own spec-decode counters (eval_vllm.py), and TREE["tok_sum"] / TREE["rounds"] as a check.
"""
from __future__ import annotations

import os

import torch

TREE = {"pending": False, "active": False, "moved": False, "q0": 0, "kv": {}, "draft_layers": set(), "bufs": None,
        "temperature": 0.0, "n": 0, "rounds": 0, "tok_sum": None, "captured_layers": 0}


def _tree_attention(impl, layer, query, key, value, kv_cache, md, output):
    """output[:n] = attention of the n = 1 + N queries over the past (FlashAttention, paged) and the n tree tokens
    (ancestor mask), merged by LSE.  Fixed shapes, no host sync (captured into the FULL decode graph)."""
    from vllm.v1.attention.backends import flash_attn as FA
    from vllm.v1.attention.ops.merge_attn_states import merge_attn_states
    b = TREE["bufs"]
    anc = b["anc"]                                                        # [n, n] bool (key k visible to query q)
    n = anc.shape[0]
    D = impl.head_size
    key_cache, value_cache = kv_cache.transpose(1, 2).split(D, dim=-1)    # [blocks, bs, kvh, D]
    h = query.shape[1]
    q = query[:n]
    # past: every cached token of the request before the n new ones (non-causal); computed once per forward (the
    # layers share one metadata object), so a captured graph holds it once
    # (always recomputed at the first target layer of a forward: a capture may reuse the warm-up's metadata object)
    name = getattr(layer, "layer_name", None)
    if TREE.get("first_layer") is None:
        TREE["first_layer"] = name
    pc = TREE.get("_past")
    if pc is None or pc[0] is not md or name == TREE["first_layer"]:
        past = (md.seq_lens[:1] - n).clamp_min(0).to(torch.int32)
        # FA3's scheduler metadata for this call, once per forward (as vLLM's own builder does), not per layer
        sched = None
        if impl.vllm_flash_attn_version == 3 and hasattr(FA, "get_scheduler_metadata"):
            sched = FA.get_scheduler_metadata(
                batch_size=1, max_seqlen_q=n, max_seqlen_k=md.max_seq_len, num_heads_q=h,
                num_heads_kv=kv_cache.shape[1], headdim=D, cache_seqlens=past, qkv_dtype=key_cache.dtype,
                cu_seqlens_q=md.query_start_loc[:2], page_size=key_cache.shape[1], causal=False,
                window_size=tuple(impl.sliding_window) if impl.sliding_window is not None else (-1, -1),
                has_softcap=bool(impl.logits_soft_cap), num_splits=md.max_num_splits)
        TREE["_past"] = pc = (md, past, sched)
    past_lens, sched = pc[1], pc[2]
    p_out, p_lse = FA.flash_attn_varlen_func(
        q=q, k=key_cache, v=value_cache, cu_seqlens_q=md.query_start_loc[:2], max_seqlen_q=n, seqused_k=past_lens,
        max_seqlen_k=md.max_seq_len, softmax_scale=impl.scale, causal=False, alibi_slopes=impl.alibi_slopes,
        window_size=list(impl.sliding_window) if impl.sliding_window is not None else [-1, -1],
        block_table=md.block_table[:1], softcap=impl.logits_soft_cap, return_softmax_lse=True,
        fa_version=impl.vllm_flash_attn_version, num_splits=md.max_num_splits, scheduler_metadata=sched)
    kname = name if name is not None else kv_cache.data_ptr()   # (not `key`: that is the key tensor)
    old = TREE["kv"].get(kname)
    if old is None or old[0].data_ptr() != kv_cache.data_ptr() or old[1].data_ptr() != md.slot_mapping.data_ptr():
        TREE["kv"][kname] = (kv_cache, md.slot_mapping)
        TREE["kv_gen"] = TREE.get("kv_gen", 0) + 1                        # the KV-move graph is recaptured on change
    if TREE.get("fused") and key is not None and value is not None:     # one Triton kernel: tree part + LSE merge
        kvh = kv_cache.shape[1]                                           # [T, KVH, D] (also from [T, KVH * D])
        TREE["attn_fused"](query, key.view(key.shape[0], kvh, D), value.view(value.shape[0], kvh, D), b["anc_u8"],
                           p_out.view(n, h, D), p_lse,
                           output[:n].view(n, h, D), impl.scale)
        return output
    # tree: the n new keys / values as stored in the cache (written before forward), ancestor mask
    slots = md.slot_mapping[:n].long().clamp_min(0)                       # capture: PAD_SLOT_ID (-1) -> 0
    bs = key_cache.shape[1]
    blk, off = slots // bs, slots % bs
    k = key_cache[blk, off].float()                                       # [n, kvh, D]
    v = value_cache[blk, off].float()
    kvh = k.shape[1]
    if h != kvh:
        k = k.repeat_interleave(h // kvh, dim=1)
        v = v.repeat_interleave(h // kvh, dim=1)
    s = torch.einsum("qhd,khd->hqk", q.float(), k) * impl.scale           # [h, n, n]
    s = s.masked_fill(~anc[None], float("-inf"))
    t_lse = torch.logsumexp(s, -1)                                        # [h, n]
    t_out = torch.einsum("hqk,khd->qhd", torch.softmax(s, -1), v)         # [n, h, D]
    out3 = output[:n].view(n, h, D)
    merge_attn_states(out3, p_out.view(n, h, D), p_lse.float().contiguous(), t_out.to(out3.dtype).contiguous(),
                      t_lse.contiguous())
    return output


def _walk(logits, b, temperature):
    """GPU tree walk.  -> path [n] (node at depth k for k <= a_len, identity after), a_len (0-d), sampled [n]."""
    toks, parent, depth, anc = b["toks"], b["parent"], b["depth"], b["anc"]
    n = anc.shape[0]
    dev = logits.device
    lg = logits[:n].float()
    if temperature < 1e-5:
        ch = lg.argmax(-1)
    else:
        ch = torch.multinomial(torch.softmax(lg / temperature, -1), 1)[:, 0]
    node_tok = torch.cat([toks.new_full((1,), -1), toks])                 # [n] over [root, nodes]
    par = torch.cat([parent.new_full((1,), 0), parent + 1])               # root: itself (always matches)
    match = node_tok == ch[par]
    match[0] = True
    acc = (anc.float() @ (~match).float()) == 0                           # all of root path (incl. self) match
    dep = torch.cat([depth.new_zeros(1), depth])
    a_len = acc.sum() - 1                                                 # accepted nodes form one root path
    ar = torch.arange(n, device=dev)
    tgt = torch.where(acc, dep, torch.full_like(dep, n))
    pb = torch.zeros(n + 1, dtype=torch.long, device=dev).scatter_(0, tgt.long(), ar)
    path = torch.where(ar <= a_len, pb[:n], ar)
    bonus = ch.gather(0, path.gather(0, a_len.view(1)))
    seq = node_tok.gather(0, path)
    vals = torch.cat([seq[1:], seq.new_full((1,), -1)])
    vals = torch.where(ar < a_len, vals, torch.full_like(vals, -1))
    vals = vals.scatter(0, a_len.view(1), bonus)
    return path, a_len, vals


def _move_path_kv_eager(path, q0):
    """The path's KV (tree order) -> the consecutive slots 0..n of the step, every target layer.  Fixed size: entries
    past the path are copied onto themselves.  Indices computed once per distinct slot buffer."""
    n = path.numel()
    ar = torch.arange(n, device=path.device)
    idx = {}
    for kv_cache, sm in TREE["kv"].values():
        bs = kv_cache.shape[2]                                            # [blocks, kvh, bs, 2D]
        k = (sm.data_ptr(), bs)
        if k not in idx:
            slots = sm[q0: q0 + n].long()
            src, dst = slots[path], slots[ar]
            idx[k] = (src // bs, src % bs, dst // bs, dst % bs)
        sb, so, db, do = idx[k]
        kv_cache[db, :, do] = kv_cache[sb, :, so].clone()                 # [n, kvh, 2D]


def _move_path_kv(path, q0):
    """_move_path_kv_eager as one CUDA graph (static inputs: the path buffer, the caches, the slot buffers), captured
    at the first verify after one eager call; ~200 small launches per round otherwise.  If the capture fails, eager
    (no RNG in these ops, so a failed capture leaves nothing broken); reported in TREE["move_graph"]."""
    # the graph is tied to the tensors it was captured with: recapture when the registered caches / slot buffers change
    # (the first verify can run in the engine's warm-up, before the KV cache and the verify graph are final)
    sig = (q0, TREE.get("kv_gen", 0))                 # kv_gen: bumped by _tree_attention when an entry changes
    g = TREE.get("move_g")
    if g is not None and TREE.get("move_sig") == sig:
        g.replay()
        return
    _move_path_kv_eager(path, q0)                                         # this round's move (also the warm-up)
    if TREE.get("move_graph") is False:                                   # capture tried and failed: eager
        return
    try:
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _move_path_kv_eager(path, q0)
        TREE.update(move_g=g, move_sig=sig, move_graph=True, move_captures=TREE.get("move_captures", 0) + 1)
        print(f"[vllm_tree] KV move: CUDA graph captured (#{TREE['move_captures']}, {len(TREE['kv'])} layers)",
              flush=True)
    except Exception as e:  # noqa: BLE001
        TREE["move_graph"] = False
        print(f"[vllm_tree] KV move: capture failed ({type(e).__name__}: {e}); eager", flush=True)


def install(ckpt_path, beam=4, budget=31, k_draft=15):
    from vllm.config.compilation import CUDAGraphMode
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends import flash_attn as FA
    from vllm.v1.worker.gpu import model_runner as MR
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.spec_decode import rejection_sampler as RS
    from vllm.v1.worker.gpu.spec_decode.dflash import speculator as S

    from dspruce.serial import SerialDraft
    from dspruce.head import head_from_state, load_ckpt
    from dspruce.tree import TreeBuilder

    cls = S.DFlashSpeculator
    if getattr(cls, "_dspruce_tree", None):
        return
    # DSPRUCE_TREE_FUSED=0: the torch tree attention / tree build (the first graph version), for comparison
    TREE["fused"] = os.environ.get("DSPRUCE_TREE_FUSED", "1") == "1"
    # (a key-block / triangle tree attention and a row-limited KV move were not faster in profiles and are not used)
    orig_init, orig_load, orig_propose = cls.__init__, cls.load_model, cls.propose
    n_all = budget + 1
    ctx = k_draft + 1                                                     # most rows a verify step can accept

    def __init__(self, vllm_config, device):
        sc = vllm_config.speculative_config
        n_spec = sc.num_speculative_tokens
        assert n_spec == budget, f"num_speculative_tokens {n_spec} != tree nodes {budget}"
        sc.num_speculative_tokens = k_draft                               # the DFlash block: 1 + k_draft
        try:
            orig_init(self, vllm_config, device)
        finally:
            sc.num_speculative_tokens = n_spec
        self._tree_tokens = torch.zeros(self.max_num_reqs, budget, dtype=torch.int64, device=device)
        TREE["bufs"] = {"toks": torch.zeros(budget, dtype=torch.long, device=device),
                        "parent": torch.full((budget,), -1, dtype=torch.long, device=device),
                        "depth": torch.arange(1, budget + 1, dtype=torch.long, device=device).clamp_max(k_draft),
                        "anc": torch.eye(n_all, dtype=torch.bool, device=device),       # read by the verify graph
                        "tree_anc": torch.eye(n_all, dtype=torch.bool, device=device),  # written by the drafter
                        "causal": torch.ones(n_all, n_all, dtype=torch.bool, device=device).tril(),
                        "orig_pos": torch.zeros(n_all, dtype=torch.long, device=device),
                        "path": torch.arange(n_all, dtype=torch.long, device=device)}
        TREE["bufs"]["anc_u8"] = TREE["bufs"]["anc"].view(torch.uint8)  # same storage (the fused kernels' input)
        TREE["bufs"]["tree_anc_u8"] = TREE["bufs"]["tree_anc"].view(torch.uint8)
        TREE["n"] = n_all
        TREE["tok_sum"] = torch.zeros((), dtype=torch.long, device=device)
        print(f"[vllm_tree] speculator K {self.num_speculative_steps}, verify 1 + {budget}", flush=True)

    def load_model(self, target_model):
        orig_load(self, target_model)
        W = self.model.lm_head.weight
        st = load_ckpt(ckpt_path)            # .pt or HF release folder
        V, d = st["head"]["code.weight"].shape[0], W.shape[1]
        head = head_from_state("RF", d, V, self.num_speculative_steps, st["args"], st["head"])
        head.load_state_dict(st["head"])
        head = head.to(W.device).eval()
        self._ccr = SerialDraft(head, W[:V], self.num_speculative_steps, W.device, graph=False)
        # graph=False: no graph of its own; build() runs inside the speculator's FULL graph
        self._tree_builder = TreeBuilder(self._ccr, self.num_speculative_steps, V, W.device, beam, budget, graph=False)
        TREE["draft_layers"] = set(getattr(self, "draft_attn_layer_names", set()))
        if TREE["fused"]:                                 # compile both kernels here, outside any CUDA-graph capture
            from dspruce.vllm_tree_attn import tree_attention_fused
            from dspruce.vllm_tree_build import vllm_tree_build
            from dspruce.vllm_tree_walk import vllm_tree_walk
            TREE["attn_fused"], TREE["walk_fused"] = tree_attention_fused, vllm_tree_walk
            dev, K = W.device, self.num_speculative_steps
            if beam == 4:                                 # the K = 15 drafter's kernel (beam 4 only)
                TREE["build_fused"] = vllm_tree_build
            else:                                         # any beam (K=31: 8): dspruce.beam.FusedTreeBuilder, the HF
                from dspruce.beam import FusedTreeBuilder    # pipeg drafter's tree (one Triton kernel, graph-safe)
                fb = FusedTreeBuilder(self._ccr, K, V, dev, beam, budget)
                # tree builder 4 / 5 read the bf16 logits themselves (5: two passes over them, no float32 copy of the
                # [K, V] logits; the vLLM table); the other builders take float32.  DSPRUCE_TREE_F32=1: float32 logits
                # for every version (the builder-version comparison of Table 12)
                f32 = (os.environ.get("DSPRUCE_BEAM_IMPL", "3") not in ("4", "5")
                       or os.environ.get("DSPRUCE_TREE_F32", "0") == "1")
                TREE["build_fused"] = lambda rf, h, base, first, bm, bg: fb.build(h, base.float() if f32 else base, first)
            TREE["build_fused"](self._ccr, torch.zeros(K, d, device=dev), torch.zeros(K, V, device=dev),
                                torch.zeros((), dtype=torch.long, device=dev), beam, budget)
            vc = self.vllm_config
            mc, pc = vc.model_config, vc.parallel_config
            H, KVH, D = mc.get_num_attention_heads(pc), mc.get_num_kv_heads(pc), mc.get_head_size()
            bs, dt = vc.cache_config.block_size, W.dtype
            tree_attention_fused(torch.zeros(n_all, H, D, dtype=dt, device=dev),
                                 torch.zeros(n_all, KVH, D, dtype=dt, device=dev),
                                 torch.zeros(n_all, KVH, D, dtype=dt, device=dev),
                                 torch.eye(n_all, dtype=torch.uint8, device=dev),
                                 torch.zeros(n_all, H, D, dtype=dt, device=dev),
                                 torch.full((H, n_all), float("inf"), device=dev),
                                 torch.zeros(n_all, H, D, dtype=dt, device=dev), D ** -0.5)
            L = lambda *s, v=0: torch.full(s, v, dtype=torch.long, device=dev)  # noqa: E731
            vllm_tree_walk(L(n_all), L(budget), L(budget, v=-1), L(budget, v=1), torch.eye(n_all, dtype=torch.uint8,
                            device=dev), L(n_all), L(n_all), torch.zeros(1, dtype=torch.int32, device=dev), L(),
                            L(n_all), L(n_all))
            from dspruce.vllm_tree_step import KVMover, tree_prep
            TREE["prep_fused"], TREE["KVMover"] = tree_prep, KVMover
            u8 = torch.eye(n_all, dtype=torch.uint8, device=dev)
            tree_prep(u8, u8.clone(), L(n_all), L(n_all), L(budget, v=1))
            nblk = n_all // bs + 2
            mv = KVMover([torch.zeros(nblk, KVH, bs, 2 * D, dtype=dt, device=dev) for _ in range(2)],
                         [torch.arange(n_all, dtype=torch.long, device=dev)] * 2)
            if mv.ok:
                mv.move(torch.arange(n_all, dtype=torch.long, device=dev))
            torch.cuda.synchronize()
            print(f"[vllm_tree] fused kernels compiled (H {H}, KVH {KVH}, D {D}, block {bs})", flush=True)
        print(f"[vllm_tree] DSpruce head {ckpt_path}: r {self._ccr.r}, m {self._ccr.m}; tree beam {beam}, "
              f"nodes {budget}; draft attention layers {len(TREE['draft_layers'])}; fused kernels {TREE['fused']}",
              flush=True)

    def _generate_draft(self, num_reqs, num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp,
                        cudagraph_runtime_mode=None):
        kw = {} if cudagraph_runtime_mode is None else {"cudagraph_runtime_mode": cudagraph_runtime_mode}
        last = self._run_model(num_tokens_padded, attn_metadata, slot_mappings, num_tokens_across_dp, **kw)
        K = self.num_speculative_steps
        if num_reqs != 1 or attn_metadata is None:                        # batch 1 only; memory-profiling run
            self._tree_tokens[:num_reqs].zero_()
            return
        h = last[self.sample_indices[:K]]                                 # [K, d]
        V = self._ccr.V
        base = self.compute_draft_logits(h, 0)[:, :V]                     # [K, V] (bf16: the fused build reads it)
        if not TREE["fused"]:
            base = base.float()
        first = self.input_buffers.input_ids[0].long()
        if TREE["fused"]:
            toks, parent, depth, _, anc = TREE["build_fused"](self._ccr, h, base, first.reshape(()), beam, budget)
        else:
            toks, parent, depth, _, anc = self._tree_builder.build(h, base, first.reshape(()))
        b = TREE["bufs"]
        b["toks"].copy_(toks)
        b["parent"].copy_(parent)
        b["depth"].copy_(depth)
        b["tree_anc"].copy_(anc > 0)
        self._tree_tokens[0].copy_(toks)

    def propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states, *a, **kw):
        dummy = bool(kw.get("dummy_run", False) or kw.get("is_profile", False))
        verify = TREE["moved"] and not dummy and input_batch.num_reqs == 1
        TREE["moved"] = False
        TREE["verify_ctx"] = verify            # the drafter's context = the accepted path's rows (_store_hidden_states)
        try:
            orig_propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                         *a, **kw)
        finally:
            TREE["verify_ctx"] = False
        if not dummy and input_batch.num_reqs == 1 and kw.get("num_speculative_tokens") != 0:
            TREE["pending"] = True
        return self._tree_tokens[: input_batch.num_reqs]

    # A tree verify step has 1 + N = 32 target rows, but at most K + 1 = 16 are accepted (rows 0..a_len after the
    # reordering above); the drafter's context (hidden-state combination, context K/V of its layers) is needed only
    # for those.  vLLM would treat rows 16..31 like prefill rows past its graph and process them eagerly every round.
    orig_pctx, orig_store = cls._precompute_context_kv, cls._store_hidden_states

    def _precompute_context_kv(self, start, end, dummy_run=False):
        if TREE.get("verify_ctx"):
            end = min(end, ctx)
            if start >= end:
                return
        return orig_pctx(self, start, end, dummy_run)

    def _store_hidden_states(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens=0):
        if not TREE.get("verify_ctx"):
            return orig_store(self, num_tokens, last_hidden_states, aux_hidden_states, num_graph_tokens)
        # verify step: context rows 0..ctx-1 = the accepted path's nodes path[0..ctx-1], whose tree indices go up to
        # n_all - 1: gathered from ALL n_all rows (orig_store would take rows [:ctx] in tree order)
        q0 = TREE["q0"]
        idx = TREE["bufs"]["path"][:ctx]
        if num_graph_tokens and self._aux_staging is not None:          # FULL graph: it combines the staged rows
            cat = torch.cat([hh[q0: q0 + n_all] for hh in aux_hidden_states], dim=-1)
            torch.index_select(cat, 0, idx, out=self._aux_staging[:ctx])
            return
        if aux_hidden_states:
            hs = self.model.combine_hidden_states(
                torch.cat([hh[q0: q0 + n_all] for hh in aux_hidden_states], dim=-1).index_select(0, idx))
        else:
            hs = last_hidden_states[q0: q0 + n_all].index_select(0, idx)
        self.hidden_states[:ctx].copy_(hs)

    cls.__init__ = __init__
    cls.load_model = load_model
    cls._generate_draft = _generate_draft
    cls.propose = propose
    cls._precompute_context_kv = _precompute_context_kv
    cls._store_hidden_states = _store_hidden_states
    cls._dspruce_tree = True

    # ---- runner: positions of a verify step (after the slot mappings)
    R = MR.GPUModelRunner
    orig_prepare, orig_prepare_attn = R.prepare_inputs, R.prepare_attn

    def prepare_inputs(self, *a, **kw):
        ib = orig_prepare(self, *a, **kw)
        TREE["active"] = False
        TREE["moved"] = False
        if TREE["pending"] and ib.num_reqs == 1 and ib.num_draft_tokens == budget:
            TREE.update(active=True, q0=int(ib.query_start_loc_np[0]))
        TREE["pending"] = False
        b = TREE["bufs"]
        if b is not None:                       # mask of the step's 1 + N-token attention: the tree (fused: prepare_attn)
            if TREE["active"]:
                if not TREE["fused"]:
                    b["anc"].copy_(b["tree_anc"])
            else:
                b["anc"].copy_(b["causal"])                               # any other use: causal
        return ib

    def prepare_attn(self, input_batch):
        out = orig_prepare_attn(self, input_batch)                         # slot mappings from consecutive positions
        if TREE["active"] and TREE["fused"]:                               # mask + positions in one kernel
            b, q0 = TREE["bufs"], TREE["q0"]
            TREE["prep_fused"](b["tree_anc_u8"], b["anc_u8"], input_batch.positions[q0: q0 + n_all], b["orig_pos"],
                               b["depth"])
        elif TREE["active"]:
            b, q0 = TREE["bufs"], TREE["q0"]
            pos = input_batch.positions[q0: q0 + n_all]
            b["orig_pos"].copy_(pos)
            dep = torch.cat([b["depth"].new_zeros(1), b["depth"]]).to(pos.dtype)
            pos.copy_(b["orig_pos"][0].to(pos.dtype) + dep)               # RoPE / attention: start + depth
        return out

    R.prepare_inputs = prepare_inputs
    R.prepare_attn = prepare_attn

    # ---- target attention with 1 + N query tokens: captured into the FULL decode graph, or eager on a verify step
    Impl = FA.FlashAttentionImpl
    orig_forward = Impl.forward

    def forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw):
        if attn_metadata is not None and TREE["bufs"] is not None and \
                attn_metadata.num_actual_tokens == n_all and \
                getattr(layer, "layer_name", None) not in TREE["draft_layers"]:
            capturing = torch.cuda.is_current_stream_capturing()
            mode = getattr(get_forward_context(), "cudagraph_runtime_mode", None)
            if TREE["active"] or capturing or mode == CUDAGraphMode.FULL:
                if capturing:
                    TREE["captured_layers"] += 1
                return _tree_attention(self, layer, query, key, value, kv_cache, attn_metadata, output)
        return orig_forward(self, layer, query, key, value, kv_cache, attn_metadata, output, *a, **kw)

    Impl.forward = forward

    # ---- the tree walk instead of the chain's acceptance (eager, GPU only, no host sync)
    Rej = RS.RejectionSampler
    orig_call = Rej.__call__

    def __call__(self, logits, input_batch, draft_logits=None):
        if not TREE["active"]:
            return orig_call(self, logits, input_batch, draft_logits)
        if TREE.get("checked") != TREE["captured_layers"]:               # first verify, and first after a capture
            TREE["checked"] = TREE["captured_layers"]
            print(f"[vllm_tree] verify (round {TREE['rounds']}): {len(TREE['kv'])} target layers with tree "
                  f"attention ({TREE['captured_layers']} captured)", flush=True)
            assert TREE["kv"], "no target layer ran the tree attention (verify graph not captured with it)"
            q0 = TREE["q0"]
            bad = [k for k, (_, sm) in TREE["kv"].items() if not bool((sm[q0: q0 + n_all] >= 0).all())]
            assert not bad, f"slot buffers not holding this step's slots (not persistent?): {bad[:3]}"
        b = TREE["bufs"]
        if TREE["fused"]:                                                 # 1 kernel (+ the argmax / sample)
            lg = logits[:n_all]
            temp = TREE["temperature"]
            ch = lg.argmax(-1) if temp < 1e-5 else torch.multinomial(torch.softmax(lg.float() / temp, -1), 1)[:, 0]
            vals = torch.empty(n_all, dtype=torch.int64, device=lg.device)   # fresh per step (vLLM keeps them)
            num_sampled = torch.empty(1, dtype=torch.int32, device=lg.device)
            q0 = TREE["q0"]
            TREE["walk_fused"](ch, b["toks"], b["parent"], b["depth"], b["anc_u8"], b["path"], vals, num_sampled,
                               TREE["tok_sum"], input_batch.positions[q0: q0 + n_all], b["orig_pos"])
        else:
            path, a_len, vals = _walk(logits, b, TREE["temperature"])
            num_sampled = (a_len + 1).to(torch.int32).view(1)
            b["path"].copy_(path)
            TREE["tok_sum"] += a_len + 1
        num_sampled, num_rejected = RS.get_num_sampled_and_rejected(
            num_sampled, input_batch.seq_lens, input_batch.cu_num_logits, input_batch.idx_mapping,
            self.sampler.req_states.prefill_len.gpu)
        q0 = TREE["q0"]
        if TREE["fused"]:
            if TREE.get("mover_gen") != TREE.get("kv_gen"):              # (re)build when the registered caches change
                ks = sorted(TREE["kv"])
                TREE["mover"] = TREE["KVMover"]([TREE["kv"][k][0] for k in ks], [TREE["kv"][k][1] for k in ks])
                TREE["mover_gen"] = TREE.get("kv_gen")
                print(f"[vllm_tree] KV move: one kernel over {len(ks)} layers: {TREE['mover'].ok}", flush=True)
            if TREE["mover"].ok:
                TREE["mover"].move(b["path"], q0)
            else:
                _move_path_kv(b["path"], q0)
        else:
            _move_path_kv(b["path"], q0)                                  # the static buffer (graph input)
            input_batch.positions[q0: q0 + n_all] = b["orig_pos"].to(input_batch.positions.dtype)
        TREE["rounds"] += 1
        TREE.update(active=False, moved=True)
        return SamplerOutput(sampled_token_ids=vals[None], logprobs_tensors=None, num_nans=None,
                             num_sampled=num_sampled, num_rejected=num_rejected)

    Rej.__call__ = __call__
    print(f"[vllm_tree] installed (CUDA graphs; beam {beam}, nodes {budget})", flush=True)
