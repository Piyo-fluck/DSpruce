"""DSpruce / DSpruce (chain) as the tree source of MFD's DDTree worker (SGLang v0.5.22 + MFD's patch).

MFD's DDTreeWorkerV2 drafts one block per request, takes the top-k of every drafted position (DDTreeDraftTopK, folded
into the draft CUDA graph) and builds a best-first tree on the host (C++).  With SGLANG_DFLASH_DDTREE_TREE=dspruce this
module replaces those two steps; everything else (the draft forward, the tree verify inside the target's CUDA graphs,
the follow kernel, the KV compaction, the draft-KV append) stays MFD's.

  setup()          before the draft graph is captured (init_cuda_graphs): the DSpruce head, its tables and the batched
                   tree builder (dspruce.beam_batch.BatchedFusedTreeBuilder: dspruce.beam.FusedTreeBuilder's tree, the HF
                   pipeg drafter's, for every request of the batch in one launch; fixed shapes, graph safe)
  sync()           first decode round: the correction table E_out U recomputed in place from the target's LM head as it
                   is then (its weights may load after the worker; as MFD's draft-vocabulary head copy)
  capture(h, ids)  in the draft graph (in place of DDTreeDraftTopK) or eagerly: the drafted positions' hidden states u
                   [bs, K, H] (K = block - 1), their base logits through the target's LM head [bs, K, V] (bf16, as the HF
                   reference's target.lm_head(h)), the roots (each block's first input id = the bonus token), and the
                   batch's trees in MFD's layout [bs, 3, W] (row 0 tokens, row 1 depths, row 2 parents; index 0 = the
                   root, parent -1; the root token is written by MFD's verify-input kernel)
  trees(...)       after the draft: the trees and the flat-mask offsets from the host-known committed lengths (no
                   GPU work, no host sync)

Environment (read at worker start):
  SGLANG_DFLASH_DDTREE_TREE=dspruce  enable
  SGLANG_DSPRUCE_CKPT                DSpruce checkpoint (.pt or HF release folder): the DSpruce head (the trained body is
                                     the draft model directory given to SGLang, training/export_body.py --block-size)
  SGLANG_DSPRUCE_BEAM                beam width (8; 1 = the DSpruce (chain) with SGLANG_DFLASH_DDTREE_BUDGET = block - 1)
  SGLANG_DSPRUCE_NOHEAD=1            correction table zeroed (EU = 0): the body's own marginal tree / chain
  SGLANG_DSPRUCE_CODE                the repository root, put on sys.path when the dspruce package is not installed
  SGLANG_DSPRUCE_DEPTH_CAP=0         the tree over all K drafted positions even when the budget is below K (default 1:
                                     over the first min(K, budget) only; a node at depth j needs its j - 1 ancestors in
                                     the tree, so no tree of `budget` nodes reaches below depth `budget`: same trees,
                                     less LM-head / preprocessing / beam work at budgets 7 / 15)
  SGLANG_DSPRUCE_MODE_ATTN           the drafter step's attention: off (default) = SGLang's flashinfer paged prefill
                                     (what MFD's worker uses for any single-mode drafter); triton = MFD's mask-free
                                     paged mode-block kernel (ddtree_mode_attention.py, built for its 8-mode drafter)
                                     with one mode.  Same attention (MFD's mode-attention check); with one mode the
                                     triton kernel is slower at batch 16, so off
  SGLANG_DSPRUCE_DUMP=<prefix>       debugging: the first SGLANG_DSPRUCE_DUMP_ROUNDS (default 8) rounds' inputs (u, base,
                                     root, committed length) and trees to <prefix>.r<k>.pt (syncs)
"""
from __future__ import annotations

import os
import sys

import torch


def dspruce_enabled() -> bool:
    return os.environ.get("SGLANG_DFLASH_DDTREE_TREE", "") == "dspruce"


def dspruce_chain_enabled() -> bool:
    """SGLANG_DSPRUCE_CHAIN=1: the DSpruce (chain) on SGLang's own DFLASH chain path (dflash_worker_v2, causal verify of
    --speculative-num-draft-tokens L tokens), DSpruceChainSampler in place of its greedy LM-head sampler."""
    return os.environ.get("SGLANG_DSPRUCE_CHAIN", "0") == "1"


class DSpruceChainSampler:
    """The DSpruce (chain) as the draft sampler of SGLang's DFLASH chain worker: a drop-in for
    dflash_worker_v2._DflashDraftSampler (called in the draft CUDA graph, or eagerly, with the block's hidden states
    [bs * L, H] and input ids [bs * L]; writes the bs * (L - 1) drafted tokens to `out`).  L is the worker's block,
    i.e. --speculative-num-draft-tokens (8 / 16 / 32): as for SGLang's DFlash chain 8 on the block-16 drafter, the
    drafter runs a block of L (anchor + L - 1 masks) and the chain drafts its L - 1 positions.  Drafting: the base
    logits of the drafted positions through the target's LM head (one 2-D GEMM, bf16), then the DSpruce serial chain as one
    Triton kernel per request (dspruce.chain_fused.rf_chain_fused, the vLLM table's chain; roots = each block's first id = the
    bonus token).  E_out U is refreshed from the loaded LM head on the first decode round (sync), as DSpruceTree."""
    dspruce = True

    def __init__(self, *, weight: torch.Tensor, block_size: int, max_bs: int):
        code = os.environ.get("SGLANG_DSPRUCE_CODE", "")
        if code and code not in sys.path:
            sys.path.insert(0, code)
        self.ckpt = os.environ["SGLANG_DSPRUCE_CKPT"]
        self.nohead = os.environ.get("SGLANG_DSPRUCE_NOHEAD", "0") == "1"
        self.L, self.K = int(block_size), int(block_size) - 1
        self.weight, self.dev = weight, weight.device
        self.V, self.d = int(weight.shape[0]), int(weight.shape[1])
        self.max_bs = int(max_bs)
        self.out = torch.zeros(self.max_bs * self.K, dtype=torch.int64, device=self.dev)
        self.u = torch.zeros(self.max_bs, self.K, self.d, dtype=weight.dtype, device=self.dev)
        self.base = torch.zeros(self.max_bs, self.K, self.V, dtype=weight.dtype, device=self.dev)
        self.chain = None
        self.synced = False
        self.setup()            # built before the draft graph is captured (the worker builds the sampler right before)

    def setup(self):
        if self.chain is not None:
            return
        from dspruce.head import head_from_state, load_ckpt
        from dspruce.chain_fused import FusedTables
        from dspruce.vllm_chain import RFChain
        st = load_ckpt(self.ckpt)
        head = head_from_state("RF", self.d, self.V, self.K, st["args"], st["head"])
        head.load_state_dict(st["head"])
        self.head = head.to(device=self.dev, dtype=torch.bfloat16).eval()
        with torch.no_grad():
            self.chain = RFChain(self.head, self.weight)
            if self.nohead:
                self.chain.EU.zero_()
            self.chain._fused_tables = FusedTables(self.chain)
        print(f"[dspruce] chain sampler: ckpt {self.ckpt} step {st.get('step')}: block {self.L} ({self.K} drafted), "
              f"m {self.chain.m}, nohead {self.nohead}, max_bs {self.max_bs}, fused DSpruce chain kernel", flush=True)

    def sync(self):
        """First decode round: E_out U from the target's LM head as it is now, in place (the graphs hold the tensor)."""
        if self.synced:
            return
        self.setup()
        from dspruce.head import corr_table_f32
        with torch.no_grad():
            eu = torch.zeros_like(self.chain.EU) if self.nohead else corr_table_f32(
                self.head, self.weight[: self.chain.V].float())
            self.chain.EU.copy_(eu)
            self.chain._fused_tables.EU.copy_(eu.to(self.chain._fused_tables.EU.dtype))
        self.synced = True

    def __call__(self, hidden_states, input_ids=None):
        if self.chain is None:
            self.setup()
        from dspruce.chain_fused import rf_chain_fused
        bs = hidden_states.shape[0] // self.L
        self.u[:bs].copy_(hidden_states.view(bs, self.L, -1)[:, 1:, :])
        torch.matmul(self.u[:bs].view(bs * self.K, self.d), self.weight.T,
                     out=self.base[:bs].view(bs * self.K, self.V))
        roots = input_ids.view(bs, self.L)[:, 0]
        drafts = rf_chain_fused(self.chain, self.u[:bs], self.base[:bs], roots)
        self.out[: bs * self.K].copy_(drafts.reshape(-1))


def dspruce_mode_attn_impl():
    """The draft attention implementation of the DSpruce drafter's step (None: SGLang's own)."""
    if not dspruce_enabled():
        return None
    v = os.environ.get("SGLANG_DSPRUCE_MODE_ATTN", "off")
    return None if v == "off" else v


class DSpruceTree:
    def __init__(self, *, lm_head_weight: torch.Tensor, block_size: int, budget: int, max_bs: int):
        code = os.environ.get("SGLANG_DSPRUCE_CODE", "")
        if code and code not in sys.path:
            sys.path.insert(0, code)
        self.ckpt = os.environ["SGLANG_DSPRUCE_CKPT"]
        self.beam = int(os.environ.get("SGLANG_DSPRUCE_BEAM", "8"))
        self.nohead = os.environ.get("SGLANG_DSPRUCE_NOHEAD", "0") == "1"
        self.L, self.K, self.budget, self.W = int(block_size), int(block_size) - 1, int(budget), int(budget) + 1
        cap = os.environ.get("SGLANG_DSPRUCE_DEPTH_CAP", "1") == "1"
        self.Kt = min(self.K, self.budget) if cap else self.K           # drafted positions the tree can reach
        dev = lm_head_weight.device
        self.dev, self.weight = dev, lm_head_weight
        self.V, self.d = int(lm_head_weight.shape[0]), int(lm_head_weight.shape[1])
        self.max_bs = int(max_bs)
        self.u = torch.zeros(self.max_bs, self.Kt, self.d, dtype=lm_head_weight.dtype, device=dev)
        self.base = torch.zeros(self.max_bs, self.Kt, self.V, dtype=lm_head_weight.dtype, device=dev)
        self.tree = torch.zeros(self.max_bs, 3, self.W, dtype=torch.int64, device=dev)
        self.tree[:, 2, 0] = -1
        self.builder = None
        self.synced = False
        self.dump = os.environ.get("SGLANG_DSPRUCE_DUMP", "")
        self.dump_rounds = int(os.environ.get("SGLANG_DSPRUCE_DUMP_ROUNDS", "8"))
        self.dumped = 0

    def setup(self):
        if self.builder is not None:
            return
        from dspruce.serial import SerialDraft
        from dspruce.head import head_from_state, load_ckpt
        from dspruce.beam_batch import BatchedFusedTreeBuilder
        st = load_ckpt(self.ckpt)
        head = head_from_state("RF", self.d, self.V, self.K, st["args"], st["head"])
        head.load_state_dict(st["head"])
        self.head = head.to(device=self.dev, dtype=torch.bfloat16).eval()
        self.rf = SerialDraft(self.head, self.weight, self.K, self.dev, graph=False)
        if self.nohead:
            self.rf.EU.zero_()
        self.builder = BatchedFusedTreeBuilder(self.rf, self.Kt, self.V, self.dev, self.beam, self.budget, self.max_bs)
        impl = os.environ.get("DSPRUCE_BEAM_IMPL", "11")
        if self.beam == 1 and impl in ("7", "8", "11"):    # beam 1 runs version 5 (dspruce.beam_batch)
            impl = "5"
        print(f"[dspruce] ckpt {self.ckpt} step {st.get('step')}: block {self.L}, beam {self.beam}, budget {self.budget}, "
              f"depths {self.Kt}, nohead {self.nohead}, max_bs {self.max_bs}, beam impl {impl}, batched in-graph tree "
              f"build", flush=True)

    def sync(self):
        """First decode round: E_out U from the target's LM head as it is now, in place (the graphs hold the tensor)."""
        if self.synced:
            return
        self.setup()
        from dspruce.head import corr_table_f32
        with torch.no_grad():
            if self.nohead:
                self.rf.EU.zero_()
            else:
                self.rf.EU.copy_(corr_table_f32(self.head, self.weight))
            t4 = getattr(self.rf, "_tables_v4", None)       # tree builder version 4 (DSPRUCE_BEAM_IMPL=4): its bf16 copy
            if t4 is not None:
                t4.EU.copy_(self.rf.EU.to(t4.EU.dtype))
        self.synced = True

    def capture(self, hidden_states: torch.Tensor, input_ids=None) -> None:
        """hidden_states [bs * L, H] (each block: the anchor, then the K drafted positions); input_ids [bs * L] (each
        block's first id = the root)."""
        if self.builder is None:
            self.setup()
        bs = hidden_states.shape[0] // self.L
        hs = hidden_states.view(bs, self.L, -1)[:, 1:1 + self.Kt, :]
        self.u[:bs].copy_(hs)                           # contiguous [bs, Kt, d] in the LM head's dtype
        roots = input_ids.view(bs, self.L)[:, 0]
        # one 2-D GEMM [bs * Kt, d] x [d, V] (a strided 3-D view would go to a batched GEMM: one pass over the LM head
        # per request)
        torch.matmul(self.u[:bs].view(bs * self.Kt, self.d), self.weight.T,
                     out=self.base[:bs].view(bs * self.Kt, self.V))
        self.builder.build_into(self.u[:bs], self.base[:bs], roots, self.tree[:bs])

    def trees(self, *, bs: int, roots: torch.Tensor, prefix_lens_cpu):
        if self.dump and self.dumped < self.dump_rounds:
            for b in range(bs):
                torch.save({"u": self.u[b].cpu(), "base": self.base[b].cpu(), "root": int(roots[b]),
                            "prefix_len": int(prefix_lens_cpu[b]), "tree": self.tree[b].cpu(), "beam": self.beam,
                            "budget": self.budget, "depths": self.Kt, "nohead": self.nohead, "ckpt": self.ckpt},
                           f"{self.dump}.r{self.dumped}.pt")
                self.dumped += 1
        offsets, off = [], 0
        for p in prefix_lens_cpu:
            offsets.append(off)
            off += self.W * (int(p) + self.W)
        offsets_gpu = torch.tensor(offsets, dtype=torch.int64, pin_memory=True).to(self.dev, non_blocking=True)
        return self.tree[:bs], offsets_gpu
