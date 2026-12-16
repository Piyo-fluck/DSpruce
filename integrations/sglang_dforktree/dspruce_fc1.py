"""DSpruce on Qwen3.5 in SGLang through DForkTree's official engine: an SGLang plugin that, with DSPRUCE_FC1=1,
keeps everything of DForkTree's tree path (github Perseus037/DForkTree @c0895fc1: its DFLASH tree worker, the EAGLE-style
tree verify, its GDN tree kernels and closed-form state commit, the draft-KV append) and replaces only its tree builder
(fc1_builder.Builder: z-lab DFlash probabilities + n-gram PMI) by DSpruce's (dspruce.beam.FusedTreeBuilder: the DSpruce
head's corrected beam tree over the drafted positions, as the HF tables).  DForkTree's engine is batch 1 (its verify
asserts bs == 1), as its paper.

Environment (with the DForkTree tree path: FC1_TREE64=1 FC1_BRANCH_PILOT=1 FC1_FUSED=1, FC1_TREE_N = budget + 1,
FC1_DRAFT_BLOCK = the drafter's block, 32 for K=31):
  DSPRUCE_FC1=1         enable (otherwise this plugin does nothing; DForkTree's own builder stays)
  SGLANG_DSPRUCE_CKPT   DSpruce checkpoint (the DSpruce head; the trained body is the draft model directory given to SGLang)
  SGLANG_DSPRUCE_CODE   the DSpruce repository root (when the dspruce package is not installed)
  SGLANG_DSPRUCE_BEAM   beam width (8)
  DSPRUCE_BEAM_IMPL     tree builder kernel (default 11, as the SGLang tables; 1 / 3 / 4 / 5 = FusedTreeBuilder)
The builder takes the drafted positions' hidden states (kept by the wrapped draft sampler next to the logits it already
keeps for DForkTree) and their base logits; the tree's depth is capped at the budget (a node at depth j needs j - 1
ancestors in the tree), as dspruce.sglang_tree.DSpruceTree in the MFD-engine path.  Output: DForkTree's layout (tokens with the root at 0,
depth, parent with -1 at the root, ancestor matrix, next child / next sibling, the conv-window indices)."""
import os
import sys

_registered = False
STATE = {}


def register():
    global _registered
    if _registered or os.environ.get("DSPRUCE_FC1", "0") != "1":
        return
    from dforktree import fc1_plugin
    fc1_plugin.register()                               # DForkTree's own registration (puts its directory on sys.path)
    import fc1_builder
    import fc1_dflash_worker
    code = os.environ.get("SGLANG_DSPRUCE_CODE", "")
    if code and code not in sys.path:
        sys.path.insert(0, code)
    S = fc1_dflash_worker._DflashDraftSampler
    orig_call = S.__call__

    def call(self, hidden_states, input_ids=None):     # keep the drafted positions' hidden states (as fc1_logits)
        import torch
        bs = hidden_states.shape[0] // self.block_size
        # a fixed buffer: a view bound here would point at whichever forward ran last (an eager one
        # after the capture, or another captured batch size); the copy inside the graph keeps the address fixed
        if getattr(self, "dspruce_hidden", None) is None:
            max_bs = self.out.shape[0] // (self.block_size - 1)
            self.dspruce_hidden = torch.empty((max_bs, self.block_size - 1, hidden_states.shape[-1]),
                                             dtype=hidden_states.dtype, device=hidden_states.device)
        self.dspruce_hidden[:bs].copy_(hidden_states.view(bs, self.block_size, -1)[:, 1:, :])
        STATE["weight"] = self.weight
        STATE["sampler"] = self
        return orig_call(self, hidden_states, input_ids)
    S.__call__ = call
    fc1_builder.Builder = DSpruceFC1Builder
    _registered = True


class DSpruceFC1Builder:
    """Drop-in for fc1_builder.Builder (__init__(logits, ...), __call__(logits, root, pre1) -> tokens [1, n], depth,
    parent, anc, nxt, sib; .cidx), batch 1."""

    def __init__(self, logits, ngram=True, compile_build=False):
        import torch
        import tree_ops as TO
        from dspruce.serial import SerialDraft
        from dspruce.head import head_from_state, load_ckpt
        from dspruce.beam import FusedTreeBuilder
        self.TO = TO
        impl = os.environ.setdefault("DSPRUCE_BEAM_IMPL", "11")
        # 7 / 8 / 11 = the batched builder (dspruce.beam_batch.BatchedFusedTreeBuilder) at batch 1, as the Qwen3 SGLang
        # tables (builder 11: version 5's trees; tests/test_beam_q35.py checks them against FusedTreeBuilder on Qwen3.5)
        self.batched = impl in ("7", "8", "11")
        if impl not in ("1", "3", "4", "5") and not self.batched:
            raise ValueError(f"DSPRUCE_BEAM_IMPL={impl}: not a tree kernel of this path")
        self.n = int(os.environ.get("FC1_TREE_N", "32"))
        self.budget = self.n - 1
        W = STATE["weight"]
        dev = W.device
        self.K, V = logits.shape[0], logits.shape[1]
        self.Kt = min(self.K, self.budget)
        st = load_ckpt(os.environ["SGLANG_DSPRUCE_CKPT"])
        d = int(W.shape[1])
        head = head_from_state("RF", d, int(W.shape[0]), self.K, st["args"], st["head"])
        head.load_state_dict(st["head"])
        head = head.to(device=dev, dtype=torch.bfloat16).eval()
        self.rf = SerialDraft(head, W, self.K, dev, graph=False)
        from dspruce.head import corr_table_f32               # E_out U from the loaded LM head (as dspruce.sglang_tree.DSpruceTree.sync)
        with torch.no_grad():
            self.rf.EU.copy_(corr_table_f32(head, W))
        beam = int(os.environ.get("SGLANG_DSPRUCE_BEAM", "8"))
        if self.batched:
            from dspruce.beam_batch import BatchedFusedTreeBuilder
            self.tree = BatchedFusedTreeBuilder(self.rf, self.Kt, int(W.shape[0]), dev, beam, self.budget, 1)
            self.tbuf = torch.zeros(1, 3, self.n, dtype=torch.long, device=dev)
        else:
            self.tree = FusedTreeBuilder(self.rf, self.Kt, int(W.shape[0]), dev, beam, self.budget)
        self.u = torch.zeros(self.Kt, d, dtype=torch.bfloat16, device=dev)
        # the LM head's dtype (bf16), as the Qwen3 SGLang path: the sampler's logits are bf16, so an fp32 copy holds the
        # same values and only doubles the reads of the vocabulary passes
        self.base = torch.zeros(self.Kt, int(W.shape[0]), dtype=W.dtype, device=dev)
        self.root = torch.zeros(1, dtype=torch.long, device=dev)
        print(f"[dspruce_fc1] DSpruce builder: ckpt step {st.get('step')}, block K {self.K}, depths {self.Kt}, "
              f"budget {self.budget}, beam {self.tree.B}, impl {impl}, V {V}",
              flush=True)
        self.run()
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.run()

    def run(self):
        import torch
        if self.batched:                                # MFD layout [1, 3, n]: row 0 tokens, row 2 parent + 1 (0: root)
            self.tree.build_into(self.u[None], self.base[None], self.root.view(1), self.tbuf)
            tok, parent = self.tbuf[0, 0, 1:], self.tbuf[0, 2, 1:] - 1
        else:
            tok, parent, depth, _, _ = self.tree.build(self.u, self.base, self.root.view(()))
        self.parent = torch.cat((torch.full_like(self.root, -1), parent + 1))     # root 0, its children's parent 0
        self.anc, self.depth, self.cidx = self.TO.tree_struct(self.parent, 4)
        self.tokens = torch.cat((self.root, tok))
        n = self.n
        u = torch.arange(n, device=self.root.device)
        children = (self.parent[None, :] == u[:, None]) & (u[None, :] > 0)
        nxt = torch.where(children, u[None, :], n).min(-1).values
        sibling = (self.parent[:, None] == self.parent[None, :]) & (u[None, :] > u[:, None])
        sib = torch.where(sibling, u[None, :], n).min(-1).values
        self.nxt = torch.where(nxt < n, nxt, -1)
        self.sib = torch.where(sib < n, sib, -1)

    def __call__(self, logits, root, pre1):
        # (built on the first tree round, after the weights are loaded: the E_out U table is that of the loaded head)
        h = STATE["sampler"].dspruce_hidden[0, : self.Kt]
        self.u.copy_(h)
        self.base.copy_(logits[: self.Kt])
        self.root.copy_(root.reshape(1))
        self.graph.replay()
        return (self.tokens[None], self.depth, self.parent, self.anc, self.nxt, self.sib)
