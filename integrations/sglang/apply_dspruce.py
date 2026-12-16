"""Wire DSpruce into MFD's patched SGLang v0.5.22 source tree (MFD's inference/sglang/install.sh: the pinned tag with
patches/sglang-v0.5.22-mfd.patch applied).

  python integrations/sglang/apply_dspruce.py <sglang source root>

Writes sglang/srt/speculative/ddtree_dspruce.py (a shim that imports dspruce.sglang_tree from the installed dspruce
package, or from $SGLANG_DSPRUCE_CODE = this repository's root) and edits two of MFD's files by exact-string
replacements (each asserted to occur once):
  ddtree_worker_v2.py   SGLANG_DFLASH_DDTREE_TREE=dspruce: the DSpruce tree replaces the top-k head + host tree build
                        (dspruce.sglang_tree.DSpruceTree: the head set up before the draft graph is captured, its E_out U
                        table refreshed on the first decode round, the trees built inside the draft graph for the whole
                        batch); optionally MFD's mode-block attention kernel for the single-mode drafter
                        (SGLANG_DSPRUCE_MODE_ATTN)
  dflash_worker_v2.py   SGLANG_DSPRUCE_CHAIN=1: DSpruce (chain) as the draft sampler of SGLang's DFLASH chain path
Everything stays off unless those variables are set.  Each file is edited from its original, saved next to it on the
first run (<file>.orig), so rerunning the script is safe.
"""
import os
import shutil
import sys

MARK = "# [dspruce]"
SHIM = '''"""DSpruce's tree / chain source for SGLang's DDTree and DFLASH workers (written by DSpruce's
integrations/sglang/apply_dspruce.py): dspruce.sglang_tree from the installed dspruce package, or from
$SGLANG_DSPRUCE_CODE (the DSpruce repository root)."""
import os
import sys

_code = os.environ.get("SGLANG_DSPRUCE_CODE", "")
if _code and _code not in sys.path:
    sys.path.insert(0, _code)
from dspruce.sglang_tree import *  # noqa: E402,F401,F403
'''


def sub(s, old, new):
    assert s.count(old) == 1, (s.count(old), old[:80])
    return s.replace(old, new)


def main():
    root = sys.argv[1]
    spec = os.path.join(root, "python/sglang/srt/speculative")
    with open(os.path.join(spec, "ddtree_dspruce.py"), "w", encoding="utf-8", newline="\n") as f:
        f.write(SHIM)
    p = os.path.join(spec, "ddtree_worker_v2.py")
    orig = p + ".orig"
    s = open(p, encoding="utf-8").read()
    if not os.path.exists(orig):
        assert MARK not in s, "no saved MFD original and the worker is already edited"
        shutil.copy2(p, orig)
    s = open(orig, encoding="utf-8").read()
    assert MARK not in s
    # 1. the tree source, after the profiles exist (single profile, single mode, full vocabulary)
    s = sub(s, """        # The profile whose draft graphs are being captured: the graphs fold in its top-k head.
        self._capturing = self._profiles[0]
""", f"""        # The profile whose draft graphs are being captured: the graphs fold in its top-k head.
        self._capturing = self._profiles[0]
        {MARK} SGLANG_DFLASH_DDTREE_TREE=dspruce: the DSpruce tree replaces the top-k head + host build
        from sglang.srt.speculative.ddtree_dspruce import DSpruceTree, dspruce_enabled

        self._dspruce = None
        if dspruce_enabled():
            if len(self._profiles) != 1 or primary.num_modes != 1 or self._draft_vocab is not None:
                raise ValueError("DSpruce: one profile, a single-mode drafter and the full draft vocabulary only.")
            self._dspruce = DSpruceTree(
                lm_head_weight=self._lm_head_weight,
                block_size=block_size,
                budget=primary.budget,
                max_bs=max_bs,
            )
""")
    # 2. the draft graph folds in DSpruce's capture (hidden states + base logits) instead of the top-k head
    s = sub(s, """    def _capture_topk(self, hidden_states, input_ids=None) -> None:
        self._capturing.topk_head(hidden_states, input_ids)
""", f"""    def _capture_topk(self, hidden_states, input_ids=None) -> None:
        if getattr(self, "_dspruce", None) is not None:  {MARK}
            self._dspruce.capture(hidden_states, input_ids)
            return
        self._capturing.topk_head(hidden_states, input_ids)
""")
    # 3. the round: DSpruce trees on the device (no host build); the verify inputs, verify, follow and commit unchanged
    s = sub(s, """        if not (self._draft_sampler is not None and draft_out.can_run_graph):
            hidden = draft_out.logits_output.hidden_states
            p.topk_head(hidden[: bs * p.draft_width])
        top_logp, top_ids = p.topk_head.outputs(bs)
        if timer is not None:
            timer.mark("draft")

        if self._async and batch.seq_lens_cpu is not None:""", f"""        if self._dspruce is not None:  {MARK}
            if not (self._draft_sampler is not None and draft_out.can_run_graph):
                self._dspruce.capture(
                    draft_out.logits_output.hidden_states[: bs * p.draft_width], block_ids.reshape(-1)
                )
            if timer is not None:
                timer.mark("draft")
            prefix_lens_cpu = [
                int(x)
                for x in (batch.seq_lens_cpu if batch.seq_lens_cpu is not None else prefix_lens).tolist()
            ]
            tree, mask_offsets = self._dspruce.trees(
                bs=bs, roots=draft_input.bonus_tokens, prefix_lens_cpu=prefix_lens_cpu
            )
        else:
            if not (self._draft_sampler is not None and draft_out.can_run_graph):
                hidden = draft_out.logits_output.hidden_states
                p.topk_head(hidden[: bs * p.draft_width])
            top_logp, top_ids = p.topk_head.outputs(bs)
            if timer is not None:
                timer.mark("draft")

        if self._dspruce is not None:
            pass
        elif self._async and batch.seq_lens_cpu is not None:""")
    # 4. the head before the draft graph is captured; its LM-head table refreshed on the first decode round
    s = sub(s, """    def init_cuda_graphs(self):
        primary = self._profiles[0]
""", f"""    def init_cuda_graphs(self):
        if getattr(self, "_dspruce", None) is not None:  {MARK} head + builder before the draft graph capture
            self._dspruce.setup()
        primary = self._profiles[0]
""")
    s = sub(s, """        self._ensure_mode_attention()
        if not self._draft_head_synced:""", f"""        self._ensure_mode_attention()
        if self._dspruce is not None:  {MARK} E_out U from the loaded LM head, once
            self._dspruce.sync()
        if not self._draft_head_synced:""")
    # 5. the mode-block attention kernel for the single-mode DSpruce drafter (SGLANG_DSPRUCE_MODE_ATTN)
    s = sub(s, """        impl = ddtree_mode_attention_impl() if spec.num_modes > 1 else None
""", f"""        impl = ddtree_mode_attention_impl() if spec.num_modes > 1 else None
        if impl is None:  {MARK} MFD's mode-block attention for the single-mode DSpruce drafter too
            from sglang.srt.speculative.ddtree_dspruce import dspruce_mode_attn_impl

            impl = dspruce_mode_attn_impl()
""")
    s = sub(s, """        if K > 1:
""", f"""        if K > 1 or p.mode_attention is not None or impl is not None:  {MARK} (one mode: DSpruce)
""")
    s = sub(s, """        self._mode_attn_check = self._profiles[0].num_modes > 1 and bool(""",
            f"""        self._mode_attn_check = (  {MARK} the single-mode DSpruce drafter on the mode kernel too
            self._profiles[0].num_modes > 1 or self._profiles[0].mode_attn_impl is not None
        ) and bool(""")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print(f"applied: {p}")
    patch_chain_worker(spec)


def patch_chain_worker(spec):
    """DSpruce (chain) on SGLang's own DFLASH chain path (dflash_worker_v2.py, causal verify of
    --speculative-num-draft-tokens tokens).  With SGLANG_DSPRUCE_CHAIN=1: the draft sampler folded into the draft
    graph is dspruce.sglang_tree.DSpruceChainSampler (the DSpruce chain) instead of the greedy LM-head argmax; its E_out U is
    refreshed on the first decode round; the eager fallback runs the same sampler; without the sampler (no draft
    graphs) the worker refuses to run (never a silent plain-DFlash chain)."""
    p = os.path.join(spec, "dflash_worker_v2.py")
    orig = p + ".orig"
    s = open(p, encoding="utf-8").read()
    if not os.path.exists(orig):
        assert MARK not in s, "no saved original of dflash_worker_v2.py and the worker is already edited"
        shutil.copy2(p, orig)
    s = open(orig, encoding="utf-8").read()
    assert MARK not in s
    # 1. the sampler: DSpruce's chain in place of the greedy head (tp = 1, dense target LM head)
    s = sub(s, """        tp_group = get_parallel().tp_group
        if self._is_domino:
            prefix_gru = self.draft_model.prefix_gru""", f"""        tp_group = get_parallel().tp_group
        {MARK} SGLANG_DSPRUCE_CHAIN=1: the DSpruce (chain) (DSpruce head) folded into the draft graph
        from sglang.srt.speculative.ddtree_dspruce import DSpruceChainSampler, dspruce_chain_enabled

        if dspruce_chain_enabled():
            if tp_group.world_size != 1 or self._is_domino or self.selector is not None:
                raise ValueError("DSpruce (chain): tp_size 1 and a plain DFlash block drafter only.")
            if self._target_tp_rank == 0:
                logger.info("DFLASH draft: the DSpruce (chain) folded into the draft cuda graph (block %s).",
                            self.block_size)
            return DSpruceChainSampler(
                weight=lm_head.weight,
                block_size=self.block_size,
                max_bs=max(get_exec().graph.cuda_graph_config.decode.bs),
            )
        if self._is_domino:
            prefix_gru = self.draft_model.prefix_gru""")
    # 2. E_out U from the loaded LM head before the first decode round's draft (the graphs hold the tensor)
    s = sub(s, """        with (
            torch.inference_mode(),
            draft_tp_context(self.draft_owns_attention),
        ):
            draft_out = self.draft_model_runner.forward(forward_batch)
        draft_logits_output = draft_out.logits_output
""", f"""        if getattr(self._draft_sampler, "dspruce", False):  {MARK} E_out U once, before the first draft replay
            self._draft_sampler.sync()
        with (
            torch.inference_mode(),
            draft_tp_context(self.draft_owns_attention),
        ):
            draft_out = self.draft_model_runner.forward(forward_batch)
        draft_logits_output = draft_out.logits_output
""")
    # 3. the eager fallback (a batch outside the captured graphs): the same DSpruce (chain), never the greedy head
    s = sub(s, """        else:
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
            with draft_tp_context(self.draft_owns_attention):
                draft_next = self._greedy_sample_from_vocab_parallel_head(""", f"""        elif getattr(self._draft_sampler, "dspruce", False):  {MARK} eager: the same chain outside the graph
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            with torch.inference_mode():
                self._draft_sampler(draft_hidden[: bs * int(self.block_size)], block_ids.reshape(-1))
            draft_next = self._draft_sampler.out[: bs * (int(self.block_size) - 1)].view(
                bs, int(self.block_size) - 1
            )
        else:
            from sglang.srt.speculative.ddtree_dspruce import dspruce_chain_enabled  {MARK}

            if dspruce_chain_enabled():
                raise RuntimeError("DSpruce (chain) needs the draft sampler (draft cuda graphs on); refusing the greedy head.")
            draft_hidden = draft_logits_output.hidden_states
            if draft_hidden is None:
                raise RuntimeError("DFLASH draft model returned no hidden states.")
            draft_hidden = draft_hidden.view(bs, int(self.block_size), -1)
            with draft_tp_context(self.draft_owns_attention):
                draft_next = self._greedy_sample_from_vocab_parallel_head(""")
    open(p, "w", encoding="utf-8", newline="\n").write(s)
    print(f"applied: {p}")


if __name__ == "__main__":
    main()
