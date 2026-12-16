"""DSpruce inside MFD's official HF speed benchmark (hhhhhhy5/multi-future-drafting @ 95040343, unchanged).

benchmark.py runs as released: the target and every drafter in one process, per prompt the autoregressive baseline and
every (draft, method) back to back in an order rotated by the prompt index, MT-Bench continuing from the baseline's
answer, datasets / seed-0 selection / chat template / stop token / timing (decode clock started after the first round's
drafter forward, as in its ddtree_generate) and the saved responses.  The only additions:

  --draft name=dspruce@<ckpt>@<block_size>@<beam>[@<opts>]:methods
          a DSpruce drafter (.pt or HF release folder; the z-lab DFlash body class / config from $DSPRUCE_DFLASH, the
          trained body loaded from the checkpoint).  <beam>: an integer B = the host-loop decoder (dspruce.tree) with
          beam B; pipe<B> = the GPU-resident decoder (dspruce.pipe, no host sync inside a round); pipef<B> = pipe with
          the fused drafter (Triton beam kernel, one-copy KV compaction, merged K/V projections); pipeg<B> = pipef with
          the grouped target verification (GQA without repeating K/V).  The paper's tables use pipeg8.
      tbN     the DSpruce tree (beam B, N drafted nodes, N + 1 verified tokens, as MFD's tbN)
      linear  DSpruce (chain) (= a beam-1 tree with N = K, the same drafts as the serial chain); with a pipe<B> /
              pipef<B> / pipeg<B> beam it runs on the same decoder as the tree (pipe1 / pipef1 / pipeg1)
      <opts> (comma-separated, ablations):
              nohead  the head's correction table zeroed (EU = 0): every depth drafts from the body's own distribution
                      (Delta_j = 0), i.e. the body-only chain (linear) and the marginal tree with the same beam
                      construction (tbN), on the same runtime
              m<M>    shortlist size M at inference (default: the trained M = 128)
              notail  the best off-shortlist token is never drafted (its mass stays in the normalisation)
  --draft name=dspruce_body@<ckpt>@<block_size>:methods   the trained body alone as an official DFlash drafter (MFD's own
              DFlashDraftModel from $DSPRUCE_DFLASH with the checkpoint's body loaded, block size <block_size>), run by
              MFD's own dflash_generate (linear) / ddtree_generate (tbN): the DDTree code on our body
  --draft name=dartree@<domino_dir>:methods   DARTree's official code (VILA-Lab/DARTree @5bb3240 in $DARTREE_DIR,
              unchanged): linear = the Domino chain (draft_model.spec_generate with its graph runner, as DARTree's
              --run-baselines), tbN = dartree_generate, released configuration (pruned, budget N, candidate-k 64,
              supertree width 12, depth bonus -0.2, block 16, as run_dartree.py)

benchmark.load_draft / ddtree_generate / dflash_generate are wrapped: official drafters go to MFD's own functions
untouched.  The baseline uses the first --draft, so put an official drafter first.
  DSPRUCE_DFLASH=<z-lab DFlash dir> python eval/hf/run_mfd_benchmark.py --mfd-hf <MFD>/inference/hf -- \
      <benchmark.py arguments>
Environment: DSPRUCE_BEAM_IMPL (tree kernel version, default 3 as in the paper; see dspruce/beam.py), DSPRUCE_WARPS
(default 8), DSPRUCE_LMAX (Qwen3.5: KV buffer length, default 16384).
"""
from __future__ import annotations

import copy
import json
import os
import sys
from types import SimpleNamespace

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))


class DSpruceDraft:
    def __init__(self, ckpt, block_size, beam, device, opts=""):
        self.ckpt, self.bs, self.device = ckpt, int(block_size), device
        o = str(opts).split(",")
        self.nohead = "nohead" in o
        self.m_inf = next((int(x[1:]) for x in o if x[:1] == "m" and x[1:].isdigit()), None)
        self.notail = "notail" in o
        self.beam = beam if str(beam).startswith("pipe") else int(beam)
        self.block_size = self.bs
        self.mask_token_id = None
        self.ready = False

    def setup(self, target):
        from dspruce.hf_drafter import load_drafter
        from dspruce.serial import SerialDraft
        from dspruce.head import head_from_state, load_ckpt, load_trained_body
        dd = os.environ["DSPRUCE_DFLASH"]
        if os.path.exists(os.path.join(dd, "modeling_dflash.py")):
            draft = load_drafter("dflash", dd, self.device)
        else:   # z-lab's Qwen3.5 DFlash ships no model code: the training's body class (dspruce.head.load_dflash =
            # z-lab's DFlashDraftModel, target layers / block from dflash_config), as the Qwen3.5 drafter was trained
            from dspruce.head import load_dflash
            draft, _ = load_dflash(dd, torch.device(self.device))
        draft.block_size = draft.config.block_size = self.bs
        st = load_ckpt(self.ckpt)
        self.K = self.bs - 1
        V = target.lm_head.weight.shape[0]
        head = head_from_state("RF", draft.config.hidden_size, V, self.K, st["args"], st["head"])
        head.load_state_dict(st["head"])
        head = head.to(device=self.device, dtype=torch.bfloat16).eval()
        self.rf = SerialDraft(head, target.lm_head.weight, self.K, self.device, graph=True, m=self.m_inf,
                              restrict=self.notail)
        if self.nohead:
            self.rf.EU.zero_()      # corrected shortlist logits = base: log q = log softmax(base) at every depth
        self.body = draft
        if st.get("body") is not None:
            self.body = copy.deepcopy(draft)
            assert load_trained_body(self.body, st)
        self.mask_token_id = (getattr(draft.config, "dflash_config", None) or {}).get("mask_token_id")
        self.trees, self.pipes, self.V = {}, {}, V
        self.ready = True
        print(json.dumps({"event": "dspruce", "ckpt": self.ckpt, "block": self.bs, "beam": self.beam,
                          "nohead": self.nohead, "m": self.rf.m, "notail": self.notail, "step": st.get("step")}),
              flush=True)

    def chain_beam(self):
        """The beam argument of the chain: pipe1 / pipef1 / pipeg1 on the tree's decoder, else 1 (the host loop)."""
        b = str(self.beam)
        return b.rstrip("0123456789") + "1" if b.startswith("pipe") else 1

    def tree(self, beam, budget):
        from dspruce.tree import TreeBuilder
        key = (beam, budget)
        if key not in self.trees:
            self.trees[key] = TreeBuilder(self.rf, self.K, self.V, self.device, beam, budget, graph=True)
        return self.trees[key]

    def generate(self, target, input_ids, max_new_tokens, stop_token_ids, temperature, beam, budget):
        from dspruce.tree import spec_generate_tree
        if not self.ready:
            self.setup(target)
        timing, stats = {}, []
        if str(beam).startswith("pipe"):
            from dspruce.pipe import PipeDecoder
            key = (beam, budget)
            if key not in self.pipes:
                gqa = str(beam).startswith("pipeg")       # pipeg<B>: fused drafter + grouped verify
                fast = gqa or str(beam).startswith("pipef")      # pipef<B>: fused drafter (pipe fast=True)
                kw = {}
                if "linear_attention" in (getattr(target.config, "layer_types", None) or []):
                    # hybrid Gated-DeltaNet target (Qwen3.5): the same decoder with MFD's exact GDN tree kernels
                    from dspruce.pipe_hybrid import HybridPipeDecoder as PipeDecoder  # noqa: F811
                    kw["lmax"] = int(os.environ.get("DSPRUCE_LMAX", "16384"))
                self.pipes[key] = PipeDecoder(self, target, int(str(beam)[5 if fast else 4:]), budget, fast=fast,
                                              gqa=gqa, **kw)
            out = self.pipes[key].generate(input_ids, max_new_tokens, stop_token_ids, temperature, stats=stats,
                                           timing=timing)
        else:
            out = spec_generate_tree(self.body, target, input_ids, self.mask_token_id, max_new_tokens,
                                     stop_token_ids, temperature, self.tree(beam, budget), stats=stats, timing=timing)
        n_in = int(input_ids.shape[1])
        n_out = int(out.shape[1]) - n_in
        return SimpleNamespace(
            output_ids=out.detach().cpu(), num_input_tokens=n_in, num_output_tokens=n_out,
            time_to_first_token=timing["prefill_end"] - timing["start"],
            time_per_output_token=(timing["end"] - timing["decode_start"]) / max(1, n_out),
            acceptance_lengths=[int(x) for x in stats], decode_rounds=len(stats), stage_times={},
            round_timestamps=[], round_trees=None)


class DARTreeDraft:
    """DARTree's official code (VILA-Lab/DARTree @5bb3240, $DARTREE_DIR, unchanged) on the shared target.  The objects
    are built as in its eval_dartree.main (normalised draft config, DominoCorrectionScorer warmed 3 times, the Domino
    chain's DraftCorrectionGraphRunner, the pruned supertree's planned score-select graph); the released configuration
    is run_dartree.py's defaults: pruned, candidate-k 64 (expansion-k = candidate-vocab-size = 64), supertree width 12,
    depth bonus -0.2, block 16, verify buffer 1 + budget."""
    EXPANSION_K = CANDIDATE_K = 64
    SUPERTREE_WIDTH = 12
    DEPTH_BONUS = -0.2

    def __init__(self, path, device):
        self.path, self.device = path, device
        self.block_size = 16
        self.mask_token_id = None
        self.ready = False

    def setup(self, target):
        d = os.environ["DARTREE_DIR"]
        if d not in sys.path:
            sys.path.insert(0, d)
        import eval_dartree as ED
        from transformers import AutoConfig
        self.ED = ED
        dev = target.device
        cfg = ED.normalize_draft_config(AutoConfig.from_pretrained(self.path))
        dm = ED.DFlashDraftModel.from_pretrained(self.path, config=cfg, attn_implementation="sdpa",
                                                 dtype=torch.bfloat16).to(dev).eval()
        self.dm = dm
        self.mask_token_id = int(dm.mask_token_id)
        prefix_len = int(getattr(dm, "pure_draft_prefix_len", 0))
        shift_label = bool(getattr(dm.config, "dflash_config", {}).get("shift_label", False))
        k_draft = self.block_size if shift_label else self.block_size - 1
        H, V = int(target.lm_head.weight.shape[1]), int(target.lm_head.weight.shape[0])
        self.chain_runner = ED.DraftCorrectionGraphRunner(
            draft_model=dm, target_model=target, batch_size=1, steps=k_draft - prefix_len, hidden_dim=H,
            gru_hidden_dim=dm.prefix_gru.hidden_size, vocab_size=V, prefix_token_count=1 + prefix_len, device=dev)
        self.scorer = ED.DominoCorrectionScorer(draft_model=dm, target_model=target, hidden_dim=H,
                                                gru_hidden_dim=dm.prefix_gru.hidden_size)
        dummy_token = torch.zeros((1,), dtype=torch.long, device=dev)
        dummy_hidden = torch.zeros((1, int(dm.prefix_gru.hidden_size)), dtype=next(dm.parameters()).dtype,
                                   device=dev)
        for _ in range(3):
            self.scorer.update_hidden(dummy_token, dummy_hidden)
        torch.cuda.synchronize(dev)
        widths = ED.supertree_width_schedule(k_draft, self.EXPANSION_K, self.SUPERTREE_WIDTH)
        pairs = ED.planned_score_select_pairs(budget=sum(widths), depth_limit=k_draft,
                                              candidate_count=self.EXPANSION_K, per_layer_widths=widths)
        self.select_graph = ED.DARTreeScoreSelectGraph(
            self.scorer, device=dev, max_batch=max((b for b, _ in pairs), default=1),
            candidate_count=self.CANDIDATE_K, select_candidate_count=self.EXPANSION_K,
            max_select=max((s for _, s in pairs), default=1), dtype=next(dm.parameters()).dtype, include_gru=True,
            warm_pairs=sorted(pairs))
        self.ready = True
        print(json.dumps({"event": "dartree", "path": self.path, "dir": d, "k_draft": k_draft,
                          "widths": list(widths)}), flush=True)

    def chain(self, target, input_ids, max_new_tokens, stop_token_ids, temperature):
        if not self.ready:
            self.setup(target)
        out = self.dm.spec_generate(target=target, input_ids=input_ids, max_new_tokens=max_new_tokens,
                                    block_size=self.block_size, stop_token_ids=stop_token_ids,
                                    temperature=temperature, graph_runner=self.chain_runner, use_bias=True,
                                    return_dict=True)
        out.output_ids = out.output_ids.detach().cpu()     # as MFD's own generate functions and dartree_generate
        return out

    def tree(self, target, input_ids, max_new_tokens, stop_token_ids, temperature, budget):
        if not self.ready:
            self.setup(target)
        return self.ED.dartree_generate(
            draft_model=self.dm, target=target, input_ids=input_ids, max_new_tokens=max_new_tokens,
            block_size=self.block_size, tree_budget=int(budget), expansion_k=self.EXPANSION_K,
            depth_bonus=self.DEPTH_BONUS, variant="pruned", supertree_width=self.SUPERTREE_WIDTH,
            correction_scorer=self.scorer, candidate_vocab_size=self.CANDIDATE_K,
            score_select_graph=self.select_graph, temperature=temperature, stop_token_ids=stop_token_ids,
            verify_buffer_nodes=1 + int(budget))


def load_dspruce_body(ckpt, block_size, device, orig_load):
    """The trained body of a DSpruce checkpoint as an official DFlash drafter (MFD's DFlashDraftModel)."""
    from dspruce.head import load_ckpt, load_trained_body
    draft = orig_load(os.environ["DSPRUCE_DFLASH"], device)
    draft.block_size = int(block_size)
    draft.config.block_size = int(block_size)
    assert load_trained_body(draft, load_ckpt(ckpt)), f"{ckpt}: no trained body"
    print(json.dumps({"event": "dsprucebody", "ckpt": ckpt, "block": int(block_size)}), flush=True)
    return draft


def main():
    i = sys.argv.index("--")
    mfd_hf = os.path.abspath(sys.argv[sys.argv.index("--mfd-hf") + 1])
    sys.argv = [os.path.join(mfd_hf, "benchmark.py")] + sys.argv[i + 1:]
    sys.path.insert(0, mfd_hf)
    import benchmark as BM

    orig_load, orig_tree, orig_chain = BM.load_draft, BM.ddtree_generate, BM.dflash_generate

    def load_draft(path, device):
        if path.startswith("dspruce@"):
            parts = path.split("@")
            return DSpruceDraft(parts[1], parts[2], parts[3], device, parts[4] if len(parts) > 4 else "")
        if path.startswith("dspruce_body@"):
            _, ckpt, bs = path.split("@")
            return load_dspruce_body(ckpt, bs, device, orig_load)
        if path.startswith("dartree@"):
            return DARTreeDraft(path.split("@", 1)[1], device)
        return orig_load(path, device)

    def ddtree_generate(*, model, target, input_ids, mask_token_id, max_new_tokens, block_size, stop_token_ids,
                        temperature=0.0, tree_budget=None, **kw):
        if isinstance(model, DSpruceDraft):
            return model.generate(target, input_ids, max_new_tokens, stop_token_ids, temperature, model.beam,
                                  int(tree_budget))
        if isinstance(model, DARTreeDraft):
            return model.tree(target, input_ids, max_new_tokens, stop_token_ids, temperature, int(tree_budget))
        return orig_tree(model=model, target=target, input_ids=input_ids, mask_token_id=mask_token_id,
                         max_new_tokens=max_new_tokens, block_size=block_size, stop_token_ids=stop_token_ids,
                         temperature=temperature, tree_budget=tree_budget, **kw)

    def dflash_generate(*, model, target, input_ids, mask_token_id, max_new_tokens, block_size, stop_token_ids,
                        temperature=0.0, **kw):
        if isinstance(model, DSpruceDraft) and block_size == 1:
            # benchmark.py times the autoregressive baseline through the first listed draft with block_size 1; the
            # draft model is then only a device holder.  Use the z-lab DFlash body (same mask token as official).
            if not model.ready:
                model.setup(target)
            return orig_chain(model=model.body, target=target, input_ids=input_ids, mask_token_id=model.mask_token_id,
                              max_new_tokens=max_new_tokens, block_size=1, stop_token_ids=stop_token_ids,
                              temperature=temperature, **kw)
        if isinstance(model, DSpruceDraft):
            assert not kw.get("draft_sampling"), "DSpruce: argmax drafts only"
            if not model.ready:
                model.setup(target)
            return model.generate(target, input_ids, max_new_tokens, stop_token_ids, temperature, model.chain_beam(),
                                  model.K)
        if isinstance(model, DARTreeDraft):
            assert block_size != 1, "put an official drafter first (it carries the AR baseline)"
            assert not kw.get("draft_sampling"), "DARTree: the Domino chain only"
            return model.chain(target, input_ids, max_new_tokens, stop_token_ids, temperature)
        return orig_chain(model=model, target=target, input_ids=input_ids, mask_token_id=mask_token_id,
                          max_new_tokens=max_new_tokens, block_size=block_size, stop_token_ids=stop_token_ids,
                          temperature=temperature, **kw)

    BM.load_draft, BM.ddtree_generate, BM.dflash_generate = load_draft, ddtree_generate, dflash_generate

    # Extra warm-up (not timed, no effect on what is measured): benchmark.py's own warm-up decodes 16 tokens, so
    # Triton kernels that specialise on the context length (MFD's mode attention, fused logits) were compiled inside
    # the first timed prompt of whichever drafter ran first (e.g. 70 ms vs 6.2 ms per draft step).  Before the timed
    # loop (benchmark.main loads the dataset right after its warm-up), every (draft, method) now decodes one long
    # answer once, at the run's temperature.
    store = {"drafts": {}}
    orig_from_pretrained = BM.AutoModelForCausalLM.from_pretrained

    def from_pretrained(*a, **k):
        store["target"] = orig_from_pretrained(*a, **k)
        return store["target"]
    BM.AutoModelForCausalLM.from_pretrained = from_pretrained
    load_draft_inner = BM.load_draft

    def load_draft_store(path, device):
        d = load_draft_inner(path, device)
        store["drafts"][path] = d
        return d
    BM.load_draft = load_draft_store
    orig_dataset = BM.load_and_process_dataset

    def load_dataset_after_warm(name):
        target, tok = store["target"], BM.AutoTokenizer.from_pretrained(store["target"].name_or_path)
        ap = sys.argv
        tau = float(ap[ap.index("--temperature") + 1]) if "--temperature" in ap else 0.0
        specs = [ap[j + 1] for j, a in enumerate(ap) if a == "--draft"]
        text = tok.apply_chat_template([{"role": "user", "content": "Write a detailed, step-by-step explanation of how "
                                         "a compiler turns source code into machine code, with examples."}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        ids = tok.encode(text, return_tensors="pt").to(target.device)
        stop = [tok.eos_token_id]
        first = store["drafts"][specs[0].split("=", 1)[1].rsplit(":", 1)[0]]
        dflash_generate(model=first, target=target, input_ids=ids, mask_token_id=first.mask_token_id,
                        max_new_tokens=1024, block_size=1, stop_token_ids=stop, temperature=tau)   # the AR baseline
        for spec in specs:
            _, rest = spec.split("=", 1)
            path, methods = rest.rsplit(":", 1)
            d = store["drafts"][path]
            for m in methods.split(","):
                if m in ("linear", "spec"):
                    dflash_generate(model=d, target=target, input_ids=ids, mask_token_id=d.mask_token_id,
                                    max_new_tokens=1024, block_size=d.block_size, stop_token_ids=stop,
                                    temperature=tau, draft_sampling=m == "spec")
                else:
                    ddtree_generate(model=d, target=target, input_ids=ids, mask_token_id=d.mask_token_id,
                                    max_new_tokens=1024, block_size=d.block_size, stop_token_ids=stop,
                                    temperature=tau, tree_budget=int(m[2:]))
        print(json.dumps({"event": "extra_warmup_done", "specs": len(specs)}), flush=True)
        return orig_dataset(name)
    BM.load_and_process_dataset = load_dataset_after_warm
    BM.main()


if __name__ == "__main__":
    main()
