"""Evaluate public drafter checkpoints (and AR) with vLLM at concurrency 1 on the same benchmark prompts.

  python eval/vllm/eval_vllm.py --target Qwen/Qwen3-8B --name dflash --method dflash \
      --draft z-lab/Qwen3-8B-DFlash-b16 --k 15 --prompts-dir data/bench_mfd --temps 0,1 --out results/vllm/qwen3-8b
  python eval/vllm/eval_vllm.py --target ... --name ar --out ...      (no speculation: the vLLM AR reference)
One prompt at a time (batch 1).  tau = 1 + accepted draft tokens / drafts, from vLLM's spec-decode counters
(it counts the target's correction / bonus token like ours).  Speed = generated tokens / wall time per benchmark;
the speedup is the tok/s ratio to the `ar` run of the same script (same engine).
--chain-head CKPT: DSpruce (chain) (dspruce.vllm_chain.install; greedy drafts; --method dflash --k 31 with the K = 31
body exported by training/export_body.py), --chain-zero-u: the same with U = 0 (must equal plain DFlash).  Both need --inproc (VLLM_ENABLE_V1_MULTIPROCESSING=0: the engine core, where the speculator lives, runs
in this process); compare them with ar / dflash runs that also use --inproc.
--tree-head CKPT: DSpruce (dspruce.vllm_tree.install: the tree of --k nodes from the same DFlash body + DSpruce head,
verified with 1 + k tokens per step; the paper: --method dflash --k 64 --tree-beam 8 --tree-kdraft 31 --inproc).
DSPRUCE_BEAM_IMPL: the tree kernel version (default here 5, as in the paper's vLLM tables).  Same engine settings and
counters as above.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
os.environ.setdefault("DSPRUCE_BEAM_IMPL", "5")
import dspruce.benchmarks as B  # noqa: E402

# The prompts of the HF main tables and of MFD's SGLang client (inference/sglang/bench_client.py task_prompts): MFD's
# load_and_process_dataset (the DFlash loader MFD and DARTree copy), seed-0 shuffle when the set is larger than the
# official count, first user turn (bench_client sends the first turn only; DFlash's own serving benchmark too).
# Written by eval/dump_mfd_prompts.py into <prompts-dir>/<bench>.json.
MFD_PROMPTS = "data/bench_mfd"
MFD_BENCH = ["gsm8k", "math500", "aime25", "humaneval", "mbpp", "livecodebench", "mt-bench", "alpaca"]


def load_mfd(name, prompts_dir=MFD_PROMPTS):
    with open(os.path.join(prompts_dir, f"{name}.json")) as f:
        rec = json.load(f)
    return [{"bench": name, "i": i, "messages": [{"role": "user", "content": t}]} for i, t in enumerate(rec["first"])]


def counters(llm):
    out = {}
    try:
        for m in llm.get_metrics():
            if m.name in ("vllm:spec_decode_num_drafts", "vllm:spec_decode_num_draft_tokens",
                          "vllm:spec_decode_num_accepted_tokens"):
                out[m.name.split(":")[1]] = getattr(m, "value", 0)
    except Exception:  # noqa: BLE001
        pass
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--name", required=True, help="label; 'ar' = no speculation")
    ap.add_argument("--method", default=None)
    ap.add_argument("--draft", default=None)
    ap.add_argument("--k", type=int, default=0)
    ap.add_argument("--bench-root", default="")
    ap.add_argument("--prompts-dir", default=MFD_PROMPTS, help="eval/dump_mfd_prompts.py output")
    ap.add_argument("--benches", default=",".join(MFD_BENCH))
    ap.add_argument("--loader", default="mfd", choices=["mfd", "own"],
                    help="mfd: the HF main tables' prompts (MFD / DFlash loader, official counts, seed 0, first turn); "
                         "own: dspruce.benchmarks files under --bench-root (--n)")
    ap.add_argument("--n", type=int, default=128)
    ap.add_argument("--limit", type=int, default=0, help="first N prompts of each benchmark only (smoke tests); 0 = all")
    ap.add_argument("--temps", default="0,1")
    ap.add_argument("--max-new", type=int, default=2048)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--inproc", action="store_true", help="VLLM_ENABLE_V1_MULTIPROCESSING=0")
    ap.add_argument("--chain-head", default="", help="DSpruce (chain) checkpoint (dspruce.vllm_chain)")
    ap.add_argument("--chain-zero-u", action="store_true")
    ap.add_argument("--tree-head", default="", help="DSpruce (vllm_tree); --k = the tree's node count")
    ap.add_argument("--tree-beam", type=int, default=8, help="tree beam width")
    ap.add_argument("--tree-kdraft", type=int, default=31, help="drafted positions per block = DFlash block - 1")
    ap.add_argument("--save-outputs", action="store_true", help="also write the generated token ids (outputs_<name>.jsonl)")
    ap.add_argument("--save-logprobs", type=int, default=0,
                    help="with --save-outputs: also the top-k logprobs per position (lp; used by the tree gate's AR run)")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.inproc:
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"
    if args.chain_head:
        assert args.inproc and args.method == "dflash", "--chain-head needs --inproc and --method dflash"
        if args.chain_zero_u:
            os.environ["DSPRUCE_ZERO_U"] = "1"
        import dspruce.vllm_chain
        dspruce.vllm_chain.install(args.chain_head)
    TG = None
    if args.tree_head:
        assert args.inproc and args.method == "dflash" and args.k >= args.tree_kdraft and not args.chain_head, \
            "--tree-head needs --inproc --method dflash and --k (tree nodes) >= --tree-kdraft"
        import dspruce.vllm_tree as TG
        TG.install(args.tree_head, beam=args.tree_beam, budget=args.k, k_draft=args.tree_kdraft)
    from vllm import LLM, SamplingParams

    spec = None
    if args.name != "ar":
        spec = {"num_speculative_tokens": args.k}
        if args.method:
            spec["method"] = args.method
        spec["model"] = args.draft or args.target
    llm = LLM(model=args.target, dtype="bfloat16", max_model_len=8192, gpu_memory_utilization=0.85,
              max_num_seqs=1, enable_prefix_caching=False, speculative_config=spec, disable_log_stats=False,
              seed=args.seed)
    tok = llm.get_tokenizer()
    summary_path = os.path.join(args.out, f"summary_{args.name}.json")
    summary = json.load(open(summary_path)) if os.path.exists(summary_path) else {}
    for name in args.benches.split(","):
        items = load_mfd(name, args.prompts_dir) if args.loader == "mfd" else B.load(name, args.bench_root, args.n, args.seed)
        if args.limit:
            items = items[:args.limit]
        prompts = [tok.apply_chat_template(it["messages"], add_generation_prompt=True, enable_thinking=False,
                                           tokenize=False) for it in items]
        for tau in [float(t) for t in args.temps.split(",")]:
            if f"{name}/T{tau:g}" in summary:   # resume: finished keys are skipped
                continue
            sp = SamplingParams(temperature=tau, max_tokens=args.max_new, seed=args.seed,
                                logprobs=args.save_logprobs or None)
            if TG is not None:
                TG.TREE["temperature"] = tau
            llm.generate(prompts[:1], sp, use_tqdm=False)                         # warm-up
            c0 = counters(llm)
            if TG is not None:
                t0 = (int(TG.TREE["tok_sum"]), TG.TREE["rounds"])
            ntok, sec = 0, 0.0
            outs, lps = [], []
            for p in prompts:
                t = time.time()
                o = llm.generate([p], sp, use_tqdm=False)[0]
                sec += time.time() - t
                ntok += len(o.outputs[0].token_ids)
                outs.append(list(o.outputs[0].token_ids))
                if args.save_logprobs:
                    lps.append([sorted(([int(k), float(v.logprob)] for k, v in d.items()), key=lambda x: -x[1])
                                for d in (o.outputs[0].logprobs or [])])
            if args.save_outputs:
                with open(os.path.join(args.out, f"outputs_{args.name}.jsonl"), "a") as fh:
                    for j, (it, ids) in enumerate(zip(items, outs)):
                        rec = {"bench": name, "i": it["i"], "tau": tau, "ids": ids}
                        if lps:
                            rec["lp"] = lps[j]
                        fh.write(json.dumps(rec) + "\n")
            c1 = counters(llm)
            d = {k: c1.get(k, 0) - c0.get(k, 0) for k in c1}
            tau_call = 1 + d["spec_decode_num_accepted_tokens"] / d["spec_decode_num_drafts"] \
                if d.get("spec_decode_num_drafts") else None
            res = {"tok_per_s": ntok / sec, "tokens": ntok, "seconds": sec, "prompts": len(prompts), "tau": tau_call, **d}
            if TG is not None:                                                    # the tree's own count (a check)
                rr = TG.TREE["rounds"] - t0[1]
                res["tree_tau"] = (int(TG.TREE["tok_sum"]) - t0[0]) / max(rr, 1)
                res["tree_rounds"] = rr
                res["tree_captured_layers"] = TG.TREE["captured_layers"]          # > 0: the verify graph has it
                res["tree_move_graph"] = TG.TREE.get("move_graph")
            summary[f"{name}/T{tau:g}"] = res
            print(json.dumps({args.name: {f"{name}/T{tau:g}": res}}), flush=True)
            json.dump(summary, open(summary_path, "w"), indent=1)


if __name__ == "__main__":
    main()
