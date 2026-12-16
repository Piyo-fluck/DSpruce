"""Generate with DSpruce on a Hugging Face Qwen3 target, batch 1, with the GPU-resident decoder of the paper's HF tables
(pipeg: no host sync inside a round, fused drafter, grouped target verification).

  python examples/generate.py --target Qwen/Qwen3-4B --dflash z-lab/Qwen3-4B-DFlash-b16 \
      --dspruce <DSpruce release folder or final.pt> --prompt "How many positive divisors does 360 have?"

--dflash: the base DFlash drafter (its model class and config; the trained backbone comes from the DSpruce checkpoint).
Tree drafting by default (beam 8, 256 nodes); --chain: DSpruce (chain).  The output is exactly the target's own greedy
decoding at T = 0 and a sample of the target's distribution at T > 0.  Prints the text, the mean acceptance length tau
and the decode speed.
"""
import argparse
import os
import sys
import time

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "eval", "hf"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--target", required=True)
    ap.add_argument("--dflash", required=True)
    ap.add_argument("--dspruce", required=True)
    ap.add_argument("--prompt", default="Explain how a compiler turns source code into machine code.")
    ap.add_argument("--max-new-tokens", type=int, default=1024)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--beam", type=int, default=8)
    ap.add_argument("--budget", type=int, default=256, help="drafted tree nodes")
    ap.add_argument("--chain", action="store_true")
    args = ap.parse_args()
    os.environ["DSPRUCE_DFLASH"] = args.dflash
    os.environ.setdefault("DSPRUCE_BEAM_IMPL", "3")
    from transformers import AutoModelForCausalLM, AutoTokenizer
    from run_mfd_benchmark import DSpruceDraft

    tok = AutoTokenizer.from_pretrained(args.target)
    target = AutoModelForCausalLM.from_pretrained(args.target, dtype=torch.bfloat16).to("cuda").eval()
    text = tok.apply_chat_template([{"role": "user", "content": args.prompt}], add_generation_prompt=True,
                                   enable_thinking=False, tokenize=False)
    ids = tok(text, add_special_tokens=False, return_tensors="pt")["input_ids"].to("cuda")
    draft = DSpruceDraft(args.dspruce, 32, f"pipeg{args.beam}", "cuda")
    draft.setup(target)
    beam, budget = (draft.chain_beam(), draft.K) if args.chain else (draft.beam, args.budget)
    for warm in (True, False):          # the first call compiles the kernels and captures the CUDA graphs
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = draft.generate(target, ids, 64 if warm else args.max_new_tokens, [tok.eos_token_id], args.temperature,
                             beam, budget)
        torch.cuda.synchronize()
        dt = time.perf_counter() - t0
    acc = out.acceptance_lengths
    print(tok.decode(out.output_ids[0, ids.shape[1]:], skip_special_tokens=True))
    print(f"\n[{'chain' if args.chain else f'tree beam {beam} x {budget} nodes'}] {out.num_output_tokens} tokens, "
          f"tau {sum(acc) / max(1, len(acc)):.2f}, {out.num_output_tokens / dt:.1f} tok/s (prefill included)")


if __name__ == "__main__":
    main()
