"""Benchmark prompts for the frozen-target evaluation (the six used by DFlash / Domino / DNeo / MFD / CPA).

  gsm8k     openai/gsm8k (main, test)              question
  math500   HuggingFaceH4/MATH-500 (test)          problem
  humaneval openai/openai_humaneval (test)         prompt (function signature + docstring)
  mbpp      google-research-datasets/mbpp (sanitized, test)   prompt + one test
  mtbench   HuggingFaceH4/mt_bench_prompts         first turn of the 80 questions
  alpaca    tatsu-lab/alpaca_eval (alpaca_eval)    instruction
Each benchmark is subsampled to `n` prompts with a fixed seed (HumanEval and MT-Bench are used in full when n is
larger).  Prompts are single user turns, rendered with the target's chat template in non-thinking mode.
download_bench.py fetches the files into <root>/<name>/.
"""
from __future__ import annotations

import glob
import json
import os
import random

REPOS = {
    "gsm8k": ("openai/gsm8k", "dataset"),
    "math500": ("HuggingFaceH4/MATH-500", "dataset"),
    "humaneval": ("openai/openai_humaneval", "dataset"),
    "mbpp": ("google-research-datasets/mbpp", "dataset"),
    "mtbench": ("HuggingFaceH4/mt_bench_prompts", "dataset"),
    "alpaca": ("tatsu-lab/alpaca_eval", "dataset"),
}
ALL = list(REPOS)


def _rows(root, name, patterns):
    files = []
    for p in patterns:                     # patterns are fallbacks: use the first one that matches
        files = sorted(set(glob.glob(os.path.join(root, name, p), recursive=True)))
        if files:
            break
    assert files, f"{name}: no files matching {patterns} under {os.path.join(root, name)}"
    out = []
    for f in files:
        if f.endswith(".parquet"):
            if os.path.exists(f + ".jsonl"):      # sidecar from `benchmarks.py --sidecars` (for environments without pyarrow)
                out += [json.loads(l) for l in open(f + ".jsonl") if l.strip()]
                continue
            import pyarrow.parquet as pq
            out += pq.read_table(f).to_pylist()
        elif f.endswith(".jsonl"):
            out += [json.loads(l) for l in open(f) if l.strip()]
        elif f.endswith(".json"):
            d = json.load(open(f))
            out += d if isinstance(d, list) else list(d.values())
    return out


def load(name, root, n=128, seed=0):
    if name == "gsm8k":
        rows = _rows(root, name, ["main/test-*.parquet", "**/main/test*.parquet"])
        prompts = [r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."
                   for r in rows]
    elif name == "math500":
        rows = _rows(root, name, ["test.jsonl", "**/test*.jsonl", "**/test*.parquet"])
        prompts = [r["problem"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."
                   for r in rows]
    elif name == "humaneval":
        rows = _rows(root, name, ["openai_humaneval/test-*.parquet", "**/test*.parquet"])
        prompts = ["Complete the following Python function. Return the full function in a Python code block.\n\n"
                   f"```python\n{r['prompt']}```" for r in rows]
    elif name == "mbpp":
        rows = _rows(root, name, ["sanitized/test-*.parquet", "**/sanitized/test*.parquet"])
        prompts = [f"{r['prompt']}\nYour code should pass this test:\n{r['test_list'][0]}\n"
                   "Write the Python function in a code block." for r in rows]
    elif name == "mtbench":
        rows = _rows(root, name, ["raw/question.jsonl", "**/*.jsonl", "**/*.parquet"])
        prompts = []
        for r in rows:
            turns = r.get("prompt") or r.get("turns")
            prompts.append(turns[0] if isinstance(turns, list) else turns)
    elif name == "alpaca":
        rows = _rows(root, name, ["alpaca_eval.json", "**/alpaca_eval.json"])
        prompts = [r["instruction"] for r in rows]
    else:
        raise ValueError(name)
    idx = list(range(len(prompts)))
    if n and len(idx) > n:
        random.Random(seed).shuffle(idx)
        idx = sorted(idx[:n])
    shard = os.environ.get("BENCH_SHARD")      # "j/S": this process takes every S-th prompt from j (one GPU per shard)
    if shard:
        j, s = map(int, shard.split("/"))
        idx = idx[j::s]
    return [{"bench": name, "i": i, "messages": [{"role": "user", "content": prompts[i]}]} for i in idx]


def write_sidecars(root):
    """Write <file>.parquet.jsonl next to every benchmark parquet (run once with an env that has pyarrow)."""
    import pyarrow.parquet as pq
    for f in sorted(glob.glob(os.path.join(root, "**", "*.parquet"), recursive=True)):
        rows = pq.read_table(f).to_pylist()
        with open(f + ".jsonl.tmp", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(f + ".jsonl.tmp", f + ".jsonl")
        print(f, len(rows))


if __name__ == "__main__":
    import sys
    if len(sys.argv) == 3 and sys.argv[1] == "--sidecars":
        write_sidecars(sys.argv[2])
