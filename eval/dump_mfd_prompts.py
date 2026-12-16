"""Write the HF tables' prompts as JSON for the engine benchmarks (vLLM eval/vllm/eval_vllm.py --loader mfd; SGLang
eval/sglang/bench_client.py --prompts-file): MFD's load_and_process_dataset (the DFlash loader that MFD and DARTree
copy), seed-0 shuffle when the set is larger than the official count (DARTree run_dartree.py SAMPLE_COUNTS = the HF
tables'), as benchmark.py / bench_client.py select them.

  python eval/dump_mfd_prompts.py <MFD repo> data/bench_mfd          (an environment with `datasets`)
Writes <out>/<bench>.json = {"bench", "count", "turns": [[turn 1, turn 2, ...] per prompt], "first": [turn 1 ...]}.
"""
import importlib.util
import json
import os
import sys

COUNTS = {"gsm8k": 128, "math500": 128, "aime25": 30, "humaneval": 164, "mbpp": 128, "livecodebench": 128,
          "mt-bench": 80, "alpaca": 128}


def main():
    mfd, out = sys.argv[1], sys.argv[2]
    os.makedirs(out, exist_ok=True)
    spec = importlib.util.spec_from_file_location("mfd_hf_utils", os.path.join(mfd, "inference/hf/model/utils.py"))
    u = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(u)
    for name, n in COUNTS.items():
        ds = u.load_and_process_dataset(name)
        if len(ds) > n:
            ds = ds.shuffle(seed=0).select(range(n))
        turns = [list(t) for t in ds["turns"]]
        rec = {"bench": name, "count": len(turns), "turns": turns, "first": [t[0] for t in turns]}
        with open(os.path.join(out, f"{name}.json"), "w") as f:
            json.dump(rec, f, ensure_ascii=False)
        print(f"{name:14s} {len(turns):4d} prompts, {sum(len(t) for t in turns)} turns")


if __name__ == "__main__":
    main()
