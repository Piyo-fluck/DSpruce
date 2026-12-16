"""Reproduction gate: tau of the official baselines in a main-table GSM8K T=0 run against MFD's tables.

  python eval/hf/mfd_gate.py 4b|8b|q35 <shard.pt> ...    -> prints one line per row and PASS / FAIL (exit 0 / 1)

tau = accepted tokens per round with the bonus token (MFD summarize.py: sum of acceptance_lengths / rounds), pooled over
the shards.  References: MFD Table 6 (Qwen3-4B, B=256) and Table 7 (Qwen3-8B, B=128), GSM8K, T=0; DARTree verifies 64
nodes in both.  Pass: every row within +-3%."""
import sys

import torch

REF = {
    "4b": {"official|linear": 6.34, "official|tb256": 9.01, "mfd|tb256": 12.83, "mfd100k|tb256": 10.49,
           "dartree|tb64": 12.58},
    "8b": {"official|linear": 6.38, "official|tb128": 8.69, "mfd|tb128": 12.47, "mfd100k|tb128": 10.17,
           "dartree|tb64": 12.51},
    # MFD Table 8 (Qwen3.5-4B, thinking, B=256), GSM8K T=0: DFlash chain, DDTree (released), MFD K=8 FT 3 ep on the
    # 1.42M data (full-data block) and on 100K (upper block, = Table 1 / Table 10's MFD row)
    "q35": {"official|linear": 5.82, "official|tb256": 8.25, "mfd|tb256": 10.85, "mfd100k|tb256": 9.68},
}


def main():
    target, paths = sys.argv[1], sys.argv[2:]
    acc, rounds = {}, {}
    for p in paths:
        for resp in torch.load(p, map_location="cpu", weights_only=False)["responses"]:
            for k, o in resp.items():
                acc[k] = acc.get(k, 0) + sum(o.acceptance_lengths)
                rounds[k] = rounds.get(k, 0) + len(o.acceptance_lengths)
    ok = True
    for k, ref in REF[target].items():
        if not rounds.get(k):
            print(f"{k:16s} missing  ref {ref:.2f}  FAIL")
            ok = False
            continue
        tau = acc[k] / rounds[k]
        d = tau / ref - 1
        good = abs(d) <= 0.03
        ok &= good
        print(f"{k:16s} tau {tau:6.3f}  ref {ref:5.2f}  {100 * d:+5.1f}%  {'ok' if good else 'FAIL'}")
    print("PASS" if ok else "FAIL")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
