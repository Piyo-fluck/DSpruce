"""Summarize MFD benchmark.py save files (several shards are pooled): per method, mean acceptance length (tau), mean
TPOT, the AR/TPOT ratio, mean output length, and whether every output matches the AR baseline token for token.

  python eval/hf/mfd_summ.py <save.pt> [<save.pt> ...]
"""
import os
import sys

import torch

resp = []
for f in sys.argv[1:]:
    resp += torch.load(f, map_location="cpu", weights_only=False)["responses"]
methods = [k for k in resp[0] if k != "baseline"]
base_tpot = sum(r["baseline"].time_per_output_token for r in resp) / len(resp)
out_len = sum(r["baseline"].num_output_tokens for r in resp) / len(resp)
names = os.path.basename(sys.argv[1]) + (f" (+{len(sys.argv) - 2} files)" if len(sys.argv) > 2 else "")
print(f"--- {names}  prompts={len(resp)}  mean output={out_len:.0f} tok  AR tpot={base_tpot * 1e3:.2f} ms")
for m in methods:
    acc = [a for r in resp for a in r[m].acceptance_lengths]
    tpot = sum(r[m].time_per_output_token for r in resp) / len(resp)
    same = all(torch.equal(r[m].output_ids.cpu(), r["baseline"].output_ids.cpu()) for r in resp)
    print(f"  {m:16s} tau={sum(acc) / len(acc):6.2f}  tpot={tpot * 1e3:6.2f} ms  AR/tpot={base_tpot / tpot:5.2f}x"
          f"  same_as_AR={same}")
