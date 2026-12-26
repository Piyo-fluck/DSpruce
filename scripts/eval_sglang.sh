#!/bin/bash
# SGLang tables (paper Tables 4, 5 and 8-10): SGLang v0.5.22 with MFD's patch (MFD's inference/sglang/install.sh) and DSpruce's
# integration (python integrations/sglang/apply_dspruce.py <sglang source>; for Qwen3.5 also
# pip install integrations/sglang_dforktree and DForkTree), MFD's launcher and client, --attention-backend flashinfer.
#   bash scripts/eval_sglang.sh qwen3      Qwen3-4B / 8B: batch 1 (bf16, T = 0 / 1) and the closed-loop sweep
#                                          (320 requests, concurrency 1-32, FP8 drafters)
#   bash scripts/eval_sglang.sh qwen35     Qwen3.5-4B, batch 1, T = 0 (thinking / DForkTree's setting)
# Run it in the SGLang environment after `source $MFD/inference/sglang/env.sh`.  Every row is divided by the AR of the
# same run; a rerun skips the finished files.
# DSpruce drafters: DSPRUCE_4B / DSPRUCE_8B / DSPRUCE_Q35 = a release folder or a training output directory (final.pt +
# draft_b32/ + draft_b16/; default $RUNS/<run>).
set -euo pipefail
source "$(dirname "$0")/common.sh"
WHICH=${1:?usage: eval_sglang.sh qwen3|qwen35}
[ -f $DATA/bench_mfd/gsm8k.json ] || python eval/dump_mfd_prompts.py $MFD $DATA/bench_mfd
# the DSpruce tree kernel of the paper's SGLang tables (version 11; also the defaults)
export DSPRUCE_BEAM_IMPL=11 DSPRUCE_TE=0 DSPRUCE_TN=0 DSPRUCE_SH=1 DSPRUCE_WARPS=auto
GPU_LIST=$(seq -s, 0 $((GPUS - 1)))
P=""
if [ $WHICH = qwen3 ]; then
  for t in 4b 8b; do
    P+="$t/ar=b1.sweep,"
    P+="$t/chain16=b1.sweep,$t/chain16+fp8=sweep,$t/chain8=sweep,$t/chain8+fp8=sweep,"
    for b in 31 63; do P+="$t/ddtree$b=b1,$t/mfd$b=b1,$t/dspruce$b=b1,"; done
    for b in 7 15 31 63; do P+="$t/ddtree$b=sweep,$t/ddtree$b+fp8=sweep,$t/mfd$b+fp8=sweep,$t/dspruce$b+fp8=sweep,"; done
    P+="$t/mfdd=b1,$t/mfdd+fp8=sweep,"
    P+="$t/dspruce_chain32=b1,$t/dspruce_chain32+fp8=sweep,$t/dspruce_chain16+fp8=sweep,$t/dspruce_chain8+fp8=sweep,"
  done
  TEMPS=0,1
else
  for t in q35 q35p; do
    for c in ar chain16 chain24 dforktree dspruce_chain16 dspruce_chain32 dspruce31 dspruce63; do P+="$t/$c=b1,"; done
  done
  TEMPS=0
fi
python eval/sglang/sglang_table.py --plan "${P%,}" --gpus $GPU_LIST --temps $TEMPS --beam-impl 11 \
  --mfd-sglang $MFD/inference/sglang --dforktree $DFORKTREE --models $HF --prompts-dir $DATA/bench_mfd \
  --dspruce-4b ${DSPRUCE_4B:-$RUNS/qwen3-4b} --dspruce-8b ${DSPRUCE_8B:-$RUNS/qwen3-8b} \
  --dspruce-q35 ${DSPRUCE_Q35:-$RUNS/qwen3.5-4b} --out $OUT/sglang
