#!/bin/bash
# HF tables (paper Tables 1, 2 and 6): every method inside MFD's official HF benchmark (benchmark.py unchanged; DSpruce
# and DARTree enter through eval/hf/run_mfd_benchmark.py), the target and all drafters in one process, per prompt the
# AR baseline and every (drafter, method) back to back.  8 benchmarks, official counts, T = 0 / 1; Qwen3: non-thinking,
# 2048 new tokens; Qwen3.5-4B: thinking, 4096 new tokens.  Each (benchmark, T) runs as $GPUS prompt shards in parallel.
#   bash scripts/eval_hf.sh 4b|8b|q35 [benchmark ...]
# DSpruce: DSPRUCE_<T> = a DSpruce release folder or training checkpoint (default $RUNS/<run>/final.pt).
# Summaries: python $MFD/inference/hf/summarize.py $OUT/hf/<run>/<bench>.t<T>.s*.pt (speedup and tau per method);
# eval/hf/mfd_gate.py checks the official baselines' tau on GSM8K T=0 against MFD's tables (+-3%).
set -euo pipefail
source "$(dirname "$0")/common.sh"
T=${1:?usage: eval_hf.sh 4b|8b|q35 [benchmark ...]}; shift
BENCHES=(${@:-gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench alpaca})
declare -A NP=([gsm8k]=128 [math500]=128 [aime25]=30 [humaneval]=164 [mbpp]=128 [livecodebench]=128 [mt-bench]=80
               [alpaca]=128)
N=$(run_name $T); TG=$HF/$(target_repo $T); D=$HF/$(dflash_repo $T)
V=DSPRUCE_${T^^}; CK=${!V:-$RUNS/$N/final.pt}
O=$OUT/hf/$N; mkdir -p $O
H=$MFD/inference/hf
export DSPRUCE_DFLASH=$D DSPRUCE_BEAM_IMPL=${DSPRUCE_BEAM_IMPL:-3} DSPRUCE_WARPS=${DSPRUCE_WARPS:-8}
export PYTORCH_ALLOC_CONF=expandable_segments:True
if [ $T = q35 ]; then
  export DISABLE_MMA_V3=1                     # MFD's Gated-DeltaNet tree kernels on H100
  GEN=(--thinking --max-new-tokens 4096)
  DR=(--draft "official=$D:linear,tb256" --draft "mfd=$HF/hhhhhhy5/MFD-Qwen3.5-4B:tb256"
      --draft "mfd100k=$HF/hhhhhhy5/MFD-Qwen3.5-4B-100K:tb256"
      --draft "dspruce=dspruce@$CK@32@pipeg8:linear,tb64,tb128,tb256")
else
  S=${T^^}
  GEN=(--max-new-tokens 2048)
  DR=(--draft "official=$D:linear,tb16,tb64,tb128,tb256"
      --draft "mfd=$HF/hhhhhhy5/MFD-Qwen3-$S:tb16,tb64,tb128,tb256"
      --draft "mfd100k=$HF/hhhhhhy5/MFD-Qwen3-$S-100K:tb16,tb64,tb128,tb256"
      --draft "dspruce=dspruce@$CK@32@pipeg8:linear,tb16,tb64,tb128,tb256")
  [ -d "$DARTREE" ] && export DARTREE_DIR=$DARTREE && \
    DR+=(--draft "dartree=dartree@$HF/Huang2020/Qwen3-$S-Domino-b16:linear,tb64")
fi
for d in "${BENCHES[@]}"; do
  for t in 0 1; do
    for g in $(seq 0 $((GPUS - 1))); do
      (cd $H && CUDA_VISIBLE_DEVICES=$g python $ROOT/eval/hf/run_mfd_benchmark.py --mfd-hf $H -- \
         --model-name-or-path $TG --dataset $d --max-samples ${NP[$d]} --shard $g/$GPUS --temperature $t "${GEN[@]}" \
         --tree-impl fast --draft-attn triton "${DR[@]}" --save-path $O/$d.t$t.s${g}of$GPUS.pt) \
        > $O/$d.t$t.s$g.log 2>&1 &
    done
    wait
    (cd $H && python summarize.py $O/$d.t$t.s*of$GPUS.pt | tail -n 30)
  done
done
