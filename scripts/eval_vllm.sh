#!/bin/bash
# vLLM table (paper Table 3): vLLM 0.34 with CUDA graphs, batch 1, DFlash's definition (generated tokens / wall time
# per benchmark with the prefill, against the same engine's AR).  8 benchmarks (prompts from eval/dump_mfd_prompts.py),
# T = 0 / 1, at most 2048 tokens.  Rows: AR, DFlash (15), DSpark (7), EAGLE-3 (7), DSpruce (chain) (K 31),
# DSpruce (64 nodes, beam 8, tree kernel version 5).  One process per row; the rows are spread over the GPUs.
#   bash scripts/eval_vllm.sh 4b|8b
# The DSpruce rows need the exported backbone (<run>/draft_b32, scripts/train.sh step 4) and the head checkpoint.
# Speedup of a row = its tok/s / summary_ar's tok/s per (benchmark, T), in $OUT/vllm/<run>/summary_<row>.json.
set -euo pipefail
source "$(dirname "$0")/common.sh"
T=${1:?usage: eval_vllm.sh 4b|8b}
N=$(run_name $T); S=${T^^}; TG=$HF/$(target_repo $T)
V=DSPRUCE_${T^^}; CK=${!V:-$RUNS/$N/final.pt}; DRAFT=${DSPRUCE_DRAFT:-$RUNS/$N/draft_b32}
O=$OUT/vllm/$N; mkdir -p $O
[ -f $DATA/bench_mfd/gsm8k.json ] || python eval/dump_mfd_prompts.py $MFD $DATA/bench_mfd
# vLLM 0.34 loads the released EAGLE-3 drafter with its architecture name as vLLM registers it and the number of
# auxiliary hidden states it reads (5): a copy of config.json with those two fields, next to the released weights
E=$HF/deepseek-ai/eagle3_qwen3_${T}_ttt7; EV=$E.vllmcfg
if [ ! -f $EV/config.json ]; then
  mkdir -p $EV && ln -sf $E/model.safetensors $EV/model.safetensors
  python - "$E/config.json" "$EV/config.json" <<'PY'
import json, sys
c = json.load(open(sys.argv[1]))
c["architectures"] = ["Eagle3Qwen3ForCausalLM"]
c["num_aux_hidden_states"] = 5
json.dump(c, open(sys.argv[2], "w"), indent=2)
PY
fi
row() {  # gpu name args...
  local g=$1 n=$2; shift 2
  CUDA_VISIBLE_DEVICES=$g DSPRUCE_BEAM_IMPL=5 python eval/vllm/eval_vllm.py --name $n --target $TG --inproc \
    --temps 0,1 --prompts-dir $DATA/bench_mfd --save-outputs --out $O "$@" > $O/$n.log 2>&1
}
ROWS=(
  "ar"
  "dflash --method dflash --draft $HF/z-lab/Qwen3-$S-DFlash-b16 --k 15"
  "dspark --method dspark --draft $HF/deepseek-ai/dspark_qwen3_${T}_block7 --k 7"
  "eagle3 --method eagle3 --draft $EV --k 7"
  "dspruce_chain --method dflash --draft $DRAFT --k 31 --chain-head $CK"
  "dspruce --method dflash --draft $DRAFT --k 64 --tree-head $CK --tree-beam 8 --tree-kdraft 31"
)
i=0
for r in "${ROWS[@]}"; do
  g=$((i % GPUS)); i=$((i + 1))
  # shellcheck disable=SC2086
  ( row $g $r ) &
  [ $((i % GPUS)) = 0 ] && wait
done
wait
