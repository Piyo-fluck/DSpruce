#!/bin/bash
# Ablations on Qwen3-4B (paper Table 6(a), Figure 3, Tables 12-13), in MFD's HF benchmark with the Qwen3 HF protocol of
# eval_hf.sh (no thinking, 2048 new tokens, tree kernel version 3).  The rows of one group share one AR baseline.
#   bash scripts/ablation.sh components    Table 6(a): body-only chain and marginal trees (head off), the trained body in
#                                          MFD's DDTree code; with K15_JOINT / K15_HEAD (K = 15 drafters, block 16) also
#                                          their chain and 128-node tree.  Full prompt sets, T = 0 / 1.
#   bash scripts/ablation.sh shape         Figure 3(b) / Table 13 (left): beam 4 / 8 / 16 x budget 16 / 64 / 128 / 256
#   bash scripts/ablation.sh shortlist     Table 13 (right): shortlist size M = 128 / 64 / 32 / 16 at inference, with
#                                          and without the off-shortlist candidate (notail), 256 nodes; plus (T = 0)
#                                          the HF decoder stages: host loop, pipe8, pipef8 (pipeg8 = the M = 128 row)
#   bash scripts/ablation.sh vocab         Table 12 (left) / Figure 3(c): serial-step time vs vocabulary size
#   bash scripts/ablation.sh vllm_builder  Table 12 (right): the vLLM tree kernel versions 1 / 3 / 4 / 5 (64 prompts, T = 0)
# shape / shortlist use the first 64 prompts of each benchmark's seed-0 selection (MT-Bench 32, AIME25 all 30).
set -euo pipefail
source "$(dirname "$0")/common.sh"
WHAT=${1:?usage: ablation.sh components|shape|shortlist|vocab|vllm_builder}
TG=$HF/Qwen/Qwen3-4B; D=$HF/z-lab/Qwen3-4B-DFlash-b16; CK=${DSPRUCE_4B:-$RUNS/qwen3-4b/final.pt}
H=$MFD/inference/hf; O=$OUT/ablation/$WHAT; mkdir -p $O
export DSPRUCE_DFLASH=$D DSPRUCE_BEAM_IMPL=3 DSPRUCE_WARPS=8 PYTORCH_ALLOC_CONF=expandable_segments:True
V8="dspruce@$CK@32@pipeg8"
declare -A FULL=([gsm8k]=128 [math500]=128 [aime25]=30 [humaneval]=164 [mbpp]=128 [livecodebench]=128 [mt-bench]=80
                 [alpaca]=128)
declare -A SUB=([gsm8k]=64 [math500]=64 [aime25]=30 [humaneval]=64 [mbpp]=64 [livecodebench]=64 [mt-bench]=32
                [alpaca]=64)

hf() {  # name temps counts(FULL|SUB) drafts...
  local n=$1 temps=$2 cnt=$3; shift 3
  local -n NP=$cnt
  for d in gsm8k math500 aime25 humaneval mbpp livecodebench mt-bench alpaca; do
    for t in ${temps//,/ }; do
      for g in $(seq 0 $((GPUS - 1))); do
        (cd $H && CUDA_VISIBLE_DEVICES=$g python $ROOT/eval/hf/run_mfd_benchmark.py --mfd-hf $H -- \
           --model-name-or-path $TG --dataset $d --max-samples ${NP[$d]} --shard $g/$GPUS --temperature $t \
           --max-new-tokens 2048 --tree-impl fast --draft-attn triton "$@" \
           --save-path $O/$n.$d.t$t.s${g}of$GPUS.pt) > $O/$n.$d.t$t.s$g.log 2>&1 &
      done
      wait
    done
  done
}

case $WHAT in
  components)
    DR=(--draft "official=$D:linear" --draft "dspruce=$V8:linear,tb128,tb256"
        --draft "nohead=$V8@nohead:linear,tb64,tb128" --draft "body=dspruce_body@$CK@32:tb64,tb128")
    [ -n "${K15_JOINT:-}" ] && DR+=(--draft "k15j=dspruce@$K15_JOINT@16@pipeg8:linear,tb128")
    [ -n "${K15_HEAD:-}" ] && DR+=(--draft "k15h=dspruce@$K15_HEAD@16@pipeg8:linear,tb128")
    hf components 0,1 FULL "${DR[@]}";;
  shape)
    hf shape 0,1 SUB --draft "official=$D:linear" \
      --draft "b4=dspruce@$CK@32@pipeg4:tb16,tb64,tb128,tb256" --draft "b8=$V8:tb16,tb64,tb128,tb256" \
      --draft "b16=dspruce@$CK@32@pipeg16:tb16,tb64,tb128,tb256";;
  shortlist)
    DR=(--draft "official=$D:linear")
    for m in 128 64 32 16; do
      DR+=(--draft "m$m=$V8@m$m:tb256" --draft "m${m}nt=$V8@m$m,notail:tb256")
    done
    hf shortlist 1 SUB "${DR[@]}"
    hf shortlist 0 SUB "${DR[@]}" --draft "host8=dspruce@$CK@32@8:tb256" \
      --draft "pipe8=dspruce@$CK@32@pipe8:tb256" --draft "pipef8=dspruce@$CK@32@pipef8:tb256";;
  vocab)
    DSPRUCE_BEAM_IMPL=3 python eval/ablation/vocab_scaling.py --out $O/hf.json
    DSPRUCE_BEAM_IMPL=5 python eval/ablation/vocab_scaling.py --out $O/engine.json;;
  vllm_builder)
    [ -f $DATA/bench_mfd/gsm8k.json ] || python eval/dump_mfd_prompts.py $MFD $DATA/bench_mfd
    DRAFT=${DSPRUCE_DRAFT:-$RUNS/qwen3-4b/draft_b32}
    python eval/vllm/eval_vllm.py --name ar --target $TG --inproc --temps 0 --limit 64 \
      --prompts-dir $DATA/bench_mfd --out $O
    for v in 1 3 4 5; do
      DSPRUCE_BEAM_IMPL=$v DSPRUCE_TREE_F32=1 python eval/vllm/eval_vllm.py --name dspruce_v$v --target $TG \
        --inproc --temps 0 --limit 64 --prompts-dir $DATA/bench_mfd --out $O --method dflash --draft $DRAFT --k 64 \
        --tree-head $CK --tree-beam 8 --tree-kdraft 31
    done;;
esac
