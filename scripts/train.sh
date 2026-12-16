#!/bin/bash
# Train a DSpruce drafter as in the paper (Sec. 5.1, Table 10): regenerate Open-PerfectBlend with the target, build the
# token cache, then train the DFlash backbone and the serial head jointly (K = 31, r = 256, M = 128, gamma = 14,
# 2 epochs, backbone LR 1e-4, head LR 6e-4), and export the backbone for the engines.
#   bash scripts/train.sh 4b|8b|q35
# Needs: $HF/Qwen/<target>, $HF/z-lab/<DFlash drafter>, $HF/mlabonne/open-perfectblend; vLLM for the regeneration.
# Every step resumes: regeneration skips the rows already written, training continues from <run>/latest.pt.
set -euo pipefail
source "$(dirname "$0")/common.sh"
T=${1:?usage: train.sh 4b|8b|q35}
M=$HF/$(target_repo $T); D=$HF/$(dflash_repo $T); N=$(run_name $T)
REGEN=$DATA/regen/$N; RUN=$RUNS/$N
if [ $T = q35 ]; then
  GEN=(--thinking --max-new 3072); MAXLEN=3072          # thinking-mode responses, as MFD's Qwen3.5-4B data
else
  GEN=(); MAXLEN=4096                                    # non-thinking responses, at most 2048 new tokens
fi

# 1. regeneration (vLLM, one shard per GPU; temperature 0.7, top-p 0.8, top-k 20)
for g in $(seq 0 $((GPUS - 1))); do
  CUDA_VISIBLE_DEVICES=$g python training/regen.py --model $M --data $HF/mlabonne/open-perfectblend/data \
    --out $REGEN --shard $g --num-shards $GPUS "${GEN[@]}" > $REGEN.regen$g.log 2>&1 &
done
wait

# 2. token cache (CPU)
[ -f $REGEN/tok_cache_$MAXLEN.pt ] || python training/build_cache.py --data $REGEN --target $M --max-len $MAXLEN

# 3. joint training (--block-chunk splits the backward over blocks to fit memory; it does not change the gradient)
torchrun --standalone --nproc_per_node $GPUS training/train.py --target $M --dflash $D --data $REGEN --out $RUN \
  --max-len $MAXLEN --block-size 32 --gamma 14 --train-body --body-lr 1e-4 --lr 6e-4 --epochs 2 \
  --max-blocks 256 --token-budget 16384 --eval-every 1000 --save-every 1000 --block-chunk ${BLOCK_CHUNK:-32}

# 4. the trained backbone as DFlash draft directories for vLLM / SGLang (block 32 = K 31; block 16 for SGLang's
#    small-budget trees), and a Hugging Face release folder (tools/export_hf_release.py)
python training/export_body.py --ckpt $RUN/final.pt --src $D --out $RUN/draft_b32 --block-size 32
python training/export_body.py --ckpt $RUN/final.pt --src $D --out $RUN/draft_b16 --block-size 16
REL=DSpruce-$(basename $(target_repo $T))
BASE_LICENSE="MIT License"; [ $T = q35 ] && BASE_LICENSE="Apache License 2.0"     # z-lab's DFlash drafters' licenses
python tools/export_hf_release.py --ckpt $RUN/final.pt --draft $RUN/draft_b32 --target $(target_repo $T) \
  --base $(dflash_repo $T) --base-license "$BASE_LICENSE" --card model_cards/$REL.md --out $RUNS/release/$REL
