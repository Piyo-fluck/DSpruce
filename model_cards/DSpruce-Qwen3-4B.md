---
license: apache-2.0
base_model: z-lab/Qwen3-4B-DFlash-b16
base_model_relation: finetune
pipeline_tag: text-generation
datasets:
- mlabonne/open-perfectblend
language:
- en
tags:
- speculative-decoding
- draft-model
- dflash
- dspruce
- qwen3
---

# DSpruce-Qwen3-4B

A DSpruce draft model for **[Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B)** (non-thinking mode).

[Paper](<arXiv link>) | [Code](https://github.com/Piyo-fluck/DSpruce)

DSpruce attaches a small gated recurrent head to a parallel block drafter (DFlash) and corrects the logits of only the
top-*M* shortlist of each drafted position, leaving every other logit unchanged.  The off-shortlist maximum and
log-sum-exp are computed once in parallel, so each serial step costs O(*Mr*) regardless of the vocabulary size, while
the draft distribution stays exact over the full vocabulary.  One backbone pass is shared by every branch of a draft
tree, and only the head state (r = 256) branches, so the same checkpoint drafts both chains, **DSpruce (chain)**, and
trees, **DSpruce**.  Verification is lossless: the output follows the target's distribution exactly, and at T = 0 it
is the target's greedy output token for token.

This is a draft model.  It needs the target model and the DSpruce code; it does not generate text on its own.

## Model details

| | |
|---|---|
| Target model | [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) |
| Base drafter | [z-lab/Qwen3-4B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16) (5-layer DFlash backbone) |
| Draft horizon | K = 31 (block size 32) |
| Head | state size r = 256, shortlist M = 128; the LM head is the target's own |
| Parameters | backbone 537M (bf16), head 40.5M (fp32) |
| Target features | hidden states of target layers 1, 9, 17, 25, 33 |

Files:

| File | Contents |
|---|---|
| `model.safetensors`, `config.json`, `*.py` | The DFlash backbone after joint training (bf16, block size 32).  vLLM and SGLang load it as a DFlash drafter; the `.py` files are the base drafter's model code. |
| `dspruce/dspruce_head.safetensors` | The DSpruce head (fp32, as trained).  It sits in a subfolder so that vLLM and SGLang, which load every top-level `.safetensors` file of a draft model directory, load only the backbone. |
| `dspruce/dspruce_config.json` | Head hyper-parameters, target, base drafter, training step |
| `NOTICE_DFLASH.txt` | Where the base drafter's files come from |

## Usage

Install the code, then run the example (Hugging Face Transformers, batch 1, GPU-resident decoder):

```bash
git clone https://github.com/Piyo-fluck/DSpruce DSpruce && cd DSpruce && pip install -e .
hf download pyflck/DSpruce-Qwen3-4B --local-dir DSpruce-Qwen3-4B
python examples/generate.py --target Qwen/Qwen3-4B --dflash z-lab/Qwen3-4B-DFlash-b16 \
    --dspruce DSpruce-Qwen3-4B --prompt "How many positive divisors does 360 have?"
```

The example drafts a tree (beam 8, 256 nodes) by default; `--chain` gives DSpruce (chain), and `--budget` sets the
number of tree nodes.  For vLLM and SGLang, see the code repository's README; its scripts take this folder wherever
they take a training checkpoint.

## Results

All numbers are 8-benchmark means: GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench and Alpaca.  Each
cell is the speedup over autoregressive decoding (AR) with the mean acceptance length τ in parentheses.  Setup: batch
size 1, one NVIDIA H100, non-thinking mode, at most 2048 new tokens.  Every baseline uses its authors' released
checkpoint and code and was run on the same hardware.  The per-benchmark tables are in the paper.

**Hugging Face Transformers** (MFD's official benchmark; decode speed, prefill excluded).  Tree methods use their best
budget (number of drafted nodes).

| Method | Budget | T = 0 | T = 1 |
|---|---|---|---|
| DFlash | chain | 4.39× (5.88) | 3.56× (4.75) |
| Domino | chain | 4.83× (6.70) | 3.70× (5.12) |
| DDTree | 256 | 6.13× (8.37) | 5.24× (7.21) |
| DARTree | 64 | 6.21× (9.37) | 5.16× (7.72) |
| MFD | 256 | 7.13× (10.01) | 5.91× (8.34) |
| DSpruce (chain) | chain | 7.10× (7.38) | 5.35× (5.53) |
| **DSpruce** | 256 | **11.41× (12.03)** | **9.08× (9.54)** |

**vLLM 0.34** (CUDA graphs; DFlash's end-to-end definition, prefill included; AR 195 tok/s)

| Method | T = 0 | T = 1 |
|---|---|---|
| EAGLE-3 | 2.39× (4.30) | 2.05× (3.69) |
| DSpark (K = 7) | 3.99× (5.38) | 3.35× (4.53) |
| DFlash (K = 15) | 4.42× (5.83) | 3.61× (4.73) |
| DSpruce (chain) | 5.14× (7.37) | 3.85× (5.48) |
| **DSpruce (64 nodes)** | **6.56× (10.53)** | **5.10× (8.42)** |

**SGLang 0.5.22** (MFD's patch and protocol; decode speed, prefill excluded; bf16).  The number in parentheses after
each method is its block length for chains and its budget for trees.

| Method | T = 0 | T = 1 |
|---|---|---|
| DFlash (16) | 3.78× (5.81) | 3.10× (4.79) |
| DDTree (63) | 4.21× (7.63) | 3.58× (6.56) |
| MFD (63) | 5.08× (9.24) | 4.16× (7.66) |
| MFD-D (63) | 5.03× (9.25) | 4.09× (7.58) |
| DSpruce (chain) (32) | 4.45× (7.41) | 3.38× (5.63) |
| **DSpruce (63)** | **5.71× (10.54)** | **4.49× (8.37)** |

**SGLang closed-loop serving** (320 requests from the 8 benchmarks, T = 0; speedup over AR at the same concurrency
*c*, prefill of new requests included; each method at its best block length or budget, bf16 or FP8 draft)

| Method | c = 1 | c = 2 | c = 4 | c = 8 | c = 16 | c = 32 |
|---|---|---|---|---|---|---|
| DFlash | 3.77× | 3.65× | 3.57× | 3.22× | 2.96× | 2.70× |
| DDTree | 4.10× | 4.04× | 3.69× | 3.36× | 2.89× | 2.24× |
| MFD | 4.84× | 4.58× | 4.10× | 3.27× | 2.68× | 2.01× |
| MFD-D | 4.80× | 4.49× | 3.94× | 3.67× | 3.22× | 2.22× |
| DSpruce (chain) | 4.18× | 4.13× | 3.86× | 3.55× | 3.20× | **2.92×** |
| DSpruce | **5.45×** | **5.19×** | **4.61×** | **3.87×** | **3.23×** | 2.57× |

## Training

- Data: prompts from [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) (first user
  turn), with responses regenerated by Qwen3-4B in non-thinking mode (vLLM; temperature 0.7, top-p 0.8, top-k 20; at
  most 2048 new tokens): 1.42M dialogues.
- Joint training of the DFlash backbone (initialized from z-lab/Qwen3-4B-DFlash-b16) and the DSpruce head.
  - Loss: DFlash's position-decayed KL to the target (γ = 14), over the target's top-512 tokens plus one tail bin.
  - Schedule: 2 epochs (31,380 steps), AdamW, backbone LR 1e-4, head LR 6e-4, warm-up 4%, clipping 1.0, seed 0.
- Command: `bash scripts/train.sh 4b` in the code repository.

## Limitations

- The draft model only changes the speed.  The output is the target model's own, with the same quality and biases.
- The speedups are for batch 1 and small batches.  With many concurrent requests, a large tree costs more target
  compute than it saves.
- Trees need an engine that verifies them.  The code repository has integrations for Hugging Face Transformers,
  vLLM 0.34 and SGLang 0.5.22 (with MFD's patch).
- The speedup depends on the prompt: it is largest on math and code and smallest on open-ended chat (MT-Bench,
  Alpaca).

## License

Apache License 2.0.  The backbone is fine-tuned from
[z-lab/Qwen3-4B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-4B-DFlash-b16) (MIT License; see `NOTICE_DFLASH.txt`).
The target model [Qwen/Qwen3-4B](https://huggingface.co/Qwen/Qwen3-4B) is under the Apache License 2.0.

## Citation

```bibtex
@article{nagao2026dspruce,
  title   = {DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding},
  author  = {Nagao, Shiyu and Inokuchi, Akihiro},
  year    = {2026}
}
```
