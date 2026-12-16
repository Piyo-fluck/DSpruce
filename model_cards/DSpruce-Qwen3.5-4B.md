---
license: apache-2.0
base_model: z-lab/Qwen3.5-4B-DFlash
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
- qwen3.5
---

# DSpruce-Qwen3.5-4B

A DSpruce draft model for **[Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B)** (hybrid Gated DeltaNet
target, thinking mode, text only).

[Paper](<arXiv link>) | [Code](https://github.com/Piyo-fluck/DSpruce)

DSpruce attaches a small gated recurrent head to a parallel block drafter (DFlash) and corrects the logits of only the
top-*M* shortlist of each drafted position, leaving every other logit unchanged.  The off-shortlist maximum and
log-sum-exp are computed once in parallel, so each serial step costs O(*Mr*) regardless of the vocabulary size (248K
for Qwen3.5), while the draft distribution stays exact over the full vocabulary.  One backbone pass is shared by every
branch of a draft tree, and only the head state (r = 256) branches, so the same checkpoint drafts both chains,
**DSpruce (chain)**, and trees, **DSpruce**.  Verification is lossless: the output follows the target's distribution
exactly, and at T = 0 it is the target's greedy output token for token.

This is a draft model.  It needs the target model and the DSpruce code; it does not generate text on its own.

## Model details

| | |
|---|---|
| Target model | [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) |
| Base drafter | [z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash) (6-layer DFlash backbone) |
| Draft horizon | K = 31 (block size 32) |
| Head | state size r = 256, shortlist M = 128; the LM head is the target's own |
| Parameters | backbone 634M (bf16), head 65.1M (fp32) |
| Target features | hidden states of target layers 1, 5, 9, 13, 17, 21, 25, 29 |

Files:

| File | Contents |
|---|---|
| `model.safetensors`, `config.json` | The DFlash backbone after joint training (bf16, block size 32).  SGLang loads it as a DFlash drafter. |
| `dspruce/dspruce_head.safetensors` | The DSpruce head (fp32, as trained).  It sits in a subfolder so that vLLM and SGLang, which load every top-level `.safetensors` file of a draft model directory, load only the backbone. |
| `dspruce/dspruce_config.json` | Head hyper-parameters, target, base drafter, training step |
| `NOTICE_DFLASH.txt` | Where the base drafter's files come from |

## Usage

Install the code and download this folder:

```bash
git clone https://github.com/Piyo-fluck/DSpruce DSpruce && cd DSpruce && pip install -e .
hf download pyflck/DSpruce-Qwen3.5-4B --local-dir DSpruce-Qwen3.5-4B
```

- Hugging Face Transformers (batch 1): `bash scripts/eval_hf.sh q35` runs the paper's benchmark.  The GPU-resident
  decoder handles the Gated DeltaNet layers with MFD's tree kernels (the script sets `DISABLE_MMA_V3=1`, which they
  need on H100).
- SGLang: DSpruce replaces the tree construction in DForkTree's engine (`pip install integrations/sglang_dforktree`,
  then `bash scripts/eval_sglang.sh qwen35`).

The scripts take this folder wherever they take a training checkpoint; see the code repository's README.

## Results

Each cell is the speedup over autoregressive decoding (AR) with the mean acceptance length τ in parentheses.  Setup:
batch size 1, one NVIDIA H100.  Every baseline uses its authors' released checkpoint and code and was run on the same
hardware.  The per-benchmark tables are in the paper.

**Hugging Face Transformers** (MFD's official benchmark; decode speed, prefill excluded; thinking mode, at most 4096
new tokens; 8-benchmark mean over GSM8K, MATH-500, AIME25, HumanEval, MBPP, LiveCodeBench, MT-Bench and Alpaca).  Tree
methods use their best budget (number of drafted nodes).

| Method | Budget | T = 0 | T = 1 |
|---|---|---|---|
| DFlash | chain | 4.91× (6.17) | 3.23× (4.04) |
| DDTree | 256 | 6.50× (8.53) | 4.70× (6.25) |
| MFD | 256 | 7.65× (10.32) | 5.07× (6.93) |
| DSpruce (chain) | chain | 7.25× (7.62) | 4.24× (4.44) |
| **DSpruce** | 256 | **11.24× (12.26)** | **7.08× (7.70)** |

**SGLang** (DForkTree's engine; MFD's decode protocol, prefill excluded; T = 0).  The number in parentheses after each
method is its block length for chains and its budget for trees.

- Thinking: thinking mode, at most 4096 new tokens, the 8 benchmarks.
- DForkTree setting: the setting of DForkTree's Table 1 (no thinking, at most 2048 new tokens, the 7 benchmarks
  without AIME25).

| Method | Thinking | DForkTree setting |
|---|---|---|
| DFlash (16) | 3.36× (6.32) | 2.98× (5.63) |
| DFlash (24) | 3.34× (6.64) | 2.93× (5.86) |
| DForkTree (31) | 3.50× (8.65) | 3.14× (7.85) |
| DSpruce (chain) (16) | 3.63× (6.94) | 3.04× (5.84) |
| DSpruce (chain) (32) | 3.49× (7.56) | 2.90× (6.30) |
| DSpruce (31) | 4.53× (9.60) | 3.88× (8.36) |
| **DSpruce (63)** | **4.58× (10.73)** | **3.93× (9.25)** |

## Training

- Data: prompts from [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) (first user
  turn), with responses regenerated by Qwen3.5-4B in thinking mode (vLLM; temperature 0.7, top-p 0.8, top-k 20; at
  most 3072 new tokens): 1.42M dialogues.
- Joint training of the DFlash backbone (initialized from z-lab/Qwen3.5-4B-DFlash) and the DSpruce head.
  - Loss: DFlash's position-decayed KL to the target (γ = 14), over the target's top-512 tokens plus one tail bin.
  - Schedule: 2 epochs (109,692 steps), sequences up to 3072 tokens, AdamW, backbone LR 1e-4, head LR 6e-4, warm-up
    4%, clipping 1.0, seed 0.
- Command: `bash scripts/train.sh q35` in the code repository.

## Limitations

- The draft model only changes the speed.  The output is the target model's own, with the same quality and biases.
- Text only: the drafter was trained on text dialogues; image and video inputs of Qwen3.5-4B were not evaluated.
- The speedups are for batch 1.  With many concurrent requests, a large tree costs more target compute than it saves.
- Trees need an engine that verifies them, including the Gated DeltaNet state.  The code repository has integrations
  for Hugging Face Transformers (inside MFD's benchmark) and SGLang (DForkTree's engine).  There is no vLLM
  integration for Qwen3.5.
- The speedup depends on the prompt: it is largest on math and code and smallest on open-ended chat (MT-Bench,
  Alpaca).

## License

Apache License 2.0.  The backbone is fine-tuned from
[z-lab/Qwen3.5-4B-DFlash](https://huggingface.co/z-lab/Qwen3.5-4B-DFlash) (Apache License 2.0; see
`NOTICE_DFLASH.txt`).  The target model [Qwen/Qwen3.5-4B](https://huggingface.co/Qwen/Qwen3.5-4B) is under the Apache
License 2.0.

## Citation

```bibtex
@article{nagao2026dspruce,
  title   = {DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding},
  author  = {Nagao, Shiyu and Inokuchi, Akihiro},
  year    = {2026}
}
```
