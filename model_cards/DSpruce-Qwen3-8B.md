---
license: apache-2.0
base_model: z-lab/Qwen3-8B-DFlash-b16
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

# DSpruce-Qwen3-8B

A DSpruce draft model for **[Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B)** (non-thinking mode).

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
| Target model | [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) |
| Base drafter | [z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) (5-layer DFlash backbone) |
| Draft horizon | K = 31 (block size 32) |
| Head | state size r = 256, shortlist M = 128; the LM head is the target's own |
| Parameters | backbone 1049M (bf16), head 41.3M (fp32) |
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
hf download pyflck/DSpruce-Qwen3-8B --local-dir DSpruce-Qwen3-8B
python examples/generate.py --target Qwen/Qwen3-8B --dflash z-lab/Qwen3-8B-DFlash-b16 \
    --dspruce DSpruce-Qwen3-8B --prompt "How many positive divisors does 360 have?"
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
| DFlash | chain | 4.34× (5.83) | 3.44× (4.61) |
| Domino | chain | 4.88× (6.78) | 3.58× (4.98) |
| DDTree | 256 | 6.08× (8.31) | 5.14× (7.10) |
| DARTree | 64 | 6.35× (9.56) | 4.90× (7.32) |
| MFD | 256 | 7.20× (10.07) | 5.87× (8.27) |
| DSpruce (chain) | chain | 7.27× (7.52) | 5.34× (5.50) |
| **DSpruce** | 128 | **11.41× (11.74)** | **8.70× (8.91)** |

**vLLM 0.34** (CUDA graphs; DFlash's end-to-end definition, prefill included; AR 120 tok/s)

| Method | T = 0 | T = 1 |
|---|---|---|
| EAGLE-3 | 2.52× (4.47) | 2.11× (3.74) |
| DSpark (K = 7) | 4.14× (5.46) | 3.36× (4.41) |
| DFlash (K = 15) | 4.46× (5.81) | 3.54× (4.58) |
| DSpruce (chain) | 5.53× (7.60) | 3.97× (5.41) |
| **DSpruce (64 nodes)** | **7.15× (10.78)** | **5.46× (8.35)** |

**SGLang 0.5.22** (MFD's patch and protocol; decode speed, prefill excluded; bf16).  The number in parentheses after
each method is its block length for chains and its budget for trees.

| Method | T = 0 | T = 1 |
|---|---|---|
| DFlash (16) | 4.10× (5.75) | 3.29× (4.62) |
| DDTree (63) | 4.80× (7.59) | 4.04× (6.43) |
| MFD (63) | 5.91× (9.23) | 4.68× (7.38) |
| MFD-D (63) | 5.86× (9.17) | 4.72× (7.45) |
| DSpruce (chain) (32) | 5.07× (7.49) | 3.72× (5.51) |
| **DSpruce (63)** | **6.53× (10.53)** | **5.13× (8.36)** |

**SGLang closed-loop serving** (320 requests from the 8 benchmarks, T = 0; speedup over AR at the same concurrency
*c*, prefill of new requests included; each method at its best block length or budget, bf16 or FP8 draft)

| Method | c = 1 | c = 2 | c = 4 | c = 8 | c = 16 | c = 32 |
|---|---|---|---|---|---|---|
| DFlash | 4.05× | 4.03× | 3.88× | 3.59× | 3.50× | 3.00× |
| DDTree | 4.79× | 4.52× | 4.29× | 3.74× | 3.50× | 2.73× |
| MFD | 5.74× | 5.42× | 4.79× | 3.88× | 3.29× | 2.23× |
| MFD-D | 5.77× | 5.39× | 4.74× | 4.28× | **4.02×** | 2.44× |
| DSpruce (chain) | 4.86× | 4.67× | 4.38× | 4.00× | 3.80× | **3.06×** |
| DSpruce | **6.36×** | **6.05×** | **5.27×** | **4.70×** | 3.89× | 2.77× |

## Training

- Data: prompts from [Open-PerfectBlend](https://huggingface.co/datasets/mlabonne/open-perfectblend) (first user
  turn), with responses regenerated by Qwen3-8B in non-thinking mode (vLLM; temperature 0.7, top-p 0.8, top-k 20; at
  most 2048 new tokens): 1.42M dialogues.
- Joint training of the DFlash backbone (initialized from z-lab/Qwen3-8B-DFlash-b16) and the DSpruce head.
  - Loss: DFlash's position-decayed KL to the target (γ = 14), over the target's top-512 tokens plus one tail bin.
  - Schedule: 2 epochs (31,898 steps), AdamW, backbone LR 1e-4, head LR 6e-4, warm-up 4%, clipping 1.0, seed 0.
- Command: `bash scripts/train.sh 8b` in the code repository.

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
[z-lab/Qwen3-8B-DFlash-b16](https://huggingface.co/z-lab/Qwen3-8B-DFlash-b16) (MIT License; see `NOTICE_DFLASH.txt`).
The target model [Qwen/Qwen3-8B](https://huggingface.co/Qwen/Qwen3-8B) is under the Apache License 2.0.

## Citation

```bibtex
@article{nagao2026dspruce,
  title   = {DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding},
  author  = {Nagao, Shiyu and Inokuchi, Akihiro},
  year    = {2026}
}
```
