# DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding

Shiyu Nagao, Akihiro Inokuchi (School of Engineering, Kwansei Gakuin University)

[Paper](#citation) | [Models](#models)

DSpruce attaches a small gated recurrent head to a parallel block drafter (DFlash) and corrects the logits of only the
top-*M* shortlist of each drafted position, leaving every other logit unchanged.  Because the off-shortlist logits do
not change, their maximum and log-sum-exp are computed once in parallel, so each serial step costs O(*Mr*) independent
of the vocabulary size while the draft distribution stays exact over the full vocabulary.  One parallel backbone pass is
shared by all branches of a draft tree; only the head state (r = 256) is advanced per branch, so the same chain-trained
checkpoint drafts both chains and full-history conditional trees.  Verification keeps the target's output distribution
exactly (greedy decoding bit for bit at T = 0).

This repository has the training code, the drafter and its tree construction (Triton kernels), the runtimes for
Hugging Face Transformers, vLLM and SGLang, and the scripts that produced the paper's tables.

## Layout

| Path | Contents |
|---|---|
| `dspruce/head.py` | The DSpruce drafter: DFlash backbone loader, the serial correction head, the training loss, checkpoint I/O |
| `dspruce/serial.py` | `SerialDraft`: the head's precomputed tables and the chain on the GPU (CUDA graph) |
| `dspruce/tree.py`, `dspruce/beam*.py` | Draft-tree construction (beam search over head states, Algorithm 1) and its fused Triton kernels |
| `dspruce/pipe.py`, `dspruce/pipe_hybrid.py` | GPU-resident HF decoders (Qwen3; Qwen3.5 with Gated DeltaNet layers) |
| `dspruce/vllm_chain.py`, `dspruce/vllm_tree*.py`, `dspruce/chain_fused.py` | vLLM 0.34 integration (chain and tree verification, CUDA graphs) |
| `dspruce/sglang_tree.py`, `integrations/` | SGLang v0.5.22 integration (MFD's tree engine; DForkTree's engine for Qwen3.5) |
| `training/` | Data regeneration, token cache, joint training, backbone export |
| `docs/TRAINING.md` | Training on a new target or base drafter: the recipe, checks with reference values, porting notes |
| `eval/` | Benchmarks of the paper: HF (inside MFD's official benchmark), vLLM, SGLang, ablations |
| `scripts/` | The commands of the paper's runs |
| `tools/export_hf_release.py` | Hugging Face release folder of a trained drafter |
| `model_cards/` | The Hugging Face model cards of the released drafters (the folders' `README.md`) |
| `tests/` | Kernel correctness tests (CPU interpreter and GPU) |

## Installation

```bash
git clone https://github.com/Piyo-fluck/DSpruce DSpruce && cd DSpruce
pip install -e .
```

Each part of the paper ran in its own environment (Python 3.12, NVIDIA H100); the versions are in `requirements/`:

| Environment | Used for | Main packages |
|---|---|---|
| `requirements/train.txt` | training | torch 2.9.0, transformers 5.16.1 |
| `requirements/regen.txt` | data regeneration | vLLM 0.34.0 |
| `requirements/hf.txt` | HF tables | torch 2.13.0, transformers 5.12.1 (MFD's benchmark) |
| `requirements/vllm.txt` | vLLM table | vLLM 0.34.0 |
| `requirements/sglang.txt` | SGLang tables | SGLang 0.5.22 with MFD's patch |

The evaluation uses the competitors' official code, cloned next to this repository (see `scripts/common.sh`):
[MFD](https://github.com/hhhhhhy5/multi-future-drafting) at `95040343` (HF benchmark, SGLang patch and launcher),
[DARTree](https://github.com/VILA-Lab/DARTree) at `5bb3240`, [DForkTree](https://github.com/Perseus037/DForkTree) at
`c0895fc1`.  For SGLang, install MFD's patched SGLang (`inference/sglang/install.sh`), then

```bash
python integrations/sglang/apply_dspruce.py <sglang source root>
pip install integrations/sglang_dforktree      # Qwen3.5 rows only, with DForkTree installed
```

## Models

| Target | Base drafter | DSpruce drafter |
|---|---|---|
| Qwen/Qwen3-4B | z-lab/Qwen3-4B-DFlash-b16 | [pyflck/DSpruce-Qwen3-4B](https://huggingface.co/pyflck/DSpruce-Qwen3-4B) |
| Qwen/Qwen3-8B | z-lab/Qwen3-8B-DFlash-b16 | [pyflck/DSpruce-Qwen3-8B](https://huggingface.co/pyflck/DSpruce-Qwen3-8B) |
| Qwen/Qwen3.5-4B | z-lab/Qwen3.5-4B-DFlash | [pyflck/DSpruce-Qwen3.5-4B](https://huggingface.co/pyflck/DSpruce-Qwen3.5-4B) |

K = 31 (block 32), r = 256, M = 128.  A release folder holds the jointly trained DFlash backbone (`model.safetensors`,
loadable as a DFlash drafter by the engines) and the head in the subfolder `dspruce/` (`dspruce_head.safetensors`,
`dspruce_config.json`; kept out of the top level because vLLM and SGLang load every top-level `.safetensors` file of a
draft model directory).  Every script accepts either a release folder or a training checkpoint (`final.pt`).

## Quick start (Hugging Face, batch 1)

```bash
hf download pyflck/DSpruce-Qwen3-4B --local-dir DSpruce-Qwen3-4B
python examples/generate.py --target Qwen/Qwen3-4B --dflash z-lab/Qwen3-4B-DFlash-b16 \
    --dspruce DSpruce-Qwen3-4B --prompt "How many positive divisors does 360 have?"
```

## Reproducing the paper

Set the paths in `scripts/common.sh` (or the environment): `HF` (local model copies as `$HF/<org>/<name>`), `MFD`,
`DARTREE`, `DFORKTREE`, `RUNS`, `OUT`.

| Paper | Command |
|---|---|
| Training (Sec. 4.5, Table 14) | `bash scripts/train.sh 4b` (`8b`, `q35`): regeneration, token cache, joint training, export (other targets: `docs/TRAINING.md`) |
| Table 1, Table 7 (HF, Qwen3) | `bash scripts/eval_hf.sh 4b` and `8b` |
| Table 2, Table 7 (HF, Qwen3.5-4B, thinking) | `bash scripts/eval_hf.sh q35` |
| Table 3 (vLLM) | `bash scripts/eval_vllm.sh 4b` and `8b` |
| Tables 4, 8, 9, Figure 3(d) (SGLang, Qwen3) | `bash scripts/eval_sglang.sh qwen3` |
| Tables 5, 10 (SGLang, Qwen3.5-4B) | `bash scripts/eval_sglang.sh qwen35` |
| Table 6(a), Figure 3(a) | `bash scripts/ablation.sh components` |
| Figure 3(b), Table 13 | `bash scripts/ablation.sh shape`, `bash scripts/ablation.sh shortlist` |
| Table 12, Figure 3(c) | `bash scripts/ablation.sh vocab`, `bash scripts/ablation.sh vllm_builder` |

Protocols: the HF rows run inside MFD's `benchmark.py` (unchanged; DSpruce and DARTree enter through
`eval/hf/run_mfd_benchmark.py`), with the AR baseline and every method on the same prompts in one process; vLLM follows
DFlash's end-to-end definition (prefill included, the same engine's AR); SGLang follows MFD's (batch-1 decode speed
with the prefill excluded, and the closed-loop sweep of 320 requests).  `eval/hf/mfd_gate.py` checks the official
baselines' acceptance lengths against MFD's published tables before the main runs.

Tree kernel versions (`DSPRUCE_BEAM_IMPL`) form two groups that build the same trees within the group: 1 / 3 (fp32) and
4 / 5 / 7 / 8 / 11 (bf16 tables; their rounding can change near-tied candidates against 1 / 3, verification stays
exact).  The paper used version 3 for HF, 5 for vLLM and 11 for SGLang (5 for the beam-1 chain in MFD's tree engine),
which are the defaults of the corresponding scripts (see `dspruce/beam.py`, `dspruce/beam_batch.py`).

## Tests

```bash
TRITON_INTERPRET=1 python tests/test_beam_cpu.py                         # CPU: kernel versions 5 / 7 build the same trees
python tests/test_beam_impls.py <final.pt> <Qwen3 target>                # GPU: versions 1 / 3
python tests/test_beam_batch.py <final.pt> <Qwen3 target>                # GPU: batched builder = per-request builder (version 1)
python tests/test_beam_v11.py <final.pt> <Qwen3 target> <env file>       # GPU: version 11 = version 5
python tests/test_beam_q35.py <Qwen3.5 final.pt> <Qwen3.5 target>        # GPU: Qwen3.5 vocabulary
```

## Citation

```bibtex
@article{nagao2026dspruce,
  title   = {DSpruce: Shortlist-Restricted Serial Correction for Parallel Block Speculative Decoding},
  author  = {Nagao, Shiyu and Inokuchi, Akihiro},
  year    = {2026}
}
```

## License

Apache License 2.0 (`LICENSE`).  Code adapted from DFlash (MIT), MFD, SGLang and DForkTree (Apache 2.0) is listed in
`NOTICE`.
