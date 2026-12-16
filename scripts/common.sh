# Shared settings of the scripts (source it; override any variable in the environment).
#   HF     local copies of the Hugging Face repositories, as $HF/<org>/<name>
#          (huggingface-cli download <org>/<name> --local-dir $HF/<org>/<name>)
#   DATA   regenerated training data and benchmark prompt files
#   RUNS   training outputs
#   OUT    evaluation outputs
#   MFD    a clone of github.com/hhhhhhy5/multi-future-drafting (commit 95040343): its HF benchmark and SGLang launcher
#   DARTREE a clone of github.com/VILA-Lab/DARTree (commit 5bb3240), for the DARTree rows only
#   DFORKTREE a clone of github.com/Perseus037/DForkTree (commit c0895fc1), for the DForkTree rows only
#   GPUS   number of GPUs (the paper: 4 x H100 96GB)
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
HF=${HF:-$ROOT/hf}
DATA=${DATA:-$ROOT/data}
RUNS=${RUNS:-$ROOT/runs}
OUT=${OUT:-$ROOT/results}
MFD=${MFD:-$ROOT/ext/MFD}
DARTREE=${DARTREE:-$ROOT/ext/DARTree}
DFORKTREE=${DFORKTREE:-$ROOT/ext/DForkTree}
GPUS=${GPUS:-4}
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH=$ROOT${PYTHONPATH:+:$PYTHONPATH}

# target name -> (target repo, base DFlash drafter repo)
target_repo() { case $1 in 4b) echo Qwen/Qwen3-4B;; 8b) echo Qwen/Qwen3-8B;; q35) echo Qwen/Qwen3.5-4B;; esac; }
dflash_repo() { case $1 in 4b) echo z-lab/Qwen3-4B-DFlash-b16;; 8b) echo z-lab/Qwen3-8B-DFlash-b16;;
                           q35) echo z-lab/Qwen3.5-4B-DFlash;; esac; }
run_name() { case $1 in 4b) echo qwen3-4b;; 8b) echo qwen3-8b;; q35) echo qwen3.5-4b;; esac; }
