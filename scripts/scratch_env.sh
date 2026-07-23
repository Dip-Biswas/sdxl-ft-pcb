#!/encs/bin/bash
# Shared Speed scratch layout — all data, caches, and temp files live on
# /speed-scratch. Never use speed-submit home, /tmp on login, or run compute
# directly on the speed-submit login node.
SCRATCH_ROOT="/speed-scratch/${USER:?set USER}"
P="${SCRATCH_ROOT}/sdxl-ft"

mkdir -p "$P"/{logs,tmp,hf_cache,pip_cache,torch_cache,data,checkpoints,code,scripts}
export TMPDIR="$P/tmp"
export HF_HOME="$P/hf_cache"
export TRANSFORMERS_CACHE="$P/hf_cache"
export HF_HUB_CACHE="$P/hf_cache"
export PIP_CACHE_DIR="$P/pip_cache"
export TORCH_HOME="$P/torch_cache"

require_slurm() {
  if [[ -z "${SLURM_JOB_ID:-}" ]]; then
    echo "ERROR: compute must run via sbatch/srun — not on speed-submit login node" >&2
    exit 1
  fi
}

require_scratch_path() {
  case "$1" in
    /speed-scratch/*) return 0 ;;
    *)
      echo "ERROR: path must be under /speed-scratch/: $1" >&2
      exit 1
      ;;
  esac
}

require_scratch_path "$P"
require_scratch_path "$TMPDIR"
