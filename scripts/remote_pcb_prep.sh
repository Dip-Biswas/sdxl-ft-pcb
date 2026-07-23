#!/encs/bin/bash
#SBATCH --job-name=pcb-prep
#SBATCH --account=mmannan
#SBATCH --partition=ps
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=0-24:00:00
#SBATCH --output=/speed-scratch/b_shuvod/sdxl-ft/logs/pcb_prep-%j.out
#SBATCH --error=/speed-scratch/b_shuvod/sdxl-ft/logs/pcb_prep-%j.err
#SBATCH --chdir=/speed-scratch/b_shuvod/sdxl-ft/scripts

# Download PCB metadata + 100k images (resized to 1024), write caption .txt files.
set -euo pipefail
P="/speed-scratch/b_shuvod/sdxl-ft"
SCRIPTS="$P/scripts"
# shellcheck source=scratch_env.sh
source "$SCRIPTS/scratch_env.sh"
require_slurm
PY=/encs/pkg/python-3.10.13/root/bin/python3
mkdir -p "$P"/{logs,data/pcb100k,hf_cache,tmp}

echo "=== PCB prep $(date) host=$(hostname) ==="

if [[ ! -x "$P/venv-prep/bin/python" ]]; then
  "$PY" -m venv "$P/venv-prep"
fi
# shellcheck disable=SC1091
source "$P/venv-prep/bin/activate"
pip install -q --upgrade pip
pip install -q pandas pyarrow pillow requests tqdm datasets huggingface_hub

python /speed-scratch/b_shuvod/sdxl-ft/scripts/prepare_pcb100k.py \
  --out_dir "$P/data/pcb100k" \
  --n_samples 100000 \
  --workers 12 \
  --size 1024

echo "=== PCB prep DONE $(date) ==="
find "$P/data/pcb100k" -name '*.jpg' | wc -l
ls -la "$P/data/pcb_prep_done.flag"
