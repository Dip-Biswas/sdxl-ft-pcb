#!/encs/bin/bash
#SBATCH --job-name=sdxl-sofa
#SBATCH --account=mmannan
#SBATCH --partition=pt
#SBATCH --gres=gpu:nvidia_a100_7g.80gb:1
#SBATCH --mem=64G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=4-00:00:00
#SBATCH --output=/speed-scratch/b_shuvod/sdxl-ft/logs/sofa_gen-%j.out
#SBATCH --error=/speed-scratch/b_shuvod/sdxl-ft/logs/sofa_gen-%j.err
#SBATCH --chdir=/speed-scratch/b_shuvod/sdxl-ft/scripts

# Generate sofa images with paper prompt using fine-tuned SDXL. Then STOP.
set -euo pipefail
P="/speed-scratch/b_shuvod/sdxl-ft"
SCRIPTS="$P/scripts"
# shellcheck source=scratch_env.sh
source "$SCRIPTS/scratch_env.sh"
require_slurm
mkdir -p "$P/sofa-images" "$P/logs"

echo "=== Sofa gen $(date) host=$(hostname) ==="
nvidia-smi || true

if [[ ! -f "$P/logs/train_done.flag" ]]; then
  echo "ERROR: training not done"; exit 2
fi

# shellcheck disable=SC1091
source "$P/venv/bin/activate"
cd "$P/scripts"

python generate_sofa.py \
  --checkpoint_dir "$P/checkpoints/ft-sdxl-pcb-100k" \
  --out_dir "$P/sofa-images" \
  --n_images 3000 \
  --images_per_trial 100 \
  --seed 42

touch "$P/logs/sofa_gen_done.flag"
echo "=== SOFA GEN DONE — STOPPING PER PLAN $(date) ===" | tee "$P/logs/sofa_gen_done.flag"
ls "$P/sofa-images" | wc -l
echo "No S2-CLIP / provenance will run unless you explicitly request it."
