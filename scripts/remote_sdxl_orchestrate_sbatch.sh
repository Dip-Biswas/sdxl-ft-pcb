#!/encs/bin/bash
#SBATCH --job-name=sdxl-orch
#SBATCH --account=mmannan
#SBATCH --partition=ps
#SBATCH --mem=2G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --time=7-00:00:00
#SBATCH --output=/speed-scratch/b_shuvod/sdxl-ft/logs/orch-%j.out
#SBATCH --error=/speed-scratch/b_shuvod/sdxl-ft/logs/orch-%j.err
#SBATCH --chdir=/speed-scratch/b_shuvod/sdxl-ft/scripts

# Orchestrator as SLURM job (not nohup on speed-submit login node).
set -euo pipefail
P="/speed-scratch/b_shuvod/sdxl-ft"
SCRIPTS="$P/scripts"
# shellcheck source=scratch_env.sh
source "$SCRIPTS/scratch_env.sh"
exec /encs/bin/bash "$SCRIPTS/remote_sdxl_orchestrate.sh"
