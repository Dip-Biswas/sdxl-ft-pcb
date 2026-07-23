#!/encs/bin/bash
#SBATCH --job-name=sdxl-vcheck
#SBATCH --account=mmannan
#SBATCH --partition=ps
#SBATCH --mem=32G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=8
#SBATCH --time=00:40:00
#SBATCH --output=/speed-scratch/b_shuvod/sdxl-ft/logs/vcheck-%j.out
#SBATCH --error=/speed-scratch/b_shuvod/sdxl-ft/logs/vcheck-%j.err
#SBATCH --chdir=/speed-scratch/b_shuvod/sdxl-ft/scripts

# Non-destructive validation of the exact training install recipe in a TEMP venv.
# Catches torch/torchvision/xformers version breakage WITHOUT needing an A100.
set -uo pipefail
P="/speed-scratch/b_shuvod/sdxl-ft"
SCRIPTS="$P/scripts"
# shellcheck source=scratch_env.sh
source "$SCRIPTS/scratch_env.sh"
require_slurm
PY=/encs/pkg/python-3.10.13/root/bin/python3
VENV=$P/venv_vcheck

echo "=== VCHECK $(date) host=$(hostname) ==="
rm -rf "$VENV"
"$PY" -m venv "$VENV"
source "$VENV/bin/activate"
pip install -q --upgrade pip wheel setuptools

cd "$P/code/sd-scripts"
grep -vE '^(-e \.|torch|torchvision|xformers)' requirements.txt > "$P/tmp/vcheck_req.txt"
pip install -q -r "$P/tmp/vcheck_req.txt"
pip install -q -e .
pip install -q accelerate transformers diffusers safetensors bitsandbytes
# Pin torch LAST, exactly like the training script
pip install -q --force-reinstall torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

echo "=== pip check ==="
pip check || echo "(pip check reported conflicts above)"

echo "=== import test ==="
python - <<'PY'
import importlib
mods = ["torch", "torchvision", "transformers", "diffusers", "accelerate", "bitsandbytes", "safetensors"]
ok = True
for m in mods:
    try:
        mod = importlib.import_module(m)
        print(f"OK  {m} {getattr(mod,'__version__','?')}")
    except Exception as e:
        ok = False
        print(f"FAIL {m}: {type(e).__name__}: {e}")
import torch
from torchvision import transforms  # the exact line that failed before
print("torchvision.transforms import OK")
print("torch", torch.__version__, "cuda_build", torch.version.cuda)
# Load kohya sdxl_train imports (the module that crashed at import in failed jobs)
import sys
sys.path.insert(0, ".")
try:
    from library import sdxl_model_util, strategy_sdxl  # noqa
    print("kohya library import OK")
except Exception as e:
    ok = False
    print(f"FAIL kohya import: {type(e).__name__}: {e}")
print("VCHECK_RESULT", "PASS" if ok else "FAIL")
PY

rm -rf "$VENV"
echo "=== VCHECK DONE $(date) ==="
