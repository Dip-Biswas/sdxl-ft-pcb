#!/encs/bin/bash
#SBATCH --job-name=sdxl-ft
#SBATCH --account=mmannan
#SBATCH --partition=pt
#SBATCH --gres=gpu:nvidia_a100_7g.80gb:1
#SBATCH --mem=128G
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=16
#SBATCH --time=3-00:00:00
#SBATCH --output=/speed-scratch/b_shuvod/sdxl-ft/logs/train-%j.out
#SBATCH --error=/speed-scratch/b_shuvod/sdxl-ft/logs/train-%j.err
#SBATCH --chdir=/speed-scratch/b_shuvod/sdxl-ft/scripts

# All-weights SDXL fine-tune: UNet + TE1 + TE2 (VAE frozen). Requires PCB prep done.
set -euo pipefail
P="/speed-scratch/b_shuvod/sdxl-ft"
SCRIPTS="$P/scripts"
# shellcheck source=scratch_env.sh
source "$SCRIPTS/scratch_env.sh"
require_slurm
PY=/encs/pkg/python-3.10.13/root/bin/python3
mkdir -p "$P"/{logs,checkpoints,code,hf_cache,tmp,pip_cache}

echo "=== SDXL all-weights FT $(date) host=$(hostname) ==="
nvidia-smi || true

if [[ ! -f "$P/data/pcb_prep_done.flag" ]]; then
  echo "ERROR: PCB not ready ($P/data/pcb_prep_done.flag missing)"; exit 2
fi
N=$(find "$P/data/pcb100k" -name '*.jpg' | wc -l)
echo "training images: $N"
if [[ "$N" -lt 50000 ]]; then
  echo "ERROR: too few images"; exit 3
fi

# Clone kohya sd-scripts (supports --train_text_encoder for SDXL)
if [[ ! -d "$P/code/sd-scripts" ]]; then
  git clone --depth=1 https://github.com/kohya-ss/sd-scripts.git "$P/code/sd-scripts"
fi

if [[ ! -x "$P/venv/bin/python" ]] || ! "$P/venv/bin/python" -c "import torch,torchvision" 2>/dev/null; then
  rm -rf "$P/venv"
  "$PY" -m venv "$P/venv"
fi
# shellcheck disable=SC1091
source "$P/venv/bin/activate"
pip install -q --upgrade pip wheel setuptools

# IMPORTANT: `-e .` in requirements is relative to CWD — must install from sd-scripts dir
cd "$P/code/sd-scripts"
# Filter editable + torch stack so sd-scripts deps cannot overwrite pinned torch
grep -vE '^(-e \.|torch|torchvision|xformers)' requirements.txt > "$P/tmp/sd_scripts_req.txt"
pip install -q -r "$P/tmp/sd_scripts_req.txt"
pip install -q -e .
pip install -q accelerate transformers diffusers safetensors bitsandbytes
# Pin matching torch/torchvision LAST (sd-scripts requirements pull torch 2.13 otherwise)
pip install -q --force-reinstall torch==2.6.0 torchvision==0.21.0 \
  --index-url https://download.pytorch.org/whl/cu124

python - <<'PY'
import torch
import torchvision
from torchvision import transforms  # noqa: F401 — fail fast if torch/torchvision mismatch
print("torch", torch.__version__, "torchvision", torchvision.__version__, "cuda", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0), "vram_gb", round(torch.cuda.get_device_properties(0).total_memory/1e9,1))
PY

# toml dataset config for kohya
cat > "$P/data/dataset.toml" <<EOF
[general]
enable_bucket = true
shuffle_caption = false
keep_tokens = 0

[[datasets]]
resolution = 1024
batch_size = 1

  [[datasets.subsets]]
  image_dir = "$P/data/pcb100k"
  num_repeats = 1
EOF

# Write accelerate config for single GPU
mkdir -p "$P/.accelerate"
cat > "$P/.accelerate/default_config.yaml" <<'EOF'
compute_environment: LOCAL_MACHINE
distributed_type: 'NO'
downcast_bf16: 'no'
machine_rank: 0
main_training_function: main
mixed_precision: bf16
num_machines: 1
num_processes: 1
rdzv_backend: static
same_network: true
tpu_env: []
tpu_use_cluster: false
tpu_use_sudo: false
use_cpu: false
EOF
export ACCELERATE_CONFIG_FILE=$P/.accelerate/default_config.yaml

echo "=== starting training $(date) ==="
accelerate launch --num_cpu_threads_per_process=8 sdxl_train.py \
  --pretrained_model_name_or_path=stabilityai/stable-diffusion-xl-base-1.0 \
  --dataset_config="$P/data/dataset.toml" \
  --output_dir="$P/checkpoints/ft-sdxl-pcb-100k" \
  --output_name=ft-sdxl-pcb-100k \
  --save_model_as=safetensors \
  --save_precision=fp16 \
  --max_train_epochs=1 \
  --train_batch_size=1 \
  --gradient_accumulation_steps=4 \
  --learning_rate=1e-5 \
  --learning_rate_te1=5e-6 \
  --learning_rate_te2=5e-6 \
  --lr_scheduler=constant \
  --optimizer_type=AdamW8bit \
  --mixed_precision=bf16 \
  --full_bf16 \
  --gradient_checkpointing \
  --cache_latents \
  --cache_latents_to_disk \
  --train_text_encoder \
  --max_data_loader_n_workers=8 \
  --persistent_data_loader_workers \
  --seed=42 \
  --logging_dir="$P/logs/tensorboard" \
  --log_with=tensorboard \
  --save_every_n_epochs=1 \
  --max_token_length=225 \
  --caption_extension=.txt \
  --resolution=1024 \
  --vae_batch_size=4 \
  --sdpa

touch "$P/logs/train_done.flag"
echo "=== TRAIN DONE $(date) ===" | tee "$P/logs/train_done.flag"
ls -lh "$P/checkpoints/ft-sdxl-pcb-100k" | head -30
