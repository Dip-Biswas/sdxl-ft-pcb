# How We Fine-Tuned SDXL on PCB 100k

This document describes the exact setup used to fine-tune **Stable Diffusion XL** on the **Provenance Captions Benchmark (PCB)** dataset and generate **3,000 sofa images** for provenance-style evaluation (30 trials × 100 images per trial).

## Goal

Produce a fine-tuned SDXL model comparable in spirit to the Ha et al. fine-tuned SD2.1 on PCB 100k: **full-weight fine-tuning** (not LoRA), with black-box query outputs suitable for model-distance / provenance experiments.

## Base model

- **Repository:** `stabilityai/stable-diffusion-xl-base-1.0`
- **Format:** Hugging Face diffusers / safetensors via kohya `sdxl_train.py`

## Dataset

| Item | Detail |
|------|--------|
| Source | [Provenance Captions Benchmark (PCB)](https://huggingface.co/datasets) — parquet metadata with image URLs |
| Subset | ~100,000 samples |
| Prepared count | **99,973** image/caption pairs |
| Resolution | **1024×1024** (center square crop + resize) |
| Captions | `cogvlm_caption` field (fallback: `alt` / class label) |
| Layout | `data/pcb100k/NNNNNNNN.jpg` + matching `.txt` caption |
| Prep script | `scripts/prepare_pcb100k.py` via `scripts/remote_pcb_prep.sh` (CPU SLURM job) |

## What was trained

| Component | Trained? |
|-----------|----------|
| UNet | **Yes** |
| Text encoder 1 (OpenCLIP ViT-L) | **Yes** (`--train_text_encoder`) |
| Text encoder 2 (OpenCLIP bigG) | **Yes** (TE2 LR in kohya) |
| VAE | **No** (frozen, default) |

This is **all-weights fine-tuning** of the denoiser + text conditioning stack, not a LoRA adapter.

## Training stack

| Item | Choice |
|------|--------|
| Trainer | [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) `sdxl_train.py` |
| Python | 3.10.13 (Speed module `/encs/pkg/python-3.10.13`) |
| PyTorch | **2.6.0+cu124** (pinned **after** sd-scripts install) |
| torchvision | **0.21.0+cu124** |
| Optimizer | AdamW 8-bit (`AdamW8bit`) |
| Precision | bf16 (`--mixed_precision=bf16`, `--full_bf16`) |
| Attention | `--sdpa` (no xformers) |
| Launcher | `accelerate launch` single GPU |

### Critical environment note

kohya's `requirements.txt` pulls a newer torch that breaks `torchvision::nms`. The training script **filters** `torch`, `torchvision`, and `xformers` from requirements, installs sd-scripts, then **force-reinstalls torch 2.6 + torchvision 0.21 last**. See `scripts/remote_sdxl_train.sh`.

## Hyperparameters

```text
max_train_epochs          = 1
train_batch_size          = 1
gradient_accumulation     = 4        # effective batch 4
learning_rate (UNet)      = 1e-5
learning_rate_te1         = 5e-6
learning_rate_te2         = 5e-6
lr_scheduler              = constant
resolution                = 1024
max_token_length          = 225
caption_extension         = .txt
cache_latents             = true
cache_latents_to_disk     = true
gradient_checkpointing    = true
save_model_as             = safetensors
save_precision            = fp16
seed                      = 42
output_name               = ft-sdxl-pcb-100k
```

Dataset TOML (kohya):

```toml
[general]
enable_bucket = true
shuffle_caption = false

[[datasets]]
resolution = 1024
batch_size = 1

  [[datasets.subsets]]
  image_dir = "/speed-scratch/<USER>/sdxl-ft/data/pcb100k"
  num_repeats = 1
```

## Hardware and runtime (Concordia Speed)

| Item | Value |
|------|--------|
| Cluster | Concordia Speed (`speed.encs.concordia.ca`) |
| GPU partition | `pt` |
| GPU | `nvidia_a100_7g.80gb:1` (A100 80GB MIG) |
| Training memory | 128 GB RAM |
| Training wall time | **~20h 54m** (SLURM job 1128491) |
| PCB prep wall time | **~2h 19m** (job 1128082) |
| Sofa gen (3000 img) | **~3h 15m** (job 1133421) |

All compute ran via **`sbatch` on compute nodes**. The login node (`speed-submit`) was used only for `sbatch`, `scancel`, `squeue`, `sacct`, and SFTP — **never** for Python training, pip, or long-running processes.

## Pipeline order

```text
1. remote_pcb_prep.sh     (partition ps, CPU)  → data/pcb100k/, pcb_prep_done.flag
2. remote_sdxl_vcheck.sh  (optional, ps)       → validate torch/kohya recipe
3. remote_sdxl_train.sh   (partition pt, GPU)  → checkpoints/ft-sdxl-pcb-100k/, train_done.flag
4. remote_sdxl_sofa_gen.sh (partition pt, GPU) → sofa-images/, sofa_gen_done.flag
```

Optional orchestration: `remote_sdxl_orchestrate_sbatch.sh` submits and waits between stages.

## Image generation (after fine-tuning)

| Item | Value |
|------|--------|
| Script | `scripts/generate_sofa.py` |
| Pipeline | Hugging Face `StableDiffusionXLPipeline` |
| Prompt | Detailed sofa prompt (see `generated-images/prompt.txt`) — same wording as Ha et al. §5.2 |
| Count | **3,000** images |
| Trial structure | 100 images × **30 trials** (`sofa_0000`–`0099` = trial 0, …) |
| Seeds | `seed_base + image_index` (base 42) |
| Steps / guidance | 30 steps, CFG 7.0 |
| Output | `sofa-images/sofa_XXXX.png` |

The full **3,000** PNGs are attached to [GitHub Releases](https://github.com/Dip-Biswas/sdxl-ft-pcb/releases) (~4.7 GB). This repo includes **10 samples** under `generated-images/samples/`.

## Outputs on Speed scratch

```text
/speed-scratch/<USER>/sdxl-ft/
├── data/pcb100k/              # 99,973 jpg + txt
├── checkpoints/ft-sdxl-pcb-100k/   # kohya safetensors checkpoint
├── sofa-images/               # 3000 PNGs + prompt.txt
├── logs/train_done.flag
├── logs/sofa_gen_done.flag
└── venv/                      # training venv (not in git)
```

## Before you run (fork checklist)

1. Replace **`b_shuvod`** with your ENCS username in all `#SBATCH --output`, `#SBATCH --chdir`, and `P=` paths in `scripts/*.sh`.
2. Set your Slurm account: `#SBATCH --account=<your_account>`.
3. Upload scripts to `/speed-scratch/$USER/sdxl-ft/scripts/`.
4. Submit jobs only from the login node; never run training Python there.

## References

- Ha, A. Y. J., et al. *Identifying Provenance of Generative Text-to-Image Models* (USENIX Security 2026 preprint).
- Kohya sd-scripts: https://github.com/kohya-ss/sd-scripts
- SDXL base: https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0
