# Training notes

## Model and data

Base checkpoint: `stabilityai/stable-diffusion-xl-base-1.0`.

Training data is a 100k subset of PCB (Provenance Captions Benchmark). `prepare_pcb100k.py` pulls rows from the HF parquet, downloads URLs, center-crops to square, resizes to 1024, and writes a `.txt` caption per image (`cogvlm_caption`, with fallbacks). We ended up with 99,973 pairs in `data/pcb100k/`.

Trained components: UNet, text encoder 1, text encoder 2. VAE left frozen. This is full fine-tuning through kohya's `sdxl_train.py`, not LoRA.

## Environment

Cluster: Concordia Speed (`speed.encs.concordia.ca`), partition `pt`, `nvidia_a100_7g.80gb:1`.

Python 3.10.13, kohya [sd-scripts](https://github.com/kohya-ss/sd-scripts), accelerate, diffusers, bitsandbytes.

Torch had to be pinned manually. kohya's requirements.txt installs a newer torch that breaks `torchvision::nms`, so `remote_sdxl_train.sh` strips torch/torchvision/xformers from the requirements, installs sd-scripts, then reinstalls `torch==2.6.0+cu124` and `torchvision==0.21.0+cu124` last. We used `--sdpa` instead of xformers.

Everything lives under `/speed-scratch/$USER/sdxl-ft/` (see `scratch_env.sh`). Jobs are submitted with `sbatch`; training and pip installs only run on compute nodes.

## Hyperparameters

One epoch, batch size 1, gradient accumulation 4. Learning rates: UNet `1e-5`, TE1/TE2 `5e-6`. AdamW 8-bit, constant schedule, bf16, gradient checkpointing, latent caching to disk. Output saved as fp16 safetensors (`ft-sdxl-pcb-100k`). Seed 42.

Full flags are in `scripts/remote_sdxl_train.sh`.

## Job order

1. `remote_pcb_prep.sh` — CPU job, builds the dataset (~2h 20m for us)
2. `remote_sdxl_vcheck.sh` — optional; sanity-checks the venv recipe without a long GPU run
3. `remote_sdxl_train.sh` — GPU training (~21h)
4. `remote_sdxl_sofa_gen.sh` — 3000 images with diffusers (~3h 15m)

## Generation

`generate_sofa.py` loads the fine-tuned checkpoint and runs the sofa prompt from the paper (text in `generated-images/prompt.txt`). 3000 images, 30 steps, CFG 7.0, seeds `42 + index`. Same prompt repeated; variation comes from the sampler.

## Paths

Scripts hardcode `b_shuvod` and account `mmannan` from our Speed setup. Change those before running under a different user.

Checkpoint and logs on scratch (not in this repo):

```
/speed-scratch/<user>/sdxl-ft/
  data/pcb100k/
  checkpoints/ft-sdxl-pcb-100k/
  sofa-images/
  logs/
```

## Reference

Ha, A. Y. J., Ding, W., Wu, S., Shan, S., Zheng, H., Zhao, B. Y. *Identifying Provenance of Generative Text-to-Image Models.* USENIX Security 2026 (preprint).
