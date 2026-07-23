# SDXL Fine-Tuning on PCB 100k

Fine-tune **Stable Diffusion XL** (all trainable weights: UNet + both text encoders; VAE frozen) on the **Provenance Captions Benchmark (PCB) ~100k** dataset, then generate **3,000 sofa prompt images** (30 trials × 100 images) using the detailed prompt from Ha et al. (*Identifying Provenance of Generative Text-to-Image Models*, USENIX Security 2026 preprint).

Training and generation were run on **Concordia Speed** HPC (NVIDIA A100 80GB MIG) via SLURM.

## Repository contents

| Path | Description |
|------|-------------|
| [`FINETUNING.md`](FINETUNING.md) | Full fine-tuning recipe, hyperparameters, and run log |
| [`scripts/`](scripts/) | SLURM batch scripts + Python helpers |
| [`generated-images/samples/`](generated-images/samples/) | 10 preview PNGs |
| [`generated-images/prompt.txt`](generated-images/prompt.txt) | Sofa prompt and generation metadata |
| **GitHub Releases** | Full **3,000** generated images (~4.7 GB, split zip) |

## Quick facts

| Item | Value |
|------|--------|
| Base model | `stabilityai/stable-diffusion-xl-base-1.0` |
| Training data | PCB ~100k (99,973 images @ 1024px + captions) |
| Trainable | UNet, text encoder 1, text encoder 2 |
| Frozen | VAE |
| Framework | [kohya-ss/sd-scripts](https://github.com/kohya-ss/sd-scripts) `sdxl_train.py` |
| Epochs | 1 |
| Training wall time | ~21 hours (A100 80GB) |
| Generated images | 3,000 (`sofa_0000.png` … `sofa_2999.png`) |

## Download full generated images

Go to **[Releases](https://github.com/Dip-Biswas/sdxl-ft-pcb/releases)** and download all `sofa-images-part*.zip` files. Extract into one folder:

```bash
unzip 'sofa-images-part*.zip' -d generated-images/
```

Trial layout: trial *t* uses images `sofa_{t*100:04d}.png` … `sofa_{t*100+99:04d}.png` (30 trials total).

## Run on Speed (summary)

1. Copy `scripts/` to `/speed-scratch/$USER/sdxl-ft/scripts/`
2. Submit PCB prep: `sbatch scripts/remote_pcb_prep.sh`
3. Submit training: `sbatch scripts/remote_sdxl_train.sh`
4. Submit generation: `sbatch scripts/remote_sdxl_sofa_gen.sh`

See [`FINETUNING.md`](FINETUNING.md) for details, environment setup, and Speed login-node rules.

## Local deploy helper (optional)

From Windows with Concordia VPN and `SPEED_PASS` set:

```powershell
$env:SPEED_PASS = "<your-password>"
python scripts/run_deploy_sdxl_ft.py   # SFTP upload only
sbatch ...                              # run on Speed login node yourself
```

## License

Code in this repository is provided as-is for research reproducibility. SDXL base model weights are subject to the [Stability AI license](https://huggingface.co/stabilityai/stable-diffusion-xl-base-1.0). PCB dataset terms apply to training data.
