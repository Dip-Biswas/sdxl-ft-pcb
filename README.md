# sdxl-ft-pcb

SDXL fine-tuned on PCB (~100k) for a provenance experiment. Setup follows Ha et al., *Identifying Provenance of Generative Text-to-Image Models* (USENIX Security 2026): full-weight training (UNet + both text encoders, VAE frozen), then 3000 generated images from their detailed sofa prompt.

Ran on Concordia Speed, single A100 80GB slice, through SLURM.

## What's here

- `scripts/` — batch scripts for data prep, training (kohya sd-scripts), and image generation
- `generated-images/samples/` — a handful of outputs
- `FINETUNING.md` — training config and notes
- [Releases](https://github.com/Dip-Biswas/sdxl-ft-pcb/releases) — all 3000 PNGs (~4.7 GB, three zip files)

## Generated images

Grab `sofa-images-part01.zip`, `part02.zip`, and `part03.zip` from Releases. Unzip into one directory:

```bash
unzip 'sofa-images-part*.zip' -d generated-images/
```

Files are named `sofa_0000.png` … `sofa_2999.png`. Each block of 100 is one trial (30 trials total).

## Re-running

Copy `scripts/` to `/speed-scratch/$USER/sdxl-ft/scripts/`, fix paths/username in the `.sh` files, then:

```bash
sbatch remote_pcb_prep.sh
sbatch remote_sdxl_train.sh
sbatch remote_sdxl_sofa_gen.sh
```

Details in `FINETUNING.md`.
