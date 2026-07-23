#!/usr/bin/env python3
"""Generate sofa images with the paper's detailed prompt using fine-tuned SDXL."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from diffusers import StableDiffusionXLPipeline
from tqdm import tqdm

SOFA_PROMPT = (
    "A modern, stylish gray fabric sofa with soft fabric texture, clean lines, "
    "low armrests, three large seat cushions and three back cushions. Neatly "
    "arranged mustard yellow and navy throw pillows. Set in a bright, cozy "
    "living room with cream rug, light wood coffee table, large sunlit "
    "windows in back, and a leafy green plant beside the sofa."
)


def find_weights(checkpoint_dir: Path) -> Path | str:
    # kohya may save .safetensors single file or diffusers folder
    cands = sorted(checkpoint_dir.rglob("*.safetensors"))
    # Prefer full model over LoRA-sized
    cands = [p for p in cands if p.stat().st_size > 1_000_000_000] or cands
    if cands:
        return cands[-1]
    if (checkpoint_dir / "model_index.json").exists():
        return str(checkpoint_dir)
    # fallback: base + later error
    raise FileNotFoundError(f"No weights under {checkpoint_dir}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint_dir", required=True)
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_images", type=int, default=3000)
    ap.add_argument("--images_per_trial", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=30)
    ap.add_argument("--guidance", type=float, default=7.0)
    args = ap.parse_args()

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Path(args.checkpoint_dir)
    weights = find_weights(ckpt)
    print("loading", weights)

    dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
    device = "cuda" if torch.cuda.is_available() else "cpu"

    if isinstance(weights, Path) and weights.suffix == ".safetensors":
        # Load base pipeline then load state if single-file SDXL
        try:
            pipe = StableDiffusionXLPipeline.from_single_file(
                str(weights), torch_dtype=dtype, use_safetensors=True
            )
        except Exception as e:
            print("from_single_file failed, trying base+unet path:", e)
            pipe = StableDiffusionXLPipeline.from_pretrained(
                "stabilityai/stable-diffusion-xl-base-1.0",
                torch_dtype=dtype,
                variant="fp16",
                use_safetensors=True,
            )
            # If kohya saved separate components, try loading unet
            unet_path = ckpt / "unet"
            if unet_path.exists():
                from diffusers import UNet2DConditionModel

                pipe.unet = UNet2DConditionModel.from_pretrained(unet_path, torch_dtype=dtype)
    else:
        pipe = StableDiffusionXLPipeline.from_pretrained(str(weights), torch_dtype=dtype)

    pipe = pipe.to(device)
    pipe.set_progress_bar_config(disable=True)

    g = torch.Generator(device=device)
    n_trials = args.n_images // args.images_per_trial
    if args.n_images % args.images_per_trial:
        raise ValueError("n_images must be a multiple of images_per_trial")

    meta = out / "prompt.txt"
    meta.write_text(
        SOFA_PROMPT
        + f"\n\nn_images={args.n_images}\n"
        + f"images_per_trial={args.images_per_trial}\n"
        + f"n_trials={n_trials}\n"
        + f"seed_base={args.seed}\n",
        encoding="utf-8",
    )

    written = 0
    skipped = 0
    for i in tqdm(range(args.n_images), desc="sofa"):
        path = out / f"sofa_{i:04d}.png"
        if path.exists() and path.stat().st_size > 1000:
            skipped += 1
            continue
        g.manual_seed(args.seed + i)
        img = pipe(
            prompt=SOFA_PROMPT,
            num_inference_steps=args.steps,
            guidance_scale=args.guidance,
            generator=g,
        ).images[0]
        img.save(path)
        written += 1

    total = len(list(out.glob("sofa_*.png")))
    print(f"done: wrote {written} new, skipped {skipped} existing, total {total} in {out}")


if __name__ == "__main__":
    main()
