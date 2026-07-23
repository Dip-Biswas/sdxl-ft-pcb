#!/usr/bin/env python3
"""Download 100k PCB samples (URL + cogvlm caption), resize to square, save jpg+txt."""
from __future__ import annotations

import argparse
import io
import os
import random
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import pandas as pd
import requests
from PIL import Image
from tqdm import tqdm


def center_square_resize(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    img = img.crop((left, top, left + side, top + side))
    return img.resize((size, size), Image.Resampling.LANCZOS)


def fetch_one(row, out_dir: Path, size: int, timeout: int = 60) -> str:
    idx = int(row["id"])
    url = row["url"]
    caption = str(row.get("cogvlm_caption") or row.get("alt") or "").strip()
    if not caption or caption.lower() == "nan":
        caption = str(row.get("class_label") or "a photo").strip()
    stem = f"{idx:08d}"
    jpg = out_dir / f"{stem}.jpg"
    txt = out_dir / f"{stem}.txt"
    if jpg.exists() and txt.exists() and jpg.stat().st_size > 1000:
        return "skip"
    try:
        r = requests.get(url, timeout=timeout, headers={"User-Agent": "speed-sdxl-ft/1.0"})
        r.raise_for_status()
        img = Image.open(io.BytesIO(r.content))
        img = center_square_resize(img, size)
        img.save(jpg, quality=92, optimize=True)
        txt.write_text(caption + "\n", encoding="utf-8")
        return "ok"
    except Exception as e:
        return f"fail:{e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--n_samples", type=int, default=100000)
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--parquet_url",
        default="https://huggingface.co/datasets/bghira/photo-concept-bucket/resolve/main/photo-concept-bucket.parquet",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out_dir.parent / "photo-concept-bucket.parquet"

    if not meta_path.exists():
        print("Downloading parquet metadata...")
        import urllib.request

        urllib.request.urlretrieve(args.parquet_url, meta_path)
    print("Loading parquet...")
    df = pd.read_parquet(meta_path)
    print("rows", len(df), "cols", list(df.columns))
    df = df.dropna(subset=["url"]).copy()
    # Prefer rows with captions
    if "cogvlm_caption" in df.columns:
        has_cap = df["cogvlm_caption"].astype(str).str.len() > 5
        df = df[has_cap | True]  # keep all; caption fallback handled in fetch
    rng = random.Random(args.seed)
    idxs = list(df.index)
    rng.shuffle(idxs)
    idxs = idxs[: args.n_samples]
    subset = df.loc[idxs]
    subset.to_parquet(out_dir.parent / "pcb100k_manifest.parquet")
    print("selected", len(subset))

    ok = skip = fail = 0
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(fetch_one, row, out_dir, args.size) for _, row in subset.iterrows()]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="download"):
            res = fut.result()
            if res == "ok":
                ok += 1
            elif res == "skip":
                skip += 1
            else:
                fail += 1
    print(f"done ok={ok} skip={skip} fail={fail}")
    n_jpg = len(list(out_dir.glob("*.jpg")))
    print("jpg_count", n_jpg)
    # Accept >=90k; orchestrator can resubmit to fill gaps via skip-existing
    if n_jpg < 90000:
        raise SystemExit(f"Too few images downloaded: {n_jpg} (need >=90000)")
    (out_dir.parent / "pcb_prep_done.flag").write_text(f"jpg={n_jpg}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
