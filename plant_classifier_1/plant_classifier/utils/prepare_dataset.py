"""
Utility: split a flat dataset into train/ and val/ folders.

Before running this, your data should look like:
    raw_data/
        rose/
            img001.jpg
            img002.jpg
            ...
        sunflower/
            ...

After running, you'll get:
    data/
        train/
            rose/
            sunflower/
        val/
            rose/
            sunflower/

Usage:
    python utils/prepare_dataset.py --src raw_data --dst data --val_split 0.2
"""

import argparse
import json
import os
import random
import shutil


def split_dataset(src: str, dst: str, val_split: float = 0.2, seed: int = 42):
    random.seed(seed)
    class_names = sorted(
        d for d in os.listdir(src)
        if os.path.isdir(os.path.join(src, d))
    )

    if not class_names:
        print(f"No class folders found in {src}")
        return

    print(f"Found {len(class_names)} classes: {class_names}\n")
    img_exts = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

    for split in ("train", "val"):
        for cls in class_names:
            os.makedirs(os.path.join(dst, split, cls), exist_ok=True)

    total_train = total_val = 0

    for cls in class_names:
        cls_src = os.path.join(src, cls)
        imgs    = [f for f in os.listdir(cls_src)
                   if os.path.splitext(f)[1].lower() in img_exts]
        random.shuffle(imgs)

        n_val   = max(1, int(len(imgs) * val_split))
        val_set = set(imgs[:n_val])

        for fname in imgs:
            split = "val" if fname in val_set else "train"
            shutil.copy2(
                os.path.join(cls_src, fname),
                os.path.join(dst, split, cls, fname),
            )

        n_train = len(imgs) - n_val
        total_train += n_train
        total_val   += n_val
        print(f"  {cls:<20}  train: {n_train:>4}   val: {n_val:>4}")

    print(f"\nTotal  →  train: {total_train}   val: {total_val}")

    # save class list for inference
    os.makedirs("models", exist_ok=True)
    out_path = "models/class_names.json"
    with open(out_path, "w") as f:
        json.dump(class_names, f, indent=2)
    print(f"\nClass names saved to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Prepare plant dataset")
    parser.add_argument("--src",       type=str, default="raw_data")
    parser.add_argument("--dst",       type=str, default="data")
    parser.add_argument("--val_split", type=float, default=0.2)
    args = parser.parse_args()
    split_dataset(args.src, args.dst, args.val_split)


if __name__ == "__main__":
    main()
