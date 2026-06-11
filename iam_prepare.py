# iam_prepare.py
import os
import shutil
from pathlib import Path
import random

WORDS_TXT   = r"D:\handwritten-ocr\data\raw\iam\iam_words\words.txt"
WORDS_ROOT  = r"D:\handwritten-ocr\data\raw\iam\iam_words\words"
OUT_IMG_DIR = r"D:\handwritten-ocr\data\raw\images"
OUT_TRAIN   = r"D:\handwritten-ocr\data\raw\train_labels.txt"
OUT_VAL     = r"D:\handwritten-ocr\data\raw\val_labels.txt"

VAL_SPLIT = 0.1

os.makedirs(OUT_IMG_DIR, exist_ok=True)

samples = []
skipped = 0
count = 0

print("Reading words.txt...")

with open(WORDS_TXT, "r", encoding="utf-8") as f:
    for line in f:
        line = line.strip()
        if not line or line.startswith("#"):
            continue

        parts = line.split(" ")
        if len(parts) < 9:
            continue

        word_id    = parts[0]
        seg_result = parts[1]
        label      = parts[-1]

        if seg_result != "ok":
            skipped += 1
            continue

        split1 = word_id.split("-")[0]
        split2 = "-".join(word_id.split("-")[:2])
        img_src = Path(WORDS_ROOT) / split1 / split2 / f"{word_id}.png"

        if not img_src.exists():
            skipped += 1
            continue

        dest_name = f"{word_id}.png"
        dest_path = Path(OUT_IMG_DIR) / dest_name

        if not dest_path.exists():
            shutil.copy2(img_src, dest_path)

        samples.append(f"{dest_name}\t{label}")
        count += 1

        if count % 1000 == 0:
            print(f"  Processed {count} images...")

print(f"Copying done. {count} ok, {skipped} skipped.")
print("Writing label files...")

random.seed(42)
random.shuffle(samples)

split_idx = int(len(samples) * (1 - VAL_SPLIT))
train_samples = samples[:split_idx]
val_samples   = samples[split_idx:]

with open(OUT_TRAIN, "w", encoding="utf-8") as f:
    f.write("\n".join(train_samples))

with open(OUT_VAL, "w", encoding="utf-8") as f:
    f.write("\n".join(val_samples))

print(f"Done.")
print(f"  Total  : {len(samples)}")
print(f"  Train  : {len(train_samples)}")
print(f"  Val    : {len(val_samples)}")