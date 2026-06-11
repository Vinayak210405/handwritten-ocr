# iiit_prepare.py
import os
import shutil
from pathlib import Path
import scipy.io as sio
import random

IIIT_ROOT   = r"D:\handwritten-ocr\data\raw\IIIT5K-Word_V3.0\IIIT5K"
OUT_IMG_DIR = r"D:\handwritten-ocr\data\raw\images"
OUT_TRAIN   = r"D:\handwritten-ocr\data\raw\train_labels.txt"
OUT_VAL     = r"D:\handwritten-ocr\data\raw\val_labels.txt"

os.makedirs(OUT_IMG_DIR, exist_ok=True)

def process_mat(mat_path, label_key):
    mat = sio.loadmat(mat_path)
    data = mat[label_key][0]

    samples = []
    skipped = 0

    for i, entry in enumerate(data):
        # ImgName contains e.g. 'train/1009_2.png'
        img_rel  = str(entry["ImgName"][0])       # 'train/1009_2.png'
        label    = str(entry["GroundTruth"][0])

        src = Path(IIIT_ROOT) / img_rel           # full path
        if not src.exists():
            skipped += 1
            continue

        # flatten to single name: 'iiit_train_1009_2.png'
        flat_name = "iiit_" + img_rel.replace("/", "_")
        dest = Path(OUT_IMG_DIR) / flat_name

        if not dest.exists():
            shutil.copy2(src, dest)

        samples.append(f"{flat_name}\t{label}")

        if (i + 1) % 500 == 0:
            print(f"  {label_key}: processed {i+1}...")

    print(f"  {label_key}: done. {len(samples)} ok, {skipped} skipped.")
    return samples

print("Processing traindata.mat...")
train_samples = process_mat(Path(IIIT_ROOT) / "traindata.mat", "traindata")

print("Processing testdata.mat...")
test_samples  = process_mat(Path(IIIT_ROOT) / "testdata.mat",  "testdata")

all_samples = train_samples + test_samples
random.seed(42)
random.shuffle(all_samples)

split_idx  = int(len(all_samples) * 0.9)
new_train  = all_samples[:split_idx]
new_val    = all_samples[split_idx:]

with open(OUT_TRAIN, "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(new_train))

with open(OUT_VAL, "a", encoding="utf-8") as f:
    f.write("\n" + "\n".join(new_val))

print(f"\nDone.")
print(f"  IIIT5K total   : {len(all_samples)}")
print(f"  Appended train : {len(new_train)}")
print(f"  Appended val   : {len(new_val)}")