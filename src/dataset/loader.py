import os
from pathlib import Path

import torch
from torch.utils.data import Dataset, DataLoader
from PIL import Image
import torchvision.transforms.functional as TF

from src.utils.charset import encode

FIXED_HEIGHT = 32


def resize_to_fixed_height(img: Image.Image, height: int = FIXED_HEIGHT) -> Image.Image:
    """Resize image to a fixed height while preserving aspect ratio."""
    w, h = img.size
    new_w = max(1, int(w * height / h))
    return img.resize((new_w, height), Image.BICUBIC)


class OCRDataset(Dataset):
    def __init__(self, root: str, split: str = "train", augment: bool = False):
        self.img_dir = Path(root) / "images"
        self.augment = augment
        self.samples: list[tuple[Path, str]] = []

        label_file = Path(root) / f"{split}_labels.txt"
        if not label_file.exists():
            raise FileNotFoundError(
                f"Label file not found: {label_file}\n"
                "Expected format per line:  filename.png<TAB>ground truth text"
            )

        with open(label_file, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line or line.startswith("#"):
                    continue
                parts = line.split("\t", 1)
                if len(parts) != 2:
                    continue
                fname, label = parts
                img_path = self.img_dir / fname
                if img_path.exists():
                    self.samples.append((img_path, label))

        print(f"[OCRDataset] {split}: {len(self.samples)} samples loaded from {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor, int]:
        img_path, label = self.samples[idx]

        try:
            img = Image.open(img_path).convert("L")
        except Exception:
            img = Image.new("L", (128, 32), color=255)

        # --- fixed-height resize ---
        img = resize_to_fixed_height(img, FIXED_HEIGHT)

        # --- augmentation ---
        if self.augment:
            import torchvision.transforms as T
            aug = T.Compose([
                T.RandomAffine(degrees=2, translate=(0.02, 0.02), shear=2),
                T.GaussianBlur(kernel_size=3, sigma=(0.1, 0.5)),
            ])
            img = aug(img)

        # --- to tensor, normalize to [-1, 1] ---
        tensor = TF.to_tensor(img)
        tensor = TF.normalize(tensor, [0.5], [0.5])

        # --- encode label ---
        encoded = torch.tensor(encode(label), dtype=torch.long)
        label_len = len(encoded)

        return tensor, encoded, label_len


def collate_fn(
    batch: list[tuple[torch.Tensor, torch.Tensor, int]]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    images, labels, label_lens = zip(*batch)

    max_w = max(img.shape[2] for img in images)

    padded_imgs = []
    for img in images:
        pad_w = max_w - img.shape[2]
        padded = torch.nn.functional.pad(img, (0, pad_w))
        padded_imgs.append(padded)

    img_batch        = torch.stack(padded_imgs, dim=0)
    label_tensor     = torch.cat(labels)
    label_len_tensor = torch.tensor(label_lens, dtype=torch.long)

    return img_batch, label_tensor, label_len_tensor


def get_dataloader(
    root: str,
    split: str = "train",
    batch_size: int = 16,
    augment: bool = False,
    num_workers: int = 0,
) -> DataLoader:
    dataset = OCRDataset(root, split=split, augment=augment)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=(split == "train"),
        collate_fn=collate_fn,
        num_workers=num_workers,
        pin_memory=False,
    )
