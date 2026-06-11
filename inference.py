# inference.py
# Run OCR on a single image or a folder of images.

import torch
import sys
from pathlib import Path
from PIL import Image
import torchvision.transforms.functional as TF

from src.model.pipeline import OCRPipeline
from src.dataset.loader import resize_to_fixed_height
from src.utils.charset import decode

DEVICE     = torch.device("cuda" if torch.cuda.is_available() else "cpu")
MODEL_PATH = r"D:\handwritten-ocr\model\ocr_model.pth"
FIXED_HEIGHT = 32


def load_model() -> OCRPipeline:
    model = OCRPipeline().to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    model.eval()
    print(f"Model loaded from {MODEL_PATH}")
    return model


def preprocess(img_path: str) -> torch.Tensor:
    try:
        img = Image.open(img_path).convert("L")
    except Exception:
        img = Image.new("L", (128, 32), color=255)
    img = resize_to_fixed_height(img, FIXED_HEIGHT)
    tensor = TF.to_tensor(img)
    tensor = TF.normalize(tensor, [0.5], [0.5])
    return tensor.unsqueeze(0).to(DEVICE)


def predict(model: OCRPipeline, img_path: str) -> str:
    with torch.no_grad():
        tensor = preprocess(img_path)
        output = model(tensor)              # [SeqLen, 1, NUM_CLASSES]
        # greedy decode — pick highest prob at each timestep
        indices = output.argmax(dim=2)      # [SeqLen, 1]
        indices = indices.squeeze(1).tolist()
        return decode(indices)


def run_folder(model: OCRPipeline, folder: str):
    folder = Path(folder)
    images = list(folder.glob("*.png")) + list(folder.glob("*.jpg"))
    if not images:
        print("No images found.")
        return
    print(f"\nRunning inference on {len(images)} images in {folder}\n")
    for img_path in sorted(images):
        result = predict(model, str(img_path))
        print(f"  {img_path.name:<30} ->  {result}")


if __name__ == "__main__":
    model = load_model()

    if len(sys.argv) < 2:
        # default: run on val images sample
        print("\nUsage:")
        print("  Single image : python inference.py path\\to\\image.png")
        print("  Folder       : python inference.py path\\to\\folder")
        print("\nRunning on a few val samples as demo...\n")

        from src.dataset.loader import OCRDataset
        val_set = OCRDataset(r"D:\handwritten-ocr\data\raw", split="val")
        for i in range(10):
            img_path, true_label = val_set.samples[i]
            predicted = predict(model, str(img_path))
            print(f"  True: {true_label:<20}  Predicted: {predicted}")

    elif Path(sys.argv[1]).is_dir():
        run_folder(model, sys.argv[1])

    else:
        result = predict(model, sys.argv[1])
        print(f"\nPredicted text: {result}")