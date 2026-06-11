# train.py
import torch
import torch.nn as nn
from src.model.pipeline import OCRPipeline
from src.dataset.loader import get_dataloader

DEVICE    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DATA_ROOT = r"D:\handwritten-ocr\data\raw"
EPOCHS    = 30
BATCH     = 32
LR        = 1e-3


def train_epoch(model, loader, optimizer, ctc_loss):
    model.train()
    total = 0.0
    for imgs, labels, label_lens in loader:
        imgs       = imgs.to(DEVICE)
        labels     = labels.to(DEVICE)
        label_lens = label_lens.to(DEVICE)

        optimizer.zero_grad()
        out = model(imgs)                           # [SeqLen, B, NUM_CLASSES]

        seq_len   = out.shape[0]
        input_lens = torch.full(
            (imgs.shape[0],), seq_len, dtype=torch.long, device=DEVICE
        )

        loss = ctc_loss(out, labels, input_lens, label_lens)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total += loss.item()

    return total / len(loader)


def overfit_test(model, loader, ctc_loss):
    """Step 5 — lock onto one batch for 100 steps. Loss must drop to near zero."""
    print("\n--- Overfit test (100 steps on 1 batch) ---")
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)

    imgs, labels, label_lens = next(iter(loader))
    imgs       = imgs.to(DEVICE)
    labels     = labels.to(DEVICE)
    label_lens = label_lens.to(DEVICE)

    for step in range(100):
        opt.zero_grad()
        out = model(imgs)
        seq_len    = out.shape[0]
        input_lens = torch.full(
            (imgs.shape[0],), seq_len, dtype=torch.long, device=DEVICE
        )
        loss = ctc_loss(out, labels, input_lens, label_lens)
        loss.backward()
        opt.step()
        if step % 10 == 0:
            print(f"  step {step:3d} | loss {loss.item():.4f}")

    print("Loss near 0 = pipeline is wired correctly.\n")


if __name__ == "__main__":
    print(f"Device: {DEVICE}")

    model    = OCRPipeline().to(DEVICE)
    ctc_loss = nn.CTCLoss(blank=0, zero_infinity=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    loader = get_dataloader(DATA_ROOT, split="train", batch_size=BATCH, augment=True, num_workers=0)
    

    
    # Step 5 — verify pipeline first
    overfit_test(model, loader, ctc_loss)

    # Full training
    for epoch in range(EPOCHS):
        loss = train_epoch(model, loader, optimizer, ctc_loss)
        scheduler.step()
        print(f"Epoch {epoch+1:3d}/{EPOCHS} | loss {loss:.4f} | lr {scheduler.get_last_lr()[0]:.5f}")

    torch.save(model.state_dict(), r"D:\handwritten-ocr\model\ocr_model.pth")
    print("Model saved to model/ocr_model.pth")