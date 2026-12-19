"""Train the Swin Transformer from scratch on NWPU-RESISC45 with the notebook's recipe.

Usage:
    python train.py path/to/NWPU-RESISC45 [--output swin_resisc45.pth]
    python train.py path/to/NWPU-RESISC45 --max-steps 5      # quick check that everything runs

AdamW (3e-4, weight decay 0.05), 3 warm-up epochs then cosine decay, label smoothing 0.1, gradient clipping and mixed
precision, 20 epochs. Saves the last epoch in the format that swin_satellite.inference.load_model reads.
"""
import argparse
import math

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torchvision import datasets

from swin_satellite.data import split
from swin_satellite.model import SwinTransformer
from swin_satellite.predict import transform

WARMUP_EPOCHS = 3


def lr_factor(epoch: int, epochs: int, warmup: int = WARMUP_EPOCHS) -> float:
    """Learning-rate multiplier: linear warm-up to 1, then cosine decay to 0 at `epochs`."""
    if epoch < warmup:
        return (epoch + 1) / warmup
    return 0.5 * (1 + math.cos(math.pi * (epoch - warmup) / max(1, epochs - warmup)))


@torch.no_grad()
def accuracy(model, loader, device: str) -> float:
    model.eval()
    correct = total = 0
    for images, labels in loader:
        correct += (model(images.to(device)).argmax(1).cpu() == labels).sum().item()
        total += len(labels)
    return correct / total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="NWPU-RESISC45 folder with one sub-folder per class")
    parser.add_argument("--output", default="swin_resisc45.pth")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=None, help="stop after this many batches, without testing")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dataset = datasets.ImageFolder(args.data, transform=transform)
    train_set, test_set = split(dataset)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=args.workers)
    test_loader = DataLoader(test_set, batch_size=64, num_workers=args.workers)

    model = SwinTransformer(num_classes=len(dataset.classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.05)
    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda epoch: lr_factor(epoch, args.epochs))
    scaler = torch.amp.GradScaler(device, enabled=device == "cuda")
    loss_fn = nn.CrossEntropyLoss(label_smoothing=0.1)

    def save():
        torch.save({"model_state_dict": model.state_dict(), "classes": dataset.classes,
                    "num_classes": len(dataset.classes), "embed_dim": 96}, args.output)
        print(f"saved {args.output}")

    step = 0
    for epoch in range(args.epochs):
        model.train()
        running_loss = 0.0
        for images, labels in train_loader:
            with torch.autocast(device, enabled=device == "cuda"):
                loss = loss_fn(model(images.to(device)), labels.to(device))
            optimizer.zero_grad()
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            scaler.step(optimizer)
            scaler.update()
            running_loss += loss.item()
            step += 1
            if step == args.max_steps:
                print(f"stopped after {step} steps, loss {loss.item():.3f}")
                return save()
        scheduler.step()
        print(f"epoch {epoch + 1}/{args.epochs}: loss {running_loss / len(train_loader):.4f}, "
              f"test accuracy {accuracy(model, test_loader, device):.2%}")
    save()


if __name__ == "__main__":
    main()
