"""Measure the published checkpoint on the NWPU-RESISC45 test split used in training.

Usage:
    python evaluate.py path/to/NWPU-RESISC45 [--output results]

The folder must hold one sub-folder per class. The split is the notebook's: 80/20 with seed 42, so the 6,300 test
images were not trained on. Writes per_class.csv (recall, precision, F1) and confusion.csv to the output folder.
"""
import argparse
import csv
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets

from swin_satellite.evaluation import confusion_matrix, per_class_report, top_confusions
from swin_satellite.inference import load_model
from swin_satellite.predict import transform

SPLIT_SEED = 42
TRAIN_FRACTION = 0.8


def test_split(dataset):
    """The 20% of the images that the notebook held out."""
    train_size = int(TRAIN_FRACTION * len(dataset))
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    return random_split(dataset, [train_size, len(dataset) - train_size], generator=generator)[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("data", help="NWPU-RESISC45 folder with one sub-folder per class")
    parser.add_argument("--output", default="results")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    model, classes = load_model(device=args.device)
    dataset = datasets.ImageFolder(args.data, transform=transform)
    if dataset.classes != list(classes):
        raise SystemExit("The class folders do not match the classes the model was trained on")
    labels, predictions = [], []
    with torch.no_grad():
        for images, batch_labels in DataLoader(test_split(dataset), batch_size=args.batch_size):
            predictions += model(images.to(args.device)).argmax(1).cpu().tolist()
            labels += batch_labels.tolist()

    matrix = confusion_matrix(labels, predictions, len(classes))
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    report = per_class_report(matrix, classes)
    with open(output / "per_class.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(report[0]))
        writer.writeheader()
        writer.writerows(report)
    with open(output / "confusion.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["true \\ predicted", *classes])
        writer.writerows([name, *row] for name, row in zip(classes, matrix.tolist()))

    print(f"accuracy {matrix.diagonal().sum() / matrix.sum():.2%} on {matrix.sum()} test images")
    print("most common confusions:")
    for true, predicted, count in top_confusions(matrix, classes):
        print(f"  {true} -> {predicted}: {count}")


if __name__ == "__main__":
    main()
