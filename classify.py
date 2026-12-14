"""Classify satellite images from the command line.

Usage:
    python classify.py samples/ship_036.jpg samples/church_031.jpg
    python classify.py samples/            # every .jpg/.png in a folder
"""
import argparse
from pathlib import Path

from PIL import Image

from swin_satellite.inference import load_model
from swin_satellite.predict import classify


def image_paths(args):
    for arg in args:
        p = Path(arg)
        if p.is_dir():
            yield from sorted(q for q in p.iterdir() if q.suffix.lower() in {".jpg", ".jpeg", ".png"})
        else:
            yield p


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("paths", nargs="+", help="image files or folders")
    parser.add_argument("-k", type=int, default=3, help="how many classes to show per image")
    args = parser.parse_args()
    model, classes = load_model()
    for path in image_paths(args.paths):
        result = classify(model, classes, Image.open(path), k=args.k)
        print(f"{path.name}: " + ", ".join(f"{name} {p:.1%}" for name, p in result.items()))


if __name__ == "__main__":
    main()
