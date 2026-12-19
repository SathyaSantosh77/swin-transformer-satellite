"""The train/test split used by the notebook, train.py and evaluate.py."""
import torch
from torch.utils.data import random_split

SPLIT_SEED = 42
TRAIN_FRACTION = 0.8


def split(dataset):
    """(train, test): the same 80/20 split every time, so test images are never trained on."""
    train_size = int(TRAIN_FRACTION * len(dataset))
    generator = torch.Generator().manual_seed(SPLIT_SEED)
    return random_split(dataset, [train_size, len(dataset) - train_size], generator=generator)
