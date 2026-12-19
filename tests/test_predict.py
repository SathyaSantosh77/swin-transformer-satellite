import torch
from PIL import Image

from swin_satellite.predict import TOP_K, classify


class Fixed(torch.nn.Module):
    """Stand-in model that always returns the same scores."""
    def forward(self, x):
        return torch.tensor([[0.1, 3.0, 2.0, 0.5, 1.0, 0.0]]).expand(x.shape[0], -1)


CLASSES = ["a", "b", "c", "d", "e", "f"]


def test_top_k_is_sorted_and_named():
    result = classify(Fixed(), CLASSES, Image.new("RGB", (300, 200)))
    assert list(result) == ["b", "c", "e", "d", "a"][:TOP_K]
    assert all(x >= y for x, y in zip(result.values(), list(result.values())[1:]))


def test_asking_for_more_classes_than_exist_returns_all():
    assert len(classify(Fixed(), CLASSES, Image.new("RGB", (64, 64)), k=50)) == len(CLASSES)


def test_rgba_and_grayscale_images_work():
    for mode in ("RGBA", "L"):
        assert len(classify(Fixed(), CLASSES, Image.new(mode, (64, 64)), k=2)) == 2
