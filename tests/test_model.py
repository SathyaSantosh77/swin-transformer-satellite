import torch

from swin_satellite.model import SwinTransformer


def test_one_score_per_class():
    model = SwinTransformer(num_classes=45).eval()
    with torch.no_grad():
        out = model(torch.rand(2, 3, 224, 224))
    assert out.shape == (2, 45)


def test_parameter_count_is_swin_tiny_sized():
    params = sum(p.numel() for p in SwinTransformer(num_classes=45).parameters())
    assert 25e6 < params < 31e6          # README: ~28M
