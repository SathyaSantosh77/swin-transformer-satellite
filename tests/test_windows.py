import torch

from swin_satellite.model import SwinBlock, window_partition, window_reverse


def test_partition_then_reverse_gives_back_the_input():
    x = torch.rand(2, 14, 14, 8)
    windows = window_partition(x, 7)
    assert windows.shape == (2 * 4, 7, 7, 8)
    assert torch.equal(window_reverse(windows, 7, 14, 14), x)


def test_the_shift_mask_moves_with_the_model_but_is_not_saved():
    block = SwinBlock(dim=12, res=(14, 14), heads=3, win=7, shift=3)
    assert "mask" in dict(block.named_buffers())
    assert "mask" not in block.state_dict()          # old checkpoints still load


def test_shifted_windows_only_mix_neighbouring_pixels():
    """After the cyclic shift, the last window holds pixels from opposite image edges; the mask must separate them."""
    block = SwinBlock(dim=12, res=(14, 14), heads=3, win=7, shift=3).eval()
    x = torch.zeros(1, 196, 12)
    changed = x.clone()
    changed[0, 0] = torch.randn(12)                  # top-left pixel
    with torch.no_grad():
        difference = (block(changed) - block(x)).abs().sum(-1).view(14, 14)
    assert difference[0, 0] > 0
    assert difference[13, 13] < 1e-5 and difference[0, 13] < 1e-5
