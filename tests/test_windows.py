import torch

from swin_satellite.model import window_partition, window_reverse


def test_partition_then_reverse_gives_back_the_input():
    x = torch.rand(2, 14, 14, 8)
    windows = window_partition(x, 7)
    assert windows.shape == (2 * 4, 7, 7, 8)
    assert torch.equal(window_reverse(windows, 7, 14, 14), x)
