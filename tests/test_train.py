import pytest

from train import lr_factor


def test_warm_up_then_cosine_decay_to_zero():
    assert [lr_factor(e, 20) for e in range(3)] == pytest.approx([1 / 3, 2 / 3, 1.0])
    decay = [lr_factor(e, 20) for e in range(3, 21)]
    assert decay[0] == 1.0 and decay == sorted(decay, reverse=True)
    assert decay[-1] == pytest.approx(0.0)
