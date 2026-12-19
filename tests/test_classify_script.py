import torch
from PIL import Image

import classify


class Fixed(torch.nn.Module):
    def forward(self, x):
        return torch.tensor([[1.0, 2.0]])


def test_a_bad_file_does_not_stop_the_others(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(classify, "load_model", lambda: (Fixed(), ["ship", "church"]))
    (tmp_path / "broken.png").write_bytes(b"not an image")
    Image.new("RGB", (8, 8)).save(tmp_path / "ok.png")
    classify.main([str(tmp_path), str(tmp_path / "missing.png"), "-k", "1"])
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == "broken.png: not a readable image"
    assert lines[1].startswith("ok.png: church")
    assert lines[2] == "missing.png: file not found"
