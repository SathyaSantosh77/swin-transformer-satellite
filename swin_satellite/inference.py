"""Loading the trained checkpoint from the Hugging Face Hub."""
import torch
from huggingface_hub import hf_hub_download

from .model import SwinTransformer

MODEL_REPO = "Sathya77/swin-transformer-satellite"
CHECKPOINT = "swin_resisc45.pth"


def load_model(device: str = "cpu"):
    """Return (model in eval mode, list of class names)."""
    checkpoint = torch.load(hf_hub_download(MODEL_REPO, CHECKPOINT), map_location=device,
                            weights_only=True)      # never run code hidden in a downloaded file
    model = SwinTransformer(embed_dim=96, num_classes=checkpoint["num_classes"])
    model.load_state_dict(checkpoint["model_state_dict"])
    return model.to(device).eval(), checkpoint["classes"]
