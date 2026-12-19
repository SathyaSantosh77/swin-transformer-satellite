"""Preprocessing and top-k prediction for one image."""
import torch
from PIL import Image
from torchvision import transforms

IMAGE_SIZE = 224
TOP_K = 5   # the demo's Label shows the 5 most likely classes

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


@torch.no_grad()
def classify(model, classes, image: Image.Image, k: int = TOP_K) -> dict:
    """Return {class name: probability} for the k most likely classes (all of them if k is larger)."""
    k = min(k, len(classes))
    x = transform(image.convert("RGB")).unsqueeze(0)   # PNGs with alpha or grayscale images
    prob = torch.softmax(model(x), dim=1)
    top_probs, top_idx = prob.topk(k, dim=1)
    return {classes[top_idx[0][i].item()]: float(top_probs[0][i]) for i in range(k)}
