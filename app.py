"""Gradio demo: classify a satellite image into one of 45 NWPU-RESISC45 land-use classes.

The Swin Transformer is defined in this file (shifted-window attention, relative position bias, patch merging);
the trained checkpoint `swin_resisc45.pth` is downloaded from the Hugging Face Hub on first start.
"""
import torch
import gradio as gr
from torchvision import transforms
from huggingface_hub import hf_hub_download
import torch.nn as nn
import math

from swin_satellite.model import SwinTransformer


      


MODEL_REPO = "Sathya77/swin-transformer-satellite"

checkpoint = torch.load(
    hf_hub_download(MODEL_REPO, "swin_resisc45.pth"),
    map_location='cpu'
)

model = SwinTransformer(
    embed_dim   = 96,
    num_classes = checkpoint['num_classes']
)
model.load_state_dict(checkpoint['model_state_dict'])
model.eval()

classes = checkpoint['classes']


transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225]),
])


def predict(image):
    x = transform(image).unsqueeze(0)
    with torch.no_grad():
        out  = model(x)
        prob = torch.softmax(out, dim=1)
    top3_probs, top3_idx = prob.topk(3, dim=1)
    return {
        classes[top3_idx[0][i].item()]: float(top3_probs[0][i])
        for i in range(3)
    }



#gradio for hugging_face

import gradio as gr

with gr.Blocks(theme=gr.themes.Soft(), title="Swin Transformer") as demo:

    gr.Markdown("""
    # 🛰️ Swin Transformer — Satellite Image Classification
    Trained on NWPU-RESISC45 | 45 land use categories | 82% test accuracy
    
    > Upload a satellite image or click an example below to classify it.
    """)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(
                type="pil",
                label="Input Satellite Image",
                height=500
            )
            with gr.Row():
                clear_btn  = gr.Button("Clear",  variant="secondary")
                submit_btn = gr.Button("Classify ✈️", variant="primary")

        with gr.Column(scale=1):
            label_output = gr.Label(
                num_top_classes=5,      # show top 5 instead of 3
                label="Predictions"
            )

    gr.Markdown("### 📷 Example Images")
    gr.Examples(
        examples=[
            "samples/airplane_062.jpg",
            "samples/airport_048.jpg",
            "samples/baseball_diamond_047.jpg",
            "samples/bridge_047.jpg",
            "samples/chaparral_045.jpg",
            "samples/church_031.jpg",
            "samples/desert_062.jpg",
            "samples/golf_course_062.jpg",
            "samples/intersection_033.jpg",
            "samples/medium_residential_073.jpg",
            "samples/palace_090.jpg",
            "samples/ship_036.jpg",
        ],
        inputs=image_input,
        cache_examples=False
    )

    gr.Markdown("""
    ---
    ### 📊 About this model
    | Property | Value |
    |---|---|
    | Architecture | Swin Transformer (full 4 stages) |
    | Dataset | NWPU-RESISC45 |
    | Classes | 45 land use categories |
    | Test Accuracy | 82% |
    | Framework | PyTorch |
    
    ### 📄 References
    - [Swin Transformer Paper](https://arxiv.org/abs/2103.14030) — Liu et al. 2021
    - [NWPU-RESISC45 Dataset](https://www.tensorflow.org/datasets/catalog/resisc45)
    """)

    # button actions
    submit_btn.click(fn=predict, inputs=image_input, outputs=label_output)
    clear_btn.click(fn=lambda: (None, None), outputs=[image_input, label_output])

if __name__ == "__main__":
    demo.launch()