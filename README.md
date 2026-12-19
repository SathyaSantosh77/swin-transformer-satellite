# Swin Transformer — Satellite Image Classification

Classifies satellite images into **45 land-use categories** with a Swin Transformer (Liu et al. 2021)
implemented and trained **from scratch in PyTorch** — no pretrained weights.

[![Live demo](https://img.shields.io/badge/Live%20demo-Hugging%20Face%20Space-yellow)](https://huggingface.co/spaces/Sathya77/swin-transformer-satellite)
[![Model](https://img.shields.io/badge/Model-Hugging%20Face-blue)](https://huggingface.co/Sathya77/swin-transformer-satellite)

## Results

Example inputs from `samples/` (NWPU-RESISC45, 256×256):

| airplane | church | intersection | ship |
|---|---|---|---|
| ![airplane](samples/airplane_062.jpg) | ![church](samples/church_031.jpg) | ![intersection](samples/intersection_033.jpg) | ![ship](samples/ship_036.jpg) |


| Property | Value |
|---|---|
| Dataset | NWPU-RESISC45 (45 classes) |
| Test accuracy | 81.2% on 6,300 held-out images |
| Input size | 224×224 |
| Embed dim | 96 (4 stages) |
| Training hardware | RTX 4050 6 GB, mixed precision, AdamW + cosine schedule |

### Per class

Measured with `python evaluate.py path/to/NWPU-RESISC45`; all 45 classes are in
[results/per_class.csv](results/per_class.csv) and the full matrix in [results/confusion.csv](results/confusion.csv).

| Hardest classes | Recall | Most often confused with |
|---|---|---|
| palace | 47.7% | church (24 of 128 images) |
| roundabout | 56.6% | intersection (14 of 152) |
| church | 58.3% | palace (23 of 139) |
| basketball_court | 64.4% | tennis_court (22 of 146) |

The held-out images were also used to follow the accuracy during training, but the published checkpoint is simply the
last epoch, not one picked for its score on them.

## What is implemented

- Shifted-window multi-head self-attention with cyclic shift and attention masks
- Relative position bias
- 4-stage hierarchy with patch merging
- Mixed-precision training loop to fit a 6 GB GPU

## Repository

| File | What it is |
|---|---|
| `Swin_Transformer.ipynb` | Model code and training on NWPU-RESISC45 |
| `Swin_T_hf.ipynb` | Uploading the trained checkpoint to Hugging Face |
| `train.py` | The training recipe as a script |
| `evaluate.py` | Per-class scores and confusions on the test split |
| `classify.py` | Classify images from the command line |
| `swin_satellite/` | The model, prediction and metrics code, with tests in `tests/` |
| `app.py` | Gradio demo (the same app as the live Space) |
| `samples/` | Example satellite images for the demo |

## Run the demo locally

```bash
pip install -r requirements.txt
python app.py
```

Or with Docker:

```bash
docker build -t swin-satellite .
docker run -p 7860:7860 swin-satellite
```

Classify images from the command line:

```bash
python classify.py samples/            # or individual files
```

The trained weights (`swin_resisc45.pth`, 110 MB) are downloaded automatically from
[the Hugging Face model repo](https://huggingface.co/Sathya77/swin-transformer-satellite) on first start.

## Train it yourself

```bash
python train.py path/to/NWPU-RESISC45                  # 20 epochs, the notebook's recipe
python evaluate.py path/to/NWPU-RESISC45               # per-class scores of the published checkpoint
```

The dataset folder needs one sub-folder per class. `--max-steps 5` checks the setup without a full run.

## Classes

airplane, airport, baseball_diamond, basketball_court, beach, bridge, chaparral, church, circular_farmland, cloud,
commercial_area, dense_residential, desert, forest, freeway, golf_course, ground_track_field, harbor,
industrial_area, intersection, island, lake, meadow, medium_residential, mobile_home_park, mountain, overpass,
palace, parking_lot, railway, railway_station, rectangular_farmland, river, roundabout, runway, sea_ice, ship,
snowberg, sparse_residential, stadium, storage_tank, tennis_court, terrace, thermal_power_station, wetland

## Limitations

- Trained from scratch on NWPU-RESISC45 only (no ImageNet pretraining), so classes that look alike (for example
  palace vs church, or basketball vs tennis court) are the most common confusions.
- Images are resized to 224×224; very small objects (storage tanks, ships) lose detail.
- Next steps: pretraining or larger embed dims, and stronger augmentation.

## References

- [Swin Transformer: Hierarchical Vision Transformer using Shifted Windows](https://arxiv.org/abs/2103.14030) — Liu et al. 2021
- NWPU-RESISC45 dataset — Cheng et al. 2017
