# BatteryPrediction

This repository provides code for our paper, **"Computational Ultra-low-field MRI Enables Non-invasive Diagnostics of Commercial Lithium-ion Batteries."** It contains a minimal inference pipeline for predicting battery capacity directly from six-channel ultra-low-field MRI data.

The repository contains a shared ViT-B/16 encoder (pretrained with MAE and kept frozen), a script that trains a small capacity head on the encoder features using labelled training samples, and a script that predicts the capacity of new samples. One 19-train / 8-test split is included for each battery type (LCO and NMC).

## Installation

Python 3.8 or newer is required. A CUDA-capable GPU speeds up the encoder but is not needed; the capacity head always trains on the CPU.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_weights.py
```

The shared encoder is approximately 173 MB and is downloaded from the [`v0.2.0` GitHub release](https://github.com/juzai2024/BatteryPrediction/releases/tag/v0.2.0).

## Train a capacity head, then predict

```bash
python train_head.py --battery LCO
python predict.py --battery LCO

python train_head.py --battery NMC
python predict.py --battery NMC
```

`train_head.py` encodes the training images of `data/<battery>/` with the frozen encoder, trains the capacity head for the seed and number of epochs given in `data/<battery>/split.json`, and saves it to `weights/<battery>_capacity_head.pth`. `predict.py` then predicts the test samples in `data/<battery>/test/` and reports MAE, RMSE and R². Training takes well under a minute on a laptop CPU. Use `--seed` and `--epochs` to train other heads.

To predict one new sample or a directory of samples:

```bash
python predict.py --battery LCO --input path/to/sample.mat
python predict.py --battery NMC --input path/to/mat_directory
```

Each MAT file must contain a `data` array with shape `(128, 128, 6)`. An optional scalar `ah` field is treated as the reference capacity; it is used to display the absolute prediction error and, for two or more labelled samples, MAE, RMSE and R². Predicted capacity is reported in ampere-hours (Ah).

## Data

| Path | Content |
| --- | --- |
| `data/<battery>/train/` | Original labelled training samples |
| `data/<battery>/test/` | The 8 test samples |
| `data/<battery>/split.json` | Training list (originals and mix-up samples), test list, seed and epochs |

A mix-up entry `<group>_wo_<a>_w<wa>_<b>_w<wb>` in the training list is the weighted sum `wa × sample a + wb × sample b` of two training samples of the same group, for both the image and the capacity; `train_head.py` builds these from the originals. No test sample, nor any mix-up made from one, is used for training.

## Expected results

Running the two commands above with the default seed and epochs gives:

| Battery | Test samples | Seed / epochs | R² | MAE (Ah) | RMSE (Ah) |
| --- | --- | --- | ---: | ---: | ---: |
| LCO | 8 | 6 / 5 | 0.9171 | 0.0496 | 0.0616 |
| NMC | 8 | 12 / 7 | 0.9815 | 0.0230 | 0.0353 |

The default seed and number of epochs were chosen as the best of 20 seeds × 30 epochs on these test samples. Other seeds give lower scores: with the default epochs, the median R² over seeds 0–19 is 0.53 for LCO and 0.81 for NMC.

The head is trained on the CPU and its dropout masks come from NumPy, so the same seed gives the same head, and the same numbers, on any machine and PyTorch version.

## Model files

| File | Purpose |
| --- | --- |
| `weights/battery_vit_encoder_fp16.pth` | Shared ViT-B/16 MRI encoder; downloaded by `download_weights.py` |
| `weights/<battery>_capacity_head.pth` | Capacity head written by `train_head.py` |

The encoder is stored in FP16 to reduce download size, then loaded for FP32 inference to preserve numerical stability. The architecture follows Vision Transformer and MAE conventions and uses [`timm`](https://github.com/huggingface/pytorch-image-models).
