# BatteryPrediction

This repository provides code for our paper, **"Computational Ultra-low-field MRI Enables Non-invasive Diagnostics of Commercial Lithium-ion Batteries."**

## Installation

Python 3.8 or newer is required. A GPU is optional.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python download_weights.py
```

`download_weights.py` downloads the pretrained encoder (about 173 MB) from the [`v0.2.0` GitHub release](https://github.com/juzai2024/BatteryPrediction/releases/tag/v0.2.0).

## Run

```bash
# LCO
python train_head.py --battery LCO
python predict.py --battery LCO

# NMC
python train_head.py --battery NMC
python predict.py --battery NMC
```

`train_head.py` trains a capacity head on the encoder features of the samples in `data/<battery>/train/`. `predict.py` then predicts the capacity of the samples in `data/<battery>/test/`.

## Predict your own samples

```bash
python predict.py --battery LCO --input path/to/sample.mat
python predict.py --battery NMC --input path/to/mat_directory
```

Each MAT file must contain a `data` array with shape `(128, 128, 6)`. An optional scalar `ah` field gives the reference capacity. Predicted capacity is reported in ampere-hours (Ah).
