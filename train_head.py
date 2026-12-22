#!/usr/bin/env python3
"""Train an LCO or NMC capacity head on the frozen encoder, using the training split.

The encoder stays frozen: its class-token features are computed once for every
training image, then a small MLP head is trained on them with
MSE + 0.1 x label-weighted cosine contrastive loss (AdamW, lr 1e-4, StepLR(10, 0.1),
batch 5). The training list in data/<battery>/split.json holds original samples and
mix-up samples; a mix-up name `<group>_wo_<a>_w<wa>_<b>_w<wb>` stands for
wa * sample a + wb * sample b (image and capacity), built here from the originals.

The head is trained on the CPU, and its dropout masks are drawn from NumPy's
RandomState rather than torch, so that a given seed gives the same head on every
machine and PyTorch version (torch draws different dropout masks on CPU and GPU and
across versions).
"""

import argparse
import json
import re
from pathlib import Path

import numpy as np
import scipy.io as sio
import torch
import torch.nn.functional as F

from battery_model import CapacityHead
from predict import DEFAULT_ENCODER, PROJECT_ROOT, choose_device, load_encoder


MIXUP_NAME = re.compile(r"^(.*)_wo_(\d+)_w(0\.\d+)_(\d+)_w(0\.\d+)\.mat$")


def load_mat(path):
    sample = sio.loadmat(path)
    return np.asarray(sample["data"], dtype=np.float64), float(np.asarray(sample["ah"]).reshape(-1)[0])


def build_training_set(names, train_dir):
    """Images (N, 6, 128, 128) float32 and capacities (N,) for the training list."""

    cache = {}

    def original(name):
        if name not in cache:
            path = train_dir / name
            if not path.exists():
                raise FileNotFoundError(f"Training sample not found: {path}")
            cache[name] = load_mat(path)
        return cache[name]

    images, labels = [], []
    for name in names:
        match = MIXUP_NAME.match(name)
        if match:
            group, a, weight_a, b, weight_b = match.groups()
            data_a, ah_a = original(f"{group}_wo_{a}.mat")
            data_b, ah_b = original(f"{group}_wo_{b}.mat")
            data = float(weight_a) * data_a + float(weight_b) * data_b
            ah = float(weight_a) * ah_a + float(weight_b) * ah_b
        else:
            data, ah = original(name)
        images.append(data.astype(np.float32).transpose(2, 0, 1))
        labels.append(ah)
    return torch.from_numpy(np.stack(images)), np.asarray(labels, dtype=np.float32)


@torch.inference_mode()
def encode(encoder, images, device, batch_size=32):
    features = [encoder(images[i:i + batch_size].to(device)).cpu() for i in range(0, len(images), batch_size)]
    return torch.cat(features).float()


def contrastive_loss(projection, labels, alpha=10.0):
    similarity = F.cosine_similarity(projection.unsqueeze(1), projection.unsqueeze(0), dim=-1)
    label_difference = torch.abs(labels.unsqueeze(1) - labels.unsqueeze(0))
    weights = torch.exp(-alpha * label_difference)
    mask = torch.eye(len(labels), dtype=torch.bool)
    similarity = similarity.masked_fill(mask, 0.0)
    weights = weights.masked_fill(mask, 0.0)
    return ((1 - similarity) * weights).sum() / (weights.sum() + 1e-6)


def forward_train(head, features, rng):
    """CapacityHead.forward in training mode, with a dropout mask drawn from `rng`."""

    hidden = head.relu(head.fc1(features))
    keep = torch.from_numpy(rng.random_sample(hidden.shape) >= head.drop.p)
    hidden = hidden * keep / (1 - head.drop.p)
    return head.reg_head(hidden), F.normalize(head.proj_head(hidden), dim=-1)


def train(features, labels, seed, epochs, batch_size=5, contrastive_weight=0.1, on_epoch=None):
    """Train on the CPU; returns the head after `epochs` epochs.

    on_epoch(epoch, head) is called after each epoch with the head in eval mode.
    """

    torch.manual_seed(seed)
    rng = np.random.RandomState(seed)
    head = CapacityHead(input_dim=features.shape[1])
    optimizer = torch.optim.AdamW(head.parameters(), lr=1e-4)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.1)
    generator = torch.Generator().manual_seed(seed)
    targets = torch.from_numpy(labels).unsqueeze(1)
    count = len(features)
    for epoch in range(1, epochs + 1):
        head.train()
        order = torch.randperm(count, generator=generator)
        for start in range(0, count - batch_size + 1, batch_size):  # drop the last partial batch
            index = order[start:start + batch_size]
            prediction, projection = forward_train(head, features[index], rng)
            target = targets[index]
            loss = F.mse_loss(prediction, target) + contrastive_weight * contrastive_loss(projection, target)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scheduler.step()
        head.eval()
        if on_epoch is not None:
            on_epoch(epoch, head)
    return head


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--battery", required=True, choices=["LCO", "NMC"])
    parser.add_argument("--data-dir", type=Path, help="Default: data/<battery>.")
    parser.add_argument("--encoder", type=Path, default=DEFAULT_ENCODER)
    parser.add_argument("--seed", type=int, help="Default: the seed in split.json.")
    parser.add_argument("--epochs", type=int, help="Default: the epochs in split.json.")
    parser.add_argument("--output", type=Path, help="Default: weights/<battery>_capacity_head.pth.")
    parser.add_argument("--device", default="auto", help="Device for the encoder; the head trains on the CPU.")
    args = parser.parse_args()

    battery = args.battery.upper()
    data_dir = args.data_dir or PROJECT_ROOT / "data" / battery
    output = args.output or PROJECT_ROOT / "weights" / f"{battery.lower()}_capacity_head.pth"
    split = json.loads((data_dir / "split.json").read_text())
    seed = split["seed"] if args.seed is None else args.seed
    epochs = split["epochs"] if args.epochs is None else args.epochs
    sources = set()
    for name in split["train"]:
        match = MIXUP_NAME.match(name)
        sources.update([f"{match[1]}_wo_{match[2]}.mat", f"{match[1]}_wo_{match[4]}.mat"] if match else [name])
    overlap = sources & set(split["test"])
    if overlap:
        raise ValueError(f"Test samples appear in the training list: {sorted(overlap)}")

    device = choose_device(args.device)
    images, labels = build_training_set(split["train"], data_dir / "train")
    original_entries = [name for name in split["train"] if not MIXUP_NAME.match(name)]
    print(f"{battery}: {len(images)} training images ({len(original_entries)} original entries from "
          f"{len(set(original_entries))} samples, {len(images) - len(original_entries)} mix-up); "
          f"encoding on {device}", flush=True)
    encoder = load_encoder(args.encoder, device)
    features = encode(encoder, images, device)
    head = train(features, labels, seed, epochs)
    with torch.inference_mode():
        fitted = head(features)[0].reshape(-1).numpy()
    print(f"Trained seed {seed}, {epochs} epochs on the CPU; training MAE {np.abs(fitted - labels).mean():.4f} Ah")

    output.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "format_version": 2,
        "battery_type": battery,
        "feature": "cls",
        "model_kwargs": {"input_dim": features.shape[1]},
        "state_dict": head.state_dict(),
        "metadata": {"seed": seed, "epochs": epochs, "num_train_images": len(images)},
    }, output)
    print(f"Saved {output}\nNext: python predict.py --battery {battery}")


if __name__ == "__main__":
    main()
