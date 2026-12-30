"""Pretrain the gravity-aware network on KungfuAthleteBot by removing simulated sensor error.

    python experiments/pretrain.py

Input windows carry a constant offset per joint, frame noise and a tilt of up to 6 degrees. The
target is the standardized token features of the clean window. Weights are saved without readout.
"""

import numpy as np
import torch
import torch.nn as nn

from gravattn.networks import GeometricAttention, average_pairs, rotate_yaw
from gravattn.paths import MODELS, PROCESSED
from gravattn.training import DEVICE, random_tilt

EPOCHS, BATCH_SIZE, LEARNING_RATE = 20, 64, 2e-3
OFFSET_SD, NOISE_SD, MAX_TILT = 0.03, 0.01, 6.0  # units of stature, degrees


def corrupt(x):
    """Clean windows with random heading, and the same windows with simulated error."""
    x = rotate_yaw(x, torch.rand(len(x), device=DEVICE) * 2 * np.pi)
    offset = OFFSET_SD * torch.randn(len(x), 1, 17, 3, device=DEVICE)
    noise = NOISE_SD * torch.randn_like(x)
    return x, random_tilt(x + (offset + noise), MAX_TILT)


def pretrain(train, valid, layers):
    torch.manual_seed(0)
    model = GeometricAttention(layers=layers).to(DEVICE)
    decoder = nn.Linear(64, model.input_norm.num_features).to(DEVICE)

    def features(x):
        return model.features(average_pairs(x))[0]

    with torch.no_grad():
        f = torch.cat([features(x).flatten(0, 1) for x in train[:2000].split(200)])
        mean, sd = f.mean(0), f.std(0) + 1e-3

    def loss(x):
        clean, noisy = corrupt(x)
        with torch.no_grad():
            target = ((features(clean) - mean) / sd).clamp(-5, 5)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            pred = decoder(model.encode(noisy))
        return ((pred.float() - target) ** 2).mean()

    parameters = [*model.parameters(), *decoder.parameters()]
    optimizer = torch.optim.AdamW(parameters, LEARNING_RATE, weight_decay=0.05, fused=True)
    steps = EPOCHS * (len(train) // BATCH_SIZE)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, steps)
    for epoch in range(1, EPOCHS + 1):
        model.train()
        for b in torch.randperm(len(train), device=DEVICE).split(BATCH_SIZE):
            if len(b) < BATCH_SIZE:
                continue
            value = loss(train[b])
            optimizer.zero_grad(set_to_none=True)
            value.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
        if epoch % 5 == 0:
            model.eval()
            with torch.no_grad():
                error = np.mean([loss(x).item() for x in valid.split(200)])
            print(f"layers {layers}, epoch {epoch}: held-out error {error:.3f}", flush=True)
    return {k: v for k, v in model.state_dict().items() if not k.startswith("readout.")}


def main():
    with np.load(PROCESSED / "kungfu.npz") as z:
        X = torch.tensor(z["X"], device=DEVICE)
        held_out = torch.tensor(z["motion"] % 20 == 0, device=DEVICE)
    X = X - X[:, :1, :1]
    MODELS.mkdir(parents=True, exist_ok=True)
    for layers in (2, 3):
        state = pretrain(X[~held_out], X[held_out], layers)
        torch.save(state, MODELS / f"pretrained_L{layers}.pt")


if __name__ == "__main__":
    main()
