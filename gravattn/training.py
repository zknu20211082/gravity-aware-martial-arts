"""Training and prediction for the networks."""

import numpy as np
import torch
import torch.nn.functional as F

from gravattn.networks import build
from gravattn.paths import MODELS, PROCESSED

DEVICE = "cuda"
MAX_TILT_AUGMENTATION = 15.0

torch.set_float32_matmul_precision("high")


class ClipData:
    """Clips of one data set. With optical=True the optical joints are used as input."""

    def __init__(self, name, optical=False):
        with np.load(PROCESSED / f"{name}.npz") as z:
            self.X = torch.tensor(z["X_optical" if optical else "X"], device=DEVICE)
            self.technique = torch.tensor(z["technique"], device=DEVICE)
            self.side = torch.tensor(z["side"], device=DEVICE)
            self.value = z["value"]
            self.participant = z["participant"]
            self.clip = z["clip"]
        self.X -= self.X[:, :1, :1].clone()

    def select(self, participants):
        return np.flatnonzero(np.isin(self.participant, participants))


def tilt_matrix(degrees, azimuth):
    a = np.radians(degrees)
    x, y = np.cos(azimuth), np.sin(azimuth)
    K = np.array([[0, 0, y], [0, 0, -x], [-y, x, 0]])
    R = np.eye(3) + np.sin(a) * K + (1 - np.cos(a)) * K @ K
    return torch.tensor(R, dtype=torch.float32, device=DEVICE)


def random_tilt(X, max_degrees):
    """Rotate each clip about a random horizontal axis through the pelvis of its first frame."""
    B = len(X)
    a = torch.rand(B, device=X.device) * np.radians(max_degrees)
    phi = torch.rand(B, device=X.device) * 2 * np.pi
    x, y = torch.cos(phi), torch.sin(phi)
    o = torch.zeros_like(x)
    K = torch.stack([o, o, y, o, o, -x, -y, x, o], -1).view(B, 3, 3)
    eye = torch.eye(3, device=X.device)
    R = eye + torch.sin(a)[:, None, None] * K + (1 - torch.cos(a))[:, None, None] * K @ K
    origin = X[:, :1, :1]
    return torch.einsum("bij,btkj->btki", R, X - origin) + origin


def fit(data, method, index, layers, lr, seed, epochs, batch_size=64):
    """Train one network on the clips in index. Returns the network and the target scaling."""
    torch.manual_seed(seed)
    model = build(method, layers=layers).to(DEVICE)
    if method == "ours_pre":
        state = torch.load(MODELS / f"pretrained_L{layers}.pt", map_location=DEVICE)
        model.load_state_dict(state, strict=False)

    value = data.value[index]
    present = np.isfinite(value).any(0)
    mean, sd = np.zeros(value.shape[1]), np.ones(value.shape[1])
    mean[present] = np.nanmean(value[:, present], 0)
    sd[present] = np.nanstd(value[:, present], 0)
    sd[sd == 0] = 1
    target = torch.tensor((value - mean) / sd, dtype=torch.float32, device=DEVICE)
    known = target.isfinite()
    target = target.nan_to_num()

    index = torch.tensor(index, device=DEVICE)
    steps = max(1, len(index) // batch_size)
    optimizer = torch.optim.AdamW(model.parameters(), lr, weight_decay=0.05, fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, lr, epochs * steps, pct_start=0.2)
    model.train()
    for _ in range(epochs):
        order = torch.randperm(len(index), device=DEVICE)
        for step in range(steps):
            b = order[step * batch_size : (step + 1) * batch_size]
            x = data.X[index[b]]
            if method == "ours_tiltaug":
                x = random_tilt(x, MAX_TILT_AUGMENTATION)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(x, data.technique[index[b]], data.side[index[b]])
            loss = F.huber_loss(out.float(), target[b], reduction="none")[known[b]].mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
    return model.eval(), mean, sd


@torch.no_grad()
def predict(data, model, mean, sd, index, rotation=None, batch_size=256):
    """Predicted measures for the clips in index, optionally after rotating the recordings."""
    index = torch.tensor(index, device=DEVICE)
    out = []
    for b in index.split(batch_size):
        x = data.X[b] if rotation is None else data.X[b] @ rotation.T
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out.append(model(x, data.technique[b], data.side[b]).float())
    return torch.cat(out).cpu().numpy() * sd + mean


def save_model(path, model, layers, mean, sd, test):
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"state": model.state_dict(), "layers": layers, "mean": mean, "sd": sd, "test": test}, path
    )


def load_models(data_name, method):
    """Yield (fold, seed, network, checkpoint) for all saved models of a method."""
    for path in sorted(MODELS.glob(f"{data_name}_{method}_f*_s*.pt")):
        fold, seed = path.stem.rsplit("_", 2)[1:]
        checkpoint = torch.load(path, map_location=DEVICE, weights_only=False)
        model = build(method, layers=checkpoint["layers"]).to(DEVICE).eval()
        model.load_state_dict(checkpoint["state"])
        yield int(fold[1:]), int(seed[1:]), model, checkpoint
