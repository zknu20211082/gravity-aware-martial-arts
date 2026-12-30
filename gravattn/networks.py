"""Networks compared in the study.

Input X has shape (batch, 64 frames, 17 joints, 3), z-up, divided by stature. The labels
technique and side have shape (batch,). Every network returns one value per rule code.

GeometricAttention  attention weights computed from bone directions, bone heights and time.
                    With gravity=False all quantities that refer to the vertical are removed,
                    which gives the rotation-invariant model B5.
CoordinateTransformer  dot-product attention on joint coordinates (B1, B2, B3).
GraphNetwork        compact ST-GCN (B4a) and CTR-GCN (B4b).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from gravattn.geometry import BONES as _BONES

BONES = torch.tensor(_BONES, dtype=torch.long)
N_BONES, N_JOINTS = 14, 17
FEET = [13, 14, 15, 16]
N_INVARIANT = 1 + N_BONES + N_JOINTS + 5
N_GRAVITY = 5


def average_pairs(X):
    """Average adjacent frames: 64 frames become 32 time steps."""
    return 0.5 * (X[:, 0::2] + X[:, 1::2]) if X.shape[1] >= 32 else X


def bone_directions(X):
    v = X[:, :, BONES[:, 1]] - X[:, :, BONES[:, 0]]
    length = v.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    return v / length, length


def invariant_features(X, d, length):
    """Token features that do not change when the whole recording is rotated or translated."""
    B, T = X.shape[:2]
    end = X[:, :, BONES[:, 1]]
    cosines = d @ d.transpose(-1, -2)
    distances = torch.cdist(end.flatten(0, 1), X.flatten(0, 1)).view(B, T, N_BONES, N_JOINTS)
    step = torch.zeros_like(length)
    pelvis_step = torch.zeros(B, T, 1, 1, device=X.device)
    if T > 1:
        step[:, 1:] = (end[:, 1:] - end[:, :-1]).norm(dim=-1, keepdim=True)
        pelvis_step[:, 1:] = (X[:, 1:, :1] - X[:, :-1, :1]).norm(dim=-1, keepdim=True)
    pelvis_travel = (X[:, :, :1] - X[:, :1, :1]).norm(dim=-1, keepdim=True)
    t = torch.linspace(0, 1, T, device=X.device).view(1, T, 1, 1).expand(B, T, N_BONES, 1)
    shared = [z.expand(-1, -1, N_BONES, -1) for z in (pelvis_step, pelvis_travel)]
    return torch.cat([length, cosines, distances, step, *shared, t, t * t], -1)


def gravity_features(X, d):
    """Token features that refer to the vertical and are invariant under yaw."""
    z = X[..., 2]
    floor = z[:, :, FEET].amin((1, 2)).view(-1, 1, 1)
    top, bottom = z[:, :, BONES[:, 1]] - floor, z[:, :, BONES[:, 0]] - floor
    pelvis = z[:, :, :1] - floor
    rise = torch.zeros_like(top)
    if X.shape[1] > 1:
        rise[:, 1:] = top[:, 1:] - top[:, :-1]
    return torch.stack([d[..., 2], top, bottom, pelvis.expand_as(top), rise], -1)


class Readout(nn.Module):
    """One attention query per rule code, conditioned on technique and side.

    The linear map has two outputs per code, a deviation logit and the continuous measure. The
    study uses the measure only.
    """

    def __init__(self, dim, n_codes, n_techniques):
        super().__init__()
        self.technique = nn.Embedding(n_techniques, dim)
        self.side = nn.Embedding(2, dim)
        self.query = nn.Parameter(torch.randn(n_codes, dim) / math.sqrt(dim))
        self.key = nn.Linear(dim, dim)
        self.norm = nn.LayerNorm(dim)
        self.weight = nn.Parameter(torch.randn(n_codes, 2, 2 * dim) * 0.01)
        self.bias = nn.Parameter(torch.zeros(n_codes, 2))

    def forward(self, h, technique, side):
        c = self.technique(technique) + self.side(side)
        h = self.norm(h)
        a = torch.einsum("bnd,cd->bcn", self.key(h + c[:, None]), self.query).softmax(-1)
        pooled = a @ h
        pooled = torch.cat([pooled, c[:, None].expand_as(pooled)], -1)
        out = torch.einsum("bcd,cod->bco", pooled, self.weight) + self.bias
        return out[..., 1]


class GeometricBlock(nn.Module):
    """Attention with weights

    w_ab ~ exp(-|d_a - d_b|^2 / tau1 - (z_a - z_b)^2 / tau2 - (t_a - t_b)^2 / tau3 + b[j_a, j_b])

    where d is the bone direction, z = d . e_z, t the time and j the bone index.
    """

    def __init__(self, dim, heads, gravity, use_time):
        super().__init__()
        self.heads, self.gravity, self.use_time = heads, gravity, use_time
        r = torch.linspace(0, 1, heads)
        self.log_tau1 = nn.Parameter(torch.log(0.25 * 8**r))
        self.log_tau2 = nn.Parameter(torch.log(0.05 * 20**r))
        self.log_tau3 = nn.Parameter(torch.log(0.002 * 100**r))
        self.bone_bias = nn.Parameter(torch.zeros(heads, N_BONES, N_BONES))
        self.value, self.out = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = nn.Sequential(nn.Linear(dim, 2 * dim), nn.GELU(), nn.Linear(2 * dim, dim))
        self.dropout = nn.Dropout(0.1)

    def weights(self, D1, D2, D3):
        """Attention weights from the squared distances between tokens."""
        T = D1.shape[-1] // N_BONES
        s = self.bone_bias.repeat(1, T, T)[None]
        s = s - D1[:, None] * torch.exp(-self.log_tau1).view(1, -1, 1, 1)
        if self.gravity:
            s = s - D2[:, None] * torch.exp(-self.log_tau2).view(1, -1, 1, 1)
        if self.use_time:
            s = s - D3 * torch.exp(-self.log_tau3).view(1, -1, 1, 1)
        return s.softmax(-1)

    def attend(self, v, d, z, t):
        """Same weights as weights(), written as inner products of queries and keys.

        The squared distances are expanded. Terms that depend on the query only cancel in the
        softmax, so the memory-efficient attention kernel of PyTorch can be used.
        """
        B, n, H = d.shape[0], d.shape[1], self.heads
        T = n // N_BONES

        def scale(log_tau):
            return math.sqrt(2) * torch.exp(-0.5 * log_tau).view(1, H, 1, 1)

        q = [d[:, None] * scale(self.log_tau1)]
        k = [q[0]]
        key_term = d.new_zeros(B, H, n, 1)
        if self.gravity:
            q.append(z[:, None, :, None] * scale(self.log_tau2))
            k.append(q[-1])
            key_term = key_term - (z[:, None, :, None] ** 2) * torch.exp(-self.log_tau2).view(
                1, H, 1, 1
            )
        if self.use_time:
            tc = (t - 0.5).view(1, 1, n, 1)
            q.append((tc * scale(self.log_tau3)).expand(B, H, n, 1))
            k.append(q[-1])
            key_term = key_term - tc**2 * torch.exp(-self.log_tau3).view(1, H, 1, 1)
        bone = torch.eye(N_BONES, device=d.device).repeat(T, 1)
        q += [torch.ones_like(key_term), bone[None, None].expand(B, H, n, N_BONES)]
        bias = self.bone_bias.transpose(1, 2).repeat(1, T, 1)[None]
        k += [key_term, bias.expand(B, H, n, N_BONES)]
        return F.scaled_dot_product_attention(torch.cat(q, -1), torch.cat(k, -1), v, scale=1.0)

    def forward(self, h, geometry, explicit=False):
        B, n, dim = h.shape
        v = self.value(self.norm1(h)).view(B, n, self.heads, -1).transpose(1, 2)
        if explicit:
            a = self.weights(*geometry) @ v
        else:
            with torch.autocast(h.device.type, enabled=False):
                a = self.attend(v.float(), *geometry)
        h = h + self.dropout(self.out(a.transpose(1, 2).reshape(B, n, dim)))
        return h + self.dropout(self.mlp(self.norm2(h)))


class GeometricAttention(nn.Module):
    def __init__(
        self,
        n_codes=7,
        n_techniques=8,
        dim=64,
        heads=4,
        layers=2,
        gravity=True,
        metric="chordal",
        use_time=True,
    ):
        super().__init__()
        self.gravity, self.metric = gravity, metric
        n_features = N_INVARIANT + (N_GRAVITY if gravity else 0)
        self.input_norm = nn.BatchNorm1d(n_features)
        self.embed = nn.Sequential(nn.Linear(n_features, dim), nn.GELU(), nn.Linear(dim, dim))
        self.bone = nn.Embedding(N_BONES, dim)
        self.blocks = nn.ModuleList(
            GeometricBlock(dim, heads, gravity, use_time) for _ in range(layers)
        )
        self.readout = Readout(dim, n_codes, n_techniques)

    def features(self, X):
        """Token features (B, tokens, features) and unit bone directions (B, tokens, 3)."""
        d, length = bone_directions(X)
        f = invariant_features(X, d, length)
        if self.gravity:
            f = torch.cat([f, gravity_features(X, d)], -1)
        return f.flatten(1, 2), d.flatten(1, 2)

    def distances(self, d):
        """Squared distances in direction, height and time between all pairs of tokens."""
        T = d.shape[1] // N_BONES
        c = (d @ d.transpose(1, 2)).clamp(-1, 1)
        if self.metric == "chordal":
            D1 = 2 - 2 * c
        else:
            D1 = torch.arccos(c.clamp(-1 + 1e-6, 1 - 1e-6)) ** 2
        z = d[..., 2]
        D2 = (z[:, :, None] - z[:, None]) ** 2 if self.gravity else None
        t = torch.linspace(0, 1, T, device=d.device).repeat_interleave(N_BONES)
        return D1, D2, (t[:, None] - t[None]) ** 2

    def encode(self, X):
        """Token states after the attention blocks."""
        X = average_pairs(X)
        explicit = self.metric != "chordal"
        with torch.autocast(X.device.type, enabled=False):
            f, d = self.features(X.float())
            if explicit:
                geometry = self.distances(d)
            else:
                T = X.shape[1]
                t = torch.linspace(0, 1, T, device=X.device).repeat_interleave(N_BONES)
                geometry = (d, d[..., 2], t)
        B, n, k = f.shape
        h = self.embed(self.input_norm(f.reshape(-1, k)).view(B, n, k))
        h = h + self.bone.weight.repeat(n // N_BONES, 1)[None]
        for block in self.blocks:
            h = block(h, geometry, explicit)
        return h

    def forward(self, X, technique, side):
        return self.readout(self.encode(X), technique, side)


def centre(X):
    """Place the pelvis of the first frame above the origin and the lowest foot at height 0."""
    origin = X[:, :1, :1].clone()
    origin[..., 2] = X[..., FEET, 2].amin((1, 2)).view(-1, 1, 1)
    return X - origin


def rotate_yaw(X, theta):
    c, s = torch.cos(theta).view(-1, 1, 1), torch.sin(theta).view(-1, 1, 1)
    x, y, z = X.unbind(-1)
    return torch.stack([c * x - s * y, s * x + c * y, z], -1)


def align_yaw(X):
    """Turn the mean heading of the pelvis to the x axis."""
    across = (X[:, :, 9] - X[:, :, 10])[..., :2]
    forward = torch.stack([across[..., 1], -across[..., 0]], -1)
    forward = F.normalize(forward, dim=-1).mean(1)
    return rotate_yaw(X, -torch.atan2(forward[:, 1], forward[:, 0]))


class CoordinateTransformer(nn.Module):
    def __init__(self, n_codes=7, n_techniques=8, dim=64, heads=4, layers=2, yaw="raw"):
        super().__init__()
        self.yaw = yaw
        self.input_norm = nn.BatchNorm1d(9)
        self.embed = nn.Sequential(nn.Linear(9, dim), nn.GELU(), nn.Linear(dim, dim))
        self.bone, self.time = nn.Embedding(N_BONES, dim), nn.Embedding(64, dim)
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(
                dim, heads, 2 * dim, 0.1, "gelu", batch_first=True, norm_first=True
            )
            for _ in range(layers)
        )
        self.readout = Readout(dim, n_codes, n_techniques)

    def forward(self, X, technique, side):
        X = centre(average_pairs(X))
        if self.yaw == "aligned":
            X = align_yaw(X)
        elif self.yaw == "augmented" and self.training:
            X = rotate_yaw(X, torch.rand(len(X), device=X.device) * 2 * math.pi)
        B, T = X.shape[:2]
        a, b = X[:, :, BONES[:, 0]], X[:, :, BONES[:, 1]]
        f = torch.cat([a, b, F.normalize(b - a, dim=-1)], -1).flatten(1, 2)
        h = self.embed(self.input_norm(f.reshape(-1, 9)).view(B, T * N_BONES, 9))
        h = h + self.bone.weight.repeat(T, 1)[None]
        h = h + self.time.weight[:T].repeat_interleave(N_BONES, 0)[None]
        for block in self.blocks:
            h = block(h)
        return self.readout(h, technique, side)


PARENT_JOINT = [0, 0, 1, 1, 1, 3, 4, 5, 6, 0, 0, 9, 10, 11, 12, 13, 14]


def skeleton_graph():
    """Adjacency matrices for self links, links towards the pelvis and links away from it."""
    inward = torch.zeros(N_JOINTS, N_JOINTS)
    for joint, parent in enumerate(PARENT_JOINT):
        if joint != parent:
            inward[parent, joint] = 1

    def normalize(A):
        return A / A.sum(0, keepdim=True).clamp_min(1)

    return torch.stack([torch.eye(N_JOINTS), normalize(inward), normalize(inward.T)])


class GraphUnit(nn.Module):
    """Spatial graph convolution followed by temporal convolution.

    With refine=True the unit uses the channel-wise topology refinement of CTR-GCN and dilated
    temporal convolutions. Otherwise it is an ST-GCN unit.
    """

    def __init__(self, c_in, c_out, refine):
        super().__init__()
        self.refine = refine
        self.register_buffer("A", skeleton_graph())
        init = torch.zeros if refine else torch.ones
        self.edge = nn.Parameter(init(3, N_JOINTS, N_JOINTS))
        self.spatial = nn.ModuleList(nn.Conv2d(c_in, c_out, 1) for _ in range(3))
        if refine:
            r = max(8, c_in // 8)
            self.theta = nn.ModuleList(nn.Conv2d(c_in, r, 1) for _ in range(3))
            self.phi = nn.ModuleList(nn.Conv2d(c_in, r, 1) for _ in range(3))
            self.xi = nn.ModuleList(nn.Conv2d(r, c_out, 1) for _ in range(3))
            self.alpha = nn.Parameter(torch.zeros(1))
            self.temporal = nn.ModuleList(
                nn.Conv2d(c_out, c_out // 4, (5, 1), padding=(2 * k, 0), dilation=(k, 1))
                for k in (1, 2, 3, 4)
            )
        else:
            self.temporal = nn.Conv2d(c_out, c_out, (9, 1), padding=(4, 0))
        self.norm1, self.norm2 = nn.BatchNorm2d(c_out), nn.BatchNorm2d(c_out)
        self.residual = nn.Conv2d(c_in, c_out, 1) if c_in != c_out else nn.Identity()
        self.dropout = nn.Dropout(0.1)

    def forward(self, x):
        y = 0
        for k in range(3):
            v = self.spatial[k](x)
            if self.refine:
                p, q = self.theta[k](x).mean(2), self.phi[k](x).mean(2)
                relation = self.xi[k](torch.tanh(p[..., None] - q[..., None, :]))
                A = self.A[k] + self.edge[k] + self.alpha * relation
                y = y + torch.einsum("bctj,bcij->bcti", v, A)
            else:
                y = y + torch.einsum("bctj,ij->bcti", v, self.A[k] * self.edge[k])
        y = F.relu(self.norm1(y))
        if self.refine:
            y = torch.cat([conv(y) for conv in self.temporal], 1)
        else:
            y = self.temporal(y)
        return F.relu(self.dropout(self.norm2(y)) + self.residual(x))


class GraphNetwork(nn.Module):
    def __init__(self, n_codes=7, n_techniques=8, dim=64, layers=4, refine=False):
        super().__init__()
        self.input_norm = nn.BatchNorm1d(3 * N_JOINTS)
        channels = [3] + [dim] * layers
        self.units = nn.ModuleList(
            GraphUnit(a, b, refine) for a, b in zip(channels[:-1], channels[1:])
        )
        self.time = nn.Parameter(torch.zeros(1, dim, 64, 1))
        self.readout = Readout(dim, n_codes, n_techniques)

    def forward(self, X, technique, side):
        X = align_yaw(centre(average_pairs(X)))
        B, T = X.shape[:2]
        x = self.input_norm(X.reshape(B, T, -1).transpose(1, 2))
        x = x.view(B, N_JOINTS, 3, T).permute(0, 2, 3, 1)
        for unit in self.units:
            x = unit(x)
        x = x + self.time[:, :, :T]
        return self.readout(x.flatten(2).transpose(1, 2), technique, side)


def build(method, layers=2):
    """Create the network of a method. Graph networks use two units per layer."""
    if method in ("ours", "ours_tiltaug", "ours_pre", "ours_optical"):
        return GeometricAttention(layers=layers)
    if method == "ours_logdist":
        return GeometricAttention(layers=layers, metric="logarithmic")
    if method == "ours_notime":
        return GeometricAttention(layers=layers, use_time=False)
    if method in ("B5", "B5_optical"):
        return GeometricAttention(layers=layers, gravity=False)
    if method in ("B1", "B2", "B3"):
        yaw = {"B1": "raw", "B2": "augmented", "B3": "aligned"}[method]
        return CoordinateTransformer(layers=layers, yaw=yaw)
    if method in ("B4a", "B4b"):
        return GraphNetwork(layers=2 * layers, refine=method == "B4b")
    raise ValueError(f"unknown method: {method}")
