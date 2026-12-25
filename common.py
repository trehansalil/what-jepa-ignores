"""Shared pieces of the moving-dot toy: data, models, regularisers, probe, metrics.

SIGReg here is our own implementation of the statistic described in the LeJEPA
paper (Epps-Pulley test on random 1-D projections). No code is taken from any
other repository.
"""
import math
import os
import time
from contextlib import contextmanager

import torch
import torch.nn.functional as F
from torch import nn

SIZE = 32
DOT_SIGMA = 1.0
MARGIN = 2.0       # dot centre stays in [MARGIN, SIZE - 1 - MARGIN]
MAX_STEP = 4.0     # each action component is uniform in [-MAX_STEP, MAX_STEP]
EMB_DIM = 128


# ---------------------------------------------------------------- data

def render(pos):
    """pos (B, 2) as (x, y) in pixels -> frames (B, 1, SIZE, SIZE), peak 1."""
    c = torch.arange(SIZE, device=pos.device, dtype=torch.float32)
    gx = torch.exp(-((c[None, :] - pos[:, :1]) ** 2) / (2 * DOT_SIGMA ** 2))
    gy = torch.exp(-((c[None, :] - pos[:, 1:]) ** 2) / (2 * DOT_SIGMA ** 2))
    return (gy[:, :, None] * gx[:, None, :]).unsqueeze(1)


def shared_noise(seed):
    """The one noise image used by every video in `shared` mode."""
    g = torch.Generator().manual_seed(90_000 + seed)
    return torch.rand(1, 1, SIZE, SIZE, generator=g)


def sample_batch(n, mode, alpha, device, generator=None, shared=None):
    """One (frame t, action, frame t+1) sample from each of n new videos.

    Returns x1, x2, action (realised displacement / MAX_STEP), pos1, pos2.
    Random numbers come from `generator` (CPU) when given, so that evaluation
    sets are identical across methods; otherwise from the device's global RNG.
    """
    def rand(*shape):
        if generator is None:
            return torch.rand(*shape, device=device)
        return torch.rand(*shape, generator=generator).to(device)

    lo, hi = MARGIN, SIZE - 1 - MARGIN
    pos1 = lo + (hi - lo) * rand(n, 2)
    step = MAX_STEP * (2 * rand(n, 2) - 1)
    pos2 = (pos1 + step).clamp(lo, hi)
    x1, x2 = render(pos1), render(pos2)
    if mode == "fresh":
        x1 = x1 + alpha * rand(n, 1, SIZE, SIZE)
        x2 = x2 + alpha * rand(n, 1, SIZE, SIZE)
    elif mode == "frozen":
        noise = alpha * rand(n, 1, SIZE, SIZE)
        x1, x2 = x1 + noise, x2 + noise
    elif mode == "shared":
        noise = alpha * shared.to(device)
        x1, x2 = x1 + noise, x2 + noise
    elif mode != "none":
        raise ValueError(mode)
    return x1, x2, (pos2 - pos1) / MAX_STEP, pos1, pos2


def input_stats(mode, alpha, shared):
    """Scalar mean and std of the input pixels, the same for every method."""
    g = torch.Generator().manual_seed(12345)
    x1 = sample_batch(8192, mode, alpha, "cpu", generator=g, shared=shared)[0]
    return x1.mean().item(), x1.std().item()


# ---------------------------------------------------------------- models

class Encoder(nn.Module):
    def __init__(self, dim=EMB_DIM):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(32, 64, 3, 2, 1), nn.ReLU(),
            nn.Conv2d(64, 64, 3, 2, 1), nn.ReLU(),
            nn.Flatten(),
            nn.Linear(64 * 4 * 4, dim),
        )

    def forward(self, x):
        return self.net(x)


class Predictor(nn.Module):
    def __init__(self, dim=EMB_DIM, hidden=256):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(dim + 2, hidden), nn.ReLU(),
            nn.Linear(hidden, hidden), nn.ReLU(),
            nn.Linear(hidden, dim),
        )

    def forward(self, z, a):
        return self.net(torch.cat([z, a], dim=1))


class Decoder(nn.Module):
    def __init__(self, dim=EMB_DIM):
        super().__init__()
        self.fc = nn.Linear(dim, 64 * 4 * 4)
        self.net = nn.Sequential(
            nn.ReLU(), nn.ConvTranspose2d(64, 64, 4, 2, 1),
            nn.ReLU(), nn.ConvTranspose2d(64, 32, 4, 2, 1),
            nn.ReLU(), nn.ConvTranspose2d(32, 1, 4, 2, 1),
        )

    def forward(self, z):
        return self.net(self.fc(z).view(-1, 64, 4, 4))


# ---------------------------------------------------------------- regularisers

def epps_pulley(proj, knots=17, t_max=3.0):
    """N * integral of |ecf(t) - exp(-t^2/2)|^2 exp(-t^2/2) dt, per column.

    proj is (N, M): N samples of M one-dimensional projections. The integrand
    is even in t, so we integrate [0, t_max] with the trapezoid rule and double.
    """
    n = proj.shape[0]
    t = torch.linspace(0.0, t_max, knots, device=proj.device, dtype=proj.dtype)
    weights = torch.full_like(t, t_max / (knots - 1))
    weights[0] *= 0.5
    weights[-1] *= 0.5
    phase = proj.unsqueeze(-1) * t
    real = torch.cos(phase).mean(0)
    imag = torch.sin(phase).mean(0)
    gauss = torch.exp(-0.5 * t ** 2)
    integrand = ((real - gauss) ** 2 + imag ** 2) * gauss
    return 2.0 * n * (integrand * weights).sum(-1)


def sigreg(z, n_dirs=256):
    """Mean Epps-Pulley statistic over fresh random unit directions."""
    dirs = torch.randn(z.shape[1], n_dirs, device=z.device, dtype=z.dtype)
    dirs = dirs / dirs.norm(dim=0, keepdim=True)
    return epps_pulley(z @ dirs).mean()


def vicreg_terms(z):
    """Variance hinge (target std 1) and off-diagonal covariance penalty."""
    z = z - z.mean(0)
    std = torch.sqrt(z.var(0) + 1e-4)
    var_loss = F.relu(1.0 - std).mean()
    cov = (z.T @ z) / (z.shape[0] - 1)
    off = (cov ** 2).sum() - (torch.diagonal(cov) ** 2).sum()
    return var_loss, off / z.shape[1]


# ---------------------------------------------------------------- metrics

def rmse_px(pred, target):
    """Root mean squared Euclidean distance between predicted and true (x, y)."""
    return ((pred - target) ** 2).sum(1).mean().sqrt().item()


def r2(pred, target):
    """R^2 per coordinate, averaged over coordinates."""
    ss_res = ((pred - target) ** 2).sum(0)
    ss_tot = ((target - target.mean(0)) ** 2).sum(0)
    return (1 - ss_res / ss_tot).mean().item()


def ridge_probe(x_train, y_train, x_val, y_val, x_test,
                lambdas=(1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1e3, 1e4)):
    """Ridge regression with intercept; lambda picked on the validation set.

    Features are standardised with training statistics. The penalty is
    lambda * n_train / 1000 so that its strength does not depend on n_train.
    Returns (test predictions, chosen lambda). Runs on CPU in float64.
    """
    x_train, y_train, x_val, y_val, x_test = (
        t.detach().cpu().double() for t in (x_train, y_train, x_val, y_val, x_test))
    mean = x_train.mean(0)
    std = x_train.std(0)
    std = torch.where(std < 1e-8, torch.ones_like(std), std)
    a, b, c = ((t - mean) / std for t in (x_train, x_val, x_test))
    y_mean = y_train.mean(0)
    gram = a.T @ a
    rhs = a.T @ (y_train - y_mean)
    eye = torch.eye(a.shape[1], dtype=torch.float64)
    best = None
    for lam in lambdas:
        w = torch.linalg.solve(gram + lam * a.shape[0] / 1000 * eye, rhs)
        err = rmse_px(b @ w + y_mean, y_val)
        if best is None or err < best[0]:
            best = (err, lam, w)
    return c @ best[2] + y_mean, best[1]


def mean_std(z):
    """Mean per-dimension standard deviation of embeddings (N, D)."""
    return z.detach().cpu().double().std(0).mean().item()


def effective_rank(z):
    """exp(entropy) of the normalised singular values of centred embeddings
    (Roy and Vetterli, 2007). D for isotropic data, 1 for rank-one data.
    Returns 0 if the embeddings are numerically constant."""
    z = z.detach().cpu().double()
    s = torch.linalg.svdvals(z - z.mean(0))
    if s.max() < 1e-8 * math.sqrt(z.shape[0]):
        return 0.0
    p = s / s.sum()
    p = p[p > 0]
    return math.exp(-(p * p.log()).sum().item())


# ---------------------------------------------------------------- matched filter

def matched_filter(x, radius=3):
    """Dot position (x, y) from one frame each, (B, 1, SIZE, SIZE): correlate
    with a zero-mean Gaussian template of the dot's size and take the argmax.
    Nothing is fitted. The answer is a whole pixel."""
    c = torch.arange(-radius, radius + 1, dtype=x.dtype)
    g = torch.exp(-c ** 2 / (2 * DOT_SIGMA ** 2))
    template = g[:, None] * g[None, :]
    template = (template - template.mean())[None, None]
    padded = F.pad(x, (radius,) * 4, mode="replicate")
    idx = F.conv2d(padded, template).flatten(1).argmax(1)
    return torch.stack([idx % SIZE, idx // SIZE], dim=1).to(x.dtype)


# ---------------------------------------------------------------- GPU lock

@contextmanager
def gpu_lock(path=None, poll=5.0):
    """Cooperative lock: a directory named by `path` or $JEPA_GPU_LOCK.

    Does nothing if neither is set. Only removes a lock this process created.
    """
    path = path or os.environ.get("JEPA_GPU_LOCK")
    if not path:
        yield
        return
    path = os.path.expanduser(path)
    while True:
        try:
            os.mkdir(path)
            break
        except FileExistsError:
            time.sleep(poll)
    try:
        yield
    finally:
        os.rmdir(path)
