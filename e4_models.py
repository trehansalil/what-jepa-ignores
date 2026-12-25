"""Frozen encoders for E4 and feature extraction on Apple MPS."""
import numpy as np
import torch
from huggingface_hub import snapshot_download
from torch.nn import functional as F
from transformers import AutoConfig, Dinov2Model, IJepaModel, ViTMAEModel

from e4_data import to_224

IMAGENET = ([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
HALF = ([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])

# name: (repo, revision, weight file, class, mean/std, has CLS token)
MODELS = {
    "ijepa_h14": ("facebook/ijepa_vith14_1k", "f157467ea509bc356ff9f61fd3c0d840eec5e04e",
                  "model.safetensors", IJepaModel, HALF, False),
    "mae_h14": ("facebook/vit-mae-huge", "fb81d96af90a5819874d638f8f576033f04e38ef",
                "pytorch_model.bin", ViTMAEModel, IMAGENET, True),
    "dinov2_l14": ("facebook/dinov2-large", "47b73eefe95e8d44ec3623f8890bd894b6ea2d6c",
                   "model.safetensors", Dinov2Model, IMAGENET, True),
    "random_h14": ("facebook/ijepa_vith14_1k", "f157467ea509bc356ff9f61fd3c0d840eec5e04e",
                   None, IJepaModel, HALF, False),
}
# Sensitivity check only: the HF preprocessor says 0.5/0.5; this uses ImageNet statistics instead.
MODELS["ijepa_h14_imnorm"] = MODELS["ijepa_h14"][:4] + (IMAGENET, False)
MAIN_MODELS = list(MODELS)


def download(name):
    repo, rev, weights = MODELS[name][:3]
    files = ["config.json", "preprocessor_config.json"] + ([weights] if weights else [])
    return snapshot_download(repo, revision=rev, allow_patterns=files)


def build(name):
    cls = MODELS[name][3]
    path = download(name)
    if name == "random_h14":
        torch.manual_seed(0)
        model = cls(AutoConfig.from_pretrained(path))
    else:
        kwargs = {"mask_ratio": 0.0} if cls is ViTMAEModel else {}
        model, info = cls.from_pretrained(path, output_loading_info=True, **kwargs)
        print(name, "missing:", info["missing_keys"][:8], "unexpected:",
              len(info["unexpected_keys"]), flush=True)
        # A pooler head we never call may be absent; any missing encoder weight is an error.
        assert all("pooler" in k or "mask_token" in k for k in info["missing_keys"])
    return model.eval().requires_grad_(False)


def parts(model):
    layers = model.encoder.layer
    norm = model.layernorm
    return layers, norm


@torch.no_grad()
def extract(name, model, dataset, images, device, batch, keep_grid, log_every=50):
    """mean: patch mean of last layer; cls; last4: patch means of last 4 layers (final norm
    applied to each); grid: 4x4 average-pooled last-layer patch grid."""
    mean, std = (torch.tensor(v, device=device).view(1, 3, 1, 1) for v in MODELS[name][4])
    has_cls = MODELS[name][5]
    layers, norm = parts(model)
    store = []
    hooks = [layer.register_forward_hook(
        lambda m, i, o: store.append(o[0] if isinstance(o, tuple) else o)) for layer in layers[-4:]]
    out = {"mean": [], "last4": []}
    if has_cls:
        out["cls"] = []
    if keep_grid:
        out["grid"] = []
    try:
        for b in range(0, len(images), batch):
            x = np.stack([np.asarray(to_224(dataset, im), np.float32)
                          for im in images[b:b + batch]])
            x = torch.from_numpy(x).permute(0, 3, 1, 2).to(device) / 255
            x = (x - mean) / std
            store.clear()
            kwargs = {}
            if isinstance(model, ViTMAEModel):
                # MAE shuffles tokens even at mask_ratio=0; increasing noise keeps spatial order.
                n = (224 // model.config.patch_size) ** 2
                kwargs["noise"] = torch.arange(n, dtype=torch.float32, device=device).repeat(len(x), 1)
            last = model(pixel_values=x, **kwargs).last_hidden_state
            toks = [norm(h) for h in store]
            if b == 0:
                assert torch.allclose(toks[-1], last, atol=1e-4), "hook output != last_hidden_state"
                side = 224 // model.config.patch_size
                assert last.shape[1] == side * side + int(has_cls), last.shape
            skip = int(has_cls)
            patches = last[:, skip:]
            out["mean"].append(patches.mean(1).cpu().numpy())
            out["last4"].append(torch.cat([t[:, skip:].mean(1) for t in toks], 1).cpu().numpy())
            if has_cls:
                out["cls"].append(last[:, 0].cpu().numpy())
            if keep_grid:
                side = int(patches.shape[1] ** 0.5)
                g = patches.transpose(1, 2).reshape(len(x), -1, side, side)
                # 16x16 -> 4x4 is exact block averaging, which MPS supports.
                g = F.avg_pool2d(g, side // 4)
                out["grid"].append(g.flatten(1).cpu().numpy().astype(np.float16))
            if (b // batch) % log_every == 0:
                print(f"  {name} {dataset} {b}/{len(images)}", flush=True)
    finally:
        for h in hooks:
            h.remove()
    res = {k: np.concatenate(v) for k, v in out.items()}
    assert all(np.isfinite(v).all() for v in res.values()), "non-finite features"
    return res
