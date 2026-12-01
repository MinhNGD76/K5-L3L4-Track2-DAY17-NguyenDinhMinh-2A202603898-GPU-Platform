"""Section 1 · the pipeline you optimise.

This file trains ResNet-18 for one epoch on 10k parcel-sized images and then
serves batched predictions. It is correct, and it is slow ON PURPOSE in
several places. Do not guess which: profile first (`python run.py s1 profile`),
name the bottleneck, change ONE thing, re-measure (`python run.py s1 bench --tag ...`).

Contract with the frozen benchmark (lab/s1/bench.py) — keep these names:
    build_model() -> nn.Module
    make_optimizer(model) -> torch.optim.Optimizer
    train_loader() / infer_loader() -> iterable of (x, y)   x: uint8 or float, any layout
    train_one_epoch(model, opt, loader, device) -> list[float]  (per-step losses)
    prepare_for_inference(model, device) -> nn.Module
    infer_step(model, x_on_device) -> logits   (x already moved by the bench)
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
import torchvision.transforms as T
from PIL import Image

from lab.common import DATA

IMAGE_SIZE = 64          # the camera crop size used at the sorting station
BATCH_SIZE = 64
INFER_BATCH = 256
NUM_WORKERS = 0
MEAN, STD = (0.491, 0.482, 0.447), (0.247, 0.243, 0.262)


class ParcelImages(torch.utils.data.Dataset):
    """Returns raw uint8 32x32 CHW tensors; resize + normalize happen on the GPU (see gpu_preprocess)."""

    def __init__(self, split: str):
        d = np.load(DATA / "cifar10k.npz")
        # NHWC uint8 -> NCHW uint8, once, up front (no PIL, no float32 on the CPU)
        self.x = torch.from_numpy(d[f"x_{split}"]).permute(0, 3, 1, 2).contiguous()
        self.y = torch.from_numpy(d[f"y_{split}"])

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.x[i], self.y[i]


_NORM_CACHE: dict = {}


def gpu_preprocess(x: torch.Tensor) -> torch.Tensor:
    """uint8 (N,3,32,32) on device -> normalized float (N,3,64,64), same math as PIL bilinear + ToTensor + Normalize."""
    key = x.device
    if key not in _NORM_CACHE:
        _NORM_CACHE[key] = (torch.tensor(MEAN, device=x.device).view(1, 3, 1, 1),
                            torch.tensor(STD, device=x.device).view(1, 3, 1, 1))
    mean, std = _NORM_CACHE[key]
    x = x.float().div_(255.0)
    x = F.interpolate(x, size=(IMAGE_SIZE, IMAGE_SIZE), mode="bilinear", align_corners=False, antialias=False)
    return ((x - mean) / std).contiguous(memory_format=torch.channels_last)


def build_model() -> torch.nn.Module:
    return torchvision.models.resnet18(num_classes=10).to(memory_format=torch.channels_last)


def make_optimizer(model):
    return torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.9, weight_decay=5e-4)


def train_loader():
    return torch.utils.data.DataLoader(ParcelImages("train"), batch_size=BATCH_SIZE,
                                       shuffle=True, num_workers=NUM_WORKERS)


def infer_loader():
    return torch.utils.data.DataLoader(ParcelImages("test"), batch_size=INFER_BATCH,
                                       shuffle=False, num_workers=NUM_WORKERS)


def train_one_epoch(model, opt, loader, device) -> list[float]:
    model.train()
    losses = []
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    for step, (x, y) in enumerate(loader):
        x, y = x.to(device), y.to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = F.cross_entropy(model(gpu_preprocess(x)), y)
        opt.zero_grad()
        scaler.scale(loss).backward()
        scaler.step(opt)
        scaler.update()
        losses.append(loss.detach())          # stays on the GPU: no CPU<->GPU sync per step
        if step % 100 == 0:
            print(f"  step {step:4d}  loss {torch.stack(losses[-100:]).float().mean().item():.3f}")
    return torch.stack(losses).float().cpu().tolist()   # one sync at the end


def prepare_for_inference(model, device):
    model = model.to(device).eval()
    # compiled once here; the first infer_step pays the compile cost (counted in cold start)
    return torch.compile(model) if device.type == "cuda" else model


@torch.no_grad()
def infer_step(model, x):
    with torch.autocast(device_type=x.device.type, dtype=torch.float16, enabled=x.device.type == "cuda"):
        return model(gpu_preprocess(x))
