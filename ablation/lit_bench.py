#!/usr/bin/env python3
"""LiT Benchmark Suite (GUI-only).

Browse and play a video with live predictions from one or more pipelines. The focus is on
interactive inspection of beam-control decisions with temporal smoothing and flicker control.

Key features
------------
- Standardized model interface: every model adapter implements .predict(frame_bgr, t_s) -> dict.
- Temporal smoothing and flicker control per model (loaded from ablation best settings).
- Supports the final multi-head network (lighting_cnn_multi.pth).
- Supports split pipelines (time-of-day + relevance) and residual v3 beam classifiers.
"""

from __future__ import annotations

import dataclasses
import json
import time
from dataclasses import dataclass
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

# OpenCV is used for video I/O and drawing.
import cv2

# Torch is used for the CNN models.
import torch
import torch.nn as nn
import torch.nn.functional as F

# GUI dependencies (Tkinter is part of the stdlib; Pillow is used to bridge OpenCV->Tk).
import tkinter as tk
from tkinter import filedialog, ttk

from PIL import Image, ImageTk

# ----------------------------
# Global constants and mapping
# ----------------------------

BeamState = str  # one of: "off", "low", "high"

# The multi-head model uses these exact labels.
ENV_CLASS_NAMES = {0: "off", 1: "low", 2: "high"}
HAZARD_CLASS_NAMES = {0: "no_hazard", 1: "hazard"}

# For time-of-day models the canonical order is day/dawn/night.
TOD_CLASS_NAMES = {0: "day", 1: "dawn", 2: "night"}


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


# ----------------------------
# Standardized outputs
# ----------------------------


@dataclass
class ModelStdOut:
    """Standard output returned by any *single* model adapter.

    The benchmark suite uses a standardized interface so models/pipelines can be swapped without
    rewriting evaluation.
    """

    name: str
    t_s: float
    latency_ms: float

    # Optional classification probabilities.
    probs: Optional[Dict[str, float]] = None
    pred_label: Optional[str] = None

    # Optional scalar score in [0,1] that can be smoothed temporally.
    score: Optional[float] = None


# ----------------------------
# Model adapters
# ----------------------------


class BaseModelAdapter:
    """Base class for all model adapters.

    Every adapter must implement:
      predict(frame_bgr, t_s) -> ModelStdOut
    """

    def __init__(self, name: str, device: torch.device):
        self.name = name
        self.device = device

    def predict(self, frame_bgr: np.ndarray, t_s: float) -> ModelStdOut:
        raise NotImplementedError


def _torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _img_to_tensor_224(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert BGR uint8 image to normalized tensor expected by ImageNet-ish models."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(rgb).float() / 255.0
    # HWC -> CHW
    x = x.permute(2, 0, 1)
    mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
    x = (x - mean) / std
    return x


def _img_to_tensor_96(frame_bgr: np.ndarray) -> torch.Tensor:
    """Convert BGR uint8 image to tensor expected by TinyCNN relevance model."""
    rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    rgb = cv2.resize(rgb, (96, 96), interpolation=cv2.INTER_AREA)
    x = torch.from_numpy(rgb).float() / 255.0
    x = x.permute(2, 0, 1)
    # Matches cnn.py normalization.
    mean = torch.tensor([0.5, 0.5, 0.5]).view(3, 1, 1)
    std = torch.tensor([0.25, 0.25, 0.25]).view(3, 1, 1)
    x = (x - mean) / std
    return x


class LightingCNNMultiNet(nn.Module):
    """The exact architecture from inference_test.py (shared backbone, two heads)."""

    def __init__(
        self, num_env_classes=3, num_hazard_classes=2, width=48, dropout_rate=0.0
    ):
        super().__init__()

        def conv_block(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            conv_block(3, width, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_block(width, width * 2, stride=2),
            conv_block(width * 2, width * 4, stride=2),
            conv_block(width * 4, width * 4, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier_env = nn.Sequential(
            nn.Dropout(dropout_rate), nn.Linear(width * 4, num_env_classes)
        )
        self.classifier_hazard = nn.Sequential(
            nn.Dropout(dropout_rate), nn.Linear(width * 4, num_hazard_classes)
        )

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier_env(x), self.classifier_hazard(x)


class LightingCNNMultiAdapter(BaseModelAdapter):
    """Adapter for lighting_cnn_multi.pth (env + hazard classification)."""

    def __init__(self, ckpt_path: Path, device: torch.device):
        super().__init__(name="lighting_cnn_multi", device=device)
        ckpt = torch.load(str(ckpt_path), map_location=device)
        if not isinstance(ckpt, dict) or ckpt.get("arch") != "LightingCNNMulti":
            raise ValueError(f"{ckpt_path} is not a LightingCNNMulti checkpoint dict")

        self.model = LightingCNNMultiNet(
            width=int(ckpt["width"]),
            num_env_classes=int(ckpt["num_env_classes"]),
            num_hazard_classes=int(ckpt["num_hazard_classes"]),
            dropout_rate=0.0,
        ).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def predict(self, frame_bgr: np.ndarray, t_s: float) -> ModelStdOut:
        t0 = _now_ms()
        x = _img_to_tensor_224(frame_bgr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out_env, out_haz = self.model(x)
            env_probs = F.softmax(out_env, dim=1)[0].detach().cpu().numpy()
            haz_probs = F.softmax(out_haz, dim=1)[0].detach().cpu().numpy()
        t1 = _now_ms()

        env_pred = int(env_probs.argmax())
        haz_pred = int(haz_probs.argmax())

        probs = {
            "env_off": float(env_probs[0]),
            "env_low": float(env_probs[1]),
            "env_high": float(env_probs[2]),
            "haz_no": float(haz_probs[0]),
            "haz_yes": float(haz_probs[1]),
        }
        # score is hazard probability (useful for smoothing).
        score = float(haz_probs[1])
        pred_label = (
            f"env={ENV_CLASS_NAMES[env_pred]},haz={HAZARD_CLASS_NAMES[haz_pred]}"
        )

        return ModelStdOut(
            name=self.name,
            t_s=t_s,
            latency_ms=t1 - t0,
            probs=probs,
            pred_label=pred_label,
            score=score,
        )


class LightingCNNNet(nn.Module):
    """CNN backbone used by lighting_cnn_classifier.pth (single head, 3 classes)."""

    def __init__(self, num_classes=3, width=48, dropout_rate=0.0):
        super().__init__()

        def conv_block(in_ch: int, out_ch: int, stride: int) -> nn.Sequential:
            return nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
            )

        self.features = nn.Sequential(
            conv_block(3, width, stride=2),
            nn.MaxPool2d(kernel_size=2, stride=2),
            conv_block(width, width * 2, stride=2),
            conv_block(width * 2, width * 4, stride=2),
            conv_block(width * 4, width * 4, stride=2),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Dropout(dropout_rate), nn.Linear(width * 4, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class LightingCNNClassifierAdapter(BaseModelAdapter):
    """Adapter for lighting_cnn_classifier.pth (3-way time-of-day)."""

    def __init__(self, ckpt_path: Path, device: torch.device):
        super().__init__(name="lighting_cnn_classifier", device=device)
        ckpt = torch.load(str(ckpt_path), map_location=device)
        if not isinstance(ckpt, dict) or ckpt.get("arch") != "LightingCNN":
            raise ValueError(f"{ckpt_path} is not a LightingCNN checkpoint dict")

        self.model = LightingCNNNet(
            width=int(ckpt["width"]),
            num_classes=int(ckpt["num_classes"]),
            dropout_rate=0.0,
        ).to(device)
        self.model.load_state_dict(ckpt["model_state"])
        self.model.eval()

    def predict(self, frame_bgr: np.ndarray, t_s: float) -> ModelStdOut:
        t0 = _now_ms()
        x = _img_to_tensor_224(frame_bgr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x)
            probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
        t1 = _now_ms()

        pred = int(probs.argmax())
        pmap = {
            "day": float(probs[0]),
            "dawn": float(probs[1]),
            "night": float(probs[2]),
        }
        return ModelStdOut(
            name=self.name,
            t_s=t_s,
            latency_ms=t1 - t0,
            probs=pmap,
            pred_label=TOD_CLASS_NAMES[pred],
            score=float(probs[2]),
        )


class TinyCNNRelevanceNet(nn.Module):
    """TinyCNN from cnn.py; outputs sigmoid probability of "relevant" (oncoming hazard)."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, 3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.net(x)).squeeze(1)


class RelevanceTinyCNNAdapter(BaseModelAdapter):
    """Adapter for light_relevance_cnn.pth (single scalar hazard score)."""

    def __init__(self, state_dict_path: Path, device: torch.device):
        super().__init__(name="light_relevance_cnn", device=device)
        sd = torch.load(str(state_dict_path), map_location=device)
        if not isinstance(sd, dict):
            raise ValueError(
                f"{state_dict_path} does not look like a PyTorch state_dict"
            )
        self.model = TinyCNNRelevanceNet().to(device)
        self.model.load_state_dict(sd)
        self.model.eval()

    def predict(self, frame_bgr: np.ndarray, t_s: float) -> ModelStdOut:
        t0 = _now_ms()
        x = _img_to_tensor_96(frame_bgr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            p = float(self.model(x)[0].detach().cpu().numpy())
        t1 = _now_ms()
        return ModelStdOut(
            name=self.name,
            t_s=t_s,
            latency_ms=t1 - t0,
            probs={"relevant": p, "irrelevant": 1.0 - p},
            pred_label="relevant" if p >= 0.5 else "irrelevant",
            score=p,
        )


def gn(num_channels: int, num_groups: int = 8):
    g = min(num_groups, num_channels)
    while num_channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, num_channels)


class SEBlock(nn.Module):
    def __init__(self, channels: int, reduction: int = 8):
        super().__init__()
        r = max(4, channels // reduction)
        self.fc1 = nn.Conv2d(channels, r, kernel_size=1)
        self.fc2 = nn.Conv2d(r, channels, kernel_size=1)

    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x):
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        rnd = x.new_empty(shape).bernoulli_(keep_prob)
        return x * rnd / keep_prob


class ResidualConvBlockGN(nn.Module):
    def __init__(
        self,
        in_ch: int,
        out_ch: int,
        stride: int = 1,
        use_se: bool = False,
        drop_path_p: float = 0.0,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.gn1 = gn(out_ch)
        self.conv2 = nn.Conv2d(
            out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.gn2 = gn(out_ch)
        self.se = SEBlock(out_ch) if use_se else nn.Identity()
        self.drop_path = DropPath(drop_path_p)

        self.proj = None
        if stride != 1 or in_ch != out_ch:
            self.proj = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=1, stride=stride, bias=False),
                gn(out_ch),
            )

    def forward(self, x):
        identity = x

        out = self.conv1(x)
        out = self.gn1(out)
        out = F.relu(out, inplace=True)

        out = self.conv2(out)
        out = self.gn2(out)
        out = self.se(out)

        out = self.drop_path(out)

        if self.proj is not None:
            identity = self.proj(identity)

        out = out + identity
        out = F.relu(out, inplace=True)
        return out


class LightingResidualCNNGN(nn.Module):
    def __init__(
        self,
        num_classes: int = 3,
        base_width: int = 48,
        blocks=(2, 2, 2, 2),
        dropout_rate: float = 0.25,
        use_se: bool = True,
        drop_path_rate: float = 0.0,
    ):
        super().__init__()
        C = base_width

        self.stem = nn.Sequential(
            nn.Conv2d(3, C, kernel_size=7, stride=2, padding=3, bias=False),
            gn(C),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        total_blocks = sum(blocks)
        dp = (
            np.linspace(0.0, float(drop_path_rate), total_blocks).tolist()
            if total_blocks > 0
            else []
        )
        self._dp_iter = iter(dp)

        self.stage1 = self._make_stage(C, C, blocks[0], stride=1, use_se=use_se)
        self.stage2 = self._make_stage(C, 2 * C, blocks[1], stride=2, use_se=use_se)
        self.stage3 = self._make_stage(2 * C, 4 * C, blocks[2], stride=2, use_se=use_se)
        self.stage4 = self._make_stage(4 * C, 8 * C, blocks[3], stride=2, use_se=use_se)

        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(8 * C, num_classes),
        )

    def _next_dp(self) -> float:
        try:
            return float(next(self._dp_iter))
        except StopIteration:
            return 0.0

    def _make_stage(
        self, in_ch: int, out_ch: int, n_blocks: int, stride: int, use_se: bool
    ):
        layers = []
        if n_blocks <= 0:
            return nn.Sequential()
        layers.append(
            ResidualConvBlockGN(
                in_ch, out_ch, stride=stride, use_se=use_se, drop_path_p=self._next_dp()
            )
        )
        for _ in range(1, n_blocks):
            layers.append(
                ResidualConvBlockGN(
                    out_ch, out_ch, stride=1, use_se=use_se, drop_path_p=self._next_dp()
                )
            )
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


class LightingResidualBeamAdapter(BaseModelAdapter):
    """Adapter for lighting_v3*.pth residual CNNs (direct beam classification)."""

    def __init__(self, ckpt_path: Path, device: torch.device, name: str):
        super().__init__(name=name, device=device)
        ckpt = torch.load(str(ckpt_path), map_location="cpu")
        base_width = int(ckpt.get("base_width", 48))
        blocks = tuple(ckpt.get("blocks", (2, 2, 2, 2)))
        use_se = bool(ckpt.get("use_se", True))
        dropout_rate = float(ckpt.get("dropout_rate", 0.25))
        drop_path_rate = float(ckpt.get("drop_path_rate", 0.0))

        self.model = LightingResidualCNNGN(
            num_classes=3,
            base_width=base_width,
            blocks=blocks,
            dropout_rate=dropout_rate,
            use_se=use_se,
            drop_path_rate=drop_path_rate,
        ).to(device)
        self.model.load_state_dict(ckpt["model_state"], strict=True)
        self.model.eval()

    def predict(self, frame_bgr: np.ndarray, t_s: float) -> ModelStdOut:
        t0 = _now_ms()
        x = _img_to_tensor_224(frame_bgr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x)
            probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
        t1 = _now_ms()
        pred = int(probs.argmax())
        pmap = {"off": float(probs[0]), "low": float(probs[1]), "high": float(probs[2])}
        return ModelStdOut(
            name=self.name,
            t_s=t_s,
            latency_ms=t1 - t0,
            probs=pmap,
            pred_label=ENV_CLASS_NAMES[pred],
            score=float(probs[1]),
        )


class BasicBlock(nn.Module):
    """Minimal ResNet BasicBlock (ResNet-18/34)."""

    expansion = 1

    def __init__(
        self,
        in_planes: int,
        planes: int,
        stride: int = 1,
        downsample: Optional[nn.Module] = None,
    ):
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_planes, planes, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(
            planes, planes, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        if self.downsample is not None:
            identity = self.downsample(x)
        out += identity
        out = self.relu(out)
        return out


class ResNet(nn.Module):
    """Minimal ResNet implementation sufficient to load torchvision ResNet18 state_dicts.

    Implementation includes only what is needed for inference (no fancy options).
    """

    def __init__(
        self, block: type[BasicBlock], layers: List[int], num_classes: int = 1000
    ):
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(
        self, block: type[BasicBlock], planes: int, blocks: int, stride: int = 1
    ) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(
                    self.inplanes,
                    planes * block.expansion,
                    kernel_size=1,
                    stride=stride,
                    bias=False,
                ),
                nn.BatchNorm2d(planes * block.expansion),
            )
        layers: List[nn.Module] = []
        layers.append(
            block(self.inplanes, planes, stride=stride, downsample=downsample)
        )
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x


def resnet18(num_classes: int = 1000) -> ResNet:
    return ResNet(BasicBlock, [2, 2, 2, 2], num_classes=num_classes)


class ResNetSmoothTODAdapter(BaseModelAdapter):
    """Adapter for lighting_classifier_smooth.pth (ResNet18 with a 3-way head).

    The checkpoint is a raw state_dict from a torchvision-style ResNet18 whose fc
    is a Sequential(Dropout, Linear(512,3)). We intentionally avoid importing
    torchvision because it is often broken on embedded environments due to binary
    mismatches.
    """

    def __init__(self, state_dict_path: Path, device: torch.device):
        super().__init__(name="lighting_classifier_smooth", device=device)
        if not state_dict_path.exists():
            raise FileNotFoundError(str(state_dict_path))
        sd = torch.load(str(state_dict_path), map_location=device)
        if not isinstance(sd, dict):
            raise ValueError(f"{state_dict_path} is not a PyTorch state_dict")

        # Some training scripts wrap the network as a submodule named 'resnet'. In that case
        # the state_dict keys are prefixed with 'resnet.'. Strip it for compatibility.
        if any(k.startswith("resnet.") for k in sd.keys()):
            sd = {k.replace("resnet.", "", 1): v for k, v in sd.items()}

        # Build minimal resnet18 and replace fc to match checkpoint.
        self.model = resnet18(num_classes=1000)
        self.model.fc = nn.Sequential(nn.Dropout(p=0.2), nn.Linear(512, 3))

        # Load state dict; strict=True should work for this checkpoint.
        self.model.load_state_dict(sd, strict=True)
        self.model.to(device)
        self.model.eval()

    def predict(self, frame_bgr: np.ndarray, t_s: float) -> ModelStdOut:
        t0 = _now_ms()
        x = _img_to_tensor_224(frame_bgr).unsqueeze(0).to(self.device)
        with torch.no_grad():
            out = self.model(x)
            probs = F.softmax(out, dim=1)[0].detach().cpu().numpy()
        t1 = _now_ms()
        pred = int(probs.argmax())
        pmap = {
            "day": float(probs[0]),
            "dawn": float(probs[1]),
            "night": float(probs[2]),
        }
        return ModelStdOut(
            name=self.name,
            t_s=t_s,
            latency_ms=t1 - t0,
            probs=pmap,
            pred_label=TOD_CLASS_NAMES[pred],
            score=float(probs[2]),
        )


@dataclass
class TemporalConfig:
    """Configuration for temporal decision logic."""

    mode: str = "none"  # none|hold
    # Hazard score threshold for immediate dim triggers.
    hazard_threshold: float = 0.4
    # Simple moving average over last N frames.
    avg_frames: int = 20
    # Hold time (seconds): once dimmed, stay dim for this long.
    hold_s: float = 1.0


class TemporalDecision:
    """Temporal decision module producing a robust binary hazard decision.

    The hazard decision is later consumed by the beam controller.
    """

    def __init__(self, cfg: TemporalConfig):
        self.cfg = cfg
        self._last_dim_t: Optional[float] = None
        self._avg_buf: deque[float] = deque()

    def reset(self) -> None:
        self._last_dim_t = None
        self._avg_buf.clear()

    def update(self, t_s: float, hazard_score: float) -> Tuple[bool, Dict[str, Any]]:
        """Update with current hazard score and return (hazard_bool, debug_info)."""
        cfg = self.cfg
        hs = float(hazard_score)
        dbg: Dict[str, Any] = {"hazard_raw": hs}

        avg_n = max(1, int(cfg.avg_frames))
        self._avg_buf.append(hs)
        while len(self._avg_buf) > avg_n:
            self._avg_buf.popleft()
        hs_avg = float(sum(self._avg_buf) / float(len(self._avg_buf)))
        dbg["hazard_avg"] = hs_avg

        # Decide hazard.
        hazard_now = hs_avg >= float(cfg.hazard_threshold)

        # Apply hold-time hysteresis for modes that include hold.
        if cfg.mode == "hold":
            if hazard_now:
                self._last_dim_t = float(t_s)
            if self._last_dim_t is not None:
                if float(t_s) - self._last_dim_t <= float(cfg.hold_s):
                    hazard_now = True
                    dbg["hold_active"] = True
                else:
                    dbg["hold_active"] = False
        else:
            dbg["hold_active"] = False

        dbg["hazard_bool"] = bool(hazard_now)
        return bool(hazard_now), dbg


# ----------------------------
# Beam controller logic
# ----------------------------


@dataclass
class ControllerConfig:
    """Config for mapping model outputs into beam states."""

    # If True, night defaults to LOW unless conditions allow HIGH.
    night_default_low: bool = True


def decide_beam_from_multi(env_pred: int, hazard_bool: bool) -> BeamState:
    """Decision rule used in inference_test.py (slightly generalized).

    env_pred: 0=off/day, 1=dawn/dusk, 2=night
    hazard_bool: True => dim
    """
    if env_pred == 0:
        return "off"
    if env_pred == 1:
        return "low"
    # Night: high unless hazard
    return "low" if hazard_bool else "high"


def decide_beam_timeofday(
    tod_pred: int,
    hazard_bool: bool,
    ctrl_cfg: ControllerConfig,
) -> BeamState:
    """Beam controller when env model predicts time-of-day (day/dawn/night).

    Implements the agreed behavior:
    - day -> off
    - dawn -> low
    - night -> low by default; allow high on dark road if no hazard
    """
    if tod_pred == 0:
        return "off"
    if tod_pred == 1:
        return "low"

    # Night:
    if hazard_bool:
        return "low"

    if not ctrl_cfg.night_default_low:
        return "high"

    return "low"


# ----------------------------
# Pipelines (model combinations)
# ----------------------------


@dataclass
class PipelineConfig:
    """Pipeline configuration.

    A pipeline combines one env/time-of-day model and one hazard model (or uses the multi-head model).
    """

    name: str
    env_model: Optional[str] = None
    hazard_model: Optional[str] = None
    # How to interpret env model output: "multi_env" (off/low/high) or "timeofday" (day/dawn/night)
    env_mode: str = "multi_env"


class Pipeline:
    """A pipeline produces a beam decision from one or more models."""

    def __init__(
        self,
        cfg: PipelineConfig,
        models: Dict[str, BaseModelAdapter],
        temporal: TemporalDecision,
        ctrl_cfg: ControllerConfig,
    ):
        self.cfg = cfg
        self.models = models
        self.temporal = temporal
        self.ctrl_cfg = ctrl_cfg

    def reset(self) -> None:
        self.temporal.reset()

    def predict(
        self, frame_bgr: np.ndarray, t_s: float
    ) -> Tuple[BeamState, Dict[str, Any], float]:
        """Return (beam_state, debug_dict, infer_ms_total)."""
        t0 = _now_ms()
        dbg: Dict[str, Any] = {}

        # 1) Run env model
        env_pred_int = 0
        if self.cfg.env_model is not None:
            m = self.models[self.cfg.env_model]
            out = m.predict(frame_bgr, t_s)
            dbg[m.name] = dataclasses.asdict(out)

            # Parse predicted class index.
            if out.pred_label in ("off", "low", "high"):
                env_pred_int = {"off": 0, "low": 1, "high": 2}[out.pred_label]
            elif out.pred_label in ("day", "dawn", "night"):
                env_pred_int = {"day": 0, "dawn": 1, "night": 2}[out.pred_label]
            else:
                # fallback: argmax over known env keys only
                if out.probs:
                    if any(k.startswith("env_") for k in out.probs.keys()):
                        env_keys = ["env_off", "env_low", "env_high"]
                        kmax = max(
                            env_keys, key=lambda k: float(out.probs.get(k, -1.0))
                        )
                        env_pred_int = {"env_off": 0, "env_low": 1, "env_high": 2}.get(
                            kmax, 0
                        )
                    else:
                        keys = ["off", "low", "high", "day", "dawn", "night"]
                        kmax = max(keys, key=lambda k: float(out.probs.get(k, -1.0)))
                        env_pred_int = {
                            "off": 0,
                            "low": 1,
                            "high": 2,
                            "day": 0,
                            "dawn": 1,
                            "night": 2,
                        }.get(kmax, 0)

        # 2) Run hazard model (or use multi model's score)
        hazard_score = 0.0
        if self.cfg.hazard_model is not None:
            hm = self.models[self.cfg.hazard_model]
            hout = hm.predict(frame_bgr, t_s)
            dbg[hm.name] = dataclasses.asdict(hout)
            hazard_score = float(hout.score if hout.score is not None else 0.0)
        else:
            # If env_model is the multi model, use its score as hazard score.
            if self.cfg.env_model is not None:
                mname = self.models[self.cfg.env_model].name
                if (
                    mname in dbg
                    and "score" in dbg[mname]
                    and dbg[mname]["score"] is not None
                ):
                    hazard_score = float(dbg[mname]["score"])

        hazard_bool, haz_dbg = self.temporal.update(t_s, hazard_score)
        dbg["temporal"] = haz_dbg

        # 3) Beam decision
        if self.cfg.env_mode == "multi_env":
            beam = decide_beam_from_multi(env_pred_int, hazard_bool)
        else:
            beam = decide_beam_timeofday(env_pred_int, hazard_bool, self.ctrl_cfg)

        # Trivial baselines override normal logic.
        if self.cfg.name == "always_dim":
            beam = "low"
        elif self.cfg.name == "never_dim":
            beam = "high"

        t1 = _now_ms()
        return beam, dbg, (t1 - t0)


def build_pipelines(
    available_models: Dict[str, BaseModelAdapter],
    temporal_cfg: TemporalConfig,
    ctrl_cfg: ControllerConfig,
) -> Dict[str, Pipeline]:
    """Construct a set of named pipelines.

    You can select these pipelines in the GUI.
    """
    pipes: Dict[str, Pipeline] = {}

    # Helper to create a pipeline with its own temporal state.
    def _mk(cfg: PipelineConfig) -> Pipeline:
        return Pipeline(
            cfg=cfg,
            models=available_models,
            temporal=TemporalDecision(temporal_cfg),
            ctrl_cfg=ctrl_cfg,
        )

    # Final system (multi model)
    if "lighting_cnn_multi" in available_models:
        pipes["final_multi"] = _mk(
            PipelineConfig(
                name="final_multi",
                env_model="lighting_cnn_multi",
                hazard_model=None,
                env_mode="multi_env",
            )
        )

    # Residual beam classifiers (v3 family)
    if "lighting_v3" in available_models:
        pipes["lighting_v3"] = _mk(
            PipelineConfig(
                name="lighting_v3",
                env_model="lighting_v3",
                hazard_model=None,
                env_mode="multi_env",
            )
        )
    if "lighting_v3_1" in available_models:
        pipes["lighting_v3_1"] = _mk(
            PipelineConfig(
                name="lighting_v3_1",
                env_model="lighting_v3_1",
                hazard_model=None,
                env_mode="multi_env",
            )
        )
    if "lighting_v3_2" in available_models:
        pipes["lighting_v3_2"] = _mk(
            PipelineConfig(
                name="lighting_v3_2",
                env_model="lighting_v3_2",
                hazard_model=None,
                env_mode="multi_env",
            )
        )

    # Split baselines: time-of-day CNN + relevance hazard
    if (
        "lighting_cnn_classifier" in available_models
        and "light_relevance_cnn" in available_models
    ):
        pipes["split_cnn+relevance"] = _mk(
            PipelineConfig(
                name="split_cnn+relevance",
                env_model="lighting_cnn_classifier",
                hazard_model="light_relevance_cnn",
                env_mode="timeofday",
            )
        )

    if (
        "lighting_classifier_smooth" in available_models
        and "light_relevance_cnn" in available_models
    ):
        pipes["split_resnet+relevance"] = _mk(
            PipelineConfig(
                name="split_resnet+relevance",
                env_model="lighting_classifier_smooth",
                hazard_model="light_relevance_cnn",
                env_mode="timeofday",
            )
        )

    # Trivial baselines (no models).
    pipes["always_dim"] = _mk(
        PipelineConfig(
            name="always_dim", env_model=None, hazard_model=None, env_mode="timeofday"
        )
    )
    pipes["never_dim"] = _mk(
        PipelineConfig(
            name="never_dim", env_model=None, hazard_model=None, env_mode="timeofday"
        )
    )

    return pipes


def load_best_settings() -> Dict[str, Dict[str, Any]]:
    """Load best settings per model from ablation artifacts if available."""
    candidates = [
        Path("ablation_artifacts") / "best_settings.json",
        Path("best_settings.json"),
    ]
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, dict):
                return data
    return {}


def load_best_model_list() -> List[str]:
    """Load ranked model list if available."""
    candidates = [
        Path("ablation_artifacts") / "best_model_ranking.json",
    ]
    for p in candidates:
        if p.exists():
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
            except Exception:
                continue
            if isinstance(data, list):
                return [str(x) for x in data]
    return []


def parse_best_setting_key(key: str) -> Optional[Dict[str, Any]]:
    """Parse config key like hold_thr0.30_avg10_hold0.5_flick2.0."""
    if not key:
        return None
    parts = str(key).split("_")
    out: Dict[str, Any] = {"mode": parts[0] if parts else "hold"}
    for p in parts[1:]:
        if p.startswith("thr"):
            out["hazard_threshold"] = float(p[3:])
        elif p.startswith("avg"):
            out["avg_frames"] = int(float(p[3:]))
        elif p.startswith("hold"):
            out["hold_s"] = float(p[4:])
        elif p.startswith("flick"):
            out["flicker_min_s"] = float(p[5:])
    return out


# ----------------------------
# Human labels: intervals + GT lookup
# ----------------------------


def load_labels(labels_path: Path) -> Dict[str, List[Dict[str, Any]]]:
    """Load interval labels.

    Expected format:
      {
        "video1.mp4": [{"start":0.0,"end":3.2,"state":"high"}, ...],
        "video2.avi": [...]
      }
    """
    if not labels_path.exists():
        try:
            labels_path.parent.mkdir(parents=True, exist_ok=True)
            labels_path.write_text("{}", encoding="utf-8")
            print(f"[WARN] labels file not found; created empty file: {labels_path}")
        except Exception:
            print(f"[WARN] labels file not found: {labels_path}")
        return {}
    try:
        with open(labels_path, "r", encoding="utf-8") as f:
            raw = f.read().strip()
            if not raw:
                try:
                    labels_path.write_text("{}", encoding="utf-8")
                    print(f"[WARN] labels file is empty; initialized: {labels_path}")
                except Exception:
                    print(f"[WARN] labels file is empty: {labels_path}")
                return {}
            data = json.loads(raw)
    except json.JSONDecodeError as e:
        print(f"[WARN] labels file is not valid JSON: {labels_path} ({e})")
        return {}
    if not isinstance(data, dict):
        raise ValueError(
            "labels.json must be a dict mapping video filename -> interval list"
        )
    return data


def load_labels_csv(
    labels_path: Path, default_end_s: Optional[float] = None
) -> List[Dict[str, Any]]:
    """Load CSV labels (timestamped states) and convert to intervals."""
    if not labels_path.exists():
        return []
    rows: List[Tuple[float, BeamState]] = []
    try:
        import csv

        with open(labels_path, "r", newline="", encoding="utf-8") as f:
            r = csv.DictReader(f)
            for row in r:
                try:
                    t_s = float(row.get("video_time_s", "0") or 0.0)
                    val = str(row.get("button_value", "")).strip().lower()
                except Exception:
                    continue
                if val in ("off", "low", "high"):
                    rows.append((t_s, val))
    except Exception:
        return []
    if not rows:
        return []
    rows.sort(key=lambda x: x[0])
    if rows[0][0] > 0.0:
        rows = [(0.0, rows[0][1])] + rows
    intervals: List[Dict[str, Any]] = []
    for i, (t_s, state) in enumerate(rows):
        end_t = None
        if i + 1 < len(rows):
            end_t = rows[i + 1][0]
        elif default_end_s is not None:
            end_t = float(default_end_s)
        if end_t is not None and end_t > t_s:
            intervals.append(
                {"start": float(t_s), "end": float(end_t), "state": str(state)}
            )
    return intervals


def gt_state_at(
    intervals: List[Dict[str, Any]], t_s: float, default: BeamState = "high"
) -> BeamState:
    """Return ground-truth beam state at time t_s given labeled intervals."""
    for seg in intervals:
        st = float(seg.get("start", 0.0))
        en = float(seg.get("end", 0.0))
        if st <= t_s < en:
            s = str(seg.get("state", default)).lower()
            if s in ("off", "low", "high"):
                return s
            # Allow synonyms.
            if s in ("dim", "lowbeam", "low_beam"):
                return "low"
            if s in ("highbeam", "high_beam"):
                return "high"
    return default


def transitions(
    intervals: List[Dict[str, Any]],
) -> List[Tuple[float, BeamState, BeamState]]:
    """Extract state transitions from interval labels.

    Returns a list of (t_transition, from_state, to_state).
    """
    # Sort intervals by start.
    segs = sorted(intervals, key=lambda s: float(s.get("start", 0.0)))
    if not segs:
        return []
    out: List[Tuple[float, BeamState, BeamState]] = []
    prev_state = str(segs[0].get("state", "high")).lower()
    prev_end = float(segs[0].get("end", 0.0))
    for seg in segs[1:]:
        st = float(seg.get("start", 0.0))
        s = str(seg.get("state", "high")).lower()
        if abs(st - prev_end) > 1e-3:
            # Gaps are allowed; treat them as no transition event.
            prev_end = float(seg.get("end", 0.0))
            prev_state = s
            continue
        if s != prev_state:
            out.append((st, prev_state, s))
        prev_state = s
        prev_end = float(seg.get("end", 0.0))
    return out


# ----------------------------
# Drawing utilities (overlay)
# ----------------------------


def draw_overlay(
    frame_bgr: np.ndarray,
    lines: List[str],
    origin: Tuple[int, int] = (10, 10),
    font_scale: float = 0.5,
    thickness: int = 1,
) -> np.ndarray:
    """Draw a multiline overlay in the top-left corner."""
    x, y = origin
    # Compute background rectangle size.
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_h = int(18 * (font_scale / 0.5))
    max_w = 0
    for ln in lines:
        (w, _), _ = cv2.getTextSize(ln, font, font_scale, thickness)
        max_w = max(max_w, w)
    pad = 6
    box_w = max_w + 2 * pad
    box_h = len(lines) * line_h + 2 * pad
    cv2.rectangle(
        frame_bgr, (x - pad, y - pad), (x - pad + box_w, y - pad + box_h), (0, 0, 0), -1
    )
    cy = y
    for ln in lines:
        cv2.putText(
            frame_bgr,
            ln,
            (x, cy + line_h - 6),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        cy += line_h
    return frame_bgr


class BenchGUI:
    """Simple Tkinter GUI for interactive benchmarking.

    The GUI is intentionally lightweight: it is for qualitative inspection and demo.
    """

    def __init__(
        self,
        root: tk.Tk,
        pipelines: Dict[str, Pipeline],
        labels_db: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        labels_path: Optional[str] = None,
    ):
        self.root = root
        self.root.title("LiT Benchmark GUI")
        self.pipelines = pipelines
        self.best_settings_raw = load_best_settings()
        self.best_settings: Dict[str, Dict[str, Any]] = {}
        for name, key in self.best_settings_raw.items():
            cfg = parse_best_setting_key(str(key))
            if cfg:
                self.best_settings[name] = cfg
        self.best_model_rank = load_best_model_list()

        # Optional labels database (video filename -> intervals).
        self.labels_db: Dict[str, List[Dict[str, Any]]] = labels_db or {}
        self.labels_path: Optional[str] = labels_path

        # Video state
        self.video_path: Optional[Path] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.src_fps: float = 10.0
        self.frame_idx: int = 0
        self.playing: bool = False

        # Config state (editable)
        self.temporal_cfg = TemporalConfig(mode="hold")
        self.ctrl_cfg = ControllerConfig(night_default_low=False)
        self.infer_fps = tk.IntVar(value=5)
        self.resize_infer = tk.IntVar(value=0)

        # Cached predictions (used when infer_fps < src_fps).
        # pipeline_name -> {beam, dbg, ms, t_s}
        self._pred_cache: Dict[str, Dict[str, Any]] = {}
        self._beam_last: Dict[str, Tuple[BeamState, float]] = {}

        # --- Labeling state (optional but useful for a 60x30s dataset) ---
        # Enable labeling, then press keys: O=OFF, L=LOW (DIM), H=HIGH.
        # Press S to save/update labels.json for this video.
        self.label_mode = tk.BooleanVar(value=False)
        self._gt_intervals: List[Dict[str, Any]] = []
        self._gt_state: BeamState = "high"
        self._gt_state_start_t: float = 0.0
        self._video_duration_s: float = 0.0
        self.seek_var = tk.DoubleVar(value=0.0)
        self._seek_dragging = False
        self.crop_roi: Optional[Tuple[int, int, int, int]] = (
            None  # (x0,y0,x1,y1) in source frame
        )
        self._crop_drag_start: Optional[Tuple[int, int]] = None
        self._crop_drag_rect: Optional[Tuple[int, int, int, int]] = None
        self._crop_rect_id = None
        self._disp_scale = 1.0
        self._disp_offset = (0, 0)

        # Keyboard shortcuts
        self.root.bind("<Key>", self._on_key)

        # Build UI
        self._build_ui()
        try:
            self.root.state("zoomed")
        except Exception:
            try:
                self.root.attributes("-zoomed", True)
            except Exception:
                pass

    def _build_ui(self) -> None:
        # Controls row
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Button(top, text="Open Video", command=self._open_video).pack(side="left")
        ttk.Button(top, text="Play", command=self._play).pack(side="left", padx=4)
        ttk.Button(top, text="Pause", command=self._pause).pack(side="left")
        ttk.Button(top, text="Clear Crop", command=self._clear_crop).pack(
            side="left", padx=4
        )

        # Labeling tools (optional)
        ttk.Checkbutton(top, text="Label mode (O/L/H)", variable=self.label_mode).pack(
            side="left", padx=(12, 4)
        )
        ttk.Button(
            top, text="Save Labels", command=self._save_labels_for_current_video
        ).pack(side="left")

        # Pipeline selection
        ttk.Label(top, text="Pipelines:").pack(side="left", padx=(12, 4))
        self.pipeline_list = tk.Listbox(
            top, selectmode="multiple", height=4, exportselection=False
        )
        for name in self.pipelines.keys():
            self.pipeline_list.insert("end", name)
        # Preselect top-3 if ranking exists; otherwise prefer v3_2 + relevance models.
        if self.best_model_rank:
            self.pipeline_list.selection_clear(0, "end")
            names = list(self.pipelines.keys())
            for m in self.best_model_rank[:3]:
                if m in names:
                    self.pipeline_list.selection_set(names.index(m))
        else:
            preferred = [
                "lighting_v3_2",
                "lighting_classifier_smooth+light_relevance_cnn",
                "lighting_cnn_classifier+light_relevance_cnn",
            ]
            names = list(self.pipelines.keys())
            self.pipeline_list.selection_clear(0, "end")
            for m in preferred:
                if m in names:
                    self.pipeline_list.selection_set(names.index(m))
            if not self.pipeline_list.curselection() and self.pipelines:
                self.pipeline_list.selection_set(0)
        self.pipeline_list.pack(side="left")
        self.pipeline_list.bind("<<ListboxSelect>>", self._on_pipeline_select)

        # Video display
        self.video_frame = ttk.Frame(self.root)
        self.video_frame.pack(fill="both", expand=True, padx=8, pady=6)
        self.canvas = tk.Canvas(
            self.video_frame, background="black", highlightthickness=0
        )
        self.canvas.pack(fill="both", expand=True)
        self._canvas_img_id = None
        self.canvas.bind("<ButtonPress-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_drag)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)

        # Seek bar
        seek_row = ttk.Frame(self.root)
        seek_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(seek_row, text="Seek:").pack(side="left")
        self.seek_scale = ttk.Scale(
            seek_row,
            from_=0.0,
            to=0.0,
            orient="horizontal",
            variable=self.seek_var,
            command=self._on_seek_move,
        )
        self.seek_scale.pack(side="left", fill="x", expand=True, padx=6)
        self.seek_label = ttk.Label(seek_row, text="0.0 / 0.0s", width=14)
        self.seek_label.pack(side="left")
        self.seek_scale.bind("<ButtonPress-1>", self._on_seek_press)
        self.seek_scale.bind("<ButtonRelease-1>", self._on_seek_release)

        # Settings display (read-only, per selected model)
        settings = ttk.Frame(self.root)
        settings.pack(fill="x", padx=8, pady=6)
        ttk.Label(settings, text="Model settings (selected):").pack(side="left")
        self._settings_text = tk.StringVar(value="--")
        self._settings_label = tk.Label(
            settings, textvariable=self._settings_text, fg="#444"
        )
        self._settings_label.pack(side="left", padx=8)

        # Night default toggle
        mode_row = ttk.Frame(self.root)
        mode_row.pack(fill="x", padx=8, pady=(0, 6))
        self.night_default_low = tk.BooleanVar(value=False)
        ttk.Checkbutton(
            mode_row, text="Night default LOW", variable=self.night_default_low
        ).pack(side="left", padx=10)

        # Status
        status_note = "No video loaded"
        if self.best_settings:
            status_note = (
                f"No video loaded | best_settings={len(self.best_settings)} models"
            )
        self.status_var = tk.StringVar(value=status_note)
        ttk.Label(self.root, textvariable=self.status_var).pack(
            fill="x", padx=8, pady=(0, 6)
        )

        # Initial settings view
        self._on_pipeline_select()

    def _on_pipeline_select(self, _event=None) -> None:
        sel = [self.pipeline_list.get(i) for i in self.pipeline_list.curselection()]
        if not sel:
            self._settings_text.set("--")
            self._settings_label.configure(fg="#444")
            return
        parts = []
        for name in sel:
            cfg = self.best_settings.get(name)
            if not cfg:
                cfg = {
                    "mode": self.temporal_cfg.mode,
                    "hazard_threshold": self.temporal_cfg.hazard_threshold,
                    "avg_frames": self.temporal_cfg.avg_frames,
                    "hold_s": self.temporal_cfg.hold_s,
                }
            mode = str(cfg.get("mode", "--"))
            thr = f"{float(cfg.get('hazard_threshold', 0.0)):.2f}"
            avg = str(int(cfg.get("avg_frames", 0)))
            hold = f"{float(cfg.get('hold_s', 0.0)):.1f}"
            flick = cfg.get("flicker_min_s")
            flick_txt = "--" if flick is None else f"{float(flick):.1f}"
            parts.append(
                f"{name} | mode={mode} thr={thr} avg={avg} hold={hold} flicker={flick_txt}"
            )
        self._settings_text.set("  ||  ".join(parts))
        self._settings_label.configure(fg="#0066aa")

    def _format_mmss(self, t_s: float) -> str:
        t_s = max(0.0, float(t_s))
        m = int(t_s // 60.0)
        s = int(t_s % 60.0)
        return f"{m}:{s:02d}"

    def _clear_crop(self) -> None:
        self.crop_roi = None
        self._crop_drag_rect = None
        if self._crop_rect_id is not None:
            self.canvas.delete(self._crop_rect_id)
            self._crop_rect_id = None

    def _canvas_to_frame(self, x: int, y: int) -> Tuple[int, int]:
        off_x, off_y = self._disp_offset
        if self._disp_scale <= 0:
            return 0, 0
        fx = int((x - off_x) / self._disp_scale)
        fy = int((y - off_y) / self._disp_scale)
        return fx, fy

    def _on_canvas_press(self, event) -> None:
        self._crop_drag_start = (int(event.x), int(event.y))
        self._crop_drag_rect = None

    def _on_canvas_drag(self, event) -> None:
        if self._crop_drag_start is None:
            return
        x0, y0 = self._crop_drag_start
        x1, y1 = int(event.x), int(event.y)
        self._crop_drag_rect = (x0, y0, x1, y1)

    def _on_canvas_release(self, event) -> None:
        if self._crop_drag_start is None:
            return
        x0, y0 = self._crop_drag_start
        x1, y1 = int(event.x), int(event.y)
        self._crop_drag_start = None
        self._crop_drag_rect = None

        fx0, fy0 = self._canvas_to_frame(x0, y0)
        fx1, fy1 = self._canvas_to_frame(x1, y1)
        if self.cap is None:
            return
        w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        if w <= 0 or h <= 0:
            return
        fx0, fx1 = sorted([max(0, min(w - 1, fx0)), max(0, min(w - 1, fx1))])
        fy0, fy1 = sorted([max(0, min(h - 1, fy0)), max(0, min(h - 1, fy1))])
        if abs(fx1 - fx0) < 4 or abs(fy1 - fy0) < 4:
            return
        self.crop_roi = (fx0, fy0, fx1, fy1)

    def _open_video(self) -> None:
        p = filedialog.askopenfilename(
            filetypes=[("Video", "*.mp4 *.avi *.mov *.mkv"), ("All", "*.*")]
        )
        if not p:
            return
        self._open_video_path(p)

    def _open_video_path(self, p: str) -> None:
        self.video_path = Path(p)
        if self.cap:
            self.cap.release()
        self.cap = cv2.VideoCapture(str(self.video_path))
        if not self.cap.isOpened():
            self.status_var.set(f"Failed to open: {self.video_path}")
            return
        self.src_fps = float(self.cap.get(cv2.CAP_PROP_FPS) or 0.0) or 10.0
        # Video duration (used for labeling convenience)
        frame_count = float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        self._video_duration_s = (
            float(frame_count / self.src_fps) if frame_count > 0 else 0.0
        )

        self.frame_idx = 0
        self.playing = False
        self.status_var.set(
            f"Loaded {self.video_path.name} (src_fps={self.src_fps:.1f})"
        )

        # Update seek bar range.
        self.seek_scale.configure(to=self._video_duration_s)
        self.seek_var.set(0.0)
        self.seek_label.config(
            text=f"{self._format_mmss(0.0)} / {self._format_mmss(self._video_duration_s)}"
        )

        # Reset cached predictions
        self._pred_cache.clear()
        self._beam_last.clear()
        self._clear_crop()

        # Load existing GT intervals for this video (if available)
        self._gt_intervals = list(self.labels_db.get(self.video_path.name, []))
        if not self._gt_intervals:
            csv_path = self.video_path.with_name(f"{self.video_path.stem}_labels.csv")
            if csv_path.exists():
                self._gt_intervals = load_labels_csv(
                    csv_path, default_end_s=self._video_duration_s
                )
        if self._gt_intervals:
            last = self._gt_intervals[-1]
            self._gt_state = str(last.get("state", "high")).lower()  # type: ignore
            self._gt_state_start_t = float(last.get("end", 0.0))
        else:
            self._gt_state = "high"
            self._gt_state_start_t = 0.0

        # Reset pipelines for a clean start.
        for p in self.pipelines.values():
            p.reset()

    def _play(self) -> None:
        if self.cap is None:
            return
        self.playing = True
        self._tick()

    def _pause(self) -> None:
        self.playing = False

    def _seek_to_time(self, t_s: float) -> None:
        if self.cap is None:
            return
        t_s = max(0.0, min(float(t_s), float(self._video_duration_s or 0.0)))
        target_frame = int(round(t_s * float(self.src_fps or 10.0)))
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, target_frame)
        self.frame_idx = target_frame
        self._pred_cache.clear()
        for p in self.pipelines.values():
            p.reset()
        self._beam_last.clear()

    def _on_seek_move(self, _v) -> None:
        t_s = float(self.seek_var.get())
        self.seek_label.config(
            text=f"{self._format_mmss(t_s)} / {self._format_mmss(self._video_duration_s)}"
        )

    def _on_seek_press(self, _event) -> None:
        self._seek_dragging = True
        self._pause()

    def _on_seek_release(self, _event) -> None:
        self._seek_dragging = False
        self._seek_to_time(float(self.seek_var.get()))

    # ----------------------------
    # Labeling helpers (optional)
    # ----------------------------

    def _on_key(self, event) -> None:
        """Keyboard shortcuts (only active when label_mode is enabled).

        Keys:
          O = OFF, L = LOW, H = HIGH, S = save labels
        """
        if not self.label_mode.get():
            return
        if self.video_path is None:
            return
        key = (event.char or "").lower()
        t_s = max(0.0, (self.frame_idx - 1) / float(self.src_fps or 10.0))
        if key == "o":
            self._set_gt_state("off", t_s)
        elif key == "l":
            self._set_gt_state("low", t_s)
        elif key == "h":
            self._set_gt_state("high", t_s)
        elif key == "s":
            self._save_labels_for_current_video()

    def _set_gt_state(self, new_state: BeamState, t_s: float) -> None:
        """Record a ground-truth state change at time t_s."""
        new_state = str(new_state).lower()  # type: ignore
        if new_state not in ("off", "low", "high"):
            return
        if t_s < 0.0:
            t_s = 0.0

        # If this is the first label interaction on this video, initialize.
        if (
            not self._gt_intervals
            and self._gt_state_start_t == 0.0
            and self._gt_state == "high"
        ):
            # Keep defaults; user can still start at t=0.
            pass

        # Close previous interval.
        if new_state != self._gt_state:
            if t_s > self._gt_state_start_t + 1e-6:
                self._gt_intervals.append(
                    {
                        "start": float(self._gt_state_start_t),
                        "end": float(t_s),
                        "state": self._gt_state,
                    }
                )
            self._gt_state = new_state  # type: ignore
            self._gt_state_start_t = float(t_s)

    def _finalize_gt_until(self, end_t: float) -> None:
        """Close the currently-open GT interval up to end_t."""
        if end_t <= self._gt_state_start_t + 1e-6:
            return
        self._gt_intervals.append(
            {
                "start": float(self._gt_state_start_t),
                "end": float(end_t),
                "state": self._gt_state,
            }
        )
        self._gt_state_start_t = float(end_t)

    def _save_labels_for_current_video(self) -> None:
        """Save or update labels.json for the currently loaded video."""
        if self.video_path is None:
            return

        # Close the open interval at current time (or full video length if known).
        t_s = max(0.0, (self.frame_idx - 1) / float(self.src_fps or 10.0))
        end_t = max(t_s, self._video_duration_s or t_s)
        self._finalize_gt_until(end_t)

        # Merge into labels_db and write to disk.
        self.labels_db[self.video_path.name] = list(self._gt_intervals)

        # Choose a save path if not provided.
        if not self.labels_path:
            from tkinter import filedialog

            self.labels_path = filedialog.asksaveasfilename(
                title="Save labels.json",
                defaultextension=".json",
                initialfile="labels.json",
            )
            if not self.labels_path:
                return

        path = Path(self.labels_path)
        # Load existing file if it exists to preserve labels for other videos.
        if path.exists():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
                if isinstance(old, dict):
                    for k, v in old.items():
                        if k not in self.labels_db:
                            self.labels_db[k] = v
            except Exception:
                pass

        path.write_text(json.dumps(self.labels_db, indent=2), encoding="utf-8")
        self.status_var.set(f"Saved labels to {path}")

    def _tick(self) -> None:
        if not self.playing or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.playing = False
            return

        t_s = self.frame_idx / float(self.src_fps)
        self.frame_idx += 1

        # Apply config from UI.
        if not self.best_settings:
            self.temporal_cfg.mode = "hold"
            self.temporal_cfg.hazard_threshold = float(
                self.temporal_cfg.hazard_threshold
            )
            self.temporal_cfg.avg_frames = int(self.temporal_cfg.avg_frames)
            self.temporal_cfg.hold_s = float(self.temporal_cfg.hold_s)
        self.ctrl_cfg.night_default_low = bool(self.night_default_low.get())

        resize_infer = int(self.resize_infer.get())
        infer_frame = frame
        if self.crop_roi is not None:
            x0, y0, x1, y1 = self.crop_roi
            crop = frame[y0:y1, x0:x1]
            if crop.size > 0:
                infer_frame = crop
        if resize_infer and resize_infer > 0:
            ih, iw = infer_frame.shape[:2]
            infer_frame = cv2.resize(
                infer_frame, (resize_infer, resize_infer), interpolation=cv2.INTER_AREA
            )
            infer_frame = cv2.resize(
                infer_frame, (iw, ih), interpolation=cv2.INTER_LINEAR
            )

        # Run selected pipelines.
        selected = [
            self.pipeline_list.get(i) for i in self.pipeline_list.curselection()
        ]
        if not selected:
            selected = [next(iter(self.pipelines.keys()))]

        # Ground-truth overlay (if labels were loaded or if labeling is active).
        gt_intervals = list(self._gt_intervals)
        if self.label_mode.get() and t_s > self._gt_state_start_t:
            # Add the current "open" interval up to now for display.
            gt_intervals.append(
                {
                    "start": float(self._gt_state_start_t),
                    "end": float(t_s),
                    "state": self._gt_state,
                }
            )
        beam_gt = gt_state_at(gt_intervals, t_s) if gt_intervals else None

        overlay_lines = [
            f"t={t_s:.2f}s  fps={self.src_fps:.1f}"
            + (f"  GT={beam_gt.upper()}" if beam_gt else "")
        ]

        # Inference subsampling: display every frame, but only run inference at ~infer_fps.
        target_infer_fps = float(self.infer_fps.get() or 0.0)
        step = (
            max(1, int(round((self.src_fps or 10.0) / target_infer_fps)))
            if target_infer_fps > 0
            else 1
        )
        idx = max(0, self.frame_idx - 1)
        do_infer = idx % step == 0

        def _apply_beam_flicker_hold(
            model_name: str, beam: BeamState, t_s: float
        ) -> BeamState:
            cfg = self.best_settings.get(model_name, {})
            flicker_min = float(cfg.get("flicker_min_s", 0.0) or 0.0)
            if flicker_min <= 0:
                return beam
            last = self._beam_last.get(model_name)
            if last is None:
                self._beam_last[model_name] = (beam, float(t_s))
                return beam
            last_beam, last_t = last
            if beam != last_beam and (t_s - last_t) < flicker_min:
                return last_beam
            if beam != last_beam:
                self._beam_last[model_name] = (beam, float(t_s))
            return beam

        for name in selected:
            pipe = self.pipelines[name]
            if do_infer or name not in self._pred_cache:
                if self.best_settings:
                    cfg = self.best_settings.get(name)
                    if cfg:
                        flicker_min = float(cfg.get("flicker_min_s", 0.0) or 0.0)
                        hold_s = float(cfg.get("hold_s", 1.0))
                        hold_s = max(hold_s, flicker_min)
                        pipe.temporal.cfg = TemporalConfig(
                            mode=str(cfg.get("mode", "hold")),
                            hazard_threshold=float(cfg.get("hazard_threshold", 0.4)),
                            avg_frames=int(cfg.get("avg_frames", 20)),
                            hold_s=hold_s,
                        )
                    else:
                        pipe.temporal.cfg = dataclasses.replace(self.temporal_cfg)
                else:
                    pipe.temporal.cfg = dataclasses.replace(self.temporal_cfg)
                pipe.ctrl_cfg = dataclasses.replace(self.ctrl_cfg)
                beam, dbg, ms = pipe.predict(infer_frame, t_s)
                beam = _apply_beam_flicker_hold(name, beam, t_s)
                self._pred_cache[name] = {
                    "beam": beam,
                    "dbg": dbg,
                    "ms": float(ms),
                    "t_s": float(t_s),
                }
            else:
                cached = self._pred_cache[name]
                beam = cached.get("beam", "high")
                dbg = cached.get("dbg", {})
                ms = cached.get("ms", 0.0)

            # Show hazard score.
            tdbg = (dbg or {}).get("temporal", {}) if isinstance(dbg, dict) else {}
            haz = float(tdbg.get("hazard_avg", tdbg.get("hazard_raw", 0.0)))

            cached_t = float(self._pred_cache.get(name, {}).get("t_s", t_s))
            age = float(t_s - cached_t)
            age_str = (
                f"  age={age*1000:.0f}ms"
                if age > (1.5 / (self.src_fps or 10.0))
                else ""
            )

            overlay_lines.append(
                f"{name}: {str(beam).upper()}  haz={haz:.2f}  ({float(ms):.0f} ms){age_str}"
            )
        # Resize frame to fit the GUI panel (keeps aspect ratio).
        display_frame = frame
        disp_w = int(self.canvas.winfo_width() or 0)
        disp_h = int(self.canvas.winfo_height() or 0)
        if disp_w > 1 and disp_h > 1:
            fh, fw = frame.shape[:2]
            scale = min(disp_w / float(fw), disp_h / float(fh))
            new_w = max(1, int(fw * scale))
            new_h = max(1, int(fh * scale))
            if new_w != fw or new_h != fh:
                interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
                display_frame = cv2.resize(frame, (new_w, new_h), interpolation=interp)
            self._disp_scale = scale
        else:
            self._disp_scale = 1.0

        # Adjust overlay font scale to fit the visible frame width.
        font_scale = 0.6
        font = cv2.FONT_HERSHEY_SIMPLEX
        thickness = 1
        if display_frame is not None:
            max_w = 1
            max_h = int(display_frame.shape[0]) - 20
            for ln in overlay_lines:
                (w, _), _ = cv2.getTextSize(ln, font, font_scale, thickness)
                max_w = max(max_w, w)
            avail_w = max(50, int(display_frame.shape[1]) - 20)
            line_h = int(18 * (font_scale / 0.5))
            total_h = len(overlay_lines) * line_h + 12
            scale_w = avail_w / float(max_w) if max_w > 0 else 1.0
            scale_h = (max_h / float(total_h)) if total_h > 0 else 1.0
            scale = min(1.0, scale_w, scale_h)
            if scale < 1.0:
                font_scale = max(0.4, font_scale * scale)

        draw_overlay(
            display_frame,
            overlay_lines,
            origin=(10, 10),
            font_scale=font_scale,
            thickness=thickness,
        )
        # Show frame centered in the canvas.
        rgb = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        imgtk = ImageTk.PhotoImage(image=img)
        self._imgtk = imgtk
        if disp_w > 1 and disp_h > 1:
            x = disp_w // 2
            y = disp_h // 2
        else:
            x = display_frame.shape[1] // 2
            y = display_frame.shape[0] // 2
        self._disp_offset = (
            x - display_frame.shape[1] // 2,
            y - display_frame.shape[0] // 2,
        )
        if self._canvas_img_id is None:
            self._canvas_img_id = self.canvas.create_image(x, y, image=imgtk)
        else:
            self.canvas.coords(self._canvas_img_id, x, y)
            self.canvas.itemconfig(self._canvas_img_id, image=imgtk)

        # Draw crop rectangle (drag or saved ROI)
        rect = None
        if self._crop_drag_rect is not None:
            rect = self._crop_drag_rect
        elif self.crop_roi is not None:
            x0, y0, x1, y1 = self.crop_roi
            ox, oy = self._disp_offset
            rect = (
                int(x0 * self._disp_scale + ox),
                int(y0 * self._disp_scale + oy),
                int(x1 * self._disp_scale + ox),
                int(y1 * self._disp_scale + oy),
            )
        if rect is not None:
            if self._crop_rect_id is None:
                self._crop_rect_id = self.canvas.create_rectangle(
                    *rect, outline="#00ff66", width=2
                )
            else:
                self.canvas.coords(self._crop_rect_id, *rect)
        elif self._crop_rect_id is not None:
            self.canvas.delete(self._crop_rect_id)
            self._crop_rect_id = None

        # Update seek bar (if not scrubbing)
        if not self._seek_dragging:
            self.seek_var.set(float(t_s))
            self.seek_label.config(
                text=f"{self._format_mmss(t_s)} / {self._format_mmss(self._video_duration_s)}"
            )

        # Schedule next tick.
        delay_ms = int(1000.0 / max(1.0, float(self.src_fps)))
        self.root.after(delay_ms, self._tick)


# ----------------------------
# GUI entry point
# ----------------------------


@dataclass
class GUIConfig:
    multi_ckpt: str = "lighting_cnn_multi.pth"
    light_cnn_ckpt: str = "lighting_cnn_classifier.pth"
    light_resnet_sd: str = "lighting_classifier_smooth.pth"
    relevance_sd: str = "light_relevance_cnn.pth"
    v3_ckpt: str = "models/lighting_v3_residual_cnn_krep_cew_20260121_180558.pth"
    v3_1_ckpt: str = (
        "models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth"
    )
    v3_2_ckpt: str = (
        "models/lighting_v3_2_residual_cnn_krep_cew_mixup_20260121_183348.pth"
    )

    temporal_mode: str = "hold"
    hazard_threshold: float = 0.4
    avg_frames: int = 20
    hold_s: float = 1.0

    night_default_low: bool = False
    night_default_high: bool = False

    video: Optional[str] = None
    labels: Optional[str] = None


def load_models_from_paths(
    cfg: GUIConfig, device: torch.device
) -> Dict[str, BaseModelAdapter]:
    """Load requested models, skipping missing ones gracefully."""
    models: Dict[str, BaseModelAdapter] = {}

    # Resolve relative paths robustly (CWD, script folder).
    script_dir = Path(__file__).resolve().parent

    def _resolve_path(pth: str) -> Path:
        pp = Path(pth)
        if pp.is_absolute():
            return pp
        for base in (Path.cwd(), script_dir):
            cand = base / pp
            if cand.exists():
                return cand
        # Fallback: if a models/ path is missing, try the base directory.
        if pp.parent.name == "models":
            for base in (Path.cwd(), script_dir):
                cand = base / pp.name
                if cand.exists():
                    return cand
        return pp

    def _try(name: str, fn) -> None:
        try:
            m = fn()
            models[m.name] = m
            print(f"[OK] Loaded {m.name}")
        except FileNotFoundError:
            print(f"[SKIP] Missing weights for {name}")
        except Exception as e:
            print(f"[SKIP] Failed to load {name}: {e}")

    if cfg.multi_ckpt:
        _try(
            "lighting_cnn_multi",
            lambda: LightingCNNMultiAdapter(_resolve_path(str(cfg.multi_ckpt)), device),
        )
    if cfg.light_cnn_ckpt:
        _try(
            "lighting_cnn_classifier",
            lambda: LightingCNNClassifierAdapter(
                _resolve_path(str(cfg.light_cnn_ckpt)), device
            ),
        )
    if cfg.light_resnet_sd:
        _try(
            "lighting_classifier_smooth",
            lambda: ResNetSmoothTODAdapter(
                _resolve_path(str(cfg.light_resnet_sd)), device
            ),
        )
    if cfg.relevance_sd:
        _try(
            "light_relevance_cnn",
            lambda: RelevanceTinyCNNAdapter(
                _resolve_path(str(cfg.relevance_sd)), device
            ),
        )
    if cfg.v3_ckpt:
        _try(
            "lighting_v3",
            lambda: LightingResidualBeamAdapter(
                _resolve_path(str(cfg.v3_ckpt)), device, name="lighting_v3"
            ),
        )
    if cfg.v3_1_ckpt:
        _try(
            "lighting_v3_1",
            lambda: LightingResidualBeamAdapter(
                _resolve_path(str(cfg.v3_1_ckpt)), device, name="lighting_v3_1"
            ),
        )
    if cfg.v3_2_ckpt:
        _try(
            "lighting_v3_2",
            lambda: LightingResidualBeamAdapter(
                _resolve_path(str(cfg.v3_2_ckpt)), device, name="lighting_v3_2"
            ),
        )

    return models


def parse_temporal_cfg(cfg: GUIConfig) -> TemporalConfig:
    return TemporalConfig(
        mode=str(cfg.temporal_mode),
        hazard_threshold=float(cfg.hazard_threshold),
        avg_frames=int(cfg.avg_frames),
        hold_s=float(cfg.hold_s),
    )


def parse_ctrl_cfg(cfg: GUIConfig) -> ControllerConfig:
    night_low = True
    if bool(cfg.night_default_high):
        night_low = False
    elif bool(cfg.night_default_low):
        night_low = True
    return ControllerConfig(night_default_low=bool(night_low))


def launch_gui(cfg: GUIConfig) -> None:
    device = _torch_device()
    models = load_models_from_paths(cfg, device)
    temporal_cfg = parse_temporal_cfg(cfg)
    ctrl_cfg = parse_ctrl_cfg(cfg)
    pipes = build_pipelines(models, temporal_cfg, ctrl_cfg)
    if not pipes:
        raise RuntimeError("No pipelines could be constructed from available models")
    if not models:
        print(
            "[WARN] No models loaded; GUI will only offer baseline pipelines (always_dim/never_dim)."
        )

    labels_db = load_labels(Path(cfg.labels)) if cfg.labels else {}

    root = tk.Tk()
    app = BenchGUI(root, pipes, labels_db=labels_db, labels_path=cfg.labels)
    if cfg.video:
        app._open_video_path(str(cfg.video))
    root.mainloop()


def main() -> None:
    launch_gui(GUIConfig())


if __name__ == "__main__":
    main()
