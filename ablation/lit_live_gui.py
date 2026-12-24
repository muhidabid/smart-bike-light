#!/usr/bin/env python3
"""LiT Live GUI: video playback + live inference + GPIO control.

Combines the live_inference model/hardware setup with the configurable GUI
controls from the benchmarking interface.
"""

from __future__ import annotations

import atexit
import time
from collections import deque
from pathlib import Path
from typing import Optional, Tuple, Dict, Any

import csv
import cv2
import numpy as np
import tkinter as tk
from tkinter import filedialog, ttk
from PIL import Image, ImageTk

import urllib.parse
import urllib.request

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms

try:
    from gpiozero import DigitalOutputDevice
except Exception:  # pragma: no cover - runtime availability depends on device
    DigitalOutputDevice = None


BEAM_CLASS_NAMES = {0: "off", 1: "low", 2: "high"}
IDX2NAME = [BEAM_CLASS_NAMES[i] for i in [0, 1, 2]]

DEFAULT_MODEL_PATH = (
    "models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth"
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


class LightingCNNMultiNet(nn.Module):
    """Multi-head CNN used by lighting_cnn_multi.pth (env + hazard)."""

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


class GPIOController:
    def __init__(
        self, pin_off_on: int = 24, pin_low_high: int = 25, enabled: bool = True
    ):
        self.enabled = enabled and DigitalOutputDevice is not None
        self.pin_off_on = pin_off_on
        self.pin_low_high = pin_low_high
        self.off_on: Optional[DigitalOutputDevice] = None
        self.low_high: Optional[DigitalOutputDevice] = None

        if self.enabled:
            self.off_on = DigitalOutputDevice(self.pin_off_on, active_high=False)
            self.low_high = DigitalOutputDevice(self.pin_low_high, active_high=True)
        elif enabled and DigitalOutputDevice is None:
            print("[GPIO] gpiozero not available; GPIO control disabled.")

        atexit.register(self.cleanup)

    def apply_class(self, cls_idx: int):
        if not self.enabled:
            return

        if cls_idx == 0:  # off
            self.off_on.on()  # 3.3V -> off
            self.low_high.off()
        elif cls_idx == 1:  # low beam
            self.off_on.off()
            self.low_high.off()
        else:  # high
            self.off_on.off()
            self.low_high.on()

    def cleanup(self):
        if not self.enabled:
            return
        try:
            self.off_on.off()
            self.low_high.off()
        except Exception:
            pass


class RemoteGPIOController:
    def __init__(self, host: str, port: int = 8840, enabled: bool = True):
        self.enabled = bool(enabled)
        self.host = host
        self.port = int(port)
        self.last_error: Optional[str] = None

    def apply_class(self, cls_idx: int):
        if not self.enabled:
            return
        qs = urllib.parse.urlencode({"cls": int(cls_idx)})
        url = f"http://{self.host}:{self.port}/apply?{qs}"
        try:
            with urllib.request.urlopen(url, timeout=0.2) as resp:
                resp.read()
            self.last_error = None
        except Exception as exc:
            self.last_error = str(exc)

    def cleanup(self):
        return


class TemporalConfig:
    def __init__(
        self,
        mode: str = "hold",
        hazard_threshold: float = 0.4,
        avg_frames: int = 20,
        hold_s: float = 1.0,
    ):
        self.mode = mode
        self.hazard_threshold = hazard_threshold
        self.avg_frames = avg_frames
        self.hold_s = hold_s


class TemporalDecision:
    def __init__(self, cfg: TemporalConfig):
        self.cfg = cfg
        self._last_dim_t: Optional[float] = None
        self._avg_buf: deque[float] = deque()

    def reset(self) -> None:
        self._last_dim_t = None
        self._avg_buf.clear()

    def update(self, t_s: float, hazard_score: float) -> Tuple[bool, Dict[str, Any]]:
        cfg = self.cfg
        hs = float(hazard_score)
        dbg: Dict[str, Any] = {"hazard_raw": hs}

        avg_n = max(1, int(cfg.avg_frames))
        self._avg_buf.append(hs)
        while len(self._avg_buf) > avg_n:
            self._avg_buf.popleft()
        hs_avg = float(sum(self._avg_buf) / float(len(self._avg_buf)))
        dbg["hazard_avg"] = hs_avg

        hazard_now = hs_avg >= float(cfg.hazard_threshold)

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


def decide_beam_from_multi(env_pred: int, hazard_bool: bool) -> str:
    if env_pred == 0:
        return "off"
    if env_pred == 1:
        return "low"
    return "low" if hazard_bool else "high"


def draw_overlay(
    frame_bgr: np.ndarray,
    lines: list[str],
    origin: Tuple[int, int] = (10, 10),
    font_scale: float = 0.6,
    thickness: int = 1,
) -> np.ndarray:
    x, y = origin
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


class LiveBenchGUI:
    def __init__(self, root: tk.Tk, model_path: str) -> None:
        self.root = root
        self.root.title("LiT Live Inference GUI")
        self.model_path = model_path
        self.model_choices = self._discover_models()
        if self.model_path not in self.model_choices and Path(self.model_path).exists():
            self.model_choices.insert(0, self.model_path)

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.backends.cudnn.benchmark = True

        self.transform = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(
                    mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]
                ),
            ]
        )

        self.model_kind = "residual"
        self.model = self._load_model()
        self.model.to(self.device)
        self.model.eval()

        self.temporal_cfg = TemporalConfig(mode="hold")
        self.temporal = TemporalDecision(self.temporal_cfg)

        self.gpio_enabled = tk.BooleanVar(value=True)
        self.remote_gpio = tk.BooleanVar(value=True)
        self.remote_host = tk.StringVar(value="10.42.0.1")
        self.remote_port = tk.IntVar(value=8840)
        self.pin_off_on = tk.IntVar(value=24)
        self.pin_low_high = tk.IntVar(value=25)
        self.gpio = GPIOController(
            self.pin_off_on.get(),
            self.pin_low_high.get(),
            enabled=self.gpio_enabled.get(),
        )

        # Video state
        self.video_path: Optional[Path] = None
        self.cap: Optional[cv2.VideoCapture] = None
        self.src_fps: float = 10.0
        self.frame_idx: int = 0
        self.playing: bool = False
        self._video_duration_s: float = 0.0

        # Inference controls
        self.infer_fps = tk.IntVar(value=5)
        self.resize_infer = tk.IntVar(value=0)
        self.hazard_thr = tk.DoubleVar(value=0.4)
        self.avg_frames = tk.IntVar(value=20)
        self.hold_s = tk.IntVar(value=1)
        self.temporal_mode = tk.StringVar(value="hold")

        # Seek
        self.seek_var = tk.DoubleVar(value=0.0)
        self._seek_dragging = False

        # Crop
        self.crop_roi: Optional[Tuple[int, int, int, int]] = None
        self._crop_drag_start: Optional[Tuple[int, int]] = None
        self._crop_drag_rect: Optional[Tuple[int, int, int, int]] = None
        self._crop_rect_id = None
        self._disp_scale = 1.0
        self._disp_offset = (0, 0)

        # Caches
        self._pred_cache: Dict[str, Any] = {}
        self._last_beam: Optional[str] = None
        self._last_beam_change_t: Optional[float] = None
        self._gt_labels: list[tuple[float, str]] = []

        self.root.protocol("WM_DELETE_WINDOW", self._on_close)

        self._build_ui()
        try:
            self.root.state("zoomed")
        except Exception:
            try:
                self.root.attributes("-zoomed", True)
            except Exception:
                pass

    def _load_model(self) -> nn.Module:
        ckpt = torch.load(self.model_path, map_location="cpu")
        arch = str(ckpt.get("arch", "")).lower()
        if "lightingcnnmulti" in arch:
            self.model_kind = "multi"
            model = LightingCNNMultiNet(
                width=int(ckpt.get("width", 48)),
                num_env_classes=int(ckpt.get("num_env_classes", 3)),
                num_hazard_classes=int(ckpt.get("num_hazard_classes", 2)),
                dropout_rate=0.0,
            )
            model.load_state_dict(ckpt["model_state"], strict=True)
            return model

        self.model_kind = "residual"
        base_width = int(ckpt.get("base_width", 48))
        blocks = tuple(ckpt.get("blocks", (2, 2, 2, 2)))
        use_se = bool(ckpt.get("use_se", True))
        dropout_rate = float(ckpt.get("dropout_rate", 0.25))
        drop_path_rate = float(ckpt.get("drop_path_rate", 0.0))

        model = LightingResidualCNNGN(
            num_classes=3,
            base_width=base_width,
            blocks=blocks,
            dropout_rate=dropout_rate,
            use_se=use_se,
            drop_path_rate=drop_path_rate,
        )
        model.load_state_dict(ckpt["model_state"], strict=True)
        return model

    def _build_ui(self) -> None:
        top = ttk.Frame(self.root)
        top.pack(fill="x", padx=8, pady=6)

        ttk.Label(top, text="Model:").pack(side="left")
        self.model_var = tk.StringVar(value=self.model_path)
        self.model_combo = ttk.Combobox(
            top,
            textvariable=self.model_var,
            values=self.model_choices,
            width=55,
            state="readonly",
        )
        self.model_combo.pack(side="left", padx=(4, 8))
        self.model_combo.bind("<<ComboboxSelected>>", self._on_model_select)

        ttk.Button(top, text="Open Video", command=self._open_video).pack(side="left")
        ttk.Button(top, text="Play", command=self._play).pack(side="left", padx=4)
        ttk.Button(top, text="Pause", command=self._pause).pack(side="left")
        ttk.Button(top, text="Clear Crop", command=self._clear_crop).pack(
            side="left", padx=4
        )

        ttk.Label(top, text="GPIO:").pack(side="left", padx=(12, 4))
        ttk.Checkbutton(
            top,
            text="Enabled",
            variable=self.gpio_enabled,
            command=self._apply_gpio_settings,
        ).pack(side="left")
        ttk.Label(top, text="off/on pin").pack(side="left", padx=(6, 2))
        ttk.Entry(top, textvariable=self.pin_off_on, width=4).pack(side="left")
        ttk.Label(top, text="low/high pin").pack(side="left", padx=(6, 2))
        ttk.Entry(top, textvariable=self.pin_low_high, width=4).pack(side="left")
        ttk.Button(top, text="Apply", command=self._apply_gpio_settings).pack(
            side="left", padx=4
        )

        ttk.Label(top, text="Remote GPIO:").pack(side="left", padx=(12, 4))
        ttk.Checkbutton(
            top,
            text="Use",
            variable=self.remote_gpio,
            command=self._apply_gpio_settings,
        ).pack(side="left")
        ttk.Label(top, text="host").pack(side="left", padx=(6, 2))
        ttk.Entry(top, textvariable=self.remote_host, width=12).pack(side="left")
        ttk.Label(top, text="port").pack(side="left", padx=(6, 2))
        ttk.Entry(top, textvariable=self.remote_port, width=5).pack(side="left")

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

        sliders = ttk.Frame(self.root)
        sliders.pack(fill="x", padx=8, pady=6)

        def _add_slider(
            row: int,
            text: str,
            var: tk.Variable,
            frm: float,
            to: float,
            is_int: bool = False,
            fmt: Optional[str] = None,
            fmt_fn=None,
        ):
            ttk.Label(sliders, text=text).grid(row=row, column=0, sticky="w")
            val_text = tk.StringVar()

            def _on_change(v) -> None:
                fv = float(v)
                if is_int:
                    iv = int(round(fv))
                    var.set(iv)
                    val_text.set(fmt_fn(iv) if fmt_fn else str(iv))
                else:
                    var.set(fv)
                    val_text.set(fmt_fn(fv) if fmt_fn else (fmt or "{:.2f}").format(fv))

            s = ttk.Scale(
                sliders,
                from_=frm,
                to=to,
                orient="horizontal",
                variable=var,
                command=_on_change,
            )
            s.grid(row=row, column=1, sticky="ew", padx=6)
            val = ttk.Label(sliders, textvariable=val_text, width=8)
            val.grid(row=row, column=2, sticky="e")
            sliders.grid_columnconfigure(1, weight=1)
            _on_change(var.get())

        _add_slider(0, "Infer FPS", self.infer_fps, 1.0, 10.0, is_int=True)
        _add_slider(
            1,
            "Resize infer (0=off)",
            self.resize_infer,
            0,
            512,
            is_int=True,
            fmt_fn=lambda v: "off" if int(v) <= 0 else f"{int(v)}x{int(v)}",
        )
        _add_slider(2, "Hazard threshold", self.hazard_thr, 0.05, 0.95, fmt="{:.2f}")
        _add_slider(3, "Avg frames", self.avg_frames, 1, 40, is_int=True)
        _add_slider(4, "Hold (s)", self.hold_s, 0, 10, is_int=True)

        mode_row = ttk.Frame(self.root)
        mode_row.pack(fill="x", padx=8, pady=(0, 6))
        ttk.Label(mode_row, text="Temporal mode:").pack(side="left")
        ttk.Combobox(
            mode_row, values=["none", "hold"], textvariable=self.temporal_mode, width=8
        ).pack(side="left", padx=6)

        help_frame = ttk.Frame(self.root)
        help_frame.pack(fill="x", padx=8, pady=(0, 6))
        help_text = (
            "Infer FPS: how often the model runs. Higher = faster reactions, more compute.\n"
            "Resize infer: downscale before inference. Higher = faster, less detail.\n"
            "Hazard threshold: low-prob score needed to dim. Higher = fewer dim events.\n"
            "Avg frames: average low-prob over last N frames. Higher = smoother, slower.\n"
            "Hold (s): hold any beam change for this long to reduce flicker.\n"
            "Temporal mode: none=instant, hold=stay LOW for a while after dim.\n"
            "Crop: drag on the video to set the inference area (Clear Crop resets)."
        )
        ttk.Label(help_frame, text=help_text, wraplength=900, justify="left").pack(
            fill="x"
        )

        self.status_var = tk.StringVar(
            value=f"Model: {Path(self.model_path).name} | Device: {self.device}"
        )
        ttk.Label(self.root, textvariable=self.status_var).pack(
            fill="x", padx=8, pady=(0, 6)
        )

    def _format_mmss(self, t_s: float) -> str:
        t_s = max(0.0, float(t_s))
        m = int(t_s // 60.0)
        s = int(t_s % 60.0)
        return f"{m}:{s:02d}"

    def _discover_models(self) -> list[str]:
        choices: list[str] = []
        for p in sorted(Path(".").glob("*.pth")):
            choices.append(str(p))
        models_dir = Path("models")
        if models_dir.exists():
            for p in sorted(models_dir.glob("*.pth")):
                choices.append(str(p))
        if not choices:
            choices.append(DEFAULT_MODEL_PATH)
        # De-dup while preserving order
        seen = set()
        out = []
        for c in choices:
            if c in seen:
                continue
            seen.add(c)
            out.append(c)
        return out

    def _on_model_select(self, _event=None) -> None:
        new_path = str(self.model_var.get()).strip()
        if not new_path or new_path == self.model_path:
            return
        if not Path(new_path).exists():
            self.status_var.set(f"Model not found: {new_path}")
            return
        try:
            self.model_path = new_path
            self.model = self._load_model()
            self.model.to(self.device)
            self.model.eval()
            self._pred_cache.clear()
            self.temporal.reset()
            self._last_beam = None
            self._last_beam_change_t = None
            self.status_var.set(
                f"Model: {Path(self.model_path).name} | Device: {self.device}"
            )
        except Exception as exc:
            self.status_var.set(f"Failed to load model: {exc}")

    def _apply_gpio_settings(self) -> None:
        if self.gpio is not None:
            self.gpio.cleanup()
        if self.remote_gpio.get():
            host = str(self.remote_host.get()).strip()
            port = int(self.remote_port.get() or 8840)
            self.gpio = RemoteGPIOController(host, port, enabled=True)
        else:
            self.gpio = GPIOController(
                self.pin_off_on.get(),
                self.pin_low_high.get(),
                enabled=self.gpio_enabled.get(),
            )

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
        frame_count = float(self.cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0)
        self._video_duration_s = (
            float(frame_count / self.src_fps) if frame_count > 0 else 0.0
        )

        self.frame_idx = 0
        self.playing = False
        self._gt_labels = self._load_gt_labels(self.video_path)
        gt_msg = "GT=loaded" if self._gt_labels else "GT=none"
        self.status_var.set(
            f"Loaded {self.video_path.name} (src_fps={self.src_fps:.1f}) | {gt_msg}"
        )

        self.seek_scale.configure(to=self._video_duration_s)
        self.seek_var.set(0.0)
        self.seek_label.config(
            text=f"{self._format_mmss(0.0)} / {self._format_mmss(self._video_duration_s)}"
        )

        self._pred_cache.clear()
        self.temporal.reset()
        self._last_beam = None
        self._last_beam_change_t = None
        self._clear_crop()

    def _load_gt_labels(self, video_path: Path) -> list[tuple[float, str]]:
        label_path = video_path.with_name(f"{video_path.stem}_labels.csv")
        if not label_path.exists():
            return []
        rows: list[tuple[float, str]] = []
        try:
            with open(label_path, "r", newline="", encoding="utf-8") as f:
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
        rows.sort(key=lambda x: x[0])
        return rows

    def _gt_at(self, t_s: float) -> Optional[str]:
        if not self._gt_labels:
            return None
        cur = None
        for ts, val in self._gt_labels:
            if ts > t_s:
                break
            cur = val
        return cur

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
        self.temporal.reset()
        self._last_beam = None
        self._last_beam_change_t = None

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

    @torch.no_grad()
    def _infer(
        self, frame_bgr: np.ndarray
    ) -> Tuple[int, np.ndarray, float, float, Optional[np.ndarray]]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = Image.fromarray(rgb)
        tens = self.transform(img).unsqueeze(0).to(self.device, non_blocking=True)
        t0 = time.perf_counter()
        if self.model_kind == "multi":
            out_env, out_haz = self.model(tens)
            env_probs = torch.softmax(out_env, dim=1).squeeze(0).detach().cpu().numpy()
            haz_probs = torch.softmax(out_haz, dim=1).squeeze(0).detach().cpu().numpy()
            pred = int(np.argmax(env_probs))
            hazard_score = float(haz_probs[1])
            t1 = time.perf_counter()
            return pred, env_probs, (t1 - t0) * 1000.0, hazard_score, haz_probs
        else:
            logits = self.model(tens)
            probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
            t1 = time.perf_counter()
            pred = int(np.argmax(probs))
            hazard_score = float(probs[1])
            return pred, probs, (t1 - t0) * 1000.0, hazard_score, None

    def _tick(self) -> None:
        if not self.playing or self.cap is None:
            return

        ok, frame = self.cap.read()
        if not ok or frame is None:
            self.playing = False
            return

        t_s = self.frame_idx / float(self.src_fps or 10.0)
        self.frame_idx += 1

        self.temporal_cfg.mode = str(self.temporal_mode.get())
        self.temporal_cfg.hazard_threshold = float(self.hazard_thr.get())
        self.temporal_cfg.avg_frames = int(self.avg_frames.get())
        self.temporal_cfg.hold_s = float(self.hold_s.get())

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

        target_infer_fps = float(self.infer_fps.get() or 0.0)
        step = (
            max(1, int(round((self.src_fps or 10.0) / target_infer_fps)))
            if target_infer_fps > 0
            else 1
        )
        idx = max(0, self.frame_idx - 1)
        do_infer = idx % step == 0

        if do_infer or not self._pred_cache:
            pred, probs, infer_ms, hazard_score, haz_probs = self._infer(infer_frame)
            hazard_bool, haz_dbg = self.temporal.update(t_s, hazard_score)
            desired_beam = decide_beam_from_multi(pred, hazard_bool)
            self._pred_cache = {
                "pred": pred,
                "probs": probs,
                "haz_probs": haz_probs,
                "beam": desired_beam,
                "infer_ms": float(infer_ms),
                "t_s": float(t_s),
                "haz_dbg": haz_dbg,
            }
        else:
            pred = int(self._pred_cache.get("pred", 2))
            probs = self._pred_cache.get("probs", np.array([0.0, 0.0, 1.0]))
            haz_probs = self._pred_cache.get("haz_probs", None)
            desired_beam = str(self._pred_cache.get("beam", "high"))
            infer_ms = float(self._pred_cache.get("infer_ms", 0.0))
            haz_dbg = self._pred_cache.get("haz_dbg", {})

        beam_hold_active = False
        applied_beam = desired_beam
        hold_s = float(self.temporal_cfg.hold_s or 0.0)
        if (
            hold_s > 0
            and self._last_beam is not None
            and desired_beam != self._last_beam
        ):
            last_t = float(self._last_beam_change_t or 0.0)
            if (t_s - last_t) < hold_s:
                applied_beam = self._last_beam
                beam_hold_active = True

        if self._last_beam != applied_beam:
            self._last_beam = applied_beam
            self._last_beam_change_t = float(t_s)

        cls_idx = {"off": 0, "low": 1, "high": 2}.get(applied_beam, 2)
        self.gpio.apply_class(cls_idx)

        hold_active = bool(haz_dbg.get("hold_active", False))
        hazard_avg = (
            float(haz_dbg.get("hazard_avg", 0.0)) if isinstance(haz_dbg, dict) else 0.0
        )
        age = float(t_s - float(self._pred_cache.get("t_s", t_s)))
        age_str = (
            f" age={age*1000:.0f}ms" if age > (1.5 / (self.src_fps or 10.0)) else ""
        )

        gt = self._gt_at(t_s)
        gt_txt = gt.upper() if gt else "N/A"

        gpio_state = "GPIO off"
        if self.gpio.enabled:
            if cls_idx == 0:
                gpio_state = "GPIO24=HIGH (off), GPIO25=LOW (low)"
            elif cls_idx == 1:
                gpio_state = "GPIO24=LOW (on), GPIO25=LOW (low)"
            else:
                gpio_state = "GPIO24=LOW (on), GPIO25=HIGH (high)"

        if self.model_kind == "multi" and haz_probs is not None:
            haz_txt = f"haz={haz_probs[1]:.2f}"
        else:
            haz_txt = f"low={probs[1]:.2f}"

        overlay_lines = [
            f"t={t_s:.2f}s  fps={self.src_fps:.1f}  infer_ms={infer_ms:.0f}{age_str}",
            f"pred={IDX2NAME[pred]}  off={probs[0]:.2f} low={probs[1]:.2f} high={probs[2]:.2f}",
            f"beam={applied_beam.upper()}  gt={gt_txt}  low_avg={hazard_avg:.2f}  hold={'on' if hold_active else 'off'}  beam_hold={'on' if beam_hold_active else 'off'}",
            f"{haz_txt}",
            gpio_state,
        ]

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

        draw_overlay(
            display_frame, overlay_lines, origin=(10, 10), font_scale=0.6, thickness=1
        )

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

        if not self._seek_dragging:
            self.seek_var.set(float(t_s))
            self.seek_label.config(
                text=f"{self._format_mmss(t_s)} / {self._format_mmss(self._video_duration_s)}"
            )

        delay_ms = int(1000.0 / max(1.0, float(self.src_fps)))
        self.root.after(delay_ms, self._tick)

    def _on_close(self) -> None:
        self.playing = False
        if self.cap:
            self.cap.release()
        if self.gpio:
            self.gpio.cleanup()
        self.root.destroy()


def main() -> None:
    root = tk.Tk()
    LiveBenchGUI(root, DEFAULT_MODEL_PATH)
    root.mainloop()


if __name__ == "__main__":
    main()
