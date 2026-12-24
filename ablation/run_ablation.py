#!/usr/bin/env python3
"""Run a full ablation study on available ground-truth videos (no CLI args)."""

from __future__ import annotations

import csv
import json
import os
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

import matplotlib.pyplot as plt

# Reuse pipeline/model adapters from lit_bench.
import lit_bench as lb

ROOT = Path(__file__).resolve().parent
GT_DIR = ROOT / "examples" / "ground truth videos"
OUT_DIR = ROOT / "ablation_artifacts"
TRIM_PATH = ROOT / "ablation_trim.json"
_TRIM_DB: Optional[Dict[str, List[List[float]]]] = None

# Core inference config (kept small and stable).
INFER_FPS = 5.0
QUALITY_FPS = 1.0
TEMPORAL_MODE = "hold"

# Sample extraction
SAMPLE_MISMATCHES = 6
SAMPLE_CORRECT = 4

# Downscale variants (original acts as "high")
LOW_W = 320
MED_W = 640
HIGH_W = 960
TARGET_FPS = 10.0

# Tuning grid (per-model). Keep small to avoid long runtimes.
TUNING_GRID = [
    {"hazard_threshold": 0.3, "avg_frames": 10, "hold_s": 0.5, "mode": "hold"},
    {"hazard_threshold": 0.3, "avg_frames": 20, "hold_s": 1.0, "mode": "hold"},
    {"hazard_threshold": 0.4, "avg_frames": 10, "hold_s": 0.5, "mode": "hold"},
    {"hazard_threshold": 0.4, "avg_frames": 20, "hold_s": 1.0, "mode": "hold"},
    {"hazard_threshold": 0.5, "avg_frames": 10, "hold_s": 1.0, "mode": "hold"},
    {"hazard_threshold": 0.5, "avg_frames": 20, "hold_s": 2.0, "mode": "hold"},
]

# Skip YOLO pipelines to keep ablation fast.
USE_YOLO = False

# Minimum stable duration for GT and predictions to avoid flicker.
FLICKER_GRID = [1.0, 2.0, 3.0]

# Composite score weights (safety-first).
SCORE_WEIGHTS = {
    "recall": 0.55,
    "fpr": 0.25,
    "latency": 0.20,
}
LATENCY_PENALTY_S = 10.0
LATENCY_NORM_S = 5.0


BEAM_LABELS = ["off", "low", "high"]
BEAM_TO_IDX = {k: i for i, k in enumerate(BEAM_LABELS)}


def _safe_mkdir(p: Path) -> None:
    p.mkdir(parents=True, exist_ok=True)


def _load_trim_db() -> Dict[str, List[List[float]]]:
    global _TRIM_DB
    if _TRIM_DB is not None:
        return _TRIM_DB
    if not TRIM_PATH.exists():
        _TRIM_DB = {}
        return _TRIM_DB
    try:
        data = json.loads(TRIM_PATH.read_text(encoding="utf-8"))
    except Exception:
        data = {}
    _TRIM_DB = data if isinstance(data, dict) else {}
    return _TRIM_DB


def _trim_ranges_for(
    video_name: str, dur: Optional[float] = None
) -> List[Tuple[float, float]]:
    db = _load_trim_db()
    raw = db.get(video_name) or db.get(Path(video_name).stem) or []
    out: List[Tuple[float, float]] = []
    for rr in raw:
        try:
            start_s = float(rr[0])
            end_s = float(rr[1])
        except Exception:
            continue
        if dur is not None:
            start_s = max(0.0, min(start_s, dur))
            end_s = max(0.0, min(end_s, dur))
        if end_s > start_s:
            out.append((start_s, end_s))
    return out


def _in_trim_ranges(t_s: float, ranges: List[Tuple[float, float]]) -> bool:
    if not ranges:
        return True
    for start_s, end_s in ranges:
        if start_s <= t_s <= end_s:
            return True
    return False


def _segment_fully_inside_trim(
    segment: Segment, ranges: List[Tuple[float, float]]
) -> bool:
    if not ranges:
        return True
    seg_start = float(segment.start_s)
    seg_end = float(segment.end_s)
    for start_s, end_s in ranges:
        if seg_start >= start_s and seg_end <= end_s:
            return True
    return False


def _torch_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def _stabilize_label_events(
    rows: List[Tuple[float, str]], min_s: float
) -> List[Tuple[float, str]]:
    if not rows:
        return rows
    out = [rows[0]]
    last_t, last_state = rows[0]
    for t_s, state in rows[1:]:
        if state == last_state:
            continue
        if (t_s - last_t) < min_s:
            # Ignore rapid toggles.
            continue
        out.append((t_s, state))
        last_t, last_state = t_s, state
    return out


def _load_labels_csv(path: Path, min_s: float = 0.0) -> List[Tuple[float, str]]:
    rows: List[Tuple[float, str]] = []
    if not path.exists():
        return rows
    with open(path, "r", newline="", encoding="utf-8") as f:
        r = csv.DictReader(f)
        for row in r:
            try:
                t_s = float(row.get("video_time_s", "0") or 0.0)
                val = str(row.get("button_value", "")).strip().lower()
            except Exception:
                continue
            if val in BEAM_TO_IDX:
                rows.append((t_s, val))
    rows.sort(key=lambda x: x[0])
    if min_s > 0:
        rows = _stabilize_label_events(rows, min_s)
    return rows


def _gt_at(labels: List[Tuple[float, str]], t_s: float) -> Optional[str]:
    if not labels:
        return None
    cur = None
    for ts, val in labels:
        if ts > t_s:
            break
        cur = val
    return cur


def _gt_changes(
    labels: List[Tuple[float, str]], start: float, end: float
) -> List[Tuple[float, str]]:
    out: List[Tuple[float, str]] = []
    prev = None
    for ts, val in labels:
        if ts < start:
            prev = val
            continue
        if ts > end:
            break
        if prev != val:
            out.append((ts, val))
        prev = val
    return out


def _resize_video(src: Path, dst: Path, width: int, target_fps: float) -> None:
    if dst.exists():
        print(f"[SKIP] Resize exists: {dst.name}")
        return
    print(f"[BUILD] Resize {src.name} -> {dst.name} ({width}px @ {target_fps:.1f}fps)")
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {src}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
    if w <= 0 or h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid size for {src}")
    if width >= w:
        width = w
    scale = width / float(w)
    new_w = int(round(w * scale))
    new_h = int(round(h * scale))

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    _safe_mkdir(dst.parent)
    out = cv2.VideoWriter(str(dst), fourcc, float(target_fps), (new_w, new_h))
    if not out.isOpened():
        cap.release()
        raise RuntimeError(f"Failed to open writer for {dst}")

    frame_idx = 0
    next_t = 0.0
    step = 1.0 / float(target_fps)
    last_log = time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        t_s = float(frame_idx) / float(fps)
        frame_idx += 1
        frame = cv2.resize(frame, (new_w, new_h), interpolation=cv2.INTER_AREA)
        if t_s + 1e-6 < next_t:
            continue
        # If source FPS is lower than target, duplicate frames to match cadence.
        while next_t <= t_s + 1e-6:
            out.write(frame)
            next_t += step
        if time.time() - last_log > 5.0:
            print(f"  ... {src.name}: {t_s:.1f}s processed")
            last_log = time.time()
    cap.release()
    out.release()
    print(f"[DONE] Resize {dst.name}")


def _copy_labels(src_csv: Path, dst_csv: Path, dst_video_name: str) -> None:
    if dst_csv.exists():
        return
    with open(src_csv, "r", newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    for i in range(1, len(rows)):
        if len(rows[i]) >= 3:
            rows[i][2] = dst_video_name
    _safe_mkdir(dst_csv.parent)
    with open(dst_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerows(rows)


def _quality_metrics(frame: np.ndarray) -> Dict[str, float]:
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    mean = float(np.mean(gray))
    std = float(np.std(gray))
    blur = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    # Simple noise estimate: residual from Gaussian blur.
    blur_img = cv2.GaussianBlur(gray, (5, 5), 0)
    noise = float(np.std(gray.astype(np.float32) - blur_img.astype(np.float32)))
    return {"brightness": mean, "contrast": std, "blur": blur, "noise": noise}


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


def gn(num_channels: int, num_groups: int = 8):
    g = min(num_groups, num_channels)
    while num_channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, num_channels)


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


class ResidualBeamModel:
    def __init__(self, name: str, ckpt_path: Path, device: torch.device):
        self.name = name
        self.device = device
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

    @torch.no_grad()
    def predict(self, frame_bgr: np.ndarray) -> Tuple[int, np.ndarray, float]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        img = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        tens = torch.from_numpy(img).float() / 255.0
        tens = tens.permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
        tens = (tens - mean) / std
        tens = tens.unsqueeze(0).to(self.device)
        t0 = time.perf_counter()
        logits = self.model(tens)
        probs = torch.softmax(logits, dim=1).squeeze(0).detach().cpu().numpy()
        t1 = time.perf_counter()
        pred = int(np.argmax(probs))
        return pred, probs, (t1 - t0) * 1000.0


@dataclass
class Segment:
    video_path: Path
    labels_path: Path
    start_s: float
    end_s: float
    variant: str
    chunk_id: str


def _make_segments() -> List[Segment]:
    vids = []
    for p in sorted(GT_DIR.glob("*")):
        if p.suffix.lower() not in (".avi", ".mp4", ".mov", ".mkv"):
            continue
        label_path = p.with_name(f"{p.stem}_labels.csv")
        if label_path.exists():
            vids.append((p, label_path))

    segments: List[Segment] = []
    for vp, lp in vids:
        cap = cv2.VideoCapture(str(vp))
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0.0
        cap.release()
        dur = (float(n) / float(fps)) if n > 0 else 0.0
        if vp.stem in ("bike-yt1", "bike-yt2", "bike-yt"):
            chunk = 30.0
            i = 0
            t = 0.0
            while t < dur:
                segments.append(
                    Segment(vp, lp, t, min(dur, t + chunk), "high", f"chunk_{i:02d}")
                )
                t += chunk
                i += 1
        else:
            segments.append(Segment(vp, lp, 0.0, dur, "high", "full"))
    return segments


def _build_variants(segments: List[Segment]) -> List[Segment]:
    low_dir = OUT_DIR / "videos_low"
    med_dir = OUT_DIR / "videos_med"
    high_dir = OUT_DIR / "videos_high"
    _safe_mkdir(low_dir)
    _safe_mkdir(med_dir)
    _safe_mkdir(high_dir)

    out: List[Segment] = []
    for seg in segments:
        # High (normalized)
        high_video = high_dir / seg.video_path.name
        _resize_video(seg.video_path, high_video, HIGH_W, TARGET_FPS)
        high_labels = high_dir / seg.labels_path.name
        _copy_labels(seg.labels_path, high_labels, high_video.name)
        out.append(
            Segment(
                high_video, high_labels, seg.start_s, seg.end_s, "high", seg.chunk_id
            )
        )
        # Low
        low_video = low_dir / seg.video_path.name
        _resize_video(seg.video_path, low_video, LOW_W, TARGET_FPS)
        low_labels = low_dir / seg.labels_path.name
        _copy_labels(seg.labels_path, low_labels, low_video.name)
        out.append(
            Segment(low_video, low_labels, seg.start_s, seg.end_s, "low", seg.chunk_id)
        )
        # Medium
        med_video = med_dir / seg.video_path.name
        _resize_video(seg.video_path, med_video, MED_W, TARGET_FPS)
        med_labels = med_dir / seg.labels_path.name
        _copy_labels(seg.labels_path, med_labels, med_video.name)
        out.append(
            Segment(med_video, med_labels, seg.start_s, seg.end_s, "med", seg.chunk_id)
        )
    return out


def _precompute_raw_cache(
    segment: Segment,
    predictors: Dict[str, Any],
    model_meta: Dict[str, Dict[str, Any]],
) -> Dict[str, Any]:
    cache_path = _raw_cache_path(segment)
    if cache_path.exists():
        try:
            return json.loads(cache_path.read_text(encoding="utf-8"))
        except Exception:
            pass

    print(f"[RAW] {segment.video_path.name} {segment.variant} {segment.chunk_id}")
    cap = cv2.VideoCapture(str(segment.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {segment.video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    start_frame = int(round(segment.start_s * fps))
    end_frame = int(round(segment.end_s * fps))
    end_frame = min(end_frame, total_frames)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    infer_step = max(1, int(round(fps / INFER_FPS)))
    qual_step = max(1, int(round(fps / QUALITY_FPS)))

    raw: Dict[str, List[Dict[str, Any]]] = {m: [] for m in predictors.keys()}
    infer_ms: Dict[str, List[float]] = {m: [] for m in predictors.keys()}
    qual_accum: List[Dict[str, float]] = []

    idx = start_frame
    last_log = time.time()
    while idx < end_frame:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        t_s = idx / float(fps)

        if (idx - start_frame) % qual_step == 0:
            qual_accum.append(_quality_metrics(frame))

        if (idx - start_frame) % infer_step == 0:
            for name, pred in predictors.items():
                if isinstance(pred, ResidualBeamModel):
                    pcls, probs, ms = pred.predict(frame)
                    hazard_score = float(probs[1])
                    env_pred = int(pcls)
                else:
                    beam, dbg, ms = pred.predict(frame, t_s)
                    # hazard_raw from temporal dbg
                    haz_dbg = (
                        (dbg or {}).get("temporal", {}) if isinstance(dbg, dict) else {}
                    )
                    hazard_score = float(haz_dbg.get("hazard_raw", 0.0))
                    # env prediction from env model dbg if present
                    env_pred = 0
                    if isinstance(dbg, dict):
                        env_key = model_meta.get(name, {}).get("env_model")
                        if env_key and env_key in dbg:
                            env_pred = _env_pred_from_dbg(dbg.get(env_key, {}))
                        else:
                            # fallback: beam -> env_pred
                            if isinstance(beam, str):
                                env_pred = {"off": 0, "low": 1, "high": 2}.get(beam, 0)

                raw[name].append(
                    {
                        "t_s": round(t_s, 3),
                        "env_pred": env_pred,
                        "hazard_score": hazard_score,
                        "infer_ms": float(ms),
                    }
                )
                infer_ms[name].append(float(ms))

        idx += 1
        if time.time() - last_log > 5.0:
            print(f"  ... raw t={t_s:.1f}s")
            last_log = time.time()

    cap.release()
    q = {
        k: float(np.mean([d[k] for d in qual_accum])) if qual_accum else 0.0
        for k in ["brightness", "contrast", "blur", "noise"]
    }
    payload = {
        "video": segment.video_path.name,
        "variant": segment.variant,
        "chunk": segment.chunk_id,
        "start_s": segment.start_s,
        "end_s": segment.end_s,
        "fps": float(fps),
        "infer_fps": float(INFER_FPS),
        "quality": q,
        "raw": raw,
    }
    _safe_mkdir(cache_path.parent)
    cache_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def _apply_beam_hold(
    last_beam: Optional[str],
    last_change_t: Optional[float],
    desired: str,
    t_s: float,
    hold_s: float,
    flicker_min_s: float,
) -> Tuple[str, bool, float]:
    hold_s = max(float(hold_s), float(flicker_min_s))
    if hold_s > 0 and last_beam is not None and desired != last_beam:
        last_t = float(last_change_t or 0.0)
        if (t_s - last_t) < hold_s:
            return last_beam, True, last_t
    return desired, False, t_s


def _evaluate_segment(
    segment: Segment,
    predictors: Dict[str, Any],
    temporal_cfg: lb.TemporalConfig,
    ctrl_cfg: lb.ControllerConfig,
    model_filter: Optional[List[str]] = None,
    include_frames: bool = True,
    flicker_min_s: float = 0.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    names = list(predictors.keys())
    if model_filter is not None:
        names = [n for n in names if n in model_filter]

    for name in names:
        model = predictors[name]
        if hasattr(model, "reset"):
            model.reset()
        if hasattr(model, "temporal") and hasattr(model.temporal, "reset"):
            model.temporal.reset()

    cap = cv2.VideoCapture(str(segment.video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open {segment.video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    labels = _load_labels_csv(segment.labels_path, min_s=0.0)
    if flicker_min_s > 0:
        labels = _stabilize_label_events(labels, float(flicker_min_s))
    trim_ranges = _trim_ranges_for(segment.video_path.name)
    if trim_ranges and not _segment_fully_inside_trim(segment, trim_ranges):
        return [], []

    start_frame = int(round(segment.start_s * fps))
    end_frame = int(round(segment.end_s * fps))
    end_frame = min(end_frame, total_frames)
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    infer_step = max(1, int(round(fps / INFER_FPS)))
    qual_step = max(1, int(round(fps / QUALITY_FPS)))

    stats_rows: List[Dict[str, Any]] = []
    frame_rows: List[Dict[str, Any]] = []

    # per-model state
    last_beam: Dict[str, Optional[str]] = {k: None for k in names}
    last_change_t: Dict[str, Optional[float]] = {k: None for k in names}
    beam_hold_active: Dict[str, bool] = {k: False for k in names}
    pred_timeline: Dict[str, List[Tuple[float, str]]] = {k: [] for k in names}
    conf_mat: Dict[str, np.ndarray] = {
        k: np.zeros((3, 3), dtype=np.int64) for k in names
    }
    infer_ms: Dict[str, List[float]] = {k: [] for k in names}
    correct: Dict[str, int] = {k: 0 for k in names}
    total: Dict[str, int] = {k: 0 for k in names}

    qual_accum: List[Dict[str, float]] = []

    idx = start_frame
    last_log = time.time()
    while idx < end_frame:
        ok, frame = cap.read()
        if not ok or frame is None:
            break
        t_s = idx / float(fps)
        if not _in_trim_ranges(t_s, trim_ranges):
            idx += 1
            continue

        if (idx - start_frame) % qual_step == 0:
            qual_accum.append(_quality_metrics(frame))

        if (idx - start_frame) % infer_step == 0:
            gt = _gt_at(labels, t_s)
            if gt is None:
                idx += 1
                continue

            for name in names:
                pred = predictors[name]
                if isinstance(pred, ResidualBeamModel):
                    pcls, probs, ms = pred.predict(frame)
                    hazard_score = float(probs[1])
                    hazard_bool, _ = pred.temporal.update(t_s, hazard_score)
                    desired = lb.decide_beam_from_multi(pcls, hazard_bool)
                else:
                    beam, _dbg, ms = pred.predict(frame, t_s)
                    desired = beam

                applied, hold_on, change_t = _apply_beam_hold(
                    last_beam[name],
                    last_change_t[name],
                    desired,
                    t_s,
                    float(temporal_cfg.hold_s),
                    float(flicker_min_s),
                )
                beam_hold_active[name] = hold_on
                if applied != last_beam[name]:
                    last_beam[name] = applied
                    last_change_t[name] = change_t

                pred_timeline[name].append((t_s, applied))
                infer_ms[name].append(ms)
                total[name] += 1
                gt_idx = BEAM_TO_IDX.get(gt, 0)
                pr_idx = BEAM_TO_IDX.get(applied, 0)
                conf_mat[name][gt_idx, pr_idx] += 1
                if applied == gt:
                    correct[name] += 1

                if include_frames:
                    frame_rows.append(
                        {
                            "video": segment.video_path.name,
                            "variant": segment.variant,
                            "chunk": segment.chunk_id,
                            "t_s": round(t_s, 3),
                            "model": name,
                            "pred": applied,
                            "gt": gt,
                        }
                    )

        idx += 1
        if time.time() - last_log > 5.0:
            print(
                f"[RUN] {segment.video_path.name} {segment.variant} {segment.chunk_id} t={t_s:.1f}s"
            )
            last_log = time.time()

    cap.release()

    # Aggregate quality metrics
    q = {
        k: float(np.mean([d[k] for d in qual_accum])) if qual_accum else 0.0
        for k in ["brightness", "contrast", "blur", "noise"]
    }

    # Compute latency metrics
    gt_changes = _gt_changes(labels, segment.start_s, segment.end_s)
    latency_rows: Dict[str, List[float]] = {k: [] for k in predictors}
    tolerance = 0.5
    min_match_dur = 2.0

    for name, timeline in pred_timeline.items():
        if not timeline:
            continue
        # build quick lookup of predictions
        for t_change, new_state in gt_changes:
            match_t = None
            # consider a small lookback tolerance
            for t_pred, p in timeline:
                if t_pred + tolerance < t_change:
                    continue
                if p != new_state:
                    continue
                # ensure stability window
                stable = True
                for t_pred2, p2 in timeline:
                    if t_pred2 < t_pred:
                        continue
                    if t_pred2 > t_pred + min_match_dur:
                        break
                    if p2 != new_state:
                        stable = False
                        break
                if stable:
                    match_t = t_pred
                    break
            if match_t is not None:
                latency = max(0.0, match_t - t_change)
                latency_rows[name].append(latency)

    # Per-model stats
    for name in names:
        cm = conf_mat[name]
        acc = float(correct[name] / max(1, total[name]))
        # Binary metrics: low vs not-low
        tp = int(cm[1, 1])
        fn = int(cm[1, 0] + cm[1, 2])
        fp = int(cm[0, 1] + cm[2, 1])
        tn = int(cm[0, 0] + cm[0, 2] + cm[2, 0] + cm[2, 2])
        precision = float(tp / max(1, (tp + fp)))
        recall = float(tp / max(1, (tp + fn)))
        fpr = float(fp / max(1, (fp + tn)))
        lat = latency_rows.get(name, [])
        stats_rows.append(
            {
                "model": name,
                "video": segment.video_path.name,
                "variant": segment.variant,
                "chunk": segment.chunk_id,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "accuracy": acc,
                "precision": precision,
                "recall": recall,
                "fpr": fpr,
                "tp_low": tp,
                "fp_low": fp,
                "fn_low": fn,
                "tn_low": tn,
                "latency_mean_s": float(np.mean(lat)) if lat else 0.0,
                "latency_median_s": float(np.median(lat)) if lat else 0.0,
                "latency_n": len(lat),
                "infer_ms_mean": (
                    float(np.mean(infer_ms[name])) if infer_ms[name] else 0.0
                ),
                "temporal_mode": temporal_cfg.mode,
                "hazard_threshold": float(temporal_cfg.hazard_threshold),
                "avg_frames": int(temporal_cfg.avg_frames),
                "hold_s": float(temporal_cfg.hold_s),
                "flicker_min_s": float(flicker_min_s),
                "brightness": q["brightness"],
                "contrast": q["contrast"],
                "blur": q["blur"],
                "noise": q["noise"],
                "n_frames": total[name],
            }
        )

    return stats_rows, frame_rows


def _evaluate_from_raw(
    segment: Segment,
    raw_payload: Dict[str, Any],
    labels: List[Tuple[float, str]],
    temporal_cfg: lb.TemporalConfig,
    ctrl_cfg: lb.ControllerConfig,
    model_meta: Dict[str, Dict[str, Any]],
    calib: Dict[str, Tuple[float, float]],
    model_filter: Optional[List[str]] = None,
    include_frames: bool = True,
    flicker_min_s: float = 0.0,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    if flicker_min_s > 0:
        labels = _stabilize_label_events(list(labels), float(flicker_min_s))
    trim_ranges = _trim_ranges_for(segment.video_path.name)
    if trim_ranges and not _segment_fully_inside_trim(segment, trim_ranges):
        return [], []
    names = list(raw_payload.get("raw", {}).keys())
    if model_filter is not None:
        names = [n for n in names if n in model_filter]

    stats_rows: List[Dict[str, Any]] = []
    frame_rows: List[Dict[str, Any]] = []

    last_beam: Dict[str, Optional[str]] = {k: None for k in names}
    last_change_t: Dict[str, Optional[float]] = {k: None for k in names}
    pred_timeline: Dict[str, List[Tuple[float, str]]] = {k: [] for k in names}
    conf_mat: Dict[str, np.ndarray] = {
        k: np.zeros((3, 3), dtype=np.int64) for k in names
    }
    infer_ms: Dict[str, List[float]] = {k: [] for k in names}
    correct: Dict[str, int] = {k: 0 for k in names}
    total: Dict[str, int] = {k: 0 for k in names}

    for name in names:
        rows = raw_payload["raw"].get(name, [])
        if not rows:
            continue
        temporal = lb.TemporalDecision(temporal_cfg)
        env_mode = model_meta.get(name, {}).get("env_mode", "multi_env")

        for r in rows:
            t_s = float(r["t_s"])
            if not _in_trim_ranges(t_s, trim_ranges):
                continue
            gt = _gt_at(labels, t_s)
            if gt is None:
                continue
            env_pred = int(r.get("env_pred", 0))
            hazard_score = float(r.get("hazard_score", 0.0))
            if name in calib:
                lo, hi = calib[name]
                if hi > lo:
                    hazard_score = max(0.0, min(1.0, (hazard_score - lo) / (hi - lo)))
            hazard_bool, _ = temporal.update(t_s, hazard_score)
            if env_mode == "multi_env":
                desired = lb.decide_beam_from_multi(env_pred, hazard_bool)
            else:
                desired = lb.decide_beam_timeofday(env_pred, hazard_bool, ctrl_cfg)

            applied, _hold_on, change_t = _apply_beam_hold(
                last_beam[name],
                last_change_t[name],
                desired,
                t_s,
                float(temporal_cfg.hold_s),
                float(flicker_min_s),
            )
            if applied != last_beam[name]:
                last_beam[name] = applied
                last_change_t[name] = change_t

            pred_timeline[name].append((t_s, applied))
            infer_ms[name].append(float(r.get("infer_ms", 0.0)))
            total[name] += 1
            gt_idx = BEAM_TO_IDX.get(gt, 0)
            pr_idx = BEAM_TO_IDX.get(applied, 0)
            conf_mat[name][gt_idx, pr_idx] += 1
            if applied == gt:
                correct[name] += 1

            if include_frames:
                frame_rows.append(
                    {
                        "video": segment.video_path.name,
                        "variant": segment.variant,
                        "chunk": segment.chunk_id,
                        "t_s": round(t_s, 3),
                        "model": name,
                        "pred": applied,
                        "gt": gt,
                    }
                )

    q = raw_payload.get(
        "quality", {"brightness": 0.0, "contrast": 0.0, "blur": 0.0, "noise": 0.0}
    )

    # latency
    gt_changes = _gt_changes(labels, segment.start_s, segment.end_s)
    latency_rows: Dict[str, List[float]] = {k: [] for k in names}
    tolerance = 0.5
    min_match_dur = 2.0
    for name, timeline in pred_timeline.items():
        if not timeline:
            continue
        for t_change, new_state in gt_changes:
            match_t = None
            for t_pred, p in timeline:
                if t_pred + tolerance < t_change:
                    continue
                if p != new_state:
                    continue
                stable = True
                for t_pred2, p2 in timeline:
                    if t_pred2 < t_pred:
                        continue
                    if t_pred2 > t_pred + min_match_dur:
                        break
                    if p2 != new_state:
                        stable = False
                        break
                if stable:
                    match_t = t_pred
                    break
            if match_t is not None:
                latency_rows[name].append(max(0.0, match_t - t_change))

    for name in names:
        cm = conf_mat[name]
        acc = float(correct[name] / max(1, total[name]))
        tp = int(cm[1, 1])
        fn = int(cm[1, 0] + cm[1, 2])
        fp = int(cm[0, 1] + cm[2, 1])
        tn = int(cm[0, 0] + cm[0, 2] + cm[2, 0] + cm[2, 2])
        precision = float(tp / max(1, (tp + fp)))
        recall = float(tp / max(1, (tp + fn)))
        fpr = float(fp / max(1, (fp + tn)))
        lat = latency_rows.get(name, [])
        stats_rows.append(
            {
                "model": name,
                "video": segment.video_path.name,
                "variant": segment.variant,
                "chunk": segment.chunk_id,
                "start_s": segment.start_s,
                "end_s": segment.end_s,
                "accuracy": acc,
                "precision": precision,
                "recall": recall,
                "fpr": fpr,
                "tp_low": tp,
                "fp_low": fp,
                "fn_low": fn,
                "tn_low": tn,
                "latency_mean_s": float(np.mean(lat)) if lat else 0.0,
                "latency_median_s": float(np.median(lat)) if lat else 0.0,
                "latency_n": len(lat),
                "infer_ms_mean": (
                    float(np.mean(infer_ms[name])) if infer_ms[name] else 0.0
                ),
                "temporal_mode": temporal_cfg.mode,
                "hazard_threshold": float(temporal_cfg.hazard_threshold),
                "avg_frames": int(temporal_cfg.avg_frames),
                "hold_s": float(temporal_cfg.hold_s),
                "flicker_min_s": float(flicker_min_s),
                "brightness": float(q.get("brightness", 0.0)),
                "contrast": float(q.get("contrast", 0.0)),
                "blur": float(q.get("blur", 0.0)),
                "noise": float(q.get("noise", 0.0)),
                "n_frames": total[name],
            }
        )

    return stats_rows, frame_rows


def _plot_metrics(df: List[Dict[str, Any]], out_dir: Path) -> None:
    _safe_mkdir(out_dir)
    # Aggregate per model
    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in df:
        by_model[r["model"]].append(r)

    models = sorted(by_model.keys())
    acc = [np.mean([x["accuracy"] for x in by_model[m]]) for m in models]
    prec = [np.mean([x["precision"] for x in by_model[m]]) for m in models]
    rec = [np.mean([x["recall"] for x in by_model[m]]) for m in models]
    fpr = [np.mean([x["fpr"] for x in by_model[m]]) for m in models]

    x = np.arange(len(models))
    plt.figure(figsize=(10, 5))
    plt.bar(x - 0.3, acc, width=0.2, label="accuracy")
    plt.bar(x - 0.1, prec, width=0.2, label="precision")
    plt.bar(x + 0.1, rec, width=0.2, label="recall")
    plt.bar(x + 0.3, fpr, width=0.2, label="fpr")
    plt.xticks(x, models, rotation=20, ha="right")
    plt.ylim(0.0, 1.0)
    plt.title("Overall Metrics (Low vs Not-Low)")
    plt.legend()
    plt.tight_layout()
    plt.savefig(out_dir / "metrics_bar.png", dpi=160)
    plt.close()

    # Latency distribution (boxplot)
    lat_data = []
    lat_labels = []
    for m in models:
        lat = [x["latency_mean_s"] for x in by_model[m] if x["latency_n"] > 0]
        if not lat:
            continue
        lat_data.append(lat)
        lat_labels.append(m)
    if lat_data:
        plt.figure(figsize=(8, 4))
        plt.boxplot(lat_data, labels=lat_labels, showfliers=False)
        plt.xticks(rotation=20, ha="right")
        plt.ylabel("Latency (s)")
        plt.title("Latency Distribution (Mean per Segment)")
        plt.tight_layout()
        plt.savefig(out_dir / "latency_box.png", dpi=160)
        plt.close()

    # Robustness vs quality (by variant)
    by_variant = defaultdict(list)
    for r in df:
        by_variant[r["variant"]].append(r)
    variants = ["low", "med", "high"]
    var_acc = [
        np.mean([x["accuracy"] for x in by_variant[v]]) if by_variant[v] else 0.0
        for v in variants
    ]
    plt.figure(figsize=(6, 4))
    plt.plot(variants, var_acc, marker="o")
    plt.ylim(0.0, 1.0)
    plt.title("Robustness vs Resolution")
    plt.ylabel("Accuracy")
    plt.tight_layout()
    plt.savefig(out_dir / "robustness_resolution.png", dpi=160)
    plt.close()

    # Confusion matrices (low vs not-low) per model
    for m in models:
        rs = by_model[m]
        tp = int(sum(int(r.get("tp_low", 0)) for r in rs))
        fp = int(sum(int(r.get("fp_low", 0)) for r in rs))
        fn = int(sum(int(r.get("fn_low", 0)) for r in rs))
        tn = int(sum(int(r.get("tn_low", 0)) for r in rs))
        mat = np.array([[tn, fp], [fn, tp]], dtype=np.int64)
        plt.figure(figsize=(5, 3.5))
        plt.imshow(mat, cmap="Blues")
        plt.title("Confusion (GT vs Pred)")
        plt.xticks([0, 1], ["pred not-low", "pred low"])
        plt.yticks([0, 1], ["gt not-low", "gt low"])
        plt.xlabel(m, fontsize=8)
        labels = {(0, 0): "TN", (0, 1): "FP", (1, 0): "FN", (1, 1): "TP"}
        for (i, j), val in np.ndenumerate(mat):
            tag = labels.get((i, j), "")
            plt.text(j, i, f"{tag}\n{val}", ha="center", va="center", color="black")
        plt.tight_layout()
        safe = m.replace("/", "_").replace("+", "_")
        plt.savefig(out_dir / f"confusion_{safe}.png", dpi=160)
        plt.close()

    # LOW ratio per model
    low_ratio = []
    for m in models:
        rs = by_model[m]
        low = sum(int(r.get("tp_low", 0)) + int(r.get("fp_low", 0)) for r in rs)
        total = sum(int(r.get("n_frames", 0)) for r in rs)
        low_ratio.append(float(low / max(1, total)))
    plt.figure(figsize=(10, 4))
    plt.bar(models, low_ratio)
    plt.xticks(rotation=20, ha="right")
    plt.ylabel("Predicted LOW ratio")
    plt.title("LOW Ratio by Model")
    plt.tight_layout()
    plt.savefig(out_dir / "low_ratio.png", dpi=160)
    plt.close()

    # Precision-Recall scatter
    plt.figure(figsize=(6, 5))
    for m, p, r in zip(models, prec, rec):
        plt.scatter(r, p, s=60)
        plt.text(r + 0.005, p + 0.005, m, fontsize=8)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Precision vs Recall")
    plt.tight_layout()
    plt.savefig(out_dir / "precision_recall_scatter.png", dpi=160)
    plt.close()

    # Accuracy by video (heatmap)
    videos = sorted({r["video"] for r in df})
    if videos:
        mat = np.zeros((len(models), len(videos)), dtype=np.float32)
        for i, m in enumerate(models):
            for j, v in enumerate(videos):
                vals = [
                    float(r["accuracy"])
                    for r in df
                    if r["model"] == m and r["video"] == v
                ]
                mat[i, j] = float(np.mean(vals)) if vals else np.nan
        plt.figure(figsize=(max(6, len(videos) * 0.6), max(4, len(models) * 0.4)))
        plt.imshow(mat, aspect="auto", cmap="viridis", vmin=0.0, vmax=1.0)
        plt.colorbar(label="Accuracy")
        plt.yticks(range(len(models)), models)
        plt.xticks(range(len(videos)), videos, rotation=30, ha="right")
        plt.title("Accuracy by Video")
        plt.tight_layout()
        plt.savefig(out_dir / "accuracy_by_video.png", dpi=160)
        plt.close()

    # Latency histograms per model
    for m in models:
        lat = [
            float(x.get("latency_mean_s", 0.0))
            for x in by_model[m]
            if float(x.get("latency_n", 0)) > 0
        ]
        if not lat:
            continue
        plt.figure(figsize=(5, 3))
        plt.hist(lat, bins=12, color="#4c78a8", alpha=0.85)
        plt.xlabel("Latency (s)")
        plt.ylabel("Segments")
        plt.title(f"Latency Histogram: {m}")
        plt.tight_layout()
        safe = m.replace("/", "_").replace("+", "_")
        plt.savefig(out_dir / f"latency_hist_{safe}.png", dpi=160)
        plt.close()

    # FPR vs Recall tradeoff
    plt.figure(figsize=(6, 5))
    for m, f, r in zip(models, fpr, rec):
        plt.scatter(r, f, s=60)
        plt.text(r + 0.005, f + 0.005, m, fontsize=8)
    plt.xlabel("Recall")
    plt.ylabel("FPR")
    plt.title("FPR vs Recall")
    plt.tight_layout()
    plt.savefig(out_dir / "fpr_vs_recall.png", dpi=160)
    plt.close()


def _write_csv(rows: List[Dict[str, Any]], path: Path) -> None:
    if not rows:
        return
    _safe_mkdir(path.parent)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    try:
        os.replace(tmp_path, path)
    except PermissionError:
        # If the target is open in another program, keep the temp copy.
        fallback = path.with_name(path.stem + "_new" + path.suffix)
        os.replace(tmp_path, fallback)
        print(
            f"[WARN] Could not overwrite {path.name} (file open?). Wrote {fallback.name} instead."
        )


def _segment_cache_path(seg: Segment) -> Path:
    safe = f"{seg.video_path.stem}__{seg.variant}__{seg.chunk_id}"
    return OUT_DIR / "segment_cache" / f"{safe}.json"


def _cfg_key(cfg: lb.TemporalConfig, flicker_min_s: float) -> str:
    return f"{cfg.mode}_thr{cfg.hazard_threshold:.2f}_avg{cfg.avg_frames}_hold{cfg.hold_s:.1f}_flick{float(flicker_min_s):.1f}"


def _format_cfg_key(cfg_key: str) -> str:
    parts = cfg_key.split("_")
    out = []
    mode = parts[0] if parts else "hold"
    out.append(mode)
    for p in parts[1:]:
        if p.startswith("thr"):
            out.append(f"thr={p[3:]}")
        elif p.startswith("avg"):
            out.append(f"avg={p[3:]}")
        elif p.startswith("hold"):
            out.append(f"hold={p[4:]}")
        elif p.startswith("flick"):
            out.append(f"flicker={p[5:]}s")
    return ", ".join(out)


def _composite_score(rows: List[Dict[str, Any]]) -> float:
    if not rows:
        return 0.0
    recall = float(np.mean([float(r.get("recall", 0.0)) for r in rows]))
    fpr = float(np.mean([float(r.get("fpr", 0.0)) for r in rows]))
    # Latency: penalize if no matches.
    lat_vals = []
    for r in rows:
        lat_n = float(r.get("latency_n", 0.0))
        if lat_n <= 0:
            lat_vals.append(float(LATENCY_PENALTY_S))
        else:
            lat_vals.append(float(r.get("latency_mean_s", 0.0)))
    lat = float(np.mean(lat_vals)) if lat_vals else float(LATENCY_PENALTY_S)
    lat_norm = min(1.0, max(0.0, lat / float(LATENCY_NORM_S)))
    score = (
        SCORE_WEIGHTS["recall"] * recall
        - SCORE_WEIGHTS["fpr"] * fpr
        - SCORE_WEIGHTS["latency"] * lat_norm
    )
    return float(score)


def _segment_cache_path_cfg(seg: Segment, cfg_key: str, suffix: str) -> Path:
    safe = f"{seg.video_path.stem}__{seg.variant}__{seg.chunk_id}__{cfg_key}__{suffix}"
    return OUT_DIR / "segment_cache" / f"{safe}.json"


def _raw_cache_path(seg: Segment) -> Path:
    safe = f"{seg.video_path.stem}__{seg.variant}__{seg.chunk_id}__raw"
    return OUT_DIR / "segment_cache" / f"{safe}.json"


def _apply_temporal_cfg(
    predictors: Dict[str, Any], temporal_cfg: lb.TemporalConfig
) -> None:
    for model in predictors.values():
        if hasattr(model, "temporal"):
            model.temporal.cfg = temporal_cfg


def _env_pred_from_dbg(dbg: Dict[str, Any]) -> int:
    pred_label = str(dbg.get("pred_label", "")).lower()
    if pred_label in ("off", "low", "high"):
        return {"off": 0, "low": 1, "high": 2}[pred_label]
    if pred_label in ("day", "dawn", "night"):
        return {"day": 0, "dawn": 1, "night": 2}[pred_label]
    probs = dbg.get("probs", {}) if isinstance(dbg.get("probs"), dict) else {}
    if probs:
        if any(k.startswith("env_") for k in probs.keys()):
            env_keys = ["env_off", "env_low", "env_high"]
            kmax = max(env_keys, key=lambda k: float(probs.get(k, -1.0)))
            return {"env_off": 0, "env_low": 1, "env_high": 2}.get(kmax, 0)
        keys = ["off", "low", "high", "day", "dawn", "night"]
        kmax = max(keys, key=lambda k: float(probs.get(k, -1.0)))
        return {"off": 0, "low": 1, "high": 2, "day": 0, "dawn": 1, "night": 2}.get(
            kmax, 0
        )
    return 0


def _annotate_frame(frame: np.ndarray, lines: List[str]) -> np.ndarray:
    font = cv2.FONT_HERSHEY_SIMPLEX
    font_scale = 0.6
    thickness = 2
    x, y = 10, 20
    pad = 6
    max_w = 0
    for ln in lines:
        (w, _), _ = cv2.getTextSize(ln, font, font_scale, thickness)
        max_w = max(max_w, w)
    box_w = max_w + 2 * pad
    box_h = len(lines) * 24 + 2 * pad
    cv2.rectangle(
        frame, (x - pad, y - pad), (x - pad + box_w, y - pad + box_h), (0, 0, 0), -1
    )
    cy = y
    for ln in lines:
        cv2.putText(
            frame,
            ln,
            (x, cy + 12),
            font,
            font_scale,
            (255, 255, 255),
            thickness,
            cv2.LINE_AA,
        )
        cy += 24
    return frame


def _write_summary(
    out_path: Path,
    best_model: str,
    best_settings: Dict[str, str],
    all_stats: List[Dict[str, Any]],
    calib: Dict[str, Tuple[float, float]],
    segments: List[Segment],
) -> None:
    by_model: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_stats:
        by_model[r["model"]].append(r)

    def _mean(rows: List[Dict[str, Any]], key: str) -> float:
        return float(np.mean([float(r.get(key, 0.0)) for r in rows])) if rows else 0.0

    # Top-3 by composite score
    ranked = sorted(
        [(m, _composite_score(rows)) for m, rows in by_model.items()],
        key=lambda x: x[1],
        reverse=True,
    )

    lines = []
    lines.append("# Ablation Summary")
    lines.append("")
    lines.append("## Overview")
    lines.append(f"- Best model: **{best_model}**")
    lines.append(f"- Models evaluated: **{len(by_model)}**")
    seg_keys = {
        (r.get("video"), r.get("variant"), r.get("chunk"))
        for r in all_stats
        if r.get("video") is not None
        and r.get("variant") is not None
        and r.get("chunk") is not None
    }
    total_seg_keys = {
        (seg.video_path.name, seg.variant, seg.chunk_id) for seg in segments
    }
    skipped_by_trim = max(0, len(total_seg_keys) - len(seg_keys))
    lines.append(
        f"- Segments evaluated: **{len(seg_keys)}** (each segment = one labeled clip or 30s chunk)"
    )
    lines.append(f"- Segments skipped by trim: **{skipped_by_trim}**")
    lines.append("")
    lines.append("## Top 3 Models (mean metrics)")
    lines.append(
        "| model | score | accuracy | precision | recall | fpr | lat_mean_s | infer_ms_mean |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, _acc in ranked[:3]:
        rs = by_model[m]
        lines.append(
            f"| {m} | {_composite_score(rs):.3f} | {_mean(rs,'accuracy'):.3f} | {_mean(rs,'precision'):.3f} | {_mean(rs,'recall'):.3f} | {_mean(rs,'fpr'):.3f} | {_mean(rs,'latency_mean_s'):.3f} | {_mean(rs,'infer_ms_mean'):.1f} |"
        )
    lines.append("")
    lines.append("## Best Settings (per model)")
    lines.append("| model | best_settings |")
    lines.append("|---|---|")
    for m in sorted(best_settings.keys()):
        lines.append(f"| {m} | {_format_cfg_key(best_settings[m])} |")
    lines.append("")
    lines.append("## Metrics (mean over segments)")
    lines.append(
        "| model | score | accuracy | precision | recall | fpr | lat_mean_s | infer_ms_mean |"
    )
    lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    for m, _score in ranked:
        rs = by_model[m]
        lines.append(
            f"| {m} | {_composite_score(rs):.3f} | {_mean(rs,'accuracy'):.3f} | {_mean(rs,'precision'):.3f} | {_mean(rs,'recall'):.3f} | {_mean(rs,'fpr'):.3f} | {_mean(rs,'latency_mean_s'):.3f} | {_mean(rs,'infer_ms_mean'):.1f} |"
        )
    lines.append("")
    lines.append("## Calibration Ranges (hazard score)")
    lines.append("| model | p05 | p95 |")
    lines.append("|---|---:|---:|")
    for m in sorted(calib.keys()):
        lo, hi = calib[m]
        lines.append(f"| {m} | {lo:.3f} | {hi:.3f} |")
    lines.append("")
    lines.append("## Notes")
    lines.append(
        f"- Composite score = {SCORE_WEIGHTS['recall']:.2f}*recall - {SCORE_WEIGHTS['fpr']:.2f}*fpr - {SCORE_WEIGHTS['latency']:.2f}*latency_norm."
    )
    lines.append(
        f"- latency_norm = min(latency/{LATENCY_NORM_S:.1f}s, 1). If no transitions matched, latency={LATENCY_PENALTY_S:.1f}s is used."
    )
    lines.append("- Why these weights (safety-first):")
    lines.append(
        "  - recall = how often dimming occurs when a hazard is present (most critical for avoiding glare)."
    )
    lines.append(
        "  - fpr = unnecessary dimming (causes flicker and reduces rider visibility)."
    )
    lines.append(
        "  - latency_norm = slow response penalty (dimming too late still risks blinding)."
    )
    lines.append(
        f"  - The {SCORE_WEIGHTS['recall']:.2f}/{SCORE_WEIGHTS['fpr']:.2f}/{SCORE_WEIGHTS['latency']:.2f} split prioritizes safety recall while still discouraging false positives and sluggish response."
    )
    lines.append(
        f"- GT/pred stability windows searched: {', '.join([str(f) for f in FLICKER_GRID])} s."
    )
    lines.append(
        "- Raw model outputs are cached per segment under ablation_artifacts/segment_cache/*__raw.json"
    )
    lines.append(
        "- Metrics/plots are computed from cached raw outputs (no re-inference)."
    )
    out_path.write_text("\n".join(lines), encoding="utf-8")


def _save_samples(best_model: str, frame_rows: List[Dict[str, Any]]) -> None:
    by_video = defaultdict(list)
    for r in frame_rows:
        if r["model"] != best_model:
            continue
        by_video[r["video"]].append(r)

    mismatches = []
    correct = []
    for video, rows in by_video.items():
        for r in rows:
            if r["pred"] != r["gt"]:
                mismatches.append(r)
            else:
                correct.append(r)

    mismatches = mismatches[:SAMPLE_MISMATCHES]
    correct = correct[:SAMPLE_CORRECT]
    samples = mismatches + correct
    if not samples:
        return

    out_dir = OUT_DIR / "samples"
    _safe_mkdir(out_dir)

    for i, r in enumerate(samples, start=1):
        video_path = GT_DIR / r["video"]
        if not video_path.exists():
            # try variants
            video_path = (OUT_DIR / f"videos_{r['variant']}") / r["video"]
        cap = cv2.VideoCapture(str(video_path))
        if not cap.isOpened():
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
        frame_idx = int(round(float(r["t_s"]) * fps))
        cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
        ok, frame = cap.read()
        cap.release()
        if not ok or frame is None:
            continue
        lines = [
            f"video={r['video']}  t={r['t_s']:.2f}s",
            f"model={best_model}",
            f"pred={r['pred']}  gt={r['gt']}",
            f"variant={r['variant']}  chunk={r['chunk']}",
        ]
        frame = _annotate_frame(frame, lines)
        out_path = out_dir / f"sample_{i:02d}.png"
        cv2.imwrite(str(out_path), frame)


def main() -> None:
    t_start = time.time()
    _safe_mkdir(OUT_DIR)
    device = _torch_device()
    torch.backends.cudnn.benchmark = True

    mode = input("Use cached raw outputs only? (y/N): ").strip().lower()
    cache_only = mode in ("y", "yes")

    print("[START] Building segments")
    segments = _make_segments()
    print(f"[INFO] Segments: {len(segments)}")
    segments = _build_variants(segments)
    print(f"[INFO] Segments with variants: {len(segments)}")

    # Build predictors
    predictors: Dict[str, Any] = {}
    model_meta: Dict[str, Dict[str, Any]] = {}
    predictors["lighting_v3"] = ResidualBeamModel(
        "lighting_v3",
        ROOT / "models" / "lighting_v3_residual_cnn_krep_cew_20260121_180558.pth",
        device,
    )
    model_meta["lighting_v3"] = {"env_mode": "multi_env", "env_model": None}
    predictors["lighting_v3_1"] = ResidualBeamModel(
        "lighting_v3_1",
        ROOT
        / "models"
        / "lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth",
        device,
    )
    model_meta["lighting_v3_1"] = {"env_mode": "multi_env", "env_model": None}
    predictors["lighting_v3_2"] = ResidualBeamModel(
        "lighting_v3_2",
        ROOT
        / "models"
        / "lighting_v3_2_residual_cnn_krep_cew_mixup_20260121_183348.pth",
        device,
    )
    model_meta["lighting_v3_2"] = {"env_mode": "multi_env", "env_model": None}

    ctrl_cfg = lb.ControllerConfig(night_default_low=True)
    base_temporal_cfg = lb.TemporalConfig(
        mode=TEMPORAL_MODE, hazard_threshold=0.4, avg_frames=20, hold_s=1.0
    )

    # Lighting multi-head
    models = {}
    try:
        models["lighting_cnn_multi"] = lb.LightingCNNMultiAdapter(
            ROOT / "lighting_cnn_multi.pth", device
        )
        predictors["lighting_cnn_multi"] = lb.Pipeline(
            cfg=lb.PipelineConfig(
                name="lighting_cnn_multi",
                env_model="lighting_cnn_multi",
                hazard_model=None,
                env_mode="multi_env",
            ),
            models=models,
            temporal=lb.TemporalDecision(base_temporal_cfg),
            ctrl_cfg=ctrl_cfg,
        )
        model_meta["lighting_cnn_multi"] = {
            "env_mode": "multi_env",
            "env_model": "lighting_cnn_multi",
        }
    except Exception as exc:
        print(f"[SKIP] lighting_cnn_multi: {exc}")

    # Older splits
    try:
        models["lighting_classifier_smooth"] = lb.ResNetSmoothTODAdapter(
            ROOT / "lighting_classifier_smooth.pth", device
        )
    except Exception as exc:
        print(f"[SKIP] lighting_classifier_smooth: {exc}")
    try:
        models["lighting_cnn_classifier"] = lb.LightingCNNClassifierAdapter(
            ROOT / "lighting_cnn_classifier.pth", device
        )
    except Exception as exc:
        print(f"[SKIP] lighting_cnn_classifier: {exc}")
    try:
        models["light_relevance_cnn"] = lb.RelevanceTinyCNNAdapter(
            ROOT / "light_relevance_cnn.pth", device
        )
    except Exception as exc:
        print(f"[SKIP] light_relevance_cnn: {exc}")

    # YOLO car-front-back (optional, slow on CPU)
    if USE_YOLO:
        try:
            models["yolo_car_front_back"] = lb.YOLOUltralyticsAdapter(
                ROOT / "car-front-back.pt",
                device,
                name="yolo_car_front_back",
                conf_thres=0.25,
                iou_thres=0.45,
                class_name_allow=["front"],
            )
        except Exception as exc:
            print(f"[SKIP] yolo_car_front_back: {exc}")

    def _add_pipeline(
        name: str, env: str, hazard: Optional[str], env_mode: str = "timeofday"
    ) -> None:
        if env not in models:
            return
        if hazard is not None and hazard not in models:
            return
        predictors[name] = lb.Pipeline(
            cfg=lb.PipelineConfig(
                name=name, env_model=env, hazard_model=hazard, env_mode=env_mode
            ),
            models=models,
            temporal=lb.TemporalDecision(base_temporal_cfg),
            ctrl_cfg=ctrl_cfg,
        )
        model_meta[name] = {"env_mode": env_mode, "env_model": env}

    _add_pipeline(
        "lighting_classifier_smooth+light_relevance_cnn",
        "lighting_classifier_smooth",
        "light_relevance_cnn",
        "timeofday",
    )
    if USE_YOLO:
        _add_pipeline(
            "lighting_classifier_smooth+car_front_back",
            "lighting_classifier_smooth",
            "yolo_car_front_back",
            "timeofday",
        )
    _add_pipeline(
        "lighting_cnn_classifier+light_relevance_cnn",
        "lighting_cnn_classifier",
        "light_relevance_cnn",
        "timeofday",
    )
    if USE_YOLO:
        _add_pipeline(
            "lighting_cnn_classifier+car_front_back",
            "lighting_cnn_classifier",
            "yolo_car_front_back",
            "timeofday",
        )

    # Add temporal state to residual models
    for name, model in predictors.items():
        if isinstance(model, ResidualBeamModel):
            model.temporal = lb.TemporalDecision(lb.TemporalConfig())

    # Precompute raw outputs once per segment (cached).
    print("[START] Precompute raw outputs")
    raw_by_seg: Dict[str, Dict[str, Any]] = {}
    labels_by_seg: Dict[str, List[Tuple[float, str]]] = {}
    scores_by_model: Dict[str, List[float]] = defaultdict(list)
    for i, seg in enumerate(segments, start=1):
        seg_key = f"{seg.video_path.stem}__{seg.variant}__{seg.chunk_id}"
        print(
            f"[RAW-SEG] {i}/{len(segments)} {seg.video_path.name} {seg.variant} {seg.chunk_id}"
        )
        if cache_only:
            cache_path = _raw_cache_path(seg)
            if cache_path.exists():
                try:
                    payload = json.loads(cache_path.read_text(encoding="utf-8"))
                except Exception:
                    payload = None
            else:
                payload = None
            if payload is None:
                print(
                    f"[SKIP] Missing raw cache for {seg.video_path.name} {seg.variant} {seg.chunk_id}"
                )
                continue
        else:
            payload = _precompute_raw_cache(seg, predictors, model_meta)
        raw_by_seg[seg_key] = payload
        labels = _load_labels_csv(seg.labels_path, min_s=0.0)
        labels_by_seg[seg_key] = labels
        for name, rows in payload.get("raw", {}).items():
            scores_by_model[name].extend(
                [float(r.get("hazard_score", 0.0)) for r in rows]
            )

    # Per-model calibration (percentile clamp).
    calib: Dict[str, Tuple[float, float]] = {}
    for name, scores in scores_by_model.items():
        if not scores:
            continue
        lo = float(np.percentile(scores, 5))
        hi = float(np.percentile(scores, 95))
        if hi <= lo:
            lo = float(min(scores))
            hi = float(max(scores))
        calib[name] = (lo, hi)

    # ---- Pass 1: grid search (stats only) ----
    print("[START] Tuning grid")
    all_stats_grid: List[Dict[str, Any]] = []
    for cfg_i, cfg in enumerate(TUNING_GRID, start=1):
        temporal_cfg = lb.TemporalConfig(
            mode=str(cfg["mode"]),
            hazard_threshold=float(cfg["hazard_threshold"]),
            avg_frames=int(cfg["avg_frames"]),
            hold_s=float(cfg["hold_s"]),
        )
        for flicker_min_s in FLICKER_GRID:
            cfg_key = _cfg_key(temporal_cfg, flicker_min_s)
            print(f"[GRID] {cfg_i}/{len(TUNING_GRID)} {cfg_key}")
            for i, seg in enumerate(segments, start=1):
                cache_path = _segment_cache_path_cfg(seg, cfg_key, "stats")
                if cache_path.exists():
                    try:
                        cached = json.loads(cache_path.read_text(encoding="utf-8"))
                        stats_rows = cached.get("stats_rows", [])
                        all_stats_grid.extend(stats_rows)
                        print(f"[SKIP] Cached {cache_path.name}")
                        continue
                    except Exception:
                        pass
                print(
                    f"[SEG] {i}/{len(segments)} {seg.video_path.name} {seg.variant} {seg.chunk_id} ({seg.start_s:.1f}-{seg.end_s:.1f}s)"
                )
                seg_key = f"{seg.video_path.stem}__{seg.variant}__{seg.chunk_id}"
                payload = raw_by_seg.get(seg_key)
                labels = labels_by_seg.get(seg_key, [])
                if payload is None:
                    print(
                        f"[SKIP] No raw cache for {seg.video_path.name} {seg.variant} {seg.chunk_id}"
                    )
                    continue
                stats_rows, _ = _evaluate_from_raw(
                    seg,
                    payload,
                    labels,
                    temporal_cfg,
                    ctrl_cfg,
                    model_meta,
                    calib,
                    include_frames=False,
                    flicker_min_s=float(flicker_min_s),
                )
                for r in stats_rows:
                    r["flicker_min_s"] = float(flicker_min_s)
                all_stats_grid.extend(stats_rows)
                _safe_mkdir(cache_path.parent)
                cache_path.write_text(
                    json.dumps({"stats_rows": stats_rows}, indent=2), encoding="utf-8"
                )

    _write_csv(all_stats_grid, OUT_DIR / "tuning_metrics.csv")
    with open(OUT_DIR / "tuning_metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_stats_grid, f, indent=2)

    # Choose best config per model
    by_model_cfg: Dict[Tuple[str, str], List[Dict[str, Any]]] = defaultdict(list)
    for r in all_stats_grid:
        cfg_key = _cfg_key(
            lb.TemporalConfig(
                mode=str(r.get("temporal_mode", "hold")),
                hazard_threshold=float(r.get("hazard_threshold", 0.4)),
                avg_frames=int(float(r.get("avg_frames", 20))),
                hold_s=float(r.get("hold_s", 1.0)),
            ),
            float(r.get("flicker_min_s", 0.0)),
        )
        by_model_cfg[(r["model"], cfg_key)].append(r)

    best_cfg_by_model: Dict[str, str] = {}
    for (model, cfg_key), rows in by_model_cfg.items():
        score = _composite_score(rows)
        cur = best_cfg_by_model.get(model)
        if cur is None:
            best_cfg_by_model[model] = cfg_key
        else:
            cur_rows = by_model_cfg[(model, cur)]
            cur_score = _composite_score(cur_rows)
            if score > cur_score:
                best_cfg_by_model[model] = cfg_key

    best_cfg_out = OUT_DIR / "best_settings.json"
    best_cfg_out.write_text(json.dumps(best_cfg_by_model, indent=2), encoding="utf-8")
    pretty_cfg = {k: _format_cfg_key(v) for k, v in best_cfg_by_model.items()}
    (OUT_DIR / "best_settings_pretty.json").write_text(
        json.dumps(pretty_cfg, indent=2), encoding="utf-8"
    )

    # ---- Pass 2: best configs (full metrics + frames) ----
    print("[START] Best-config evaluation")
    all_stats: List[Dict[str, Any]] = []
    all_frames: List[Dict[str, Any]] = []

    # Group models by cfg key to reduce passes.
    cfg_groups: Dict[str, List[str]] = defaultdict(list)
    for model, cfg_key in best_cfg_by_model.items():
        cfg_groups[cfg_key].append(model)

    for cfg_key, model_names in cfg_groups.items():
        # rebuild cfg from key by matching in grid
        match = None
        for cfg in TUNING_GRID:
            for flicker_min_s in FLICKER_GRID:
                tmp = lb.TemporalConfig(
                    mode=str(cfg["mode"]),
                    hazard_threshold=float(cfg["hazard_threshold"]),
                    avg_frames=int(cfg["avg_frames"]),
                    hold_s=float(cfg["hold_s"]),
                )
                if _cfg_key(tmp, flicker_min_s) == cfg_key:
                    match = (tmp, float(flicker_min_s))
                    break
            if match is not None:
                break
        if match is None:
            continue
        print(f"[CFG] {cfg_key} -> {model_names}")
        for i, seg in enumerate(segments, start=1):
            cache_path = _segment_cache_path_cfg(seg, cfg_key, "full")
            if cache_path.exists():
                try:
                    cached = json.loads(cache_path.read_text(encoding="utf-8"))
                    stats_rows = [
                        r
                        for r in cached.get("stats_rows", [])
                        if r.get("model") in model_names
                    ]
                    frame_rows = [
                        r
                        for r in cached.get("frame_rows", [])
                        if r.get("model") in model_names
                    ]
                    all_stats.extend(stats_rows)
                    all_frames.extend(frame_rows)
                    print(f"[SKIP] Cached {cache_path.name}")
                    continue
                except Exception:
                    pass
            print(
                f"[SEG] {i}/{len(segments)} {seg.video_path.name} {seg.variant} {seg.chunk_id} ({seg.start_s:.1f}-{seg.end_s:.1f}s)"
            )
            seg_key = f"{seg.video_path.stem}__{seg.variant}__{seg.chunk_id}"
            payload = raw_by_seg.get(seg_key)
            labels = labels_by_seg.get(seg_key, [])
            if payload is None:
                print(
                    f"[SKIP] No raw cache for {seg.video_path.name} {seg.variant} {seg.chunk_id}"
                )
                continue
            stats_rows, frame_rows = _evaluate_from_raw(
                seg,
                payload,
                labels,
                match[0],
                ctrl_cfg,
                model_meta,
                calib,
                model_filter=model_names,
                include_frames=True,
                flicker_min_s=float(match[1]),
            )
            for r in stats_rows:
                r["flicker_min_s"] = float(match[1])
            all_stats.extend(stats_rows)
            all_frames.extend(frame_rows)
            _safe_mkdir(cache_path.parent)
            cache_path.write_text(
                json.dumps(
                    {"stats_rows": stats_rows, "frame_rows": frame_rows}, indent=2
                ),
                encoding="utf-8",
            )

    if not all_stats:
        print("[ERROR] No metrics were computed.")
        print(
            "[HINT] Check ablation_trim.json ranges, label CSV presence, and raw cache availability."
        )
        print(
            "[HINT] If cache-only was selected, make sure ablation_artifacts/segment_cache/*__raw.json exists."
        )
        return

    _write_csv(all_stats, OUT_DIR / "metrics.csv")
    _write_csv(all_frames, OUT_DIR / "frame_preds.csv")
    with open(OUT_DIR / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(all_stats, f, indent=2)

    print("[PLOT] Generating plots")
    _plot_metrics(all_stats, OUT_DIR / "plots")

    # Choose best model by composite score (using tuned configs)
    by_model = defaultdict(list)
    for r in all_stats:
        by_model[r["model"]].append(r)
    best_model = max(by_model.keys(), key=lambda k: _composite_score(by_model[k]))
    ranked_models = sorted(
        by_model.keys(), key=lambda k: _composite_score(by_model[k]), reverse=True
    )
    (OUT_DIR / "best_model_ranking.json").write_text(
        json.dumps(ranked_models, indent=2), encoding="utf-8"
    )
    with open(OUT_DIR / "best_model.txt", "w", encoding="utf-8") as f:
        f.write(best_model + "\n")

    print(f"[BEST] {best_model}")
    _save_samples(best_model, all_frames)
    _write_summary(
        OUT_DIR / "summary.md",
        best_model,
        best_cfg_by_model,
        all_stats,
        calib,
        segments,
    )

    print(f"Done. Results in {OUT_DIR}")
    print(f"Best model: {best_model}")
    elapsed_s = time.time() - t_start
    print(f"Total time: {elapsed_s/60.0:.1f} min ({elapsed_s:.0f} s)")


if __name__ == "__main__":
    main()
