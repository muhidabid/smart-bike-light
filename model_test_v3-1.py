import os
import json
import csv
import random
import argparse
from dataclasses import asdict, dataclass
from typing import Tuple, Optional, List

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms

Image.MAX_IMAGE_PIXELS = None


# Cluster path to BDD images; update manually for your training environment.
IMAGE_BASE_DIR = "/home/vault/v123be/v123be23/100k"
# Cluster path to BDD label JSONs; update manually for your training environment.
LABEL_BASE_DIR = "/home/hpc/v123be/v123be23/bddlabels/100k"

BEAM_CLASS_NAMES = {0: "off", 1: "dim", 2: "high"}
IDX2NAME = [BEAM_CLASS_NAMES[i] for i in [0, 1, 2]]

HAZARD_CATEGORIES = {"car", "truck", "rider", "person", "bus"}
HAZARD_MIN_AREA_FRAC = 0.004
HAZARD_CENTER_X_RANGE = (0.20, 0.80)


# Seed all RNGs for reproducible evaluation.
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


class SingleLightingDataset(Dataset):
    def __init__(self, dataframe: pd.DataFrame, base_transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.base_transform = base_transform

    # Dataset size.
    def __len__(self):
        return len(self.df)

    # Load one image + label for inference.
    def __getitem__(self, idx):
        filepath = self.df.iloc[idx]["filepath"]
        beam_label = int(self.df.iloc[idx]["beam_label"])
        image = Image.open(filepath).convert("RGB")
        if self.base_transform is not None:
            image = self.base_transform(image)
        return image, beam_label, filepath


# Find an image file with common extensions.
def _find_image_path(image_dir: str, img_name_no_ext: str) -> Optional[str]:
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        p = os.path.join(image_dir, img_name_no_ext + ext)
        if os.path.exists(p):
            return p
    return None


# Determine hazard label from bounding boxes for a single image.
def compute_hazard_label_from_json(
    data: dict,
    img_w: int,
    img_h: int,
    min_area_frac: float = HAZARD_MIN_AREA_FRAC,
    x_center_range: Tuple[float, float] = HAZARD_CENTER_X_RANGE,
) -> int:
    for frame in data.get("frames", []):
        for obj in frame.get("objects", []):
            cat = (obj.get("category") or "").lower()
            if cat not in HAZARD_CATEGORIES:
                continue
            box = obj.get("box2d")
            if not box:
                continue

            x1, y1, x2, y2 = (
                float(box["x1"]),
                float(box["y1"]),
                float(box["x2"]),
                float(box["y2"]),
            )
            bw = max(0.0, x2 - x1)
            bh = max(0.0, y2 - y1)
            area_frac = (bw * bh) / float(img_w * img_h)
            x_center = ((x1 + x2) * 0.5) / float(img_w)

            if area_frac >= min_area_frac and (
                x_center_range[0] <= x_center <= x_center_range[1]
            ):
                return 1
    return 0


# Build the test dataframe from BDD labels and derived beam labels.
def build_test_dataframe() -> pd.DataFrame:
    split = "test"
    label_dir = os.path.join(LABEL_BASE_DIR, split)
    image_dir = os.path.join(IMAGE_BASE_DIR, split)
    if not os.path.isdir(label_dir) or not os.path.isdir(image_dir):
        raise ValueError(
            f"Missing split dirs for '{split}': {label_dir} or {image_dir}"
        )

    rows = []
    label_files = [f for f in os.listdir(label_dir) if f.endswith(".json")]
    for label_file in label_files:
        label_path = os.path.join(label_dir, label_file)
        try:
            with open(label_path, "r") as f:
                data = json.load(f)
        except Exception:
            continue

        img_name = data.get("name", os.path.splitext(label_file)[0])
        img_path = _find_image_path(image_dir, img_name)
        if img_path is None:
            continue

        attrs = data.get("attributes", {})
        time_of_day = (attrs.get("timeofday") or "").lower()
        if time_of_day == "" or time_of_day == "undefined":
            continue
        if time_of_day not in ["daytime", "night"]:
            continue

        try:
            with Image.open(img_path) as im:
                img_w, img_h = im.size
        except Exception:
            continue

        hazard_label = compute_hazard_label_from_json(
            data=data,
            img_w=img_w,
            img_h=img_h,
            min_area_frac=HAZARD_MIN_AREA_FRAC,
            x_center_range=HAZARD_CENTER_X_RANGE,
        )

        if time_of_day == "daytime":
            beam_label = 0
        else:
            beam_label = 1 if hazard_label == 1 else 2

        rows.append({"filepath": img_path, "beam_label": beam_label})

    df = pd.DataFrame(rows)
    if df.empty:
        raise ValueError("No usable samples for test split.")
    print(
        f"[TEST] samples: {len(df)}, Beam dist: {df['beam_label'].value_counts().to_dict()}"
    )
    return df


# GroupNorm helper that picks a valid group count for the channel size.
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

    # Squeeze-and-Excitation forward pass.
    def forward(self, x):
        s = F.adaptive_avg_pool2d(x, 1)
        s = F.relu(self.fc1(s), inplace=True)
        s = torch.sigmoid(self.fc2(s))
        return x * s


class DropPath(nn.Module):
    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    # Stochastic depth during training.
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

    # Residual block forward pass.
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

    # Consume the next drop-path rate for the current block.
    def _next_dp(self) -> float:
        try:
            return float(next(self._dp_iter))
        except StopIteration:
            return 0.0

    # Build a stage with N residual blocks.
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

    # CNN forward pass to logits.
    def forward(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        x = self.stage4(x)
        x = self.pool(x).flatten(1)
        return self.head(x)


@dataclass
class EvalSummary:
    test_size: int
    test_loss: float
    test_acc: float
    per_class_precision: List[float]
    per_class_recall: List[float]
    per_class_f1: List[float]
    per_class_support: List[int]


# Create directory if missing.
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


# Write a text file to disk.
def save_txt(path: str, s: str):
    with open(path, "w") as f:
        f.write(s)


# Write JSON to disk.
def save_json(path: str, obj):
    with open(path, "w") as f:
        json.dump(obj, f, indent=2)


# Plot and save a confusion matrix image.
def plot_confusion(cm: np.ndarray, out_path: str, title: str):
    plt.figure(figsize=(7, 6))
    plt.imshow(cm, interpolation="nearest")
    plt.title(title)
    plt.colorbar()
    ticks = np.arange(len(IDX2NAME))
    plt.xticks(ticks, IDX2NAME, rotation=30)
    plt.yticks(ticks, IDX2NAME)
    plt.xlabel("Predicted")
    plt.ylabel("Actual")

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, str(cm[i, j]), ha="center", va="center")

    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Plot and save a bar chart for per-class metrics.
def plot_bar(values: List[float], out_path: str, title: str, ylabel: str):
    plt.figure(figsize=(8, 5))
    x = np.arange(len(values))
    plt.bar(x, values)
    plt.xticks(x, IDX2NAME)
    plt.title(title)
    plt.ylabel(ylabel)
    plt.ylim(
        0,
        (
            100
            if "Acc" in title
            or "Precision" in title
            or "Recall" in title
            or "F1" in title
            else None
        ),
    )
    plt.grid(True, axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Plot confidence histograms for correct vs incorrect predictions.
def plot_confidence_hist(conf: np.ndarray, correct: np.ndarray, out_path: str):
    plt.figure(figsize=(8, 5))
    plt.hist(conf[correct == 1], bins=20, alpha=0.7, label="Correct")
    plt.hist(conf[correct == 0], bins=20, alpha=0.7, label="Wrong")
    plt.title("Confidence Histogram (max softmax prob)")
    plt.xlabel("Confidence")
    plt.ylabel("Count")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Plot a reliability (calibration) diagram.
def reliability_diagram(
    conf: np.ndarray, correct: np.ndarray, out_path: str, n_bins: int = 10
):

    bins = np.linspace(0.0, 1.0, n_bins + 1)
    bin_ids = np.digitize(conf, bins) - 1
    bin_acc = []
    bin_conf = []
    bin_count = []

    for b in range(n_bins):
        m = bin_ids == b
        if np.any(m):
            bin_acc.append(float(np.mean(correct[m])))
            bin_conf.append(float(np.mean(conf[m])))
            bin_count.append(int(np.sum(m)))
        else:
            bin_acc.append(0.0)
            bin_conf.append((bins[b] + bins[b + 1]) * 0.5)
            bin_count.append(0)

    plt.figure(figsize=(6, 6))
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.plot(bin_conf, bin_acc, marker="o")
    plt.title("Reliability Diagram")
    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# Load a system font (fallback to default if missing).
def _load_font(size: int = 22) -> ImageFont.ImageFont:

    for p in [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/freefont/FreeSans.ttf",
    ]:
        if os.path.exists(p):
            return ImageFont.truetype(p, size=size)
    return ImageFont.load_default()


# Render a single annotated sample image for manual inspection.
def annotate_image(
    img_path: str,
    y_true: int,
    y_pred: int,
    probs: np.ndarray,
    out_path: str,
    max_width: int = 1280,
):
    img = Image.open(img_path).convert("RGB")

    if img.width > max_width:
        ratio = max_width / float(img.width)
        img = img.resize((int(img.width * ratio), int(img.height * ratio)))

    draw = ImageDraw.Draw(img)
    font = _load_font(24)
    font_small = _load_font(18)

    conf = float(np.max(probs))
    t_name = BEAM_CLASS_NAMES[int(y_true)]
    p_name = BEAM_CLASS_NAMES[int(y_pred)]
    ok = int(y_true) == int(y_pred)

    pad = 10
    banner_h = 90
    draw.rectangle([0, 0, img.width, banner_h], fill=(0, 0, 0))

    line1 = f"TRUE: {t_name}   PRED: {p_name}   CONF: {conf:.3f}   {'OK' if ok else 'WRONG'}"
    draw.text((pad, 10), line1, fill=(255, 255, 255), font=font)

    order = np.argsort(-probs)
    parts = []
    for k in range(min(3, len(probs))):
        c = int(order[k])
        parts.append(f"{BEAM_CLASS_NAMES[c]}={probs[c]:.3f}")
    line2 = " | ".join(parts)
    draw.text((pad, 50), line2, fill=(200, 200, 200), font=font_small)

    ensure_dir(os.path.dirname(out_path))
    img.save(out_path, quality=95)


# Run evaluation loop and collect predictions + probabilities.
@torch.no_grad()
def run_inference(model: nn.Module, loader: DataLoader, device: torch.device):
    model.eval()
    criterion = nn.CrossEntropyLoss()

    total_loss = 0.0
    total = 0
    correct = 0

    all_y = []
    all_p = []
    all_probs = []
    all_paths = []

    for images, labels, paths in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion(logits, labels)

        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total += bs
        correct += int((preds == labels).sum().item())

        all_y.append(labels.detach().cpu().numpy())
        all_p.append(preds.detach().cpu().numpy())
        all_probs.append(probs.detach().cpu().numpy())
        all_paths.extend(list(paths))

    y_true = np.concatenate(all_y) if all_y else np.array([], dtype=np.int64)
    y_pred = np.concatenate(all_p) if all_p else np.array([], dtype=np.int64)
    probs = np.concatenate(all_probs) if all_probs else np.array([], dtype=np.float32)

    avg_loss = total_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    return avg_loss, acc, y_true, y_pred, probs, all_paths


# CLI entry point for running test-set evaluation.
def main():
    ap = argparse.ArgumentParser()
    # Cluster path for model checkpoint; update manually for your environment.
    ap.add_argument(
        "--model_path",
        type=str,
        default="/home/hpc/v123be/v123be23/perception-for-smart-bike-lights/models/lighting_v3_1_residual_cnn_krep_cew_droppath_warmup_20260121_183348.pth",
    )
    ap.add_argument("--out_dir", type=str, default="output/infer_v3_1")
    ap.add_argument("--batch_size", type=int, default=128)
    ap.add_argument("--num_workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--num_viz", type=int, default=10)
    args = ap.parse_args()

    seed_everything(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"[DEVICE] {device}")

    ensure_dir(args.out_dir)
    viz_dir = os.path.join(args.out_dir, "viz_random_10")
    ensure_dir(viz_dir)

    test_df = build_test_dataframe()

    test_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    test_ds = SingleLightingDataset(test_df, base_transform=test_tf)
    test_loader = DataLoader(
        test_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
    )

    ckpt = torch.load(args.model_path, map_location="cpu")
    arch = ckpt.get("arch", "")
    base_width = int(ckpt.get("base_width", 48))
    blocks = tuple(ckpt.get("blocks", (2, 2, 2, 2)))
    use_se = bool(ckpt.get("use_se", True))
    dropout_rate = float(ckpt.get("dropout_rate", 0.25))
    drop_path_rate = float(ckpt.get("drop_path_rate", 0.0))

    print(f"[CKPT] arch={arch}")
    print(
        f"[CKPT] base_width={base_width} blocks={blocks} use_se={use_se} dropout={dropout_rate} drop_path_rate={drop_path_rate}"
    )

    model = LightingResidualCNNGN(
        num_classes=3,
        base_width=base_width,
        blocks=blocks,
        dropout_rate=dropout_rate,
        use_se=use_se,
        drop_path_rate=drop_path_rate,
    )

    model.load_state_dict(ckpt["model_state"], strict=True)
    model.to(device)
    model.eval()

    test_loss, test_acc, y_true, y_pred, probs, paths = run_inference(
        model, test_loader, device
    )

    pr, rc, f1, sup = precision_recall_fscore_support(
        y_true, y_pred, labels=[0, 1, 2], zero_division=0
    )
    pr = (pr * 100.0).tolist()
    rc = (rc * 100.0).tolist()
    f1 = (f1 * 100.0).tolist()
    sup = sup.tolist()

    summary = EvalSummary(
        test_size=int(len(y_true)),
        test_loss=float(test_loss),
        test_acc=float(test_acc),
        per_class_precision=[float(x) for x in pr],
        per_class_recall=[float(x) for x in rc],
        per_class_f1=[float(x) for x in f1],
        per_class_support=[int(x) for x in sup],
    )

    report_txt = classification_report(
        y_true,
        y_pred,
        labels=[0, 1, 2],
        target_names=IDX2NAME,
        digits=4,
        zero_division=0,
    )
    print(report_txt)

    save_txt(os.path.join(args.out_dir, "classification_report.txt"), report_txt)
    save_json(os.path.join(args.out_dir, "metrics.json"), asdict(summary))

    per_sample_csv = os.path.join(args.out_dir, "per_sample_predictions.csv")
    with open(per_sample_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(
            [
                "filepath",
                "y_true",
                "y_true_name",
                "y_pred",
                "y_pred_name",
                "correct",
                "conf_max",
                "prob_off",
                "prob_dim",
                "prob_high",
            ]
        )
        for fp, yt, yp, prb in zip(paths, y_true, y_pred, probs):
            conf = float(np.max(prb))
            w.writerow(
                [
                    fp,
                    int(yt),
                    BEAM_CLASS_NAMES[int(yt)],
                    int(yp),
                    BEAM_CLASS_NAMES[int(yp)],
                    int(int(yt) == int(yp)),
                    conf,
                    float(prb[0]),
                    float(prb[1]),
                    float(prb[2]),
                ]
            )
    print(f"[SAVE] {per_sample_csv}")

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1, 2])
    plot_confusion(
        cm,
        os.path.join(args.out_dir, "confusion_matrix.png"),
        "Confusion Matrix (Test)",
    )

    plot_bar(
        [summary.test_acc, np.nan, np.nan],
        os.path.join(args.out_dir, "test_accuracy.png"),
        "Test Accuracy",
        "Accuracy (%)",
    )

    plot_bar(
        summary.per_class_f1,
        os.path.join(args.out_dir, "per_class_f1.png"),
        "Per-class F1 (Test)",
        "F1 (%)",
    )
    plot_bar(
        summary.per_class_precision,
        os.path.join(args.out_dir, "per_class_precision.png"),
        "Per-class Precision (Test)",
        "Precision (%)",
    )
    plot_bar(
        summary.per_class_recall,
        os.path.join(args.out_dir, "per_class_recall.png"),
        "Per-class Recall (Test)",
        "Recall (%)",
    )

    conf_max = probs.max(axis=1) if probs.size else np.array([])
    correct = (y_true == y_pred).astype(np.int64) if len(y_true) else np.array([])
    if conf_max.size:
        plot_confidence_hist(
            conf_max, correct, os.path.join(args.out_dir, "confidence_hist.png")
        )
        reliability_diagram(
            conf_max,
            correct,
            os.path.join(args.out_dir, "reliability_diagram.png"),
            n_bins=10,
        )

    rng = np.random.default_rng(args.seed)
    n = min(int(args.num_viz), int(len(paths)))
    pick = rng.choice(len(paths), size=n, replace=False) if n > 0 else []
    for k, i in enumerate(pick):
        out_img = os.path.join(viz_dir, f"sample_{k:02d}.jpg")
        annotate_image(
            img_path=paths[i],
            y_true=int(y_true[i]),
            y_pred=int(y_pred[i]),
            probs=probs[i],
            out_path=out_img,
        )

    md_path = os.path.join(args.out_dir, "REPORT.md")
    md = []
    md.append("# Test Report\n")
    md.append(f"- Model: `{args.model_path}`\n")
    md.append(f"- Test size: **{summary.test_size}**\n")
    md.append(f"- Test loss: **{summary.test_loss:.6f}**\n")
    md.append(f"- Test accuracy: **{summary.test_acc:.4f}%**\n\n")
    md.append("## Per-class metrics\n")
    for c in range(3):
        md.append(
            f"- **{IDX2NAME[c]}**: "
            f"P={summary.per_class_precision[c]:.2f}%, "
            f"R={summary.per_class_recall[c]:.2f}%, "
            f"F1={summary.per_class_f1[c]:.2f}%, "
            f"support={summary.per_class_support[c]}\n"
        )
    md.append("\n## Artifacts\n")
    md.append("- `classification_report.txt`\n")
    md.append("- `metrics.json`\n")
    md.append("- `per_sample_predictions.csv`\n")
    md.append("- `confusion_matrix.png`\n")
    md.append(
        "- `per_class_f1.png`, `per_class_precision.png`, `per_class_recall.png`\n"
    )
    md.append(
        "- `confidence_hist.png`, `reliability_diagram.png` (if confidence available)\n"
    )
    md.append(
        f"- Random annotated images: `{os.path.relpath(viz_dir, args.out_dir)}/`\n"
    )

    save_txt(md_path, "".join(md))
    print(f"[SAVE] {md_path}")

    print("\nDone.")
    print(f"[OUT_DIR] {os.path.abspath(args.out_dir)}")


if __name__ == "__main__":
    main()
