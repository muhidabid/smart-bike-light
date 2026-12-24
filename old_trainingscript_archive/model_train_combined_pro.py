import os
import copy
import json
import csv
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import deque
from typing import Dict, Tuple

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms
import torch.nn.functional as F

Image.MAX_IMAGE_PIXELS = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Cluster path to BDD images; update manually for your environment.
IMAGE_BASE_DIR = "/home/vault/v123be/v123be23/100k"
# Cluster path to BDD labels; update manually for your environment.
LABEL_BASE_DIR = "/home/hpc/v123be/v123be23/bddlabels/100k"

ENV_CLASS_NAMES = {0: "off", 1: "low", 2: "high"}
HAZARD_CLASS_NAMES = {0: "no_hazard", 1: "hazard"}


HAZARD_CATEGORIES = {"car", "truck", "rider", "person"}
HAZARD_MIN_AREA_FRAC = 0.004
HAZARD_CENTER_X_RANGE = (0.20, 0.80)


SAMPLER_MODE = "hazard_only"


CB_BETA_ENV = 0.9995
CB_BETA_HAZ = 0.9999


LABEL_SMOOTHING_ENV = 0.05
LABEL_SMOOTHING_HAZ = 0.03

REPORT_CSV = os.environ.get(
    "CNN_TRAIN_REPORT_CSV", "output/training_report_cnn_multi.csv"
)
MODEL_OUT = "models/lighting_cnn_multi.pth"


class MultiLightingDataset(Dataset):
    """Returns (image, env_label, hazard_label)"""

    def __init__(self, dataframe: pd.DataFrame, transform=None):
        self.df = dataframe.reset_index(drop=True)
        self.transform = transform

    # Dataset size.
    def __len__(self):
        return len(self.df)

    # Load one image + env/hazard labels.
    def __getitem__(self, idx):
        filepath = self.df.iloc[idx]["filepath"]
        env_label = int(self.df.iloc[idx]["env_label"])
        hazard_label = int(self.df.iloc[idx]["hazard_label"])

        image = Image.open(filepath).convert("RGB")
        if self.transform:
            image = self.transform(image)

        return image, env_label, hazard_label


# Find an image file with common extensions.
def _find_image_path(image_dir: str, img_name_no_ext: str) -> str | None:
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        p = os.path.join(image_dir, img_name_no_ext + ext)
        if os.path.exists(p):
            return p
    return None


def compute_hazard_label_from_json(
    data: dict,
    img_w: int,
    img_h: int,
    min_area_frac: float = HAZARD_MIN_AREA_FRAC,
    x_center_range: Tuple[float, float] = HAZARD_CENTER_X_RANGE,
) -> int:
    """
    hazard=1 if any (car/truck/rider/person) has:
      - bbox area >= min_area_frac * image_area
      - bbox center_x in [x_center_range[0], x_center_range[1]]
    """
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


def build_label_dataframes():
    """Build DataFrames for train/val/test."""
    split_dfs: Dict[str, pd.DataFrame] = {}

    for split in ["train", "val", "test"]:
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
            with open(label_path, "r") as f:
                data = json.load(f)

            img_name = data.get("name", os.path.splitext(label_file)[0])
            img_path = _find_image_path(image_dir, img_name)
            if img_path is None:
                continue

            attrs = data.get("attributes", {})
            time_of_day = (attrs.get("timeofday") or "").lower()
            scene_type = (attrs.get("scene") or "").lower()

            if time_of_day == "" or time_of_day == "undefined":
                continue

            if time_of_day == "daytime":
                env_label = 1 if scene_type == "tunnel" else 0
            elif time_of_day in ["dawn/dusk", "dawn", "dusk"]:
                env_label = 1
            elif time_of_day == "night":
                env_label = 2
            else:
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

            rows.append(
                {
                    "filepath": img_path,
                    "env_label": env_label,
                    "hazard_label": hazard_label,
                }
            )

        df_split = pd.DataFrame(rows)
        if df_split.empty:
            raise ValueError(f"No usable samples for split: {split}")

        split_dfs[split] = df_split

        env_counts = df_split["env_label"].value_counts().to_dict()
        haz_counts = df_split["hazard_label"].value_counts().to_dict()
        print(
            f"[{split.upper()}] samples: {len(df_split)}, Env distribution: {env_counts}, Hazard distribution: {haz_counts}"
        )

    return split_dfs["train"], split_dfs["val"], split_dfs["test"]


class LightingCNNMulti(nn.Module):
    """Shared CNN backbone with two heads."""

    def __init__(
        self, num_env_classes=3, num_hazard_classes=2, width=48, dropout_rate=0.30
    ):
        super().__init__()

        def conv_block(in_ch, out_ch, stride):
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
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_env_classes),
        )
        self.classifier_hazard = nn.Sequential(
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_hazard_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier_env(x), self.classifier_hazard(x)


def count_model_layers(model: nn.Module) -> dict:
    counts = {"conv2d": 0, "linear": 0, "batchnorm2d": 0, "relu": 0, "maxpool2d": 0}
    for m in model.modules():
        if isinstance(m, nn.Conv2d):
            counts["conv2d"] += 1
        elif isinstance(m, nn.Linear):
            counts["linear"] += 1
        elif isinstance(m, nn.BatchNorm2d):
            counts["batchnorm2d"] += 1
        elif isinstance(m, nn.ReLU):
            counts["relu"] += 1
        elif isinstance(m, nn.MaxPool2d):
            counts["maxpool2d"] += 1
    counts["total_listed_layers"] = sum(counts.values())
    return counts


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")

    def __call__(self, val_loss):
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
        return self.counter >= self.patience


class MovingAverage:
    def __init__(self, window_size=5):
        self.values = deque(maxlen=window_size)

    def update(self, value):
        self.values.append(value)
        return sum(self.values) / len(self.values)


def _class_balanced_weights(counts: torch.Tensor, beta: float) -> torch.Tensor:
    """
    Class-balanced weights from "effective number of samples":
      w_c = (1 - beta) / (1 - beta^{n_c})
    """
    counts = counts.clamp_min(1.0)
    effective_num = 1.0 - torch.pow(torch.tensor(beta, dtype=torch.float32), counts)
    w = (1.0 - beta) / effective_num
    w = w / w.sum() * float(len(counts))
    return w


def _make_class_weights_from_loader(loader: DataLoader):
    env_counts = torch.zeros(3)
    haz_counts = torch.zeros(2)
    for _, env_labels, haz_labels in loader:
        for e in env_labels:
            env_counts[int(e)] += 1
        for h in haz_labels:
            haz_counts[int(h)] += 1

    env_w = _class_balanced_weights(env_counts, beta=CB_BETA_ENV)
    haz_w = _class_balanced_weights(haz_counts, beta=CB_BETA_HAZ)

    return env_counts, haz_counts, env_w, haz_w


def train_model_multi(train_loader, val_loader, num_epochs=50, patience=7, width=48):
    model = LightingCNNMulti(width=width).to(device)

    env_counts, haz_counts, env_weights, haz_weights = _make_class_weights_from_loader(
        train_loader
    )
    print(
        f"[WEIGHTS] env_counts={env_counts.tolist()} env_weights={env_weights.tolist()}"
    )
    print(
        f"[WEIGHTS] haz_counts={haz_counts.tolist()} haz_weights={haz_weights.tolist()}"
    )

    criterion_env = nn.CrossEntropyLoss(
        weight=env_weights.to(device), label_smoothing=LABEL_SMOOTHING_ENV
    )
    criterion_hazard = nn.CrossEntropyLoss(
        weight=haz_weights.to(device), label_smoothing=LABEL_SMOOTHING_HAZ
    )

    optimizer = optim.AdamW(model.parameters(), lr=3e-4, weight_decay=0.01)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    early_stopping = EarlyStopping(patience=patience, min_delta=0.001)
    train_loss_ma = MovingAverage(window_size=5)
    val_loss_ma = MovingAverage(window_size=3)

    train_losses, val_losses = [], []
    val_acc_env_list, val_acc_haz_list = [], []
    train_losses_smooth, val_losses_smooth, learning_rates = [], [], []

    best_val_loss = float("inf")
    best_model_state = None

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0

        for images, env_labels, haz_labels in train_loader:
            images = images.to(device, non_blocking=True)
            env_labels = env_labels.to(device, non_blocking=True)
            haz_labels = haz_labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            out_env, out_haz = model(images)
            loss_env = criterion_env(out_env, env_labels)
            loss_haz = criterion_hazard(out_haz, haz_labels)

            loss = loss_env + loss_haz
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item()

        model.eval()
        val_loss = 0.0
        correct_env, correct_haz, total = 0, 0, 0

        with torch.no_grad():
            for images, env_labels, haz_labels in val_loader:
                images = images.to(device, non_blocking=True)
                env_labels = env_labels.to(device, non_blocking=True)
                haz_labels = haz_labels.to(device, non_blocking=True)

                out_env, out_haz = model(images)
                loss_env = criterion_env(out_env, env_labels)
                loss_haz = criterion_hazard(out_haz, haz_labels)
                loss = loss_env + loss_haz

                val_loss += loss.item()

                _, pred_env = torch.max(out_env, 1)
                _, pred_haz = torch.max(out_haz, 1)

                total += env_labels.size(0)
                correct_env += (pred_env == env_labels).sum().item()
                correct_haz += (pred_haz == haz_labels).sum().item()

        train_loss = running_loss / max(1, len(train_loader))
        val_loss = val_loss / max(1, len(val_loader))

        val_acc_env = 100.0 * correct_env / max(1, total)
        val_acc_haz = 100.0 * correct_haz / max(1, total)

        train_loss_smooth_val = train_loss_ma.update(train_loss)
        val_loss_smooth_val = val_loss_ma.update(val_loss)

        train_losses.append(train_loss)
        val_losses.append(val_loss)
        val_acc_env_list.append(val_acc_env)
        val_acc_haz_list.append(val_acc_haz)
        train_losses_smooth.append(train_loss_smooth_val)
        val_losses_smooth.append(val_loss_smooth_val)
        learning_rates.append(optimizer.param_groups[0]["lr"])

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_model_state = copy.deepcopy(model.state_dict())

        scheduler.step()

        print(f"Epoch [{epoch + 1}/{num_epochs}]")
        print(f"Train Loss: {train_loss:.4f} (smooth: {train_loss_smooth_val:.4f})")
        print(f"Val Loss:   {val_loss:.4f} (smooth: {val_loss_smooth_val:.4f})")
        print(
            f"Val Acc (Env): {val_acc_env:.2f}%   Val Acc (Hazard): {val_acc_haz:.2f}%"
        )
        print(f"LR: {optimizer.param_groups[0]['lr']:.6f}")
        print("-" * 60)

        if early_stopping(val_loss):
            print(f"Early stopping at epoch {epoch + 1}")
            break

    if best_model_state is not None:
        model.load_state_dict(best_model_state)
        print(f"Loaded best model with val loss: {best_val_loss:.4f}")

    return (
        model,
        train_losses,
        val_losses,
        val_acc_env_list,
        val_acc_haz_list,
        train_losses_smooth,
        val_losses_smooth,
        learning_rates,
        best_val_loss,
    )


def evaluate_model(model, test_loader):
    model.eval()
    env_preds, env_labels = [], []
    haz_preds, haz_labels = [], []

    with torch.no_grad():
        for images, env_label_batch, haz_label_batch in test_loader:
            images = images.to(device, non_blocking=True)
            out_env, out_haz = model(images)

            _, pred_env = torch.max(out_env, 1)
            _, pred_haz = torch.max(out_haz, 1)

            env_preds.extend(pred_env.cpu().numpy())
            haz_preds.extend(pred_haz.cpu().numpy())
            env_labels.extend(env_label_batch.numpy())
            haz_labels.extend(haz_label_batch.numpy())

    print("Environment Classification Report:")
    print(
        classification_report(
            env_labels,
            env_preds,
            labels=[0, 1, 2],
            target_names=[ENV_CLASS_NAMES[i] for i in [0, 1, 2]],
        )
    )

    print("Hazard Detection Classification Report:")
    print(
        classification_report(
            haz_labels,
            haz_preds,
            labels=[0, 1],
            target_names=[HAZARD_CLASS_NAMES[i] for i in [0, 1]],
        )
    )

    cm_env = confusion_matrix(env_labels, env_preds, labels=[0, 1, 2])
    cm_haz = confusion_matrix(haz_labels, haz_preds, labels=[0, 1])

    os.makedirs("output", exist_ok=True)

    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm_env,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[ENV_CLASS_NAMES[i] for i in [0, 1, 2]],
        yticklabels=[ENV_CLASS_NAMES[i] for i in [0, 1, 2]],
    )
    plt.title("Confusion Matrix - Env (Off/Low/High)")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("output/confusion_matrix_env.png")

    plt.figure(figsize=(4, 4))
    sns.heatmap(
        cm_haz,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[HAZARD_CLASS_NAMES[i] for i in [0, 1]],
        yticklabels=[HAZARD_CLASS_NAMES[i] for i in [0, 1]],
    )
    plt.title("Confusion Matrix - Hazard")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("output/confusion_matrix_hazard.png")

    return env_preds, env_labels, haz_preds, haz_labels


def save_checkpoint(model, path, width):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "model_state": model.state_dict(),
        "width": width,
        "num_env_classes": 3,
        "num_hazard_classes": 2,
        "arch": "LightingCNNMulti",
        "hazard_min_area_frac": HAZARD_MIN_AREA_FRAC,
        "hazard_center_x_range": HAZARD_CENTER_X_RANGE,
        "hazard_categories": sorted(list(HAZARD_CATEGORIES)),
    }
    torch.save(ckpt, path)
    print(f"Saved checkpoint: {path}")


def load_trained_model(model_path=MODEL_OUT):
    ckpt = torch.load(model_path, map_location=device)
    assert ckpt.get("arch") == "LightingCNNMulti", "Checkpoint architecture mismatch."
    model = LightingCNNMulti(
        width=ckpt["width"],
        num_env_classes=ckpt["num_env_classes"],
        num_hazard_classes=ckpt["num_hazard_classes"],
        dropout_rate=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


def decide_beam(env_pred: int, hazard_pred: int) -> str:
    if env_pred == 0:
        return "off"
    if env_pred == 1:
        return "low"
    return "low" if hazard_pred == 1 else "high"


def predict_single_image(model, image_path, transform):
    image = Image.open(image_path).convert("RGB")
    image_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        out_env, out_haz = model(image_tensor)
        env_probs = F.softmax(out_env, dim=1)
        haz_probs = F.softmax(out_haz, dim=1)

        env_conf, env_pred = torch.max(env_probs, 1)
        haz_conf, haz_pred = torch.max(haz_probs, 1)

    env_pred_i = int(env_pred.item())
    haz_pred_i = int(haz_pred.item())

    return {
        "env_pred": env_pred_i,
        "haz_pred": haz_pred_i,
        "env_class": ENV_CLASS_NAMES[env_pred_i],
        "haz_class": HAZARD_CLASS_NAMES[haz_pred_i],
        "env_conf": float(env_conf.item()),
        "haz_conf": float(haz_conf.item()),
        "beam_decision": decide_beam(env_pred_i, haz_pred_i),
        "env_probs": env_probs[0].cpu().numpy(),
        "haz_probs": haz_probs[0].cpu().numpy(),
    }


def _make_sampler(train_df: pd.DataFrame) -> WeightedRandomSampler | None:
    if SAMPLER_MODE == "none":
        return None

    if SAMPLER_MODE == "hazard_only":

        haz = train_df["hazard_label"].astype(int)
        counts = haz.value_counts().to_dict()
        weights = haz.map(lambda h: 1.0 / float(counts[int(h)])).values.astype(
            np.float64
        )
        return WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )

    if SAMPLER_MODE == "joint":

        groups = train_df["env_label"].astype(int) * 2 + train_df[
            "hazard_label"
        ].astype(int)
        group_counts = groups.value_counts().to_dict()
        weights = groups.map(lambda g: 1.0 / float(group_counts[int(g)])).values.astype(
            np.float64
        )
        return WeightedRandomSampler(
            weights, num_samples=len(weights), replacement=True
        )

    raise ValueError(f"Unknown SAMPLER_MODE: {SAMPLER_MODE}")


# CLI entry point for training the multi-head CNN.
def main():
    torch.manual_seed(42)
    os.makedirs("output", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    print("Building labeled datasets...")
    train_df, val_df, test_df = build_label_dataframes()
    print(
        f"Datasets sizes -> Train: {len(train_df)}, Val: {len(val_df)}, Test: {len(test_df)}"
    )
    print(
        f"[HAZARD CONFIG] categories={sorted(HAZARD_CATEGORIES)}, "
        f"min_area_frac={HAZARD_MIN_AREA_FRAC}, center_x_range={HAZARD_CENTER_X_RANGE}"
    )
    print(
        f"[IMBALANCE] SAMPLER_MODE={SAMPLER_MODE}, CB_BETA_ENV={CB_BETA_ENV}, CB_BETA_HAZ={CB_BETA_HAZ}"
    )

    train_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.RandomHorizontalFlip(0.5),
            transforms.ColorJitter(
                brightness=0.18, contrast=0.18, saturation=0.12, hue=0.03
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    train_dataset = MultiLightingDataset(train_df, transform=train_transform)
    val_dataset = MultiLightingDataset(val_df, transform=val_transform)
    test_dataset = MultiLightingDataset(test_df, transform=val_transform)

    sampler = _make_sampler(train_df)
    if sampler is not None:
        if SAMPLER_MODE == "hazard_only":
            print(
                "[SAMPLER] Using hazard-only weighted sampler (balances hazard classes)."
            )
        else:
            print(
                "[SAMPLER] Using joint weighted sampler (env,hazard). Use with caution."
            )

    train_loader = DataLoader(
        train_dataset,
        batch_size=32,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_dataset,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    print("Training multi-head CNN...")
    width = 48
    num_epochs = 50

    (
        model,
        train_losses,
        val_losses,
        val_acc_env,
        val_acc_haz,
        train_losses_smooth,
        val_losses_smooth,
        lr_history,
        best_val_loss,
    ) = train_model_multi(
        train_loader, val_loader, num_epochs=num_epochs, patience=7, width=width
    )

    print(f"Total parameters: {sum(p.numel() for p in model.parameters()):,}")

    plt.figure(figsize=(12, 8))
    plt.plot(train_losses, alpha=0.3, label="Train Loss (raw)")
    plt.plot(train_losses_smooth, linewidth=2, label="Train Loss (smooth)")
    plt.plot(val_losses, alpha=0.3, label="Val Loss (raw)")
    plt.plot(val_losses_smooth, linewidth=2, label="Val Loss (smooth)")
    plt.title("Training and Validation Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/training_curves_multi.png")

    plt.figure(figsize=(8, 6))
    plt.plot(lr_history, linewidth=2)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/learning_rate_schedule_multi.png")

    print("Evaluating on test set...")
    evaluate_model(model, test_loader)

    save_checkpoint(model, MODEL_OUT, width=width)

    layer_counts = count_model_layers(model)
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    epochs_run = len(train_losses)
    best_val_acc_env = max(val_acc_env) if val_acc_env else 0.0
    best_val_acc_haz = max(val_acc_haz) if val_acc_haz else 0.0
    best_val_epoch_env = (val_acc_env.index(best_val_acc_env) + 1) if val_acc_env else 0
    best_val_epoch_haz = (val_acc_haz.index(best_val_acc_haz) + 1) if val_acc_haz else 0
    final_train_loss = train_losses_smooth[-1] if train_losses_smooth else None
    final_val_loss = val_losses_smooth[-1] if val_losses_smooth else None
    early_stopped = epochs_run < num_epochs
    lr_start = lr_history[0] if lr_history else None
    lr_end = lr_history[-1] if lr_history else None

    class_dist_env = train_df["env_label"].value_counts().to_dict()
    class_dist_haz = train_df["hazard_label"].value_counts().to_dict()

    report_fields = [
        "timestamp",
        "model_arch",
        "width",
        "total_params",
        "trainable_params",
        "layers_total_listed",
        "layers_conv2d",
        "layers_linear",
        "layers_batchnorm2d",
        "layers_relu",
        "layers_maxpool2d",
        "epochs_run",
        "early_stopped",
        "best_val_loss",
        "best_val_acc_env",
        "best_val_acc_hazard",
        "best_val_epoch_env",
        "best_val_epoch_hazard",
        "final_train_loss_smooth",
        "final_val_loss_smooth",
        "lr_start",
        "lr_end",
        "batch_size_train",
        "batch_size_val",
        "train_size",
        "val_size",
        "test_size",
        "hazard_min_area_frac",
        "hazard_center_x_low",
        "hazard_center_x_high",
        "hazard_categories",
        "class_distribution_env",
        "class_distribution_hazard",
    ]

    report_row = {
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "model_arch": "LightingCNNMulti",
        "width": width,
        "total_params": total_params,
        "trainable_params": trainable_params,
        "layers_total_listed": layer_counts["total_listed_layers"],
        "layers_conv2d": layer_counts["conv2d"],
        "layers_linear": layer_counts["linear"],
        "layers_batchnorm2d": layer_counts["batchnorm2d"],
        "layers_relu": layer_counts["relu"],
        "layers_maxpool2d": layer_counts["maxpool2d"],
        "epochs_run": epochs_run,
        "early_stopped": early_stopped,
        "best_val_loss": best_val_loss,
        "best_val_acc_env": best_val_acc_env,
        "best_val_acc_hazard": best_val_acc_haz,
        "best_val_epoch_env": best_val_epoch_env,
        "best_val_epoch_hazard": best_val_epoch_haz,
        "final_train_loss_smooth": final_train_loss,
        "final_val_loss_smooth": final_val_loss,
        "lr_start": lr_start,
        "lr_end": lr_end,
        "batch_size_train": train_loader.batch_size,
        "batch_size_val": val_loader.batch_size,
        "train_size": len(train_dataset),
        "val_size": len(val_dataset),
        "test_size": len(test_dataset),
        "hazard_min_area_frac": HAZARD_MIN_AREA_FRAC,
        "hazard_center_x_low": HAZARD_CENTER_X_RANGE[0],
        "hazard_center_x_high": HAZARD_CENTER_X_RANGE[1],
        "hazard_categories": json.dumps(sorted(list(HAZARD_CATEGORIES))),
        "class_distribution_env": json.dumps(class_dist_env, sort_keys=True),
        "class_distribution_hazard": json.dumps(class_dist_haz, sort_keys=True),
    }

    os.makedirs(os.path.dirname(REPORT_CSV), exist_ok=True)
    write_header = not os.path.exists(REPORT_CSV)
    with open(REPORT_CSV, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=report_fields)
        if write_header:
            writer.writeheader()
        writer.writerow(report_row)

    print(f"[REPORT] Appended training summary to {REPORT_CSV}")
    print("Training and evaluation completed.")


if __name__ == "__main__":
    main()
