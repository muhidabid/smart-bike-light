import os
import copy
import json
import csv
import random
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import deque
from typing import Dict, Tuple, Optional

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, WeightedRandomSampler
import torchvision.transforms as transforms

Image.MAX_IMAGE_PIXELS = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Seed all RNGs for reproducible training.
def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


# Cluster path to BDD images; update manually for your environment.
IMAGE_BASE_DIR = "/home/vault/v123be/v123be23/100k"
# Cluster path to BDD labels; update manually for your environment.
LABEL_BASE_DIR = "/home/hpc/v123be/v123be23/bddlabels/100k"

BEAM_CLASS_NAMES = {0: "off", 1: "dim", 2: "high"}
HIGH_BEAM_LABEL = 2


HAZARD_CATEGORIES = {"car", "truck", "rider", "person"}
HAZARD_MIN_AREA_FRAC = 0.004
HAZARD_CENTER_X_RANGE = (0.20, 0.80)


SAMPLER_MODE = "beam"
HIGH_CLASS_SAMPLER_MULTIPLIER = 1.5

LABEL_SMOOTHING_TRAIN = 0.05
DROPOUT_RATE = 0.30
WIDTH = 48
NUM_EPOCHS = 50
PATIENCE = 7

LR = 3e-4
WEIGHT_DECAY = 0.01

REPORT_CSV = os.environ.get(
    "CNN_TRAIN_REPORT_CSV", "output/training_report_cnn_single_fixed.csv"
)
MODEL_OUT = "models/lighting_cnn_mono_fixed.pth"


EMA_DECAY = 0.995


class SingleLightingDataset(Dataset):
    """Returns (image, beam_label)"""

    def __init__(
        self,
        dataframe: pd.DataFrame,
        base_transform=None,
        class_transform: Optional[Dict[int, object]] = None,
    ):
        self.df = dataframe.reset_index(drop=True)
        self.base_transform = base_transform
        self.class_transform = class_transform or {}

    # Dataset size.
    def __len__(self):
        return len(self.df)

    # Load one image + label with optional augmentations.
    def __getitem__(self, idx):
        filepath = self.df.iloc[idx]["filepath"]
        beam_label = int(self.df.iloc[idx]["beam_label"])

        image = Image.open(filepath).convert("RGB")

        ct = self.class_transform.get(beam_label)
        if ct is not None:
            image = ct(image)

        if self.base_transform is not None:
            image = self.base_transform(image)

        return image, beam_label


class RandomAutoContrast:
    def __init__(self, p: float = 0.2):
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        return ImageOps.autocontrast(img)


class RandomGamma:
    def __init__(self, gamma_range: Tuple[float, float] = (0.7, 1.5), p: float = 0.5):
        self.gamma_range = gamma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
        img_np = np.asarray(img).astype(np.float32) / 255.0
        img_np = np.power(img_np, gamma)
        img_np = np.clip(img_np * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(img_np)


class RandomGaussianNoise:
    def __init__(self, sigma_range: Tuple[float, float] = (0.0, 0.03), p: float = 0.4):
        self.sigma_range = sigma_range
        self.p = p

    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        sigma = random.uniform(self.sigma_range[0], self.sigma_range[1])
        if sigma <= 0.0:
            return img
        img_np = np.asarray(img).astype(np.float32) / 255.0
        noise = np.random.normal(0.0, sigma, img_np.shape).astype(np.float32)
        img_np = np.clip(img_np + noise, 0.0, 1.0)
        return Image.fromarray((img_np * 255.0).astype(np.uint8))


# Find an image file with common extensions.
def _find_image_path(image_dir: str, img_name_no_ext: str) -> Optional[str]:
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        p = os.path.join(image_dir, img_name_no_ext + ext)
        if os.path.exists(p):
            return p
    return None


# Derive hazard label from bounding boxes in a BDD label JSON.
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


# Build train/val/test dataframes and derive beam labels.
def build_label_dataframes():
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

        df_split = pd.DataFrame(rows)
        if df_split.empty:
            raise ValueError(f"No usable samples for split: {split}")

        split_dfs[split] = df_split
        print(
            f"[{split.upper()}] samples: {len(df_split)}, Beam dist: {df_split['beam_label'].value_counts().to_dict()}"
        )

    return split_dfs["train"], split_dfs["val"], split_dfs["test"]


def gn(num_channels: int, num_groups: int = 8):
    g = min(num_groups, num_channels)
    while num_channels % g != 0 and g > 1:
        g -= 1
    return nn.GroupNorm(g, num_channels)


class LightingCNNSingle(nn.Module):
    def __init__(self, num_classes=3, width=48, dropout_rate=0.30):
        super().__init__()

        def conv_block(in_ch, out_ch, stride):
            return nn.Sequential(
                nn.Conv2d(
                    in_ch, out_ch, kernel_size=3, stride=stride, padding=1, bias=False
                ),
                gn(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(
                    out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False
                ),
                gn(out_ch),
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
            nn.Dropout(dropout_rate),
            nn.Linear(width * 4, num_classes),
        )

    def forward(self, x):
        x = self.features(x)
        x = self.pool(x).flatten(1)
        return self.classifier(x)


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best = float("inf")

    def step(self, metric: float) -> bool:
        if metric < self.best - self.min_delta:
            self.best = metric
            self.counter = 0
            return False
        self.counter += 1
        return self.counter >= self.patience


class MovingAverage:
    def __init__(self, window_size=5):
        self.values = deque(maxlen=window_size)

    def update(self, v: float) -> float:
        self.values.append(v)
        return float(sum(self.values) / len(self.values))


@torch.no_grad()
def ema_update(ema_model: nn.Module, model: nn.Module, decay: float):
    ema_sd = ema_model.state_dict()
    sd = model.state_dict()
    for k in ema_sd.keys():
        if ema_sd[k].dtype.is_floating_point:
            ema_sd[k].mul_(decay).add_(sd[k], alpha=1.0 - decay)
        else:
            ema_sd[k].copy_(sd[k])
    ema_model.load_state_dict(ema_sd)


def _make_sampler(train_df: pd.DataFrame) -> Optional[WeightedRandomSampler]:
    if SAMPLER_MODE == "none":
        return None
    if SAMPLER_MODE != "beam":
        raise ValueError(f"Unknown SAMPLER_MODE={SAMPLER_MODE}")

    labels = train_df["beam_label"].astype(int)
    counts = labels.value_counts().to_dict()
    weights = labels.map(lambda b: 1.0 / float(counts[int(b)])).values.astype(
        np.float64
    )

    if HIGH_CLASS_SAMPLER_MULTIPLIER != 1.0:
        weights = weights * np.where(
            labels.to_numpy() == HIGH_BEAM_LABEL, HIGH_CLASS_SAMPLER_MULTIPLIER, 1.0
        )

    return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)


@torch.no_grad()
def evaluate(model: nn.Module, loader: DataLoader, criterion_eval: nn.Module):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0

    all_preds, all_labels = [], []

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion_eval(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total += bs

        preds = torch.argmax(logits, dim=1)
        correct += int((preds == labels).sum().item())

        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_labels = np.concatenate(all_labels) if all_labels else np.array([])
    return avg_loss, acc, all_preds, all_labels


def train_model(train_loader, val_loader, width=48, num_epochs=50, patience=7):
    model = LightingCNNSingle(width=width, dropout_rate=DROPOUT_RATE).to(device)
    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad = False

    criterion_train = nn.CrossEntropyLoss(label_smoothing=LABEL_SMOOTHING_TRAIN)
    criterion_eval = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=num_epochs, eta_min=1e-6
    )

    early = EarlyStopping(patience=patience, min_delta=0.0)
    train_ma = MovingAverage(5)
    val_ma = MovingAverage(3)

    best_state = None
    best_val = float("inf")

    hist = {
        "train_loss": [],
        "val_loss": [],
        "train_loss_smooth": [],
        "val_loss_smooth": [],
        "val_acc": [],
        "lr": [],
    }

    for epoch in range(num_epochs):
        model.train()
        running = 0.0
        seen = 0

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            logits = model(images)
            loss = criterion_train(logits, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            ema_update(ema_model, model, decay=EMA_DECAY)

            bs = labels.size(0)
            running += float(loss.item()) * bs
            seen += bs

        train_loss = running / max(1, seen)

        val_loss, val_acc, _, _ = evaluate(ema_model, val_loader, criterion_eval)

        train_s = train_ma.update(train_loss)
        val_s = val_ma.update(val_loss)

        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["train_loss_smooth"].append(train_s)
        hist["val_loss_smooth"].append(val_s)
        hist["val_acc"].append(val_acc)
        hist["lr"].append(optimizer.param_groups[0]["lr"])

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(ema_model.state_dict())

        scheduler.step()

        print(
            f"Epoch [{epoch+1}/{num_epochs}]  "
            f"TrainLoss={train_loss:.4f} (sm {train_s:.4f})  "
            f"ValLoss={val_loss:.4f} (sm {val_s:.4f})  "
            f"ValAcc={val_acc:.2f}%  "
            f"LR={optimizer.param_groups[0]['lr']:.6f}"
        )

        if early.step(val_loss):
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        ema_model.load_state_dict(best_state)
        print(f"Loaded best EMA model with val loss: {best_val:.4f}")

    return ema_model, hist, best_val


def save_checkpoint(model: nn.Module, path: str, width: int):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "arch": "LightingCNNSingle_GN_EMA",
        "width": width,
        "num_classes": 3,
        "model_state": model.state_dict(),
        "beam_class_names": BEAM_CLASS_NAMES,
        "hazard_min_area_frac": HAZARD_MIN_AREA_FRAC,
        "hazard_center_x_range": HAZARD_CENTER_X_RANGE,
        "hazard_categories": sorted(list(HAZARD_CATEGORIES)),
    }
    torch.save(ckpt, path)
    print(f"Saved checkpoint: {path}")


# CLI entry point for training the single-head CNN.
def main():
    seed_everything(42)
    os.makedirs("output", exist_ok=True)
    os.makedirs("models", exist_ok=True)

    train_df, val_df, test_df = build_label_dataframes()
    print(f"Sizes -> Train {len(train_df)}  Val {len(val_df)}  Test {len(test_df)}")

    base_train_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ColorJitter(
                brightness=0.18, contrast=0.18, saturation=0.12, hue=0.03
            ),
            transforms.RandomGrayscale(p=0.05),
            transforms.GaussianBlur(kernel_size=3, sigma=(0.1, 1.0)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    val_tf = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    class_tf = {
        0: transforms.Compose(
            [
                transforms.RandomHorizontalFlip(p=0.5),
            ]
        ),
        2: transforms.Compose(
            [
                RandomAutoContrast(p=0.25),
                RandomGamma(gamma_range=(0.6, 1.6), p=0.6),
                RandomGaussianNoise(sigma_range=(0.0, 0.04), p=0.5),
            ]
        ),
    }

    train_ds = SingleLightingDataset(
        train_df, base_transform=base_train_tf, class_transform=class_tf
    )
    val_ds = SingleLightingDataset(val_df, base_transform=val_tf)
    test_ds = SingleLightingDataset(test_df, base_transform=val_tf)

    sampler = _make_sampler(train_df)
    train_loader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=(sampler is None),
        sampler=sampler,
        num_workers=4,
        pin_memory=True,
        drop_last=True,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=64,
        shuffle=False,
        num_workers=4,
        pin_memory=True,
    )

    model, hist, best_val = train_model(
        train_loader, val_loader, width=WIDTH, num_epochs=NUM_EPOCHS, patience=PATIENCE
    )

    plt.figure(figsize=(12, 8))
    plt.plot(hist["train_loss"], alpha=0.3, label="Train Loss (raw)")
    plt.plot(hist["train_loss_smooth"], linewidth=2, label="Train Loss (smooth)")
    plt.plot(hist["val_loss"], alpha=0.3, label="Val Loss (raw, plain CE)")
    plt.plot(hist["val_loss_smooth"], linewidth=2, label="Val Loss (smooth, plain CE)")
    plt.title("Training and Validation Loss (Fixed Monitoring)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/training_curves_single_fixed.png")

    plt.figure(figsize=(8, 6))
    plt.plot(hist["lr"], linewidth=2)
    plt.title("Learning Rate Schedule")
    plt.xlabel("Epoch")
    plt.ylabel("Learning Rate")
    plt.yscale("log")
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("output/learning_rate_schedule_single_fixed.png")

    criterion_eval = nn.CrossEntropyLoss()
    test_loss, test_acc, preds, labels = evaluate(model, test_loader, criterion_eval)

    print(f"[TEST] loss={test_loss:.4f} acc={test_acc:.2f}%")
    print(
        classification_report(
            labels,
            preds,
            labels=[0, 1, 2],
            target_names=[BEAM_CLASS_NAMES[i] for i in [0, 1, 2]],
        )
    )

    cm = confusion_matrix(labels, preds, labels=[0, 1, 2])
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=[BEAM_CLASS_NAMES[i] for i in [0, 1, 2]],
        yticklabels=[BEAM_CLASS_NAMES[i] for i in [0, 1, 2]],
    )
    plt.title("Confusion Matrix - Beam (Off/Dim/High)")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig("output/confusion_matrix_beam_fixed.png")

    save_checkpoint(model, MODEL_OUT, width=WIDTH)

    os.makedirs(os.path.dirname(REPORT_CSV), exist_ok=True)
    fields = [
        "timestamp",
        "model_arch",
        "width",
        "best_val_loss_plainCE",
        "test_loss_plainCE",
        "test_acc",
        "sampler_mode",
        "high_class_sampler_multiplier",
        "label_smoothing_train",
        "ema_decay",
        "train_size",
        "val_size",
        "test_size",
        "hazard_min_area_frac",
        "hazard_center_x_low",
        "hazard_center_x_high",
        "hazard_categories",
        "class_distribution_beam",
    ]
    row = {
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "model_arch": "LightingCNNSingle_GN_EMA",
        "width": WIDTH,
        "best_val_loss_plainCE": best_val,
        "test_loss_plainCE": test_loss,
        "test_acc": test_acc,
        "sampler_mode": SAMPLER_MODE,
        "high_class_sampler_multiplier": HIGH_CLASS_SAMPLER_MULTIPLIER,
        "label_smoothing_train": LABEL_SMOOTHING_TRAIN,
        "ema_decay": EMA_DECAY,
        "train_size": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "hazard_min_area_frac": HAZARD_MIN_AREA_FRAC,
        "hazard_center_x_low": HAZARD_CENTER_X_RANGE[0],
        "hazard_center_x_high": HAZARD_CENTER_X_RANGE[1],
        "hazard_categories": json.dumps(sorted(list(HAZARD_CATEGORIES))),
        "class_distribution_beam": json.dumps(
            train_df["beam_label"].value_counts().to_dict(), sort_keys=True
        ),
    }
    write_header = not os.path.exists(REPORT_CSV)
    with open(REPORT_CSV, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(f"[REPORT] Wrote {REPORT_CSV}")
    print("Done.")


if __name__ == "__main__":
    main()
