import os
import copy
import json
import csv
import random
import numpy as np
import pandas as pd
from PIL import Image
import matplotlib.pyplot as plt
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from collections import deque
from typing import Dict, Tuple, Optional, List

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import torchvision.transforms as transforms
import torch.nn.functional as F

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


# Cluster path to BDD images; update manually for your training environment.
IMAGE_BASE_DIR = "/home/vault/v123be/v123be23/100k"
# Cluster path to BDD label JSONs; update manually for your training environment.
LABEL_BASE_DIR = "/home/hpc/v123be/v123be23/bddlabels/100k"

BEAM_CLASS_NAMES = {0: "off", 1: "dim", 2: "high"}
HIGH_BEAM_LABEL = 2

HAZARD_CATEGORIES = {"car", "truck", "rider", "person", "bus"}
HAZARD_MIN_AREA_FRAC = 0.004
HAZARD_CENTER_X_RANGE = (0.20, 0.80)


LABEL_SMOOTHING_TRAIN = 0.05
DROPOUT_RATE = 0.25

BASE_WIDTH = 48
BLOCKS = (2, 2, 2, 2)


USE_SE = True
HIGH_REPEAT_K = 3

NUM_EPOCHS = 50
PATIENCE = 7

LR = 3e-4
WEIGHT_DECAY = 0.003
EMA_DECAY = 0.995


WARMUP_EPOCHS = 5
DROP_PATH_RATE = 0.10
AMP_ENABLED = True

VERSION = "v3_1_residual_cnn_krep_cew_droppath_warmup"
REPORT_CSV_ENV = os.environ.get("CNN_TRAIN_REPORT_CSV", "").strip()


class SingleLightingDataset(Dataset):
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

    # Load one image + label with optional class-specific augmentation.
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


class IndexRepeatWrapper(Dataset):
    """
    No-disk oversampling: repeat indices for repeat_class K times.
    Each occurrence still gets its own random augmentations (in __getitem__).
    """

    def __init__(
        self, base_ds: Dataset, labels: List[int], repeat_class: int, repeat_k: int
    ):
        self.base_ds = base_ds
        idxs = []
        for i, y in enumerate(labels):
            idxs.append(i)
            if int(y) == int(repeat_class):
                for _ in range(max(0, int(repeat_k) - 1)):
                    idxs.append(i)
        random.shuffle(idxs)
        self.idxs = idxs

    # Effective dataset size after oversampling.
    def __len__(self):
        return len(self.idxs)

    # Map repeated indices back to the base dataset.
    def __getitem__(self, i):
        return self.base_ds[self.idxs[i]]


class RandomGamma:
    def __init__(self, gamma_range: Tuple[float, float] = (0.9, 1.1), p: float = 0.5):
        self.gamma_range = gamma_range
        self.p = p

    # Apply random gamma correction.
    def __call__(self, img: Image.Image) -> Image.Image:
        if random.random() > self.p:
            return img
        gamma = random.uniform(self.gamma_range[0], self.gamma_range[1])
        img_np = np.asarray(img).astype(np.float32) / 255.0
        img_np = np.power(img_np, gamma)
        img_np = np.clip(img_np * 255.0, 0.0, 255.0).astype(np.uint8)
        return Image.fromarray(img_np)


class RandomGaussianNoise:
    def __init__(self, sigma_range: Tuple[float, float] = (0.0, 0.01), p: float = 0.4):
        self.sigma_range = sigma_range
        self.p = p

    # Add random Gaussian noise.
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


# Build train/val/test dataframes and derive beam labels from BDD metadata.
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

        df_split = pd.DataFrame(rows)
        if df_split.empty:
            raise ValueError(f"No usable samples for split: {split}")

        split_dfs[split] = df_split
        print(
            f"[{split.upper()}] samples: {len(df_split)}, Beam dist: {df_split['beam_label'].value_counts().to_dict()}"
        )

    return split_dfs["train"], split_dfs["val"], split_dfs["test"]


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
    """
    Stochastic depth (a.k.a. DropPath).
    Randomly drops residual branch during training.
    """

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


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0.0):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best = float("inf")

    # Return True when patience is exceeded.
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

    # Update the moving average with a new value.
    def update(self, v: float) -> float:
        self.values.append(v)
        return float(sum(self.values) / len(self.values))


# Update EMA weights from the current model.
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


# Compute inverse-frequency class weights from the training split.
def compute_class_weights_from_train(
    train_df: pd.DataFrame, num_classes: int = 3
) -> torch.Tensor:
    counts = train_df["beam_label"].astype(int).value_counts().to_dict()
    total = float(len(train_df))
    w = []
    for c in range(num_classes):
        cnt = float(counts.get(c, 1))
        w.append(total / (num_classes * cnt))
    w = torch.tensor(w, dtype=torch.float32)
    w = w / w.mean()
    return w


# Build warmup + cosine LR scheduler.
def make_warmup_cosine_scheduler(
    optimizer, num_epochs: int, warmup_epochs: int, eta_min: float = 1e-6
):
    """
    Warmup for warmup_epochs, then cosine anneal for the remaining epochs.
    Implemented as LambdaLR to keep behavior predictable.
    """
    warmup_epochs = int(max(0, warmup_epochs))
    num_epochs = int(max(1, num_epochs))
    cosine_epochs = max(1, num_epochs - warmup_epochs)

    def lr_lambda(epoch: int):

        if warmup_epochs > 0 and epoch < warmup_epochs:

            return 0.1 + 0.9 * float(epoch + 1) / float(warmup_epochs)

        e = epoch - warmup_epochs
        e = min(max(e, 0), cosine_epochs)
        cos = 0.5 * (1.0 + np.cos(np.pi * float(e) / float(cosine_epochs)))

        floor = float(eta_min) / float(LR)
        return floor + (1.0 - floor) * cos

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


# Evaluate model and compute per-class accuracy.
@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    criterion_eval: nn.Module,
    num_classes: int = 3,
):
    model.eval()
    total_loss = 0.0
    total = 0
    correct = 0
    all_preds, all_labels = [], []
    all_probs = []

    cls_correct = np.zeros((num_classes,), dtype=np.int64)
    cls_total = np.zeros((num_classes,), dtype=np.int64)

    for images, labels in loader:
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        logits = model(images)
        loss = criterion_eval(logits, labels)

        bs = labels.size(0)
        total_loss += float(loss.item()) * bs
        total += bs

        probs = F.softmax(logits, dim=1)
        preds = torch.argmax(probs, dim=1)
        correct += int((preds == labels).sum().item())

        y_true = labels.detach().cpu().numpy()
        y_pred = preds.detach().cpu().numpy()
        for c in range(num_classes):
            m = y_true == c
            cls_total[c] += int(m.sum())
            cls_correct[c] += int((y_pred[m] == c).sum())

        all_probs.append(probs.detach().cpu().numpy())
        all_preds.append(preds.cpu().numpy())
        all_labels.append(labels.cpu().numpy())

    avg_loss = total_loss / max(1, total)
    acc = 100.0 * correct / max(1, total)
    all_preds = np.concatenate(all_preds) if all_preds else np.array([])
    all_labels = np.concatenate(all_labels) if all_labels else np.array([])
    all_probs = np.concatenate(all_probs) if all_probs else np.array([])

    cls_acc = []
    for c in range(num_classes):
        if cls_total[c] > 0:
            cls_acc.append(100.0 * float(cls_correct[c]) / float(cls_total[c]))
        else:
            cls_acc.append(0.0)

    return avg_loss, acc, all_preds, all_labels, all_probs, cls_acc


# Train model with EMA + early stopping and return best EMA state.
def train_model(
    train_loader, val_loader, class_weights: torch.Tensor, num_epochs=50, patience=7
):
    model = LightingResidualCNNGN(
        num_classes=3,
        base_width=BASE_WIDTH,
        blocks=BLOCKS,
        dropout_rate=DROPOUT_RATE,
        use_se=USE_SE,
        drop_path_rate=DROP_PATH_RATE,
    ).to(device)

    ema_model = copy.deepcopy(model).to(device)
    for p in ema_model.parameters():
        p.requires_grad = False

    criterion_train = nn.CrossEntropyLoss(
        weight=class_weights.to(device), label_smoothing=LABEL_SMOOTHING_TRAIN
    )
    criterion_eval = nn.CrossEntropyLoss()

    optimizer = optim.AdamW(model.parameters(), lr=LR, weight_decay=WEIGHT_DECAY)
    scheduler = make_warmup_cosine_scheduler(
        optimizer, num_epochs=num_epochs, warmup_epochs=WARMUP_EPOCHS, eta_min=1e-6
    )

    early = EarlyStopping(patience=patience, min_delta=0.0)
    train_ma = MovingAverage(5)
    val_ma = MovingAverage(3)

    scaler = torch.cuda.amp.GradScaler(
        enabled=bool(AMP_ENABLED and device.type == "cuda")
    )

    best_state = None
    best_val = float("inf")

    hist = {
        "train_loss": [],
        "val_loss": [],
        "train_loss_smooth": [],
        "val_loss_smooth": [],
        "val_acc": [],
        "lr": [],
        "grad_norm": [],
        "val_conf_mean": [],
        "val_conf_p90": [],
        "val_entropy_mean": [],
        "val_acc_c0": [],
        "val_acc_c1": [],
        "val_acc_c2": [],
    }

    for epoch in range(num_epochs):
        model.train()
        running = 0.0
        seen = 0
        gns = []

        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)

            with torch.cuda.amp.autocast(
                enabled=bool(AMP_ENABLED and device.type == "cuda")
            ):
                logits = model(images)
                loss = criterion_train(logits, labels)

            scaler.scale(loss).backward()

            scaler.unscale_(optimizer)
            gn_val = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            try:
                gns.append(float(gn_val.detach().cpu().item()))
            except Exception:
                pass

            scaler.step(optimizer)
            scaler.update()

            ema_update(ema_model, model, decay=EMA_DECAY)

            bs = labels.size(0)
            running += float(loss.item()) * bs
            seen += bs

        train_loss = running / max(1, seen)

        val_loss, val_acc, _, _, val_probs, cls_acc = evaluate(
            ema_model, val_loader, criterion_eval, num_classes=3
        )

        if val_probs.size != 0:
            maxp = val_probs.max(axis=1)
            ent = -np.sum(val_probs * np.log(np.clip(val_probs, 1e-12, 1.0)), axis=1)
            conf_mean = float(np.mean(maxp))
            conf_p90 = float(np.percentile(maxp, 90))
            ent_mean = float(np.mean(ent))
        else:
            conf_mean, conf_p90, ent_mean = 0.0, 0.0, 0.0

        train_s = train_ma.update(train_loss)
        val_s = val_ma.update(val_loss)

        hist["train_loss"].append(train_loss)
        hist["val_loss"].append(val_loss)
        hist["train_loss_smooth"].append(train_s)
        hist["val_loss_smooth"].append(val_s)
        hist["val_acc"].append(val_acc)
        hist["lr"].append(float(optimizer.param_groups[0]["lr"]))
        hist["grad_norm"].append(float(np.mean(gns)) if gns else 0.0)
        hist["val_conf_mean"].append(conf_mean)
        hist["val_conf_p90"].append(conf_p90)
        hist["val_entropy_mean"].append(ent_mean)
        hist["val_acc_c0"].append(float(cls_acc[0]))
        hist["val_acc_c1"].append(float(cls_acc[1]))
        hist["val_acc_c2"].append(float(cls_acc[2]))

        if val_loss < best_val:
            best_val = val_loss
            best_state = copy.deepcopy(ema_model.state_dict())

        scheduler.step()

        print(
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"TrainLoss={train_loss:.4f} (sm {train_s:.4f}) "
            f"ValLoss={val_loss:.4f} (sm {val_s:.4f}) "
            f"ValAcc={val_acc:.2f}% "
            f"ValAcc(c0/c1/c2)={cls_acc[0]:.1f}/{cls_acc[1]:.1f}/{cls_acc[2]:.1f} "
            f"LR={optimizer.param_groups[0]['lr']:.6f} "
            f"GradNorm={hist['grad_norm'][-1]:.3f} "
            f"ValConf(mean/p90)={conf_mean:.3f}/{conf_p90:.3f} "
            f"ValEnt={ent_mean:.3f}"
        )

        if early.step(val_loss):
            print(f"Early stopping at epoch {epoch+1}")
            break

    if best_state is not None:
        ema_model.load_state_dict(best_state)
        print(f"Loaded best EMA model with val loss: {best_val:.4f}")

    return ema_model, hist, best_val


# Save model checkpoint and training metadata.
def save_checkpoint(
    model: nn.Module, path: str, run_meta: dict, class_weights: List[float]
):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "arch": "LightingResidualCNN_GN_SE_DropPath_EMA",
        "version": VERSION,
        "model_state": model.state_dict(),
        "num_classes": 3,
        "beam_class_names": BEAM_CLASS_NAMES,
        "hazard_min_area_frac": HAZARD_MIN_AREA_FRAC,
        "hazard_center_x_range": HAZARD_CENTER_X_RANGE,
        "hazard_categories": sorted(list(HAZARD_CATEGORIES)),
        "base_width": BASE_WIDTH,
        "blocks": BLOCKS,
        "use_se": USE_SE,
        "dropout_rate": DROPOUT_RATE,
        "drop_path_rate": DROP_PATH_RATE,
        "ema_decay": EMA_DECAY,
        "label_smoothing_train": LABEL_SMOOTHING_TRAIN,
        "high_repeat_k": HIGH_REPEAT_K,
        "loss_class_weights": class_weights,
        "optimizer": {"name": "AdamW", "lr": LR, "weight_decay": WEIGHT_DECAY},
        "lr_schedule": {
            "type": "warmup+cosine",
            "warmup_epochs": WARMUP_EPOCHS,
            "eta_min": 1e-6,
        },
        "amp_enabled": AMP_ENABLED,
        "run_meta": run_meta,
    }
    torch.save(ckpt, path)
    print(f"Saved checkpoint: {path}")


# Plot and save training curves for a set of metrics.
def plot_history(
    hist: dict, out_path: str, title: str, keys: List[str], ylog: bool = False
):
    plt.figure(figsize=(10, 6))
    for k in keys:
        plt.plot(hist[k], linewidth=2, label=k)
    plt.title(title)
    plt.xlabel("Epoch")
    plt.ylabel("Value")
    if ylog:
        plt.yscale("log")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_path)
    plt.close()


# CLI entry point for training the CNN model.
def main():
    seed_everything(42)

    run_name = pd.Timestamp.utcnow().strftime("%Y%m%d_%H%M%S")
    run_dir = os.path.join("output", f"{VERSION}_{run_name}")
    os.makedirs(run_dir, exist_ok=True)
    os.makedirs("models", exist_ok=True)

    curves_path = os.path.join(run_dir, "training_curves.png")
    lr_path = os.path.join(run_dir, "learning_rate.png")
    cm_path = os.path.join(run_dir, "confusion_matrix.png")

    grad_path = os.path.join(run_dir, "grad_norm.png")
    acc_path = os.path.join(run_dir, "val_accuracy.png")
    conf_path = os.path.join(run_dir, "val_confidence.png")
    ent_path = os.path.join(run_dir, "val_entropy.png")
    loss_gap_path = os.path.join(run_dir, "loss_gap.png")
    raw_loss_path = os.path.join(run_dir, "raw_losses.png")
    perclass_acc_path = os.path.join(run_dir, "val_accuracy_per_class.png")

    model_out = os.path.join("models", f"lighting_{VERSION}_{run_name}.pth")
    report_csv = (
        REPORT_CSV_ENV
        if REPORT_CSV_ENV
        else os.path.join(run_dir, "training_report.csv")
    )

    train_df, val_df, test_df = build_label_dataframes()
    print(f"Sizes -> Train {len(train_df)}  Val {len(val_df)}  Test {len(test_df)}")

    class_weights = compute_class_weights_from_train(train_df, num_classes=3)
    print(f"[LOSS] class_weights={class_weights.tolist()}")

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
                transforms.ColorJitter(
                    brightness=0.06, contrast=0.06, saturation=0.0, hue=0.0
                ),
                RandomGamma(gamma_range=(0.9, 1.1), p=0.6),
                RandomGaussianNoise(sigma_range=(0.0, 0.01), p=0.4),
            ]
        ),
    }

    train_base_ds = SingleLightingDataset(
        train_df, base_transform=base_train_tf, class_transform=class_tf
    )
    val_ds = SingleLightingDataset(val_df, base_transform=val_tf)
    test_ds = SingleLightingDataset(test_df, base_transform=val_tf)

    train_labels = train_df["beam_label"].astype(int).tolist()
    train_ds = IndexRepeatWrapper(
        train_base_ds,
        labels=train_labels,
        repeat_class=HIGH_BEAM_LABEL,
        repeat_k=HIGH_REPEAT_K,
    )
    print(
        f"[DATA] train_base={len(train_base_ds)}  train_effective={len(train_ds)}  high_repeat_k={HIGH_REPEAT_K}"
    )

    train_loader = DataLoader(
        train_ds,
        batch_size=32,
        shuffle=True,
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
        train_loader,
        val_loader,
        class_weights=class_weights,
        num_epochs=NUM_EPOCHS,
        patience=PATIENCE,
    )

    plt.figure(figsize=(12, 8))
    plt.plot(hist["train_loss"], alpha=0.25, label="train_loss_raw")
    plt.plot(hist["train_loss_smooth"], linewidth=2, label="train_loss_smooth")
    plt.plot(hist["val_loss"], alpha=0.25, label="val_loss_raw")
    plt.plot(hist["val_loss_smooth"], linewidth=2, label="val_loss_smooth")
    plt.title("Training and Validation Loss (v3.1)")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(curves_path)
    plt.close()

    plot_history(
        hist, raw_loss_path, "Raw Losses", ["train_loss", "val_loss"], ylog=False
    )
    plot_history(
        hist, lr_path, "Learning Rate Schedule (warmup+cosine)", ["lr"], ylog=True
    )
    plot_history(
        hist, grad_path, "Gradient Norm (mean per epoch)", ["grad_norm"], ylog=True
    )
    plot_history(hist, acc_path, "Validation Accuracy", ["val_acc"], ylog=False)
    plot_history(
        hist,
        conf_path,
        "Validation Confidence (max prob)",
        ["val_conf_mean", "val_conf_p90"],
        ylog=False,
    )
    plot_history(
        hist,
        ent_path,
        "Validation Predictive Entropy (mean)",
        ["val_entropy_mean"],
        ylog=False,
    )

    loss_gap = [
        float(t - v) for t, v in zip(hist["train_loss_smooth"], hist["val_loss_smooth"])
    ]
    plot_history(
        {"loss_gap": loss_gap},
        loss_gap_path,
        "Loss Gap (train_smooth - val_smooth)",
        ["loss_gap"],
        ylog=False,
    )

    plot_history(
        hist,
        perclass_acc_path,
        "Validation Accuracy per Class",
        ["val_acc_c0", "val_acc_c1", "val_acc_c2"],
        ylog=False,
    )

    criterion_eval = nn.CrossEntropyLoss()
    test_loss, test_acc, preds, labels, _, cls_acc = evaluate(
        model, test_loader, criterion_eval, num_classes=3
    )

    print(f"[TEST] loss={test_loss:.4f} acc={test_acc:.2f}%")
    print(
        f"[TEST] acc_per_class(off/dim/high)={cls_acc[0]:.2f}/{cls_acc[1]:.2f}/{cls_acc[2]:.2f}"
    )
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
    plt.title("Confusion Matrix - Beam (v3.1)")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(cm_path)
    plt.close()

    run_meta = {
        "timestamp_utc": pd.Timestamp.utcnow().isoformat(),
        "run_dir": run_dir,
        "model_out": model_out,
    }
    save_checkpoint(
        model,
        model_out,
        run_meta=run_meta,
        class_weights=[float(x) for x in class_weights.tolist()],
    )

    os.makedirs(os.path.dirname(report_csv), exist_ok=True)
    fields = [
        "timestamp",
        "version",
        "run_dir",
        "model_out",
        "model_arch",
        "base_width",
        "blocks",
        "use_se",
        "dropout_rate",
        "drop_path_rate",
        "warmup_epochs",
        "amp_enabled",
        "best_val_loss_plainCE",
        "test_loss_plainCE",
        "test_acc",
        "label_smoothing_train",
        "ema_decay",
        "lr",
        "weight_decay",
        "high_repeat_k",
        "loss_class_weights",
        "train_size_base",
        "train_size_effective",
        "val_size",
        "test_size",
        "hazard_min_area_frac",
        "hazard_center_x_low",
        "hazard_center_x_high",
        "hazard_categories",
        "class_distribution_beam",
        "curves_path",
        "raw_loss_path",
        "lr_path",
        "grad_path",
        "acc_path",
        "perclass_acc_path",
        "conf_path",
        "ent_path",
        "loss_gap_path",
        "cm_path",
    ]

    row = {
        "timestamp": pd.Timestamp.utcnow().isoformat(),
        "version": VERSION,
        "run_dir": run_dir,
        "model_out": model_out,
        "model_arch": "LightingResidualCNN_GN_SE_DropPath_EMA",
        "base_width": BASE_WIDTH,
        "blocks": json.dumps(list(BLOCKS)),
        "use_se": USE_SE,
        "dropout_rate": DROPOUT_RATE,
        "drop_path_rate": DROP_PATH_RATE,
        "warmup_epochs": WARMUP_EPOCHS,
        "amp_enabled": AMP_ENABLED,
        "best_val_loss_plainCE": best_val,
        "test_loss_plainCE": test_loss,
        "test_acc": test_acc,
        "label_smoothing_train": LABEL_SMOOTHING_TRAIN,
        "ema_decay": EMA_DECAY,
        "lr": LR,
        "weight_decay": WEIGHT_DECAY,
        "high_repeat_k": HIGH_REPEAT_K,
        "loss_class_weights": json.dumps([float(x) for x in class_weights.tolist()]),
        "train_size_base": len(train_base_ds),
        "train_size_effective": len(train_ds),
        "val_size": len(val_ds),
        "test_size": len(test_ds),
        "hazard_min_area_frac": HAZARD_MIN_AREA_FRAC,
        "hazard_center_x_low": HAZARD_CENTER_X_RANGE[0],
        "hazard_center_x_high": HAZARD_CENTER_X_RANGE[1],
        "hazard_categories": json.dumps(sorted(list(HAZARD_CATEGORIES))),
        "class_distribution_beam": json.dumps(
            train_df["beam_label"].value_counts().to_dict(), sort_keys=True
        ),
        "curves_path": curves_path,
        "raw_loss_path": raw_loss_path,
        "lr_path": lr_path,
        "grad_path": grad_path,
        "acc_path": acc_path,
        "perclass_acc_path": perclass_acc_path,
        "conf_path": conf_path,
        "ent_path": ent_path,
        "loss_gap_path": loss_gap_path,
        "cm_path": cm_path,
    }

    write_header = not os.path.exists(report_csv)
    with open(report_csv, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(f"[REPORT] {report_csv}")
    print(f"[ARTIFACTS] {run_dir}")
    print("Done.")


if __name__ == "__main__":
    main()
