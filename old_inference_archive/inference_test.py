import os
import json
import random
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as transforms
from PIL import Image, ImageDraw, ImageFont

Image.MAX_IMAGE_PIXELS = None
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


# Cluster path to BDD images; update manually for your environment.
IMAGE_BASE_DIR = "/home/vault/v123be/v123be23/100k"
# Cluster path to BDD labels; update manually for your environment.
LABEL_BASE_DIR = "/home/hpc/v123be/v123be23/bddlabels/100k"
# Model checkpoint path to evaluate.
MODEL_PATH = "models/lighting_cnn_multi.pth"
# Output folder for annotated samples.
INFERENCE_DIR = "inference results"
SAMPLES_PER_GROUP = 3
FONT_SIZE = 24

ENV_CLASS_NAMES = {0: "off", 1: "low", 2: "high"}
HAZARD_CLASS_NAMES = {0: "no_hazard", 1: "hazard"}


HAZARD_CATEGORIES = {"car", "truck", "rider", "person"}
HAZARD_MIN_AREA_FRAC = 0.004
HAZARD_CENTER_X_RANGE = (0.20, 0.80)


# Find an image with common extensions.
def _find_image_path(image_dir: str, img_name_no_ext: str) -> str | None:
    for ext in [".jpg", ".jpeg", ".png", ".JPG", ".JPEG", ".PNG"]:
        p = os.path.join(image_dir, img_name_no_ext + ext)
        if os.path.exists(p):
            return p
    return None


# Derive a hazard label from bounding boxes in a BDD label JSON.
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


# Convert BDD attributes into an environment label.
def _label_from_attributes(attrs: dict) -> int | None:
    time_of_day = (attrs.get("timeofday") or "").lower()
    scene_type = (attrs.get("scene") or "").lower()

    if time_of_day == "" or time_of_day == "undefined":
        return None

    if time_of_day == "daytime":
        return 1 if scene_type == "tunnel" else 0
    if time_of_day in ["dawn/dusk", "dawn", "dusk"]:
        return 1
    if time_of_day == "night":
        return 2
    return None


# Build a list of test samples with labels for evaluation.
def _gather_test_samples() -> List[dict]:
    label_dir = os.path.join(LABEL_BASE_DIR, "test")
    image_dir = os.path.join(IMAGE_BASE_DIR, "test")
    if not os.path.isdir(label_dir) or not os.path.isdir(image_dir):
        raise ValueError(f"Missing test dirs: {label_dir} or {image_dir}")

    samples = []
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
        env_label = _label_from_attributes(attrs)
        if env_label is None:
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

        samples.append(
            {
                "image_path": img_path,
                "timeofday": (attrs.get("timeofday") or "").lower(),
                "env_label": int(env_label),
                "hazard_label": int(hazard_label),
            }
        )

    if not samples:
        raise ValueError("No usable test samples found.")

    return samples


class LightingCNNMulti(nn.Module):
    """Shared CNN backbone with two heads."""

    def __init__(
        self, num_env_classes=3, num_hazard_classes=2, width=48, dropout_rate=0.0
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


# Load model checkpoint and restore the multi-head CNN.
def _load_model(model_path: str) -> LightingCNNMulti:
    ckpt = torch.load(model_path, map_location=device)
    if ckpt.get("arch") != "LightingCNNMulti":
        raise ValueError("Checkpoint architecture mismatch.")
    model = LightingCNNMulti(
        width=ckpt["width"],
        num_env_classes=ckpt["num_env_classes"],
        num_hazard_classes=ckpt["num_hazard_classes"],
        dropout_rate=0.0,
    ).to(device)
    model.load_state_dict(ckpt["model_state"])
    model.eval()
    return model


# Run a single forward pass and return class probabilities.
def _predict_single(model: LightingCNNMulti, image: Image.Image, transform):
    image_tensor = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        out_env, out_haz = model(image_tensor)
        env_probs = F.softmax(out_env, dim=1)[0].cpu().numpy()
        haz_probs = F.softmax(out_haz, dim=1)[0].cpu().numpy()
    return env_probs, haz_probs


# Format probability vector for display.
def _format_probs(names: dict, probs) -> str:
    parts = []
    for idx, name in names.items():
        parts.append(f"{name}={probs[idx]:.3f}")
    return ", ".join(parts)


# Decision logic for beam state from env/hazard predictions.
def _decide_beam(env_pred: int, hazard_pred: int) -> str:
    if env_pred == 0:
        return "off"
    if env_pred == 1:
        return "low"
    return "low" if hazard_pred == 1 else "high"


# Load a system font for annotation (fallback to default).
def _get_font(size: int) -> ImageFont.ImageFont:
    candidates = [
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ]
    for path in candidates:
        if os.path.exists(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


# Overlay prediction details on an image for manual inspection.
def _annotate_image(
    image: Image.Image, env_probs, haz_probs, truth_env: int, truth_haz: int
) -> Image.Image:
    draw = ImageDraw.Draw(image)
    font = _get_font(FONT_SIZE)

    env_pred = int(env_probs.argmax())
    haz_pred = int(haz_probs.argmax())
    env_conf = float(env_probs[env_pred])
    haz_conf = float(haz_probs[haz_pred])

    pred_beam = _decide_beam(env_pred, haz_pred)
    true_beam = _decide_beam(truth_env, truth_haz)

    lines = [
        f"Pred Env: {ENV_CLASS_NAMES[env_pred]} ({env_conf:.3f})",
        f"True Env: {ENV_CLASS_NAMES[truth_env]}",
        f"Env probs: {_format_probs(ENV_CLASS_NAMES, env_probs)}",
        f"Pred Hazard: {HAZARD_CLASS_NAMES[haz_pred]} ({haz_conf:.3f})",
        f"True Hazard: {HAZARD_CLASS_NAMES[truth_haz]}",
        f"Hazard probs: {_format_probs(HAZARD_CLASS_NAMES, haz_probs)}",
        f"Decision (pred): {pred_beam}",
        f"Decision (true): {true_beam}",
    ]

    text = "\n".join(lines)
    bbox = draw.multiline_textbbox((0, 0), text, font=font)
    pad = 8
    box = (bbox[0] - pad, bbox[1] - pad, bbox[2] + pad, bbox[3] + pad)
    draw.rectangle(box, fill=(0, 0, 0))
    draw.multiline_text((pad, pad), text, fill=(255, 255, 255), font=font)
    return image


# Sample a balanced set across day/dusk/night categories.
def _pick_group_samples(samples: List[dict]) -> List[dict]:
    by_group: Dict[str, List[dict]] = {
        "daytime": [],
        "dawn_dusk": [],
        "night_no_hazard": [],
        "night_hazard": [],
    }

    for s in samples:
        tod = s["timeofday"]
        if tod == "daytime":
            by_group["daytime"].append(s)
        elif tod in ["dawn/dusk", "dawn", "dusk"]:
            by_group["dawn_dusk"].append(s)
        elif tod == "night" and s["hazard_label"] == 0:
            by_group["night_no_hazard"].append(s)
        elif tod == "night" and s["hazard_label"] == 1:
            by_group["night_hazard"].append(s)

    picked = []
    for group_name, group_samples in by_group.items():
        if not group_samples:
            continue
        k = min(SAMPLES_PER_GROUP, len(group_samples))
        picked.extend(random.sample(group_samples, k=k))

    return picked


# CLI entry point: run inference and save annotated samples.
def main():
    random.seed(42)
    os.makedirs(INFERENCE_DIR, exist_ok=True)

    samples = _gather_test_samples()
    picked_samples = _pick_group_samples(samples)

    transform = transforms.Compose(
        [
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
        ]
    )

    model = _load_model(MODEL_PATH)

    saved = 0
    for sample in picked_samples:
        img_path = sample["image_path"]
        try:
            image = Image.open(img_path).convert("RGB")
        except Exception:
            continue

        env_probs, haz_probs = _predict_single(model, image, transform)
        annotated = _annotate_image(
            image,
            env_probs,
            haz_probs,
            truth_env=sample["env_label"],
            truth_haz=sample["hazard_label"],
        )

        out_name = os.path.basename(img_path)
        out_path = os.path.join(INFERENCE_DIR, out_name)
        annotated.save(out_path)
        saved += 1

    print(f"Saved {saved} annotated images to {INFERENCE_DIR}")


if __name__ == "__main__":
    main()
