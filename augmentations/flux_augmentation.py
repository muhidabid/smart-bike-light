import os
import random
from pathlib import Path
from typing import List

import numpy as np
from PIL import Image, ImageEnhance
import torch

from diffusers import AutoPipelineForImage2Image, Flux2Pipeline, FluxImg2ImgPipeline


class FluxPipelineLoadError(Exception):
    """Raised when a Flux pipeline cannot be loaded."""


# Cluster path for the base dataset; update via env or edit for your environment.
BASE_DIR = os.environ.get("FLUX_AUG_BASE_DIR", "/home/vault/v123be/v123be23/data")
# Cluster output path for augmented images; update via env or edit for your environment.
NEW_AUGMENTED_IMAGES_BASE_DIR = os.environ.get(
    "FLUX_AUG_OUT_DIR", "/home/vault/v123be/v123be23/augmented_images_flux"
)

DAY_DIR = os.path.join(BASE_DIR, "day")
AUG_SUBDIR_NAME = "augmented"


# Hugging Face model id for FLUX image-to-image; requires access token.
FLUX_MODEL_ID = os.environ.get(
    "FLUX_MODEL_ID",
    "black-forest-labs/FLUX.1-dev",
)
HF_TOKEN = os.environ.get("HUGGINGFACE_HUB_TOKEN") or os.environ.get("HF_TOKEN")


# Optional device map/offload settings for large models.
DEVICE_MAP = os.environ.get("FLUX_DEVICE_MAP", "none")
OFFLOAD_DIR = os.environ.get("FLUX_OFFLOAD_DIR", "/tmp/flux_offload")

OUT_SIZE = 1024
NUM_INFERENCE_STEPS = 30


TWILIGHT_STRENGTH_RANGE = (0.18, 0.32)
NIGHT_STRENGTH_RANGE = (0.25, 0.40)


TWILIGHT_GUIDANCE_RANGE = (2.5, 4.2)
NIGHT_GUIDANCE_RANGE = (3.0, 4.8)

ENABLE_PHOTOMETRIC_PRE = True


ENABLE_DAY_JITTER = True


# Recursively collect image files under a base directory.
def get_image_files_recursive(
    base_dir: str, exclude_augmented: bool = True
) -> List[Path]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
    base_path = Path(base_dir)
    files: List[Path] = []
    for p in base_path.rglob("*"):
        if not p.is_file():
            continue
        if exclude_augmented and AUG_SUBDIR_NAME in p.parts:
            continue
        if p.suffix.lower() in exts:
            files.append(p)
    return files


# Validate an image by attempting to open/verify it.
def is_image_corrupt(path: Path) -> bool:
    try:
        with Image.open(path) as img:
            img.verify()
        return False
    except Exception:
        return True


# Create parent directory for a file path.
def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)


# Ensure offload directory exists when using balanced device map.
def ensure_offload_dir():
    if DEVICE_MAP and DEVICE_MAP.lower() == "balanced":
        Path(OFFLOAD_DIR).mkdir(parents=True, exist_ok=True)


# Load the correct FLUX img2img pipeline (Flux1 vs Flux2).
def load_flux_pipeline(model_id: str, device: str, dtype: torch.dtype):
    """
    Flux 1.x uses FluxImg2ImgPipeline, Flux 2.x uses Flux2Pipeline (img2img).
    We load the correct class and raise a custom error if it fails.
    """
    dm_raw = (DEVICE_MAP or "").lower()
    if dm_raw == "auto":
        print("[INFO] FLUX_DEVICE_MAP=auto not supported for Flux2; using cuda.")
        dm_raw = "cuda"
    if dm_raw not in ("balanced", "cuda", "none", "", "cpu"):
        print(f"[WARN] Unknown FLUX_DEVICE_MAP='{DEVICE_MAP}', defaulting to none.")
        dm_raw = "none"

    target_device = "cpu" if dm_raw == "cpu" else device
    use_device_map = None if dm_raw in ("none", "", "cpu") else dm_raw
    use_offload = OFFLOAD_DIR if dm_raw == "balanced" else None
    is_flux2 = "flux.2" in model_id.lower()

    if is_flux2:
        try:
            ensure_offload_dir()
            pipe = Flux2Pipeline.from_pretrained(
                model_id,
                torch_dtype=dtype,
                token=HF_TOKEN,
                device_map=use_device_map,
                offload_folder=use_offload,
            )
            return pipe if use_device_map else pipe.to(target_device)
        except torch.cuda.OutOfMemoryError as e:
            if dm_raw == "cuda" and DEVICE_MAP.lower() == "cuda":
                print(
                    "[WARN] CUDA OOM while loading Flux2; retrying with device_map=balanced + offload."
                )
                os.environ["FLUX_DEVICE_MAP"] = "balanced"
                return load_flux_pipeline(model_id, device, dtype)
            raise FluxPipelineLoadError(
                f"Failed to load Flux 2 pipeline '{model_id}' due to CUDA OOM. "
                "Try FLUX_DEVICE_MAP=balanced and ensure OFFLOAD_DIR is on fast storage."
            ) from e
        except Exception as e:
            raise FluxPipelineLoadError(
                f"Failed to load Flux 2 pipeline '{model_id}'. "
                "Ensure you have HF access and are logged in (e.g., `huggingface-cli login` "
                "or set HUGGINGFACE_HUB_TOKEN/HF_TOKEN)."
            ) from e

    try:
        ensure_offload_dir()
        pipe = FluxImg2ImgPipeline.from_pretrained(
            model_id,
            torch_dtype=dtype,
            token=HF_TOKEN,
            device_map=use_device_map,
            offload_folder=use_offload,
        )
        return pipe if use_device_map else pipe.to(target_device)
    except Exception:
        try:
            pipe = AutoPipelineForImage2Image.from_pretrained(
                model_id,
                torch_dtype=dtype,
                token=HF_TOKEN,
                device_map=use_device_map,
                offload_folder=use_offload,
            )
            return pipe if use_device_map else pipe.to(target_device)
        except Exception as e2:
            raise FluxPipelineLoadError(
                f"Failed to load Flux 1.x pipeline '{model_id}'. "
                "Verify the model id and your HF access (login or set HUGGINGFACE_HUB_TOKEN/HF_TOKEN)."
            ) from e2


# Resize while preserving aspect ratio, then center-crop to size.
def resize_center_crop(img: Image.Image, size: int) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = int(round(w * scale)), int(round(h * scale))
    img = img.resize((new_w, new_h), Image.BICUBIC)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


# Apply a radial vignette to an image array.
def add_vignette(x: np.ndarray, strength: float) -> np.ndarray:
    h, w, _ = x.shape
    yy, xx = np.mgrid[0:h, 0:w]
    cy, cx = h / 2.0, w / 2.0
    r = np.sqrt(((yy - cy) / cy) ** 2 + ((xx - cx) / cx) ** 2)
    v = 1.0 - strength * np.clip(r, 0, 1)
    return np.clip(x * v[..., None], 0, 1)


# Cool the white balance by boosting blue and reducing red.
def cool_wb(x: np.ndarray, blue_boost: float, red_cut: float) -> np.ndarray:
    out = x.copy()
    out[..., 2] = np.clip(out[..., 2] * (1.0 + blue_boost), 0, 1)
    out[..., 0] = np.clip(out[..., 0] * (1.0 - red_cut), 0, 1)
    return out


# Add Gaussian noise to an image array.
def add_noise(x: np.ndarray, sigma: float) -> np.ndarray:
    if sigma <= 0:
        return x
    n = np.random.normal(0, sigma, size=x.shape).astype(np.float32)
    return np.clip(x + n, 0, 1)


# Pre-darken and cool a daytime image before FLUX twilight generation.
def photometric_pre_twilight(img: Image.Image) -> Image.Image:

    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.58, 0.75))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(1.05, 1.18))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.85, 0.98))

    x = np.asarray(img).astype(np.float32) / 255.0
    x = cool_wb(
        x, blue_boost=random.uniform(0.08, 0.18), red_cut=random.uniform(0.04, 0.10)
    )
    x = add_vignette(x, strength=random.uniform(0.06, 0.14))
    x = add_noise(x, sigma=random.uniform(0.003, 0.009))
    return Image.fromarray((x * 255).astype(np.uint8))


# Pre-darken and cool a daytime image before FLUX night generation.
def photometric_pre_night(img: Image.Image) -> Image.Image:

    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.38, 0.55))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(1.10, 1.30))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.75, 0.95))

    x = np.asarray(img).astype(np.float32) / 255.0
    x = cool_wb(
        x, blue_boost=random.uniform(0.12, 0.26), red_cut=random.uniform(0.06, 0.14)
    )
    x = add_vignette(x, strength=random.uniform(0.10, 0.22))
    x = add_noise(x, sigma=random.uniform(0.005, 0.012))
    return Image.fromarray((x * 255).astype(np.uint8))


# Mild jitter for day images to add variation.
def photometric_day_jitter(img: Image.Image) -> Image.Image:

    img = ImageEnhance.Brightness(img).enhance(random.uniform(0.92, 1.08))
    img = ImageEnhance.Contrast(img).enhance(random.uniform(0.92, 1.08))
    img = ImageEnhance.Color(img).enhance(random.uniform(0.92, 1.08))
    return img


class FluxTimeOfDayAugmentor:
    def __init__(self, model_id: str):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"[INFO] Loading FLUX img2img: {model_id} on {self.device}")

        dtype = torch.float16 if self.device == "cuda" else torch.float32
        self.pipe = load_flux_pipeline(model_id, self.device, dtype)

        self.twilight_prompts = [
            "same exact scene, late dusk, blue hour, low ambient light, darker sky gradient, realistic exposure, preserve geometry, photo",
            "same exact scene, twilight approaching night, cool ambient lighting, low visibility, realistic camera exposure, preserve layout, photo",
        ]
        self.night_prompts = [
            "same exact scene, night time, very low ambient light, dark sky, realistic camera exposure, preserve geometry, photo",
            "same exact scene, night, dark environment, low visibility, realistic sensor noise, preserve layout, photo",
        ]

        self.negative_prompt = (
            "new objects, added cars, new cars, added headlights, new headlights, pedestrians, people, humans, animals, "
            "text, logos, signs, billboards, license plates, "
            "changed road layout, changed geometry, warped lanes, artifacts, deformed, blurry, cartoon, cgi, 3d render"
        )

    # Run a single FLUX img2img pass with prompt/guidance settings.
    def _run(
        self, img: Image.Image, prompt: str, strength: float, guidance_scale: float
    ) -> Image.Image:
        seed = random.randint(0, 2**31 - 1)
        generator = torch.Generator(self.device).manual_seed(seed)

        if isinstance(self.pipe, Flux2Pipeline):

            result = self.pipe(
                prompt=prompt,
                image=img,
                guidance_scale=guidance_scale,
                num_inference_steps=NUM_INFERENCE_STEPS,
                height=OUT_SIZE,
                width=OUT_SIZE,
                generator=generator,
            )
        else:
            result = self.pipe(
                prompt=prompt,
                negative_prompt=self.negative_prompt,
                image=img,
                strength=strength,
                guidance_scale=guidance_scale,
                num_inference_steps=NUM_INFERENCE_STEPS,
                generator=generator,
            )
        return result.images[0]

    # Convert a daytime image to twilight via FLUX.
    def to_twilight(self, img: Image.Image) -> Image.Image:
        if ENABLE_PHOTOMETRIC_PRE:
            img = photometric_pre_twilight(img)
        prompt = random.choice(self.twilight_prompts)
        strength = random.uniform(*TWILIGHT_STRENGTH_RANGE)
        guidance = random.uniform(*TWILIGHT_GUIDANCE_RANGE)
        return self._run(img, prompt, strength, guidance)

    # Convert a daytime image to night via FLUX.
    def to_night(self, img: Image.Image) -> Image.Image:
        if ENABLE_PHOTOMETRIC_PRE:
            img = photometric_pre_night(img)
        prompt = random.choice(self.night_prompts)
        strength = random.uniform(*NIGHT_STRENGTH_RANGE)
        guidance = random.uniform(*NIGHT_GUIDANCE_RANGE)
        return self._run(img, prompt, strength, guidance)


# Compute output path while preserving directory structure.
def output_path_for(src_path: Path, day_root: Path, out_root: Path, cls: str) -> Path:
    """
    Preserve relative structure under out_root/<cls>/...
    Example:
      src:  day_root/sub/a.jpg
      out:  out_root/cls/sub/a.jpg
    """
    rel = src_path.relative_to(day_root)
    out = out_root / cls / rel

    return out.with_suffix(".jpg")


# Main driver: create day/twilight/night triples from the day dataset.
def generate_from_day_dataset():
    day_root = Path(DAY_DIR)
    out_root = Path(NEW_AUGMENTED_IMAGES_BASE_DIR)
    out_root.mkdir(parents=True, exist_ok=True)

    day_files = get_image_files_recursive(DAY_DIR, exclude_augmented=True)
    print(
        f"[INFO] Found {len(day_files)} day images (excluding '{AUG_SUBDIR_NAME}' folders)."
    )

    augmentor = FluxTimeOfDayAugmentor(FLUX_MODEL_ID)

    num_ok = 0
    num_skip = 0

    for idx, src_path in enumerate(day_files, start=1):
        if is_image_corrupt(src_path):
            print(f"[WARN] Corrupt image skipped: {src_path}")
            num_skip += 1
            continue

        try:
            with Image.open(src_path) as img:
                img = img.convert("RGB")
        except Exception as e:
            print(f"[WARN] Could not open {src_path}: {e}")
            num_skip += 1
            continue

        base = resize_center_crop(img, OUT_SIZE)

        day_img = base
        if ENABLE_DAY_JITTER:
            day_img = photometric_day_jitter(day_img)

        day_out = output_path_for(src_path, day_root, out_root, "day")
        ensure_parent_dir(day_out)
        day_img.save(day_out, quality=95)

        try:
            tw_img = augmentor.to_twilight(base)
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError(
                "CUDA OOM. Reduce OUT_SIZE (e.g. 768) or NUM_INFERENCE_STEPS."
            )
        except Exception as e:
            print(f"[WARN] Twilight generation failed for {src_path}: {e}")
            num_skip += 1
            continue

        tw_out = output_path_for(src_path, day_root, out_root, "twilight")
        ensure_parent_dir(tw_out)
        tw_img.save(tw_out, quality=95)

        try:
            ng_img = augmentor.to_night(base)
        except torch.cuda.OutOfMemoryError:
            raise RuntimeError(
                "CUDA OOM. Reduce OUT_SIZE (e.g. 768) or NUM_INFERENCE_STEPS."
            )
        except Exception as e:
            print(f"[WARN] Night generation failed for {src_path}: {e}")
            num_skip += 1
            continue

        ng_out = output_path_for(src_path, day_root, out_root, "night")
        ensure_parent_dir(ng_out)
        ng_img.save(ng_out, quality=95)

        num_ok += 1
        if idx % 25 == 0:
            print(
                f"[INFO] Processed {idx}/{len(day_files)} | ok={num_ok} skip={num_skip}"
            )

    print(f"[DONE] Generated triples for {num_ok} images. Skipped={num_skip}")
    print(f"[DONE] Output root: {out_root}")


if __name__ == "__main__":
    generate_from_day_dataset()
