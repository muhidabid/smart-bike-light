import os
import random
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image

# Cluster path to dataset root; update manually for your environment.
BASE_DIR = "/home/vault/v123be/v123be23/data"

DAY_DIR = os.path.join(BASE_DIR, "day")
TWILIGHT_DIR = os.path.join(BASE_DIR, "twilight")
NIGHT_DIR = os.path.join(BASE_DIR, "night")

CLASS_DIRS = {
    "day": DAY_DIR,
    "twilight": TWILIGHT_DIR,
    "night": NIGHT_DIR,
}

AUG_SUBDIR_NAME = "augmented"


PROCESS_SIZE = (512, 512)


# Recursively collect image files under a base directory.
def get_image_files_recursive(
    base_dir: str, exclude_augmented: bool = False
) -> List[Path]:
    exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
    base_path = Path(base_dir)
    files = []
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


# Scan a class directory and filter out corrupt images.
def scan_class_dir(
    class_name: str, class_dir: str, exclude_augmented: bool = False
) -> Tuple[List[Path], int]:
    all_files = get_image_files_recursive(
        class_dir, exclude_augmented=exclude_augmented
    )
    valid_files = []
    for p in all_files:
        if not is_image_corrupt(p):
            valid_files.append(p)
        else:
            print(f"[WARN] Corrupt image skipped: {p}")
    print(
        f"[INFO] {class_name}: {len(valid_files)} valid images "
        f"(from {len(all_files)} total, exclude_augmented={exclude_augmented})"
    )
    return valid_files, len(valid_files)


# Pretty-print class counts.
def print_distribution(counts: Dict[str, int], header: str):
    print("\n" + "=" * 60)
    print(header)
    for k, v in counts.items():
        print(f"  {k:9s}: {v}")
    print("=" * 60 + "\n")


# Create output directory for augmented images in a class.
def make_output_dir_for_class(class_name: str) -> Path:
    base_dir = Path(CLASS_DIRS[class_name])
    out_dir = base_dir / AUG_SUBDIR_NAME
    out_dir.mkdir(parents=True, exist_ok=True)
    return out_dir


# Load an image with OpenCV and resize to PROCESS_SIZE.
def load_bgr(path: Path) -> np.ndarray:
    """
    Robust image load using cv2.imdecode, then optional resize.
    Returns BGR uint8.
    """
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise IOError(f"cv2.imdecode failed for {path}")
    if PROCESS_SIZE is not None:
        img = cv2.resize(img, PROCESS_SIZE, interpolation=cv2.INTER_AREA)
    return img


# Match source color statistics to a reference image (Reinhard transfer).
def reinhard_color_transfer(src_bgr: np.ndarray, ref_bgr: np.ndarray) -> np.ndarray:
    """
    Reinhard colour transfer in Lab space.
    src_bgr, ref_bgr: uint8 BGR images.
    Returns uint8 BGR with src structure and ref colour stats.
    """
    src = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    ref = cv2.cvtColor(ref_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    src_mean, src_std = cv2.meanStdDev(src)
    ref_mean, ref_std = cv2.meanStdDev(ref)

    src_mean = src_mean.reshape((1, 1, 3))
    src_std = src_std.reshape((1, 1, 3))
    ref_mean = ref_mean.reshape((1, 1, 3))
    ref_std = ref_std.reshape((1, 1, 3))

    src_std = np.where(src_std < 1e-6, 1.0, src_std)

    result = (src - src_mean) / src_std * ref_std + ref_mean
    result = np.clip(result, 0, 255).astype(np.uint8)
    result_bgr = cv2.cvtColor(result, cv2.COLOR_LAB2BGR)
    return result_bgr


# Apply random gamma correction.
def random_gamma(img_bgr: np.ndarray, gamma_range=(0.8, 1.4)) -> np.ndarray:
    gamma = random.uniform(*gamma_range)
    inv_gamma = 1.0 / gamma
    table = np.array([(i / 255.0) ** inv_gamma * 255 for i in range(256)]).astype(
        "uint8"
    )
    return cv2.LUT(img_bgr, table)


# Blend between original and color-transferred images.
def blend_with_source(
    src_bgr: np.ndarray, transferred_bgr: np.ndarray, min_alpha=0.7, max_alpha=0.95
) -> np.ndarray:
    """
    Blend between original and transferred images.
    alpha = weight on transferred (style), 1-alpha on original.
    """
    alpha = random.uniform(min_alpha, max_alpha)
    blended = cv2.addWeighted(transferred_bgr, alpha, src_bgr, 1 - alpha, 0)
    return blended


# Force global brightness into a target band in HSV space.
def force_luminance_band(
    bgr: np.ndarray,
    target_mean: float,
    min_mean: float,
    max_mean: float,
) -> np.ndarray:
    """
    Force global brightness (mean V in HSV, [0..1]) into [min_mean, max_mean],
    aiming at target_mean.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = hsv[:, :, 2] / 255.0

    mean_v = float(v.mean())
    if mean_v < min_mean or mean_v > max_mean:
        scale = target_mean / (mean_v + 1e-6)
        v *= scale
        v = np.clip(v, 0.0, 1.0)
        hsv[:, :, 2] = v * 255.0
        bgr = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    return bgr


# Augment a day image into a twilight-like appearance.
def day_to_twilight(src_bgr: np.ndarray, ref_twilight_bgr: np.ndarray) -> np.ndarray:
    """
    Twilight = fairly dark, close to night but slightly brighter.
    Used for LOW BEAM. Visually: you can still see road/objects clearly, but sky
    and scene are much darker than day.

    We enforce:
        mean V in ~[0.22, 0.32], target ~0.27
    Night will be darker than this.
    """

    transferred = reinhard_color_transfer(src_bgr, ref_twilight_bgr)

    transferred = blend_with_source(src_bgr, transferred, 0.75, 0.95)

    hsv = cv2.cvtColor(transferred, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = hsv[:, :, 2] / 255.0

    dark_factor = random.uniform(0.45, 0.65)
    v = v * dark_factor
    v = np.clip(v, 0.0, 1.0)

    v_uint8 = (v * 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    v_uint8 = clahe.apply(v_uint8)
    v = v_uint8.astype(np.float32) / 255.0

    hsv[:, :, 2] = v * 255.0
    transferred = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    warm = transferred.copy().astype(np.float32)
    warm[:, :, 2] *= random.uniform(1.02, 1.12)
    warm[:, :, 0] *= random.uniform(0.9, 0.98)
    warm = np.clip(warm, 0, 255).astype(np.uint8)
    transferred = blend_with_source(transferred, warm, 0.3, 0.6)

    transferred = force_luminance_band(
        transferred,
        target_mean=0.27,
        min_mean=0.22,
        max_mean=0.32,
    )

    return transferred


# Augment a day image into a night-like appearance.
def day_to_night(src_bgr: np.ndarray, ref_night_bgr: np.ndarray) -> np.ndarray:
    """
    Night = clearly darker than twilight, strong contrast, cooler overall.
    Used for HIGH BEAM.

    We enforce:
        mean V in ~[0.10, 0.18], target ~0.14
    """

    transferred = reinhard_color_transfer(src_bgr, ref_night_bgr)

    transferred = blend_with_source(src_bgr, transferred, 0.85, 0.98)

    hsv = cv2.cvtColor(transferred, cv2.COLOR_BGR2HSV).astype(np.float32)
    v = hsv[:, :, 2] / 255.0

    dark_factor = random.uniform(0.25, 0.4)
    v = v * dark_factor
    v = np.clip(v, 0.0, 1.0)

    v_uint8 = (v * 255.0).astype(np.uint8)
    clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
    v_uint8 = clahe.apply(v_uint8)
    v = v_uint8.astype(np.float32) / 255.0

    hsv[:, :, 2] = v * 255.0
    transferred = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)

    cool = transferred.copy().astype(np.float32)
    cool[:, :, 0] *= random.uniform(1.1, 1.3)
    cool[:, :, 2] *= random.uniform(0.7, 0.9)
    cool = np.clip(cool, 0, 255).astype(np.uint8)
    transferred = blend_with_source(transferred, cool, 0.4, 0.8)

    transferred = force_luminance_band(
        transferred,
        target_mean=0.14,
        min_mean=0.10,
        max_mean=0.18,
    )

    return transferred


# Generate a target class (twilight/night) from day images.
def augment_class_from_day(
    day_source_files: List[Path],
    ref_files: List[Path],
    needed: int,
    target_class: str,
):
    assert target_class in ("twilight", "night")
    out_dir = make_output_dir_for_class(target_class)
    print(f"[INFO] Generating {needed} {target_class} images into {out_dir}")

    if len(ref_files) == 0:
        raise RuntimeError(
            f"No reference images for {target_class}; cannot colour-transfer."
        )

    for i in range(needed):
        src_path = random.choice(day_source_files)
        ref_path = random.choice(ref_files)

        try:
            src_bgr = load_bgr(src_path)
            ref_bgr = load_bgr(ref_path)
        except Exception as e:
            print(f"[WARN] Failed to load src/ref ({src_path}, {ref_path}): {e}")
            continue

        if target_class == "twilight":
            aug_bgr = day_to_twilight(src_bgr, ref_bgr)
        else:
            aug_bgr = day_to_night(src_bgr, ref_bgr)

        base_name = src_path.stem
        out_name = f"{base_name}_aug_{target_class}_{i:05d}.jpg"
        out_path = out_dir / out_name

        try:
            success, buf = cv2.imencode(
                ".jpg", aug_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 95]
            )
            if not success:
                print(f"[WARN] cv2.imencode failed for {out_path}")
                continue
            buf.tofile(str(out_path))
        except Exception as e:
            print(f"[WARN] Failed to save {out_path}: {e}")


# CLI entry point: balance class counts via augmentation.
def main():

    valid_files_by_class: Dict[str, List[Path]] = {}
    counts: Dict[str, int] = {}

    for cls, cls_dir in CLASS_DIRS.items():
        files_all, count_all = scan_class_dir(cls, cls_dir, exclude_augmented=False)
        valid_files_by_class[cls] = files_all
        counts[cls] = count_all

    print_distribution(
        counts, "Initial class distribution (valid images, incl. augmented)"
    )

    day_source_files, day_source_count = scan_class_dir(
        "day", DAY_DIR, exclude_augmented=True
    )
    if day_source_count == 0:
        raise RuntimeError("No valid non-augmented 'day' images found; cannot augment.")

    twilight_ref_files, tw_ref_count = scan_class_dir(
        "twilight", TWILIGHT_DIR, exclude_augmented=True
    )
    night_ref_files, night_ref_count = scan_class_dir(
        "night", NIGHT_DIR, exclude_augmented=True
    )

    if tw_ref_count == 0:
        print(
            "[WARN] No twilight reference images found; twilight augmentation will be skipped."
        )
    if night_ref_count == 0:
        print(
            "[WARN] No night reference images found; night augmentation will be skipped."
        )

    target_count = max(counts.values())
    print(f"[INFO] Target count per class: {target_count}")

    if counts["twilight"] < target_count and tw_ref_count > 0:
        needed_tw = target_count - counts["twilight"]
        augment_class_from_day(
            day_source_files, twilight_ref_files, needed_tw, "twilight"
        )
        counts["twilight"] += needed_tw
    else:
        print(
            "[INFO] Twilight already at or above target (or no refs); skipping twilight augmentation."
        )

    if counts["night"] < target_count and night_ref_count > 0:
        needed_n = target_count - counts["night"]
        augment_class_from_day(day_source_files, night_ref_files, needed_n, "night")
        counts["night"] += needed_n
    else:
        print(
            "[INFO] Night already at or above target (or no refs); skipping night augmentation."
        )

    final_counts: Dict[str, int] = {}
    for cls, cls_dir in CLASS_DIRS.items():
        files_all, count_all = scan_class_dir(cls, cls_dir, exclude_augmented=False)
        final_counts[cls] = count_all

    print_distribution(final_counts, "Final class distribution (after augmentation)")


if __name__ == "__main__":
    main()
