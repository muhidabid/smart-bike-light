import os
import shutil
import cv2
import numpy as np

VALID_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".tiff")


# Extract simple brightness/color features for dawn/dusk detection.
def extract_features(image_path):
    img = cv2.imread(image_path)
    if img is None:
        return None

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY)

    brightness = float(gray.mean())
    p10, p50, p90 = np.percentile(gray, [10, 50, 90])

    bright_pixels = float((gray > 200).mean())
    dark_pixels = float((gray < 50).mean())

    h, w = gray.shape[:2]
    sky_region = gray[: max(1, h // 4), :]
    sky_brightness = float(sky_region.mean())

    blue_channel = float(img_rgb[:, :, 2].mean())
    red_channel = float(img_rgb[:, :, 0].mean())
    green_channel = float(img_rgb[:, :, 1].mean())

    warm_ratio = red_channel / (blue_channel + 1e-8)
    blue_dominance = blue_channel / (red_channel + green_channel + 1e-8)

    return {
        "brightness": brightness,
        "p10": float(p10),
        "p50": float(p50),
        "p90": float(p90),
        "bright_pixels": bright_pixels,
        "dark_pixels": dark_pixels,
        "sky_brightness": sky_brightness,
        "warm_ratio": warm_ratio,
        "blue_dominance": blue_dominance,
    }


# Heuristic filter to decide if an image looks like dawn/dusk.
def is_dawn_dusk(features):
    if features is None:
        return False

    b = features["brightness"]
    sky = features["sky_brightness"]
    dark = features["dark_pixels"]
    bright = features["bright_pixels"]
    p90 = features["p90"]
    warm = features["warm_ratio"]
    blue = features["blue_dominance"]

    if b < 40 or b > 140:
        return False
    if sky < 30 or sky > 150:
        return False
    if dark > 0.75 or dark < 0.15:
        return False
    if bright > 0.35:
        return False
    if p90 < 80 or p90 > 220:
        return False

    warmish = 0.9 <= warm <= 1.5
    blueish = blue > 0.25
    if not (warmish or blueish):
        return False

    return True


# Yield all image files under a directory tree.
def collect_images(root_dir):
    for dirpath, _, filenames in os.walk(root_dir):
        for fname in filenames:
            if fname.lower().endswith(VALID_EXTS):
                yield os.path.join(dirpath, fname)


# Move detected dawn/dusk images into a target folder.
def move_dawn_dusk_images(src_root, dst_root, dry_run=False):
    src_root = os.path.abspath(src_root)
    dst_root = os.path.abspath(dst_root)

    if not os.path.isdir(src_root):
        raise ValueError(f"Source directory does not exist: {src_root}")

    os.makedirs(dst_root, exist_ok=True)

    total = 0
    moved = 0

    for src_path in collect_images(src_root):
        total += 1
        feats = extract_features(src_path)
        if not is_dawn_dusk(feats):
            continue

        rel_path = os.path.relpath(src_path, src_root)
        dst_path = os.path.join(dst_root, rel_path)
        dst_dir = os.path.dirname(dst_path)
        os.makedirs(dst_dir, exist_ok=True)

        print(f"[TWILIGHT] {src_path} -> {dst_path}")
        if not dry_run:
            shutil.move(src_path, dst_path)
        moved += 1

    print(f"Processed {total} images, moved {moved} as dawn/dusk.")


# CLI entry point with hard-coded paths (update for your environment).
def main():
    move_dawn_dusk_images(
        "/home/atuin/v123be/v123be23/data",
        "/home/atuin/v123be/v123be23/data/twilight",
        dry_run=False,
    )


if __name__ == "__main__":
    main()
