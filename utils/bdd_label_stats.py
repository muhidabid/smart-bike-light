import os
import json
import time
from collections import Counter
from typing import Dict, Any, List, Tuple, Optional

import pandas as pd

# Cluster path to BDD label JSONs; update manually for your training environment.
LABELS_ROOT_DIR = "/home/hpc/v123be/v123be23/bddlabels/100k"
OUTPUT_DIR = (
    "/home/hpc/v123be/v123be23/perception-for-smart-bike-lights/bddlabel_stats_output"
)
# Cluster output path for reports; update manually for your training environment.
PER_IMAGE_CSV_NAME = "bdd_labels_per_image.csv"
AGG_CSV_NAME = "bdd_labels_aggregation.csv"


LABEL_EXTENSIONS = (".json",)


INCLUDE_IMAGE_ATTRIBUTES = True
INCLUDE_OBJECT_ATTR_COUNTS = False
OBJECT_ATTR_BY_CATEGORY = True
SANITIZE_COLUMN_NAMES = False
INCLUDE_LABEL_NAME = True


PROGRESS_EVERY_FILES = 200
PROGRESS_EVERY_SECONDS = 5.0


# Ensure output directories exist before writing files.
def ensure_dir(path: str) -> None:
    if path:
        os.makedirs(path, exist_ok=True)


# Infer train/val/test split label from the file path.
def infer_split_from_path(path: str) -> str:
    """
    Infer train/val/test from any component of the path.
    Returns 'train', 'val', 'test', or 'unknown'.
    """
    parts = [p.lower() for p in path.replace("\\", "/").split("/")]
    for key in ("train", "val", "test"):
        if key in parts:
            return key

    if "valid" in parts or "validation" in parts:
        return "val"
    return "unknown"


# Load JSON safely and skip corrupted/invalid label files.
def safe_read_json(path: str) -> Optional[Dict[str, Any]]:
    try:
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)
    except Exception as e:
        print(f"[WARN] Failed to parse JSON: {path} ({e})")
        return None


# Normalize keys for consistent attribute/object naming.
def normalize_key(raw: Any) -> str:
    if raw is None:
        return ""
    if isinstance(raw, str):
        return raw.strip()
    return str(raw).strip()


# Normalize values into deterministic string tokens.
def normalize_value(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if value is None:
        return "null"
    if isinstance(value, (int, float)):
        return str(value)
    if isinstance(value, str):
        value = value.strip()
        return value if value else "empty"
    try:
        return json.dumps(value, sort_keys=True)
    except (TypeError, ValueError):
        return str(value)


# Format keys for column-safe naming (optional sanitization).
def format_key(token: str) -> str:
    if not token:
        return token
    if SANITIZE_COLUMN_NAMES:
        token = token.replace("/", "__").replace(" ", "_").replace("\t", "_")
    return token


# Convert seconds into a compact human-readable time string.
def format_duration(seconds: Optional[float]) -> str:
    if seconds is None:
        return "unknown"
    seconds = max(0, int(seconds + 0.5))
    minutes, secs = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    if hours:
        return f"{hours}h{minutes:02d}m{secs:02d}s"
    return f"{minutes}m{secs:02d}s"


# Extract image-level attributes from a BDD label JSON.
def extract_attributes(label: Dict[str, Any]) -> Dict[str, Any]:
    """
    BDD typically has image-level attributes at top-level: label['attributes'].
    Keep all keys as-is (optionally sanitized).
    """
    if not INCLUDE_IMAGE_ATTRIBUTES:
        return {}
    attrs = label.get("attributes", {})
    if not isinstance(attrs, dict):
        return {}

    cleaned: Dict[str, Any] = {}
    for raw_key, value in attrs.items():
        key = normalize_key(raw_key)
        if not key:
            continue
        cleaned[format_key(key)] = value
    return cleaned


# Count object categories across all frames in a label JSON.
def count_objects(label: Dict[str, Any]) -> Counter:
    """
    Count object categories across all frames[*].objects[*].category.
    """
    c = Counter()
    frames = label.get("frames", [])
    if not isinstance(frames, list):
        return c

    for fr in frames:
        objs = fr.get("objects", [])
        if not isinstance(objs, list):
            continue
        for obj in objs:
            cat_raw = normalize_key(obj.get("category", None))
            if not cat_raw:
                cat_raw = "unknown"
            c[format_key(cat_raw)] += 1
    return c


# Count object attribute/value occurrences across all frames in a label JSON.
def count_object_attributes(label: Dict[str, Any]) -> Counter:
    """
    Count object attribute/value occurrences across all frames.
    Columns look like:
      objattr_<category>__<attr>__<value>
    or, if OBJECT_ATTR_BY_CATEGORY=False:
      objattr_<attr>__<value>
    """
    c = Counter()
    frames = label.get("frames", [])
    if not isinstance(frames, list):
        return c

    for fr in frames:
        objs = fr.get("objects", [])
        if not isinstance(objs, list):
            continue
        for obj in objs:
            attrs = obj.get("attributes", {})
            if not isinstance(attrs, dict) or not attrs:
                continue

            cat_raw = normalize_key(obj.get("category", None))
            if not cat_raw:
                cat_raw = "unknown"
            cat = format_key(cat_raw)

            for raw_key, raw_value in attrs.items():
                key = normalize_key(raw_key)
                if not key:
                    continue
                value = normalize_value(raw_value)
                if OBJECT_ATTR_BY_CATEGORY:
                    col = f"objattr_{cat}__{format_key(key)}__{format_key(value)}"
                else:
                    col = f"objattr_{format_key(key)}__{format_key(value)}"
                c[col] += 1

    return c


# Walk the label tree and collect all JSON files.
def find_label_files(root: str, extensions: Tuple[str, ...]) -> List[str]:
    paths = []
    for r, _, files in os.walk(root):
        for fn in files:
            if fn.lower().endswith(tuple(ext.lower() for ext in extensions)):
                paths.append(os.path.join(r, fn))
    return sorted(paths)


# Build per-image rows and collect unique attribute/object keys.
def build_rows(
    label_files: List[str],
) -> Tuple[List[Dict[str, Any]], List[str], List[str], List[str]]:
    """
    Returns:
      - rows: list of dicts containing metadata + attributes + object counts (sparse)
      - all_attr_keys: sorted unique attribute keys (if enabled)
      - all_obj_cats: sorted unique object categories
      - all_obj_attr_keys: sorted unique object attribute/value keys (if enabled)
    """
    rows: List[Dict[str, Any]] = []
    attr_keys_set = set()
    obj_cats_set = set()
    obj_attr_keys_set = set()

    total_files = len(label_files)
    start_time = time.perf_counter()
    last_report = start_time
    parsed = 0
    failed = 0

    for idx, fp in enumerate(label_files, start=1):
        label = safe_read_json(fp)
        if label is None:
            failed += 1
            continue
        parsed += 1

        split = infer_split_from_path(fp)
        filename = os.path.basename(fp)

        attrs = extract_attributes(label)
        obj_counts = count_objects(label)
        obj_attr_counts = Counter()
        if INCLUDE_OBJECT_ATTR_COUNTS:
            obj_attr_counts = count_object_attributes(label)

        if INCLUDE_IMAGE_ATTRIBUTES:
            attr_keys_set.update(attrs.keys())
        obj_cats_set.update(obj_counts.keys())
        if INCLUDE_OBJECT_ATTR_COUNTS:
            obj_attr_keys_set.update(obj_attr_counts.keys())

        row = {
            "fullpath": os.path.abspath(fp),
            "split": split,
            "filename": filename,
        }

        if INCLUDE_LABEL_NAME:
            label_name = normalize_key(label.get("name"))
            if label_name:
                row["label_name"] = label_name

        if INCLUDE_IMAGE_ATTRIBUTES:
            for k, v in attrs.items():
                row[f"attr_{k}"] = v

        for cat, n in obj_counts.items():
            row[f"obj_{cat}"] = int(n)

        if INCLUDE_OBJECT_ATTR_COUNTS:
            for key, n in obj_attr_counts.items():
                row[key] = int(n)

        rows.append(row)

        now = time.perf_counter()
        if (
            idx == total_files
            or idx % PROGRESS_EVERY_FILES == 0
            or (now - last_report) >= PROGRESS_EVERY_SECONDS
        ):
            elapsed = now - start_time
            rate = (idx / elapsed) if elapsed > 0 else 0.0
            eta = (total_files - idx) / rate if rate > 0 else None
            pct = (idx / total_files * 100.0) if total_files else 100.0
            print(
                f"[PROGRESS] {idx}/{total_files} ({pct:.1f}%) "
                f"parsed={parsed} failed={failed} rate={rate:.1f}/s "
                f"eta={format_duration(eta)}"
            )
            last_report = now

    total_elapsed = time.perf_counter() - start_time
    print(
        f"[INFO] Finished parsing: processed={total_files} parsed={parsed} "
        f"failed={failed} elapsed={format_duration(total_elapsed)}"
    )

    all_attr_keys = sorted(attr_keys_set)
    all_obj_cats = sorted(obj_cats_set)
    all_obj_attr_keys = sorted(obj_attr_keys_set)
    return rows, all_attr_keys, all_obj_cats, all_obj_attr_keys


# Expand sparse rows into a wide dataframe with consistent columns.
def to_wide_dataframe(
    rows: List[Dict[str, Any]],
    all_attr_keys: List[str],
    all_obj_cats: List[str],
    all_obj_attr_keys: List[str],
) -> pd.DataFrame:
    """
    Build a consistent wide dataframe with:
      fullpath, split, filename, (optional) label_name,
      attr_<key> for all keys (if enabled),
      obj_<cat> for all categories,
      objattr_* for all object attribute/value keys (if enabled)
    Missing -> NaN for attrs, 0 for obj counts.
    """
    base_cols = ["fullpath", "split", "filename"]
    if INCLUDE_LABEL_NAME:
        base_cols.append("label_name")
    attr_cols = [f"attr_{k}" for k in all_attr_keys] if INCLUDE_IMAGE_ATTRIBUTES else []
    obj_cols = [f"obj_{c}" for c in all_obj_cats]
    obj_attr_cols = all_obj_attr_keys[:] if INCLUDE_OBJECT_ATTR_COUNTS else []

    df = pd.DataFrame(rows)

    for col in base_cols + attr_cols + obj_cols + obj_attr_cols:
        if col not in df.columns:
            df[col] = pd.NA

    for col in obj_cols + obj_attr_cols:
        df[col] = df[col].fillna(0).astype(int)

    df = df[base_cols + attr_cols + obj_cols + obj_attr_cols]
    return df


# Write the per-image CSV report.
def write_per_image_csv(df: pd.DataFrame, out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    df.to_csv(out_path, index=False)
    print(f"[OK] Wrote per-image CSV: {out_path} ({len(df)} rows)")


# Aggregate per-image stats into split-level and overall summaries.
def build_aggregation(df: pd.DataFrame) -> pd.DataFrame:
    """
    Creates an aggregation table with overall + per-split rows:
      - total_images
      - images_with_any_attribute_present (if enabled)
      - pct_images_with_any_attribute_present (if enabled)
      - images_with_any_object_attribute_present (if enabled)
      - pct_images_with_any_object_attribute_present (if enabled)
      - per-attribute presence count (non-null, if enabled)
      - per-object total counts
      - per-object-attribute total counts (if enabled)
    """
    attr_cols = (
        [c for c in df.columns if c.startswith("attr_")]
        if INCLUDE_IMAGE_ATTRIBUTES
        else []
    )
    obj_cols = [c for c in df.columns if c.startswith("obj_")]
    obj_attr_cols = (
        [c for c in df.columns if c.startswith("objattr_")]
        if INCLUDE_OBJECT_ATTR_COUNTS
        else []
    )

    def agg_for(sub: pd.DataFrame, group_name: str) -> Dict[str, Any]:
        total = len(sub)

        if attr_cols:
            any_attr = sub[attr_cols].notna().any(axis=1).sum()
        else:
            any_attr = 0

        if obj_attr_cols:
            any_obj_attr = (sub[obj_attr_cols].sum(axis=1) > 0).sum()
        else:
            any_obj_attr = 0

        row = {
            "group": group_name,
            "total_images": int(total),
        }

        if INCLUDE_IMAGE_ATTRIBUTES:
            row["images_with_any_attribute_present"] = int(any_attr)
            row["pct_images_with_any_attribute_present"] = (
                float(any_attr / total) if total else 0.0
            )
        if INCLUDE_OBJECT_ATTR_COUNTS:
            row["images_with_any_object_attribute_present"] = int(any_obj_attr)
            row["pct_images_with_any_object_attribute_present"] = (
                float(any_obj_attr / total) if total else 0.0
            )

        if INCLUDE_IMAGE_ATTRIBUTES:
            for c in attr_cols:
                row[f"presence_{c}"] = int(sub[c].notna().sum())

        for c in obj_cols:
            row[f"total_{c}"] = int(sub[c].sum())

        if INCLUDE_OBJECT_ATTR_COUNTS:
            for c in obj_attr_cols:
                row[f"total_{c}"] = int(sub[c].sum())

        return row

    rows = [agg_for(df, "ALL")]

    for split in sorted(df["split"].unique()):
        sub = df[df["split"] == split]
        rows.append(agg_for(sub, f"SPLIT_{split}"))

    return pd.DataFrame(rows)


# Write the aggregated summary CSV report.
def write_agg_csv(df_agg: pd.DataFrame, out_path: str) -> None:
    ensure_dir(os.path.dirname(out_path))
    df_agg.to_csv(out_path, index=False)
    print(f"[OK] Wrote aggregation CSV: {out_path} ({len(df_agg)} rows)")


# Entry point: scan labels and emit per-image + aggregate CSV reports.
def main() -> None:
    ensure_dir(OUTPUT_DIR)

    label_files = find_label_files(LABELS_ROOT_DIR, LABEL_EXTENSIONS)
    if not label_files:
        raise RuntimeError(f"No label files found under: {LABELS_ROOT_DIR}")

    print(f"[INFO] Found {len(label_files)} label files under {LABELS_ROOT_DIR}")

    rows, all_attr_keys, all_obj_cats, all_obj_attr_keys = build_rows(label_files)
    if not rows:
        raise RuntimeError("No valid JSON label files could be parsed.")

    if INCLUDE_IMAGE_ATTRIBUTES:
        print(f"[INFO] Unique attribute keys: {len(all_attr_keys)} -> {all_attr_keys}")
    print(
        f"[INFO] Unique object categories: {len(all_obj_cats)} (first 30 shown) -> {all_obj_cats[:30]}"
    )
    if INCLUDE_OBJECT_ATTR_COUNTS:
        print(
            f"[INFO] Unique object attribute keys: {len(all_obj_attr_keys)} "
            f"(first 30 shown) -> {all_obj_attr_keys[:30]}"
        )

    df = to_wide_dataframe(rows, all_attr_keys, all_obj_cats, all_obj_attr_keys)

    per_image_out = os.path.join(OUTPUT_DIR, PER_IMAGE_CSV_NAME)
    write_per_image_csv(df, per_image_out)

    df_agg = build_aggregation(df)
    agg_out = os.path.join(OUTPUT_DIR, AGG_CSV_NAME)
    write_agg_csv(df_agg, agg_out)

    print("[DONE]")


if __name__ == "__main__":
    main()
