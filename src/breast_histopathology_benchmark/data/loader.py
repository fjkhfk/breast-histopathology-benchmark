import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


DEFAULT_BREAKHIS_PATTERN = (
    r"^SOB_(?P<cls>[BM])_(?P<subtype>[^-]+)-(?P<year>[^-]+)-(?P<patient_id>[^-]+)-(?P<mag>[^-]+)-(?P<patch>\d+)"
)
SUPPORTED_EXTENSIONS = {".png"}


def compile_filename_pattern(pattern: str | None = None) -> re.Pattern:
    selected_pattern = pattern or DEFAULT_BREAKHIS_PATTERN
    return re.compile(selected_pattern, re.IGNORECASE)


def parse_breakhis_metadata(
    image_path: Path,
    raw_dir: Path,
    filename_pattern: re.Pattern | None = None,
) -> dict:
    compiled_pattern = filename_pattern or compile_filename_pattern()
    stem = image_path.stem
    rel_parts = [part.lower() for part in image_path.relative_to(raw_dir).parts]

    label = None
    label_id = None
    subtype = "unknown"
    patient_id = "unknown"

    match = compiled_pattern.match(stem)
    if match:
        cls_code = match.group("cls").upper()
        if cls_code == "B":
            label = "benign"
            label_id = 0
        elif cls_code == "M":
            label = "malignant"
            label_id = 1
        subtype = match.group("subtype")
        patient_id = match.group("patient_id")
    else:
        if any("benign" in part for part in rel_parts):
            label = "benign"
            label_id = 0
        elif any("malignant" in part for part in rel_parts):
            label = "malignant"
            label_id = 1

    return {
        "path": str(image_path),
        "filename": image_path.name,
        "patient_id": patient_id,
        "subtype": subtype,
        "label": label,
        "label_id": label_id,
    }


def load_dataset_index(
    raw_dir: Path,
    filename_pattern: str | None = None,
    extensions: set[str] | None = None,
) -> pd.DataFrame:
    raw_path = Path(raw_dir)
    if not raw_path.exists():
        raise FileNotFoundError(f"Raw data directory not found: {raw_path}")

    valid_exts = {ext.lower() for ext in (extensions or SUPPORTED_EXTENSIONS)}
    compiled_pattern = compile_filename_pattern(filename_pattern)

    image_files = sorted(
        path
        for path in raw_path.rglob("*")
        if path.is_file() and path.suffix.lower() in valid_exts
    )
    if not image_files:
        raise FileNotFoundError(f"No matching image files found under: {raw_path}")

    records = [
        parse_breakhis_metadata(path, raw_path, compiled_pattern)
        for path in image_files
    ]
    df = pd.DataFrame(records)
    df = df.dropna(subset=["label", "label_id"]).reset_index(drop=True)
    df["label_id"] = df["label_id"].astype(int)
    return df


def load_rgb_image(image_path: str | Path, image_size: int | None = 224) -> np.ndarray:
    path = Path(image_path)
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None or bgr.ndim != 3 or bgr.shape[2] != 3:
        raise ValueError(f"Failed to load valid 3-channel RGB image: {path}")

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if image_size is not None:
        if image_size <= 0:
            raise ValueError(f"image_size must be a positive integer, got: {image_size}")
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return rgb