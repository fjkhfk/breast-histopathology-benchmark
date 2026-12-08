import argparse
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pandas as pd


IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
BREAKHIS_PATTERN = re.compile(
    r"^SOB_(?P<cls>[BM])_(?P<subtype>[^-]+)-(?P<year>[^-]+)-(?P<patient_id>[^-]+)-(?P<mag>[^-]+)-(?P<patch>\d+)",
    re.IGNORECASE,
)


def parse_record(path: Path, raw_root: Path) -> dict[str, object]:
    rel_parts = [part.lower() for part in path.relative_to(raw_root).parts]
    stem = path.stem

    split_name = "unknown"
    for part in rel_parts:
        if part in {"train", "training"}:
            split_name = "train"
            break
        if part in {"test", "testing", "val", "validation"}:
            split_name = part
            break

    label = "unknown"
    subtype = "unknown"
    patient_id = "unknown"
    mag = "unknown"

    match = BREAKHIS_PATTERN.match(stem)
    if match:
        cls_code = match.group("cls").upper()
        label = "benign" if cls_code == "B" else "malignant"
        subtype = match.group("subtype")
        patient_id = match.group("patient_id")
        mag = match.group("mag")
    else:
        if any("benign" in part for part in rel_parts):
            label = "benign"
        elif any("malignant" in part for part in rel_parts):
            label = "malignant"
        for part in rel_parts:
            if "400" in part:
                mag = "400"
                break

    img = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if img is None:
        return {
            "path": str(path),
            "filename": path.name,
            "split": split_name,
            "label": label,
            "subtype": subtype,
            "patient_id": patient_id,
            "mag": mag,
            "is_corrupt": 1,
            "width": np.nan,
            "height": np.nan,
            "channels": np.nan,
            "mean_r": np.nan,
            "mean_g": np.nan,
            "mean_b": np.nan,
            "std_r": np.nan,
            "std_g": np.nan,
            "std_b": np.nan,
        }

    if img.ndim == 2:
        channels = 1
        height, width = img.shape
        mean_b = mean_g = mean_r = float(img.mean())
        std_b = std_g = std_r = float(img.std())
    else:
        height, width, channels = img.shape[:3]
        rgb = cv2.cvtColor(img[:, :, :3], cv2.COLOR_BGR2RGB).astype(np.float32)
        mean_r, mean_g, mean_b = [float(rgb[:, :, c].mean()) for c in range(3)]
        std_r, std_g, std_b = [float(rgb[:, :, c].std()) for c in range(3)]

    return {
        "path": str(path),
        "filename": path.name,
        "split": split_name,
        "label": label,
        "subtype": subtype,
        "patient_id": patient_id,
        "mag": mag,
        "is_corrupt": 0,
        "width": int(width),
        "height": int(height),
        "channels": int(channels),
        "mean_r": mean_r,
        "mean_g": mean_g,
        "mean_b": mean_b,
        "std_r": std_r,
        "std_g": std_g,
        "std_b": std_b,
    }


def save_eda_outputs(df: pd.DataFrame, valid: pd.DataFrame, output_dir: Path) -> dict[str, object]:
    output_dir.mkdir(parents=True, exist_ok=True)

    train_patients = set(valid[valid["split"] == "train"]["patient_id"]) - {"unknown"}
    test_patients = set(valid[valid["split"] == "test"]["patient_id"]) - {"unknown"}
    overlap_patients = sorted(train_patients.intersection(test_patients))

    overview = {
        "total_files": int(len(df)),
        "valid_files": int(len(valid)),
        "corrupt_files": int((df["is_corrupt"] == 1).sum()),
        "unique_patients_all": int(valid["patient_id"].nunique()),
        "unknown_patient_count": int((valid["patient_id"] == "unknown").sum()),
        "train_unique_patients": int(len(train_patients)),
        "test_unique_patients": int(len(test_patients)),
        "train_test_overlap_patients_count": int(len(overlap_patients)),
        "overlap_patient_ids": overlap_patients,
        "label_counts": valid["label"].value_counts().to_dict(),
    }

    with (output_dir / "eda_overview.json").open("w", encoding="utf-8") as f:
        json.dump(overview, f, indent=2, ensure_ascii=False)

    split_label_df = pd.crosstab(valid["split"], valid["label"], margins=True).reset_index()
    split_label_df.to_csv(output_dir / "split_label_counts.csv", index=False)

    split_subtype_df = pd.crosstab(
        [valid["split"], valid["label"]], valid["subtype"], margins=True
    ).reset_index()
    split_subtype_df.to_csv(output_dir / "split_subtype_counts.csv", index=False)

    res_summary = (
        valid.groupby(["split", "width", "height", "channels"], as_index=False)
        .size()
        .rename(columns={"size": "count"})
    )
    res_summary.to_csv(output_dir / "resolution_summary.csv", index=False)

    rgb_summary = (
        valid.groupby("label")[["mean_r", "mean_g", "mean_b", "std_r", "std_g", "std_b"]]
        .agg(["mean", "std"])
        .round(2)
    )
    rgb_summary.columns = [f"{col}_{stat}" for col, stat in rgb_summary.columns]
    rgb_summary.reset_index().to_csv(output_dir / "rgb_summary_by_label.csv", index=False)

    valid.to_csv(output_dir / "eda_records.csv", index=False)
    return overview


def run_eda(raw_dir: Path, output_dir: Path) -> None:
    files = sorted(
        p for p in raw_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    if not files:
        raise FileNotFoundError(f"No images found under {raw_dir}")

    df = pd.DataFrame([parse_record(p, raw_dir) for p in files])
    valid = df[df["is_corrupt"] == 0].copy()
    overview = save_eda_outputs(df, valid, output_dir)

    print("SAVED_EDA_OUTPUTS_TO:", output_dir)
    for key, value in overview.items():
        print(f"{key}: {value}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    run_eda(args.raw_dir, args.output_dir)


if __name__ == "__main__":
    main()