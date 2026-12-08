import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def compute_classification_metrics(
    y_true: np.ndarray,
    y_prob: np.ndarray,
    threshold: float = 0.5,
    model_name: str | None = None,
    split_name: str | None = None,
) -> dict[str, object]:
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)

    if y_true_arr.ndim != 1 or y_prob_arr.ndim != 1 or len(y_true_arr) != len(y_prob_arr):
        raise ValueError("y_true and y_prob must be 1D arrays of equal length")
    if len(y_true_arr) == 0:
        raise ValueError("Cannot compute metrics on empty arrays")
    if not (0.0 < threshold < 1.0):
        raise ValueError("threshold must be strictly between 0.0 and 1.0")

    y_pred = (y_prob_arr >= threshold).astype(int)
    has_both_classes = len(np.unique(y_true_arr)) > 1

    roc_auc = float(roc_auc_score(y_true_arr, y_prob_arr)) if has_both_classes else float("nan")
    pr_auc = (
        float(average_precision_score(y_true_arr, y_prob_arr))
        if has_both_classes
        else float("nan")
    )

    tn, fp, fn, tp = confusion_matrix(y_true_arr, y_pred, labels=[0, 1]).ravel()

    metrics: dict[str, object] = {
        "n_samples": int(len(y_true_arr)),
        "threshold": float(threshold),
        "accuracy": round(float(accuracy_score(y_true_arr, y_pred)), 4),
        "precision": round(float(precision_score(y_true_arr, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true_arr, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true_arr, y_pred, zero_division=0)), 4),
        "roc_auc": round(roc_auc, 4) if np.isfinite(roc_auc) else None,
        "pr_auc": round(pr_auc, 4) if np.isfinite(pr_auc) else None,
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
    }

    if model_name is not None:
        metrics = {"model_name": model_name, **metrics}
    if split_name is not None:
        metrics = {"split": split_name, **metrics}

    return metrics


def build_comparison_table(records: list[dict[str, object]]) -> pd.DataFrame:
    if not records:
        raise ValueError("records list is empty; cannot build comparison table")
    df = pd.DataFrame(records)
    sort_cols = [col for col in ["roc_auc", "f1"] if col in df.columns]
    if sort_cols:
        df = df.sort_values(by=sort_cols, ascending=False, na_position="last").reset_index(
            drop=True
        )
    return df


def save_evaluation_outputs(
    metrics_list: list[dict[str, object]],
    output_dir: str | Path,
    filename_prefix: str = "evaluation",
) -> tuple[Path, Path]:
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    json_path = out_path / f"{filename_prefix}_metrics.json"
    csv_path = out_path / f"{filename_prefix}_comparison.csv"

    with json_path.open("w", encoding="utf-8") as f:
        json.dump(metrics_list, f, indent=2, ensure_ascii=False)

    comparison_df = build_comparison_table(metrics_list)
    comparison_df.to_csv(csv_path, index=False)

    return json_path, csv_path