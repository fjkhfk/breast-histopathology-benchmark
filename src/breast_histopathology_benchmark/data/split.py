import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, StratifiedGroupKFold


def validate_group_split(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "patient_id",
) -> None:
    train_groups = set(train_df[group_col])
    val_groups = set(val_df[group_col])
    test_groups = set(test_df[group_col])

    train_val_overlap = train_groups & val_groups
    train_test_overlap = train_groups & test_groups
    val_test_overlap = val_groups & test_groups

    if train_val_overlap or train_test_overlap or val_test_overlap:
        raise ValueError(
            "Group leakage detected across splits: "
            f"train-val={sorted(train_val_overlap)}, "
            f"train-test={sorted(train_test_overlap)}, "
            f"val-test={sorted(val_test_overlap)}"
        )


def split_dataset_by_group(
    df: pd.DataFrame,
    group_col: str = "patient_id",
    target_col: str = "label_id",
    test_size: float = 0.2,
    val_size: float = 0.15,
    seed: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if df.empty:
        raise ValueError("Input dataframe is empty; cannot perform split.")
    if group_col not in df.columns or target_col not in df.columns:
        raise KeyError(f"Required columns missing: '{group_col}' or '{target_col}'")

    groups = df[group_col]
    targets = df[target_col]
    n_splits = max(2, int(round(1.0 / test_size)))

    sgkf = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    train_val_idx, test_idx = next(sgkf.split(df, targets, groups))

    train_val_df = df.iloc[train_val_idx].reset_index(drop=True)
    test_df = df.iloc[test_idx].copy().reset_index(drop=True)
    test_df["split"] = "test"

    val_ratio_within_train_val = min(max(val_size / (1.0 - test_size), 0.05), 0.5)
    gss = GroupShuffleSplit(
        n_splits=1,
        test_size=val_ratio_within_train_val,
        random_state=seed,
    )
    train_idx, val_idx = next(
        gss.split(
            train_val_df,
            train_val_df[target_col],
            train_val_df[group_col],
        )
    )

    train_df = train_val_df.iloc[train_idx].copy().reset_index(drop=True)
    val_df = train_val_df.iloc[val_idx].copy().reset_index(drop=True)
    train_df["split"] = "train"
    val_df["split"] = "val"

    validate_group_split(train_df, val_df, test_df, group_col=group_col)
    return train_df, val_df, test_df


def summarize_splits(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    group_col: str = "patient_id",
    target_col: str = "label_id",
) -> pd.DataFrame:
    combined = pd.concat([train_df, val_df, test_df], ignore_index=True)
    summary = (
        combined.groupby("split", as_index=False)
        .agg(
            rows=("path", "count"),
            unique_patients=(group_col, "nunique"),
            positive_rate=(target_col, "mean"),
        )
        .sort_values("split")
        .reset_index(drop=True)
    )
    summary["positive_rate"] = np.round(summary["positive_rate"], 4)
    return summary