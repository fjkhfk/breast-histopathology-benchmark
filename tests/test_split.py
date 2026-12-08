import numpy as np
import pandas as pd
import pytest

from breast_histopathology_benchmark.data.split import (
    split_dataset_by_group,
    summarize_splits,
    validate_group_split,
)


def _build_sample_dataset(n_patients: int = 20, patches_per_patient: int = 5) -> pd.DataFrame:
    rows = []
    for patient_idx in range(n_patients):
        patient_id = f"P{patient_idx:03d}"
        label_id = patient_idx % 2
        label = "malignant" if label_id == 1 else "benign"
        for patch_idx in range(patches_per_patient):
            rows.append(
                {
                    "path": f"/data/{patient_id}_patch_{patch_idx}.png",
                    "filename": f"{patient_id}_patch_{patch_idx}.png",
                    "patient_id": patient_id,
                    "subtype": "DC" if label_id == 1 else "A",
                    "label": label,
                    "label_id": label_id,
                }
            )
    return pd.DataFrame(rows)


def test_validate_group_split_passes_when_patients_are_disjoint() -> None:
    train_df = pd.DataFrame({"patient_id": ["P001", "P002"]})
    val_df = pd.DataFrame({"patient_id": ["P003"]})
    test_df = pd.DataFrame({"patient_id": ["P004", "P005"]})

    validate_group_split(train_df, val_df, test_df)


@pytest.mark.parametrize(
    ("train_patients", "val_patients", "test_patients"),
    [
        (["P001", "P002"], ["P002", "P003"], ["P004"]),
        (["P001", "P002"], ["P003"], ["P001", "P004"]),
        (["P001"], ["P002", "P003"], ["P003", "P004"]),
    ],
)
def test_validate_group_split_raises_on_any_overlap(
    train_patients: list[str],
    val_patients: list[str],
    test_patients: list[str],
) -> None:
    train_df = pd.DataFrame({"patient_id": train_patients})
    val_df = pd.DataFrame({"patient_id": val_patients})
    test_df = pd.DataFrame({"patient_id": test_patients})

    with pytest.raises(ValueError, match="Group leakage detected"):
        validate_group_split(train_df, val_df, test_df)


def test_split_dataset_by_group_has_no_patient_leakage_and_sets_split_column() -> None:
    df = _build_sample_dataset(n_patients=24, patches_per_patient=6)

    train_df, val_df, test_df = split_dataset_by_group(
        df,
        group_col="patient_id",
        target_col="label_id",
        test_size=0.25,
        val_size=0.15,
        seed=42,
    )

    assert set(train_df["split"]) == {"train"}
    assert set(val_df["split"]) == {"val"}
    assert set(test_df["split"]) == {"test"}

    total_rows = len(train_df) + len(val_df) + len(test_df)
    assert total_rows == len(df)
    assert not train_df.empty
    assert not val_df.empty
    assert not test_df.empty

    validate_group_split(train_df, val_df, test_df)


def test_split_dataset_by_group_is_reproducible_with_same_seed() -> None:
    df = _build_sample_dataset(n_patients=20, patches_per_patient=4)

    train_a, val_a, test_a = split_dataset_by_group(df, seed=123)
    train_b, val_b, test_b = split_dataset_by_group(df, seed=123)

    pd.testing.assert_frame_equal(train_a, train_b)
    pd.testing.assert_frame_equal(val_a, val_b)
    pd.testing.assert_frame_equal(test_a, test_b)


def test_split_dataset_by_group_raises_on_empty_or_missing_columns() -> None:
    empty_df = pd.DataFrame(columns=["path", "patient_id", "label_id"])
    with pytest.raises(ValueError, match="empty"):
        split_dataset_by_group(empty_df)

    df = _build_sample_dataset(n_patients=6, patches_per_patient=2).drop(columns=["patient_id"])
    with pytest.raises(KeyError):
        split_dataset_by_group(df)


def test_summarize_splits_returns_expected_counts_and_rates() -> None:
    train_df = pd.DataFrame(
        {
            "path": ["a.png", "b.png", "c.png", "d.png"],
            "patient_id": ["P1", "P1", "P2", "P2"],
            "label_id": [1, 1, 0, 0],
            "split": ["train", "train", "train", "train"],
        }
    )
    val_df = pd.DataFrame(
        {
            "path": ["e.png", "f.png"],
            "patient_id": ["P3", "P3"],
            "label_id": [1, 0],
            "split": ["val", "val"],
        }
    )
    test_df = pd.DataFrame(
        {
            "path": ["g.png", "h.png"],
            "patient_id": ["P4", "P5"],
            "label_id": [0, 0],
            "split": ["test", "test"],
        }
    )

    summary = summarize_splits(train_df, val_df, test_df)

    assert list(summary["split"]) == ["test", "train", "val"]

    train_row = summary.loc[summary["split"] == "train"].iloc[0]
    assert train_row["rows"] == 4
    assert train_row["unique_patients"] == 2
    assert train_row["positive_rate"] == pytest.approx(0.5)

    val_row = summary.loc[summary["split"] == "val"].iloc[0]
    assert val_row["rows"] == 2
    assert val_row["unique_patients"] == 1
    assert val_row["positive_rate"] == pytest.approx(0.5)

    test_row = summary.loc[summary["split"] == "test"].iloc[0]
    assert test_row["rows"] == 2
    assert test_row["unique_patients"] == 2
    assert np.isclose(test_row["positive_rate"], 0.0)