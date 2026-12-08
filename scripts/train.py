import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import yaml

from breast_histopathology_benchmark.data.loader import load_dataset_index
from breast_histopathology_benchmark.data.split import (
    split_dataset_by_group,
    summarize_splits,
    validate_group_split,
)
from breast_histopathology_benchmark.evaluation.metrics import (
    compute_classification_metrics,
    save_evaluation_outputs,
)
from breast_histopathology_benchmark.features.extract import extract_features_dataframe
from breast_histopathology_benchmark.models.dl.custom_cnn import (
    predict_custom_cnn_proba,
    train_custom_cnn,
)
from breast_histopathology_benchmark.models.dl.transfer import (
    predict_transfer_proba,
    train_transfer_model,
)
from breast_histopathology_benchmark.models.ml.train import (
    predict_positive_proba,
    train_lightgbm,
    train_svm_rbf,
)

ALL_MODELS = ["svm_rbf", "lightgbm", "custom_cnn", "densenet121", "resnet50"]


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        loaded = yaml.safe_load(f) or {}
    return loaded


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("configs/config.yaml"),
    )
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS + ["all"],
        default=["all"],
    )
    return parser.parse_args()


def resolve_selected_models(requested: list[str]) -> list[str]:
    if "all" in requested:
        return list(ALL_MODELS)
    seen: list[str] = []
    for name in requested:
        if name not in seen:
            seen.append(name)
    return seen


def run_training(config_path: Path, requested_models: list[str]) -> None:
    cfg = load_config(config_path)
    selected_models = resolve_selected_models(requested_models)

    seed = int(cfg.get("seed", 42))
    np.random.seed(seed)

    paths_cfg = cfg.get("paths", {})
    data_cfg = cfg.get("data", {})
    features_cfg = cfg.get("features", {})
    models_cfg = cfg.get("models", {})
    outputs_cfg = cfg.get("outputs", {})

    raw_dir = Path(data_cfg.get("raw_dir", paths_cfg.get("raw_dir", "data/raw")))
    processed_dir = Path(paths_cfg.get("processed_dir", "data/processed"))
    outputs_dir = Path(outputs_cfg.get("dir", paths_cfg.get("outputs_dir", "outputs")))

    image_size = int(data_cfg.get("image_size", 224))
    test_size = float(data_cfg.get("test_size", 0.2))
    val_size = float(data_cfg.get("val_size", 0.15))
    group_col = str(data_cfg.get("group_col", "patient_id"))
    target_col = "label_id"
    filename_pattern = data_cfg.get("filename_pattern")

    df = load_dataset_index(
        raw_dir=raw_dir,
        filename_pattern=filename_pattern,
    )

    train_df, val_df, test_df = split_dataset_by_group(
        df=df,
        group_col=group_col,
        target_col=target_col,
        test_size=test_size,
        val_size=val_size,
        seed=seed,
    )
    validate_group_split(train_df, val_df, test_df, group_col=group_col)

    processed_dir.mkdir(parents=True, exist_ok=True)
    train_df.to_csv(processed_dir / "train.csv", index=False)
    val_df.to_csv(processed_dir / "val.csv", index=False)
    test_df.to_csv(processed_dir / "test.csv", index=False)

    split_summary = summarize_splits(
        train_df,
        val_df,
        test_df,
        group_col=group_col,
        target_col=target_col,
    )

    run_dir = outputs_dir / "runs"
    run_dir.mkdir(parents=True, exist_ok=True)
    split_summary.to_csv(run_dir / "split_summary.csv", index=False)

    y_train = train_df[target_col].to_numpy().astype(int)
    y_val = val_df[target_col].to_numpy().astype(int)
    y_test = test_df[target_col].to_numpy().astype(int)

    ml_requested = any(m in {"svm_rbf", "lightgbm"} for m in selected_models)
    x_train = x_val = x_test = None

    if ml_requested:
        color_hist_bins = int(features_cfg.get("color_hist_bins", 16))
        use_glcm = bool(features_cfg.get("use_glcm", True))
        x_train = extract_features_dataframe(
            train_df,
            path_col="path",
            image_size=image_size,
            color_hist_bins=color_hist_bins,
            use_glcm=use_glcm,
        )
        x_val = extract_features_dataframe(
            val_df,
            path_col="path",
            image_size=image_size,
            color_hist_bins=color_hist_bins,
            use_glcm=use_glcm,
        )
        x_test = extract_features_dataframe(
            test_df,
            path_col="path",
            image_size=image_size,
            color_hist_bins=color_hist_bins,
            use_glcm=use_glcm,
        )

    all_metrics: list[dict[str, object]] = []
    training_summaries: list[dict[str, object]] = []
    test_predictions: dict[str, list[float]] = {
        "y_true": y_test.tolist(),
    }

    for model_name in selected_models:
        if model_name == "svm_rbf":
            assert x_train is not None and x_val is not None and x_test is not None
            svm_cfg = models_cfg.get("svm_rbf", {})
            c_values = svm_cfg.get("c_values", [0.1, 1.0, 10.0])
            gamma = svm_cfg.get("gamma", "scale")
            model, info = train_svm_rbf(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                c_values=c_values,
                gamma=gamma,
                seed=seed,
            )
            val_prob = predict_positive_proba(model, x_val)
            test_prob = predict_positive_proba(model, x_test)
        elif model_name == "lightgbm":
            assert x_train is not None and x_val is not None and x_test is not None
            lgb_cfg = models_cfg.get("lightgbm", {})
            model, info = train_lightgbm(
                x_train=x_train,
                y_train=y_train,
                x_val=x_val,
                y_val=y_val,
                n_estimators=int(lgb_cfg.get("n_estimators", 300)),
                learning_rate=float(lgb_cfg.get("learning_rate", 0.05)),
                num_leaves=int(lgb_cfg.get("num_leaves", 31)),
                seed=seed,
            )
            val_prob = predict_positive_proba(model, x_val)
            test_prob = predict_positive_proba(model, x_test)
        elif model_name == "custom_cnn":
            cnn_cfg = models_cfg.get("custom_cnn", {})
            batch_size = int(cnn_cfg.get("batch_size", 32))
            cnn_model, info = train_custom_cnn(
                train_df=train_df,
                val_df=val_df,
                epochs=int(cnn_cfg.get("epochs", 20)),
                batch_size=batch_size,
                learning_rate=float(cnn_cfg.get("learning_rate", 0.001)),
                image_size=image_size,
                seed=seed,
                checkpoint_path=run_dir / "checkpoints" / "custom_cnn.pt",
            )
            val_prob = predict_custom_cnn_proba(
                cnn_model,
                val_df,
                batch_size=batch_size,
                image_size=image_size,
            )
            test_prob = predict_custom_cnn_proba(
                cnn_model,
                test_df,
                batch_size=batch_size,
                image_size=image_size,
            )
        elif model_name in {"densenet121", "resnet50"}:
            t_cfg = models_cfg.get(model_name, {})
            batch_size = int(t_cfg.get("batch_size", 32))
            t_model, info = train_transfer_model(
                model_name=model_name,
                train_df=train_df,
                val_df=val_df,
                epochs=int(t_cfg.get("epochs", 15)),
                batch_size=batch_size,
                learning_rate=float(t_cfg.get("learning_rate", 0.0005)),
                fine_tune_layers=int(t_cfg.get("fine_tune_layers", 20)),
                image_size=image_size,
                seed=seed,
                checkpoint_path=run_dir / "checkpoints" / f"{model_name}.pt",
            )
            val_prob = predict_transfer_proba(
                t_model,
                val_df,
                batch_size=batch_size,
                image_size=image_size,
            )
            test_prob = predict_transfer_proba(
                t_model,
                test_df,
                batch_size=batch_size,
                image_size=image_size,
            )
        else:
            raise ValueError(f"Unsupported model: {model_name}")

        training_summaries.append(info)
        test_predictions[model_name] = [float(p) for p in test_prob]

        all_metrics.append(
            compute_classification_metrics(
                y_true=y_val,
                y_prob=val_prob,
                model_name=model_name,
                split_name="val",
            )
        )
        all_metrics.append(
            compute_classification_metrics(
                y_true=y_test,
                y_prob=test_prob,
                model_name=model_name,
                split_name="test",
            )
        )

    save_evaluation_outputs(
        metrics_list=all_metrics,
        output_dir=run_dir,
        filename_prefix="benchmark",
    )

    with (run_dir / "training_info.json").open("w", encoding="utf-8") as f:
        json.dump(training_summaries, f, indent=2, ensure_ascii=False)

    with (run_dir / "test_predictions.json").open("w", encoding="utf-8") as f:
        json.dump(test_predictions, f, indent=2)

    print("SAVED_BENCHMARK_OUTPUTS_TO:", run_dir)


def main() -> None:
    args = parse_args()
    run_training(config_path=args.config, requested_models=args.models)


if __name__ == "__main__":
    main()