import lightgbm as lgb
import numpy as np
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


def build_svm_pipeline(
    c_value: float = 1.0,
    gamma: str | float = "scale",
    seed: int = 42,
) -> Pipeline:
    return Pipeline(
        steps=[
            ("scaler", StandardScaler()),
            (
                "model",
                SVC(
                    C=c_value,
                    gamma=gamma,
                    class_weight="balanced",
                    probability=True,
                    random_state=seed,
                ),
            ),
        ]
    )


def build_lightgbm_model(
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    seed: int = 42,
) -> lgb.LGBMClassifier:
    return lgb.LGBMClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        class_weight="balanced",
        random_state=seed,
        n_jobs=-1,
        verbose=-1,
    )


def _score_predictions(
    y_true: np.ndarray,
    y_prob: np.ndarray,
) -> float:
    y_pred = (y_prob >= 0.5).astype(int)
    if len(np.unique(y_true)) > 1:
        auc = float(roc_auc_score(y_true, y_prob))
        f1 = float(f1_score(y_true, y_pred, zero_division=0))
        return 0.5 * auc + 0.5 * f1
    return float(f1_score(y_true, y_pred, zero_division=0))


def train_svm_rbf(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    c_values: list[float] | None = None,
    gamma: str | float = "scale",
    seed: int = 42,
) -> tuple[Pipeline, dict[str, object]]:
    candidates = c_values if c_values is not None else [0.1, 1.0, 10.0]
    best_model: Pipeline | None = None
    best_score = -1.0
    best_params: dict[str, object] = {}

    for c_val in candidates:
        model = build_svm_pipeline(c_value=float(c_val), gamma=gamma, seed=seed)
        model.fit(x_train, y_train)
        val_prob = model.predict_proba(x_val)[:, 1]
        score = _score_predictions(y_val, val_prob)
        if score > best_score:
            best_score = score
            best_model = model
            best_params = {
                "model_name": "svm_rbf",
                "C": float(c_val),
                "gamma": gamma,
                "val_selection_score": round(best_score, 4),
            }

    assert best_model is not None
    return best_model, best_params


def train_lightgbm(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    n_estimators: int = 300,
    learning_rate: float = 0.05,
    num_leaves: int = 31,
    seed: int = 42,
) -> tuple[lgb.LGBMClassifier, dict[str, object]]:
    model = build_lightgbm_model(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
        seed=seed,
    )
    model.fit(
        x_train,
        y_train,
        eval_set=[(x_val, y_val)],
        callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
    )
    val_prob = model.predict_proba(x_val)[:, 1]
    score = _score_predictions(y_val, val_prob)
    params: dict[str, object] = {
        "model_name": "lightgbm",
        "n_estimators": n_estimators,
        "learning_rate": learning_rate,
        "num_leaves": num_leaves,
        "best_iteration": int(getattr(model, "best_iteration_", n_estimators) or n_estimators),
        "val_selection_score": round(score, 4),
    }
    return model, params


def predict_positive_proba(
    model: Pipeline | lgb.LGBMClassifier,
    x_data: np.ndarray,
) -> np.ndarray:
    return model.predict_proba(x_data)[:, 1].astype(np.float32)