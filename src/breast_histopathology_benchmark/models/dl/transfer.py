from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader
from torchvision import models

from breast_histopathology_benchmark.models.dl.custom_cnn import (
    HistopathologyImageDataset,
    _compute_pos_weight,
    _evaluate_loader,
    resolve_device,
)

SUPPORTED_TRANSFER_MODELS = {"densenet121", "resnet50"}


def build_transfer_model(
    model_name: str,
    fine_tune_layers: int = 20,
    pretrained: bool = True,
) -> nn.Module:
    normalized = model_name.strip().lower()
    if normalized not in SUPPORTED_TRANSFER_MODELS:
        raise ValueError(
            f"Unsupported transfer model '{model_name}'. Expected one of {sorted(SUPPORTED_TRANSFER_MODELS)}"
        )
    if fine_tune_layers < 0:
        raise ValueError("fine_tune_layers must be a non-negative integer")

    if normalized == "densenet121":
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        model = models.densenet121(weights=weights)
        in_features = model.classifier.in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
        )
        trainable_head = model.classifier
    else:
        weights = models.ResNet50_Weights.DEFAULT if pretrained else None
        model = models.resnet50(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, 1),
        )
        trainable_head = model.fc

    for param in model.parameters():
        param.requires_grad = False

    for param in trainable_head.parameters():
        param.requires_grad = True

    if fine_tune_layers > 0:
        all_params = list(model.parameters())
        for param in all_params[-fine_tune_layers:]:
            param.requires_grad = True

    return model


def train_transfer_model(
    model_name: str,
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 15,
    batch_size: int = 32,
    learning_rate: float = 0.0005,
    fine_tune_layers: int = 20,
    image_size: int = 224,
    seed: int = 42,
    pretrained: bool = True,
    checkpoint_path: str | Path | None = None,
) -> tuple[nn.Module, dict[str, object]]:
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_device()

    train_dataset = HistopathologyImageDataset(
        train_df,
        image_size=image_size,
        is_train=True,
        seed=seed,
    )
    val_dataset = HistopathologyImageDataset(
        val_df,
        image_size=image_size,
        is_train=False,
        seed=seed,
    )

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    pos_weight = _compute_pos_weight(train_df["label_id"].to_numpy(), device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    model = build_transfer_model(
        model_name=model_name,
        fine_tune_layers=fine_tune_layers,
        pretrained=pretrained,
    ).to(device)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=learning_rate, weight_decay=1e-4)

    best_val_loss = float("inf")
    best_state: dict[str, torch.Tensor] | None = None
    best_epoch = 0

    for epoch in range(1, epochs + 1):
        model.train()
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x).squeeze(-1)
            loss = criterion(logits, batch_y.float())
            loss.backward()
            optimizer.step()

        val_loss, _ = _evaluate_loader(model, val_loader, criterion, device)
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})

    if checkpoint_path is not None:
        ckpt = Path(checkpoint_path)
        ckpt.parent.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), ckpt)

    info: dict[str, object] = {
        "model_name": model_name.strip().lower(),
        "device": str(device),
        "fine_tune_layers": fine_tune_layers,
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val_loss), 4),
    }
    return model, info


def predict_transfer_proba(
    model: nn.Module,
    df: pd.DataFrame,
    batch_size: int = 32,
    image_size: int = 224,
) -> np.ndarray:
    device = resolve_device()
    model = model.to(device)
    model.eval()
    dataset = HistopathologyImageDataset(df, image_size=image_size, is_train=False)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False)
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch in loader:
            batch_x = batch[0] if isinstance(batch, (list, tuple)) else batch
            batch_x = batch_x.to(device)
            logits = model(batch_x).squeeze(-1)
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            probs_list.append(probs)
    return np.concatenate(probs_list) if probs_list else np.array([], dtype=np.float32)