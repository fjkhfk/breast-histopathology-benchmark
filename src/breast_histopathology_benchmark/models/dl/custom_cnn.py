from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset

from breast_histopathology_benchmark.data.loader import load_rgb_image


class HistopathologyImageDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        path_col: str = "path",
        target_col: str = "label_id",
        image_size: int = 224,
        is_train: bool = False,
        seed: int = 42,
    ) -> None:
        self.paths = df[path_col].tolist()
        self.targets = df[target_col].astype(np.float32).tolist() if target_col in df.columns else None
        self.image_size = image_size
        self.is_train = is_train
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.paths)

    def _augment(self, rgb: np.ndarray) -> np.ndarray:
        if self.rng.random() < 0.5:
            rgb = np.fliplr(rgb).copy()
        if self.rng.random() < 0.5:
            rgb = np.flipud(rgb).copy()
        k = int(self.rng.integers(0, 4))
        if k > 0:
            rgb = np.rot90(rgb, k=k).copy()
        return rgb

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, ...]:
        rgb = load_rgb_image(image_path=self.paths[idx], image_size=self.image_size)
        if self.is_train:
            rgb = self._augment(rgb)
        tensor = torch.from_numpy(rgb.astype(np.float32) / 255.0).permute(2, 0, 1)
        mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(3, 1, 1)
        tensor = (tensor - mean) / std
        if self.targets is None:
            return (tensor,)
        target = torch.tensor(self.targets[idx], dtype=torch.float32)
        return tensor, target


class CustomCNN(nn.Module):
    def __init__(self, in_channels: int = 3) -> None:
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(256),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d((1, 1)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=0.3),
            nn.Linear(256, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.classifier(x)
        return x


def resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) is not None and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _compute_pos_weight(y_train: np.ndarray, device: torch.device) -> torch.Tensor:
    pos_count = float((y_train == 1).sum())
    neg_count = float((y_train == 0).sum())
    if pos_count == 0.0 or neg_count == 0.0:
        return torch.tensor(1.0, dtype=torch.float32, device=device)
    return torch.tensor(neg_count / pos_count, dtype=torch.float32, device=device)


def _evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
) -> tuple[float, np.ndarray]:
    model.eval()
    total_loss = 0.0
    total_items = 0
    probs_list: list[np.ndarray] = []
    with torch.no_grad():
        for batch_x, batch_y in loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)
            logits = model(batch_x).squeeze(-1)
            loss = criterion(logits, batch_y)
            total_loss += float(loss.item()) * batch_x.size(0)
            total_items += batch_x.size(0)
            probs = torch.sigmoid(logits).cpu().numpy().astype(np.float32)
            probs_list.append(probs)
    avg_loss = total_loss / max(total_items, 1)
    all_probs = np.concatenate(probs_list) if probs_list else np.array([], dtype=np.float32)
    return avg_loss, all_probs


def train_custom_cnn(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    epochs: int = 20,
    batch_size: int = 32,
    learning_rate: float = 0.001,
    image_size: int = 224,
    seed: int = 42,
    checkpoint_path: str | Path | None = None,
) -> tuple[CustomCNN, dict[str, object]]:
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
    model = CustomCNN(in_channels=3).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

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
            loss = criterion(logits, batch_y)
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
        "model_name": "custom_cnn",
        "device": str(device),
        "best_epoch": best_epoch,
        "best_val_loss": round(float(best_val_loss), 4),
    }
    return model, info


def predict_custom_cnn_proba(
    model: CustomCNN,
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