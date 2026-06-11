from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from imblearn.over_sampling import SMOTE
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from torch import nn
from torch.utils.data import DataLoader, TensorDataset


@dataclass(frozen=True)
class PyTorchMLPTrainingResult:
    training_time_seconds: float
    history: pd.DataFrame


class MLPNetwork(nn.Module):
    def __init__(
        self,
        num_features: int,
        num_classes: int,
        hidden_layers: tuple[int, int, int] = (128, 64, 32),
        dropout: float = 0.2,
    ) -> None:
        super().__init__()
        h1, h2, h3 = hidden_layers
        self.network = nn.Sequential(
            nn.Linear(num_features, h1),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h1, h2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(h2, h3),
            nn.ReLU(),
            nn.Linear(h3, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x)


def select_device() -> torch.device:
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def split_mlp_train_validation(
    x_train_scaled: np.ndarray,
    y_train_encoded: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    counts = pd.Series(y_train_encoded).value_counts()
    stratify = y_train_encoded if len(counts) > 1 and counts.min() >= 2 else None
    try:
        return train_test_split(x_train_scaled, y_train_encoded, test_size=0.15, random_state=42, stratify=stratify)
    except ValueError:
        return train_test_split(x_train_scaled, y_train_encoded, test_size=0.15, random_state=42, stratify=None)


def build_smote_strategy(y_train: np.ndarray, smote_ratio: float) -> tuple[dict[int, int], int] | None:
    counts = pd.Series(y_train).value_counts().sort_index()
    min_class_count = int(counts.min())
    if min_class_count < 2:
        print(
            "SMOTE для MLP неможливий: принаймні один клас має менше 2 записів у mlp_train.",
            flush=True,
        )
        return None

    max_class_count = int(counts.max())
    target_count = max(2, int(max_class_count * smote_ratio))
    strategy = {int(class_id): target_count for class_id, count in counts.items() if int(count) < target_count}
    if not strategy:
        return None
    return strategy, min(5, min_class_count - 1)


def apply_smote_for_mlp(
    x_train: np.ndarray,
    y_train: np.ndarray,
    smote_ratio: float,
) -> tuple[np.ndarray, np.ndarray]:
    strategy_result = build_smote_strategy(y_train, smote_ratio)
    if strategy_result is None:
        return x_train, y_train

    sampling_strategy, k_neighbors = strategy_result
    sampler = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=42)
    return sampler.fit_resample(x_train, y_train)


def predict_with_model(
    model: nn.Module,
    x_scaled: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    predictions: list[np.ndarray] = []
    probabilities: list[np.ndarray] = []
    x_tensor = torch.tensor(x_scaled, dtype=torch.float32)
    loader = DataLoader(TensorDataset(x_tensor), batch_size=batch_size, shuffle=False)

    with torch.no_grad():
        for (batch_x,) in loader:
            logits = model(batch_x.to(device))
            proba = torch.softmax(logits, dim=1)
            max_proba, encoded = torch.max(proba, dim=1)
            predictions.append(encoded.cpu().numpy())
            probabilities.append(max_proba.cpu().numpy())

    return np.concatenate(predictions), np.concatenate(probabilities)


def compute_history_metrics(
    model: nn.Module,
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    labels: np.ndarray,
    batch_size: int,
    device: torch.device,
) -> dict[str, float]:
    train_pred, _ = predict_with_model(model, x_train, batch_size, device)
    val_pred, _ = predict_with_model(model, x_val, batch_size, device)
    return {
        "train_accuracy": accuracy_score(y_train, train_pred),
        "val_accuracy": accuracy_score(y_val, val_pred),
        "train_macro_f1": f1_score(y_train, train_pred, labels=labels, average="macro", zero_division=0),
        "val_macro_f1": f1_score(y_val, val_pred, labels=labels, average="macro", zero_division=0),
        "train_weighted_f1": f1_score(y_train, train_pred, labels=labels, average="weighted", zero_division=0),
        "val_weighted_f1": f1_score(y_val, val_pred, labels=labels, average="weighted", zero_division=0),
    }


def save_training_curves(history: pd.DataFrame, report_dir: Path) -> None:
    if history.empty:
        return

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(history["epoch"], history["train_accuracy"], marker="o", label="Train accuracy")
    ax.plot(history["epoch"], history["val_accuracy"], marker="o", label="Validation accuracy")
    ax.set_title("MLP Training Accuracy")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "training_curve_mlp_accuracy.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(history["epoch"], history["train_macro_f1"], marker="o", label="Train macro F1")
    ax.plot(history["epoch"], history["val_macro_f1"], marker="o", label="Validation macro F1")
    ax.plot(history["epoch"], history["train_weighted_f1"], marker="o", label="Train weighted F1")
    ax.plot(history["epoch"], history["val_weighted_f1"], marker="o", label="Validation weighted F1")
    ax.set_title("MLP Training F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("F1-score")
    ax.set_ylim(0, 1.05)
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "training_curve_mlp_f1.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8.5, 4.8))
    ax.plot(history["epoch"], history["loss"], marker="o", label="Train loss")
    ax.set_title("MLP Training Loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(report_dir / "training_curve_mlp_loss.png", dpi=150)
    plt.close(fig)


def train_pytorch_mlp(
    x_train_scaled_raw: np.ndarray,
    y_train_encoded_raw: np.ndarray,
    model_path: Path,
    metadata_path: Path,
    report_dir: Path,
    label_classes: list[str],
    smote_ratio: float,
    epochs: int = 100,
    batch_size: int = 512,
    learning_rate: float = 0.001,
    log_every: int = 10,
    hidden_layers: tuple[int, int, int] = (128, 64, 32),
    dropout: float = 0.2,
) -> PyTorchMLPTrainingResult:
    torch.manual_seed(42)
    np.random.seed(42)

    x_mlp_train, x_mlp_val, y_mlp_train, y_mlp_val = split_mlp_train_validation(
        x_train_scaled_raw,
        y_train_encoded_raw,
    )
    x_mlp_train, y_mlp_train = apply_smote_for_mlp(x_mlp_train, y_mlp_train, smote_ratio)

    device = select_device()
    num_features = int(x_train_scaled_raw.shape[1])
    num_classes = int(len(label_classes))
    model = MLPNetwork(num_features, num_classes, hidden_layers=hidden_layers, dropout=dropout).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

    train_dataset = TensorDataset(
        torch.tensor(x_mlp_train, dtype=torch.float32),
        torch.tensor(y_mlp_train, dtype=torch.long),
    )
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    labels = np.arange(num_classes)
    history_rows: list[dict[str, float | int]] = []
    log_every = max(1, int(log_every))

    start = time.perf_counter()
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        total_records = 0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()

            total_loss += float(loss.item()) * int(batch_x.size(0))
            total_records += int(batch_x.size(0))

        avg_loss = total_loss / total_records if total_records else 0.0
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            metrics = compute_history_metrics(
                model,
                x_mlp_train,
                y_mlp_train,
                x_mlp_val,
                y_mlp_val,
                labels,
                batch_size,
                device,
            )
            row = {"epoch": epoch, **metrics, "loss": avg_loss}
            history_rows.append(row)
            print(
                f"Epoch {epoch}/{epochs} | "
                f"Train acc: {row['train_accuracy']:.4f} | Val acc: {row['val_accuracy']:.4f} | "
                f"Train macro F1: {row['train_macro_f1']:.4f} | Val macro F1: {row['val_macro_f1']:.4f} | "
                f"Train weighted F1: {row['train_weighted_f1']:.4f} | Val weighted F1: {row['val_weighted_f1']:.4f} | "
                f"Loss: {row['loss']:.6f}",
                flush=True,
            )

    training_time = time.perf_counter() - start
    history = pd.DataFrame(history_rows)
    history.to_csv(report_dir / "training_history_mlp.csv", index=False)
    save_training_curves(history, report_dir)

    metadata = {
        "num_features": num_features,
        "num_classes": num_classes,
        "hidden_layers": hidden_layers,
        "dropout": dropout,
        "label_classes": label_classes,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": learning_rate,
        "smote_ratio": smote_ratio,
    }
    torch.save(model.state_dict(), model_path)
    joblib.dump(metadata, metadata_path)
    return PyTorchMLPTrainingResult(training_time_seconds=training_time, history=history)


def load_pytorch_mlp(
    model_path: Path,
    metadata_path: Path,
    device: torch.device | None = None,
) -> tuple[MLPNetwork, dict]:
    if not model_path.exists() or not metadata_path.exists():
        missing = [str(path) for path in (model_path, metadata_path) if not path.exists()]
        raise FileNotFoundError("Не знайдено артефакти PyTorch MLP: " + ", ".join(missing))

    metadata = joblib.load(metadata_path)
    device = device or select_device()
    model = MLPNetwork(
        int(metadata["num_features"]),
        int(metadata["num_classes"]),
        hidden_layers=tuple(metadata.get("hidden_layers", (128, 64, 32))),
        dropout=float(metadata.get("dropout", 0.2)),
    ).to(device)
    state_dict = torch.load(model_path, map_location=device)
    model.load_state_dict(state_dict)
    model.eval()
    return model, metadata


def predict_pytorch_mlp(
    x_scaled: np.ndarray,
    model_path: Path,
    metadata_path: Path,
    batch_size: int | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    device = select_device()
    model, metadata = load_pytorch_mlp(model_path, metadata_path, device=device)
    effective_batch_size = int(batch_size or metadata.get("batch_size", 512))
    return predict_with_model(model, x_scaled, effective_batch_size, device)
