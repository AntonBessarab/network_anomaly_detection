from __future__ import annotations

import argparse
import time
from dataclasses import dataclass
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import LinearSVC

try:
    from .utils import (
        ATTACK_TYPE_ORDER,
        MODELS_DIR,
        PROCESSED_DATA_DIR,
        REPORTS_DIR,
        configure_utf8_output,
        ensure_directories,
    )
except ImportError:
    from utils import (
        ATTACK_TYPE_ORDER,
        MODELS_DIR,
        PROCESSED_DATA_DIR,
        REPORTS_DIR,
        configure_utf8_output,
        ensure_directories,
    )


configure_utf8_output()


DEFAULT_MODELS = ("random_forest", "svm", "mlp")
ALL_MODELS = ("random_forest", "svm", "mlp")
TARGET_COLUMNS = {"attack_type", "binary_label", "original_label"}


@dataclass(frozen=True)
class ModelSpec:
    key: str
    display_name: str
    metrics_path: str
    report_path: str
    confusion_matrix_path: str


MODEL_SPECS = {
    "random_forest": ModelSpec(
        key="random_forest",
        display_name="Random Forest",
        metrics_path="metrics_random_forest_attack_type.txt",
        report_path="classification_report_random_forest_attack_type.txt",
        confusion_matrix_path="confusion_matrix_random_forest_attack_type.png",
    ),
    "svm": ModelSpec(
        key="svm",
        display_name="SVM",
        metrics_path="metrics_svm_attack_type.txt",
        report_path="classification_report_svm_attack_type.txt",
        confusion_matrix_path="confusion_matrix_svm_attack_type.png",
    ),
    "mlp": ModelSpec(
        key="mlp",
        display_name="PyTorch MLP",
        metrics_path="metrics_mlp_attack_type.txt",
        report_path="classification_report_mlp_attack_type.txt",
        confusion_matrix_path="confusion_matrix_mlp_attack_type.png",
    ),
}


def normalize_model_names(model_names: list[str] | None) -> list[str]:
    requested = list(DEFAULT_MODELS) if not model_names else model_names
    normalized: list[str] = []
    for model_name in requested:
        key = model_name.strip().lower()
        if key not in ALL_MODELS:
            raise ValueError(f"Невідома модель: {model_name}. Доступні моделі: {', '.join(ALL_MODELS)}")
        if key not in normalized:
            normalized.append(key)
    return normalized


def feature_columns_from_dataset(df: pd.DataFrame) -> list[str]:
    return [column for column in df.columns if column not in TARGET_COLUMNS]


def stratified_sample(df: pd.DataFrame, sample_size: int | None, label_column: str = "attack_type") -> pd.DataFrame:
    if sample_size is None or sample_size <= 0 or sample_size >= len(df):
        return df.reset_index(drop=True)

    counts = df[label_column].value_counts()
    stratify = df[label_column] if len(counts) > 1 and counts.min() >= 2 else None
    try:
        sampled, _ = train_test_split(df, train_size=sample_size, random_state=42, stratify=stratify)
        return sampled.reset_index(drop=True)
    except ValueError as exc:
        print(
            f"Stratified sampling недоступний ({exc}). Використано випадкову підвибірку.",
            flush=True,
        )
        return df.sample(n=sample_size, random_state=42).reset_index(drop=True)


def safe_train_test_split(df: pd.DataFrame, label_column: str = "attack_type") -> tuple[pd.DataFrame, pd.DataFrame]:
    counts = df[label_column].value_counts()
    if len(counts) < 2:
        raise ValueError("Для multiclass-класифікації потрібно щонайменше два класи attack_type.")

    rare_labels = counts[counts < 2].index
    if len(rare_labels) == 0:
        train_df, test_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df[label_column])
        return train_df.reset_index(drop=True), test_df.reset_index(drop=True)

    rare_df = df[df[label_column].isin(rare_labels)]
    common_df = df[~df[label_column].isin(rare_labels)]
    common_counts = common_df[label_column].value_counts()
    stratify = common_df[label_column] if len(common_counts) > 1 and common_counts.min() >= 2 else None
    train_common, test_df = train_test_split(common_df, test_size=0.2, random_state=42, stratify=stratify)
    train_df = pd.concat([train_common, rare_df], ignore_index=True)
    print(
        "Деякі класи мають лише один запис, тому вони додані тільки у train-вибірку: "
        + ", ".join(map(str, rare_labels)),
        flush=True,
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def ordered_labels(label_encoder: LabelEncoder) -> list[str]:
    classes = set(label_encoder.classes_.tolist())
    ordered = [label for label in ATTACK_TYPE_ORDER if label in classes]
    ordered.extend(sorted(classes - set(ordered)))
    return ordered


def save_distribution_chart(counts: pd.Series, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(9.5, 4.6))
    ax.bar(counts.index, counts.values, color="#33658a")
    ax.set_title(title)
    ax.set_ylabel("Кількість")
    ax.set_xlabel("Клас")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def distribution_counts(encoded_labels: np.ndarray, label_encoder: LabelEncoder) -> pd.Series:
    labels = label_encoder.inverse_transform(encoded_labels.astype(int))
    return pd.Series(labels).value_counts().reindex(ATTACK_TYPE_ORDER, fill_value=0)


def build_smote_strategy(y_train: np.ndarray, smote_ratio: float) -> tuple[dict[int, int], int] | None:
    if not 0 < smote_ratio <= 1:
        raise ValueError("--smote-ratio має бути в діапазоні (0, 1].")

    counts = pd.Series(y_train).value_counts().sort_index()
    min_class_count = int(counts.min())
    if min_class_count < 2:
        print(
            "SMOTE неможливий: принаймні один клас має менше 2 записів у train-вибірці. "
            "Навчання продовжиться без синтетичного збільшення цього запуску.",
            flush=True,
        )
        return None

    max_class_count = int(counts.max())
    target_count = max(2, int(max_class_count * smote_ratio))
    strategy = {int(class_id): target_count for class_id, count in counts.items() if int(count) < target_count}
    if not strategy:
        print("SMOTE не змінив train-вибірку: класи вже мають достатньо записів.", flush=True)
        return None

    k_neighbors = min(5, min_class_count - 1)
    return strategy, k_neighbors


def apply_smote(
    x_train_scaled: np.ndarray,
    y_train_encoded: np.ndarray,
    smote_ratio: float,
) -> tuple[np.ndarray, np.ndarray, int | None]:
    strategy_result = build_smote_strategy(y_train_encoded, smote_ratio)
    if strategy_result is None:
        return x_train_scaled, y_train_encoded, None

    sampling_strategy, k_neighbors = strategy_result
    sampler = SMOTE(sampling_strategy=sampling_strategy, k_neighbors=k_neighbors, random_state=42)
    x_resampled, y_resampled = sampler.fit_resample(x_train_scaled, y_train_encoded)
    return x_resampled, y_resampled, k_neighbors


def save_smote_report(
    before_counts: pd.Series,
    after_counts: pd.Series,
    smote_ratio: float,
    k_neighbors: int | None,
) -> None:
    lines = [
        "SMOTE distribution report",
        f"SMOTE ratio: {smote_ratio}",
        f"k_neighbors: {k_neighbors if k_neighbors is not None else 'not applied'}",
        "",
        "Before SMOTE:",
        before_counts.to_string(),
        "",
        "After SMOTE:",
        after_counts.to_string(),
        "",
    ]
    (REPORTS_DIR / "smote_distribution_report.txt").write_text("\n".join(lines), encoding="utf-8")


def save_confusion_matrix(y_true: list[str], y_pred: list[str], labels: list[str], title: str, output_path: Path) -> None:
    matrix = confusion_matrix(y_true, y_pred, labels=labels)
    fig_width = max(6, min(13, 0.75 * len(labels) + 3))
    fig_height = max(5, min(11, 0.75 * len(labels) + 2))
    fig, ax = plt.subplots(figsize=(fig_width, fig_height))
    image = ax.imshow(matrix, interpolation="nearest", cmap="Blues")
    ax.figure.colorbar(image, ax=ax)
    ax.set(
        xticks=np.arange(len(labels)),
        yticks=np.arange(len(labels)),
        xticklabels=labels,
        yticklabels=labels,
        title=title,
        ylabel="True label",
        xlabel="Predicted label",
    )
    ax.tick_params(axis="x", rotation=45)

    threshold = matrix.max() / 2 if matrix.size and matrix.max() > 0 else 0
    for row in range(matrix.shape[0]):
        for column in range(matrix.shape[1]):
            ax.text(
                column,
                row,
                format(matrix[row, column], "d"),
                ha="center",
                va="center",
                color="white" if matrix[row, column] > threshold else "black",
                fontsize=8,
            )
    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def build_metrics_row(
    spec: ModelSpec,
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    training_time: float,
    prediction_time: float,
) -> dict[str, float | str]:
    record_count = len(y_true)
    return {
        "model": spec.display_name,
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "macro_f1_score": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "weighted_precision": precision_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "weighted_recall": recall_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "weighted_f1_score": f1_score(y_true, y_pred, labels=labels, average="weighted", zero_division=0),
        "training_time_seconds": training_time,
        "prediction_time_seconds": prediction_time,
        "prediction_time_per_record_seconds": prediction_time / record_count if record_count else 0.0,
    }


def evaluate_and_save(
    spec: ModelSpec,
    y_true: list[str],
    y_pred: list[str],
    labels: list[str],
    training_time: float,
    prediction_time: float,
    smote_ratio: float,
    best_info: dict[str, float | int | str] | None = None,
) -> dict[str, float | str]:
    metrics = build_metrics_row(spec, y_true, y_pred, labels, training_time, prediction_time)
    report_text = classification_report(y_true, y_pred, labels=labels, zero_division=0)
    best_text = ""
    if best_info is not None:
        best_text = (
            "\nBest checkpoint:\n"
            f"Best epoch: {best_info['best_epoch']}\n"
            f"Best selection metric: {best_info['best_selection_metric']}\n"
            f"Best validation macro F1: {float(best_info['best_val_macro_f1']):.6f}\n"
            f"Best validation weighted F1: {float(best_info['best_val_weighted_f1']):.6f}\n"
            f"Best validation accuracy: {float(best_info['best_val_accuracy']):.6f}\n"
        )
    metrics_text = (
        f"Model: {spec.display_name}\n"
        "Balancing method: SMOTE\n"
        f"SMOTE ratio: {smote_ratio}\n"
        "Class weight: None\n"
        f"Accuracy: {metrics['accuracy']:.6f}\n"
        f"Macro Precision: {metrics['macro_precision']:.6f}\n"
        f"Macro Recall: {metrics['macro_recall']:.6f}\n"
        f"Macro F1-score: {metrics['macro_f1_score']:.6f}\n"
        f"Weighted Precision: {metrics['weighted_precision']:.6f}\n"
        f"Weighted Recall: {metrics['weighted_recall']:.6f}\n"
        f"Weighted F1-score: {metrics['weighted_f1_score']:.6f}\n"
        f"Training time: {metrics['training_time_seconds']:.6f} seconds\n"
        f"Prediction time: {metrics['prediction_time_seconds']:.6f} seconds\n"
        f"Prediction time per record: {metrics['prediction_time_per_record_seconds']:.9f} seconds\n\n"
        f"{best_text}\n"
        "Classification Report:\n"
        f"{report_text}\n"
    )
    (REPORTS_DIR / spec.metrics_path).write_text(metrics_text, encoding="utf-8")
    (REPORTS_DIR / spec.report_path).write_text(report_text, encoding="utf-8")
    save_confusion_matrix(
        y_true,
        y_pred,
        labels,
        f"{spec.display_name} Confusion Matrix",
        REPORTS_DIR / spec.confusion_matrix_path,
    )
    return metrics


def save_comparison_charts(comparison: pd.DataFrame) -> None:
    if comparison.empty:
        return

    fig, ax = plt.subplots(figsize=(9, 4.8))
    ax.bar(comparison["model"], comparison["accuracy"], color="#33658a")
    ax.set_title("Attack Type Accuracy Comparison")
    ax.set_ylabel("Accuracy")
    ax.set_xlabel("Model")
    ax.tick_params(axis="x", rotation=20)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_accuracy_attack_type_comparison.png", dpi=150)
    plt.close(fig)

    x = np.arange(len(comparison))
    width = 0.35
    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, comparison["macro_f1_score"], width, label="Macro F1")
    ax.bar(x + width / 2, comparison["weighted_f1_score"], width, label="Weighted F1")
    ax.set_title("Attack Type F1 Comparison")
    ax.set_ylabel("F1-score")
    ax.set_xlabel("Model")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["model"], rotation=20, ha="right")
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_f1_attack_type_comparison.png", dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 5))
    ax.bar(x - width / 2, comparison["training_time_seconds"], width, label="Training time")
    ax.bar(x + width / 2, comparison["prediction_time_seconds"], width, label="Prediction time")
    ax.set_title("Attack Type Time Comparison")
    ax.set_ylabel("Seconds")
    ax.set_xlabel("Model")
    ax.set_xticks(x)
    ax.set_xticklabels(comparison["model"], rotation=20, ha="right")
    ax.legend()
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    fig.savefig(REPORTS_DIR / "model_time_attack_type_comparison.png", dpi=150)
    plt.close(fig)


def save_common_artifacts(scaler: StandardScaler, feature_columns: list[str], label_encoder: LabelEncoder) -> None:
    joblib.dump(scaler, MODELS_DIR / "scaler.joblib")
    joblib.dump(feature_columns, MODELS_DIR / "feature_columns.joblib")
    joblib.dump(label_encoder, MODELS_DIR / "attack_type_label_encoder.joblib")


def train_supervised_model(
    spec: ModelSpec,
    model,
    artifact_path: Path,
    x_train_scaled: np.ndarray,
    x_test_scaled: np.ndarray,
    y_train_encoded: np.ndarray,
    y_test_labels: list[str],
    label_encoder: LabelEncoder,
    smote_ratio: float,
) -> dict[str, float | str]:
    print(f"Навчання {spec.display_name} для multiclass attack_type...", flush=True)
    start = time.perf_counter()
    model.fit(x_train_scaled, y_train_encoded)
    training_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred_encoded = model.predict(x_test_scaled)
    prediction_time = time.perf_counter() - start

    y_pred_labels = label_encoder.inverse_transform(y_pred_encoded.astype(int)).tolist()
    joblib.dump(model, artifact_path)
    print(f"{spec.display_name} завершено за {training_time:.2f} с", flush=True)
    return evaluate_and_save(
        spec,
        y_test_labels,
        y_pred_labels,
        ordered_labels(label_encoder),
        training_time,
        prediction_time,
        smote_ratio,
    )


def train_mlp_model(
    x_train_scaled_raw: np.ndarray,
    y_train_encoded_raw: np.ndarray,
    x_test_scaled: np.ndarray,
    y_test_labels: list[str],
    label_encoder: LabelEncoder,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    mlp_patience: int | None,
    smote_ratio: float,
) -> dict[str, float | str]:
    try:
        from .pytorch_mlp import predict_pytorch_mlp, train_pytorch_mlp
    except ImportError as exc:
        try:
            from pytorch_mlp import predict_pytorch_mlp, train_pytorch_mlp
        except ImportError as inner_exc:
            raise RuntimeError(
                "PyTorch не встановлено. Встановіть залежності командою: pip install -r requirements.txt"
            ) from inner_exc

    labels = ordered_labels(label_encoder)
    print("Навчання PyTorch MLP для multiclass attack_type...", flush=True)
    train_result = train_pytorch_mlp(
        x_train_scaled_raw=x_train_scaled_raw,
        y_train_encoded_raw=y_train_encoded_raw,
        model_path=MODELS_DIR / "mlp_attack_type_model.pt",
        metadata_path=MODELS_DIR / "mlp_attack_type_metadata.joblib",
        report_dir=REPORTS_DIR,
        label_classes=label_encoder.classes_.tolist(),
        smote_ratio=smote_ratio,
        epochs=epochs,
        batch_size=batch_size,
        learning_rate=learning_rate,
        patience=mlp_patience,
    )

    start = time.perf_counter()
    y_pred_encoded, _ = predict_pytorch_mlp(
        x_test_scaled,
        model_path=MODELS_DIR / "mlp_attack_type_model.pt",
        metadata_path=MODELS_DIR / "mlp_attack_type_metadata.joblib",
    )
    prediction_time = time.perf_counter() - start
    y_pred_labels = label_encoder.inverse_transform(y_pred_encoded.astype(int)).tolist()

    metrics = evaluate_and_save(
        MODEL_SPECS["mlp"],
        y_test_labels,
        y_pred_labels,
        labels,
        train_result.training_time_seconds,
        prediction_time,
        smote_ratio,
        best_info={
            "best_epoch": train_result.best_epoch,
            "best_selection_metric": train_result.best_selection_metric,
            "best_val_macro_f1": train_result.best_val_macro_f1,
            "best_val_weighted_f1": train_result.best_val_weighted_f1,
            "best_val_accuracy": train_result.best_val_accuracy,
        },
    )
    print("PyTorch MLP training completed.", flush=True)
    print(f"Best epoch: {train_result.best_epoch}", flush=True)
    print(f"Best val macro F1: {train_result.best_val_macro_f1:.6f}", flush=True)
    print(f"Best val weighted F1: {train_result.best_val_weighted_f1:.6f}", flush=True)
    print(f"Best val accuracy: {train_result.best_val_accuracy:.6f}", flush=True)
    print(f"Test accuracy: {metrics['accuracy']:.6f}", flush=True)
    print(f"Test macro F1: {metrics['macro_f1_score']:.6f}", flush=True)
    print(f"Test weighted F1: {metrics['weighted_f1_score']:.6f}", flush=True)
    return metrics


def train_models(
    sample: int | None = None,
    models_to_train: list[str] | None = None,
    epochs: int = 100,
    batch_size: int = 512,
    learning_rate: float = 0.001,
    mlp_patience: int | None = 20,
    smote_ratio: float = 0.3,
) -> pd.DataFrame:
    ensure_directories()
    selected_models = normalize_model_names(models_to_train)

    dataset_path = PROCESSED_DATA_DIR / "prepared_dataset.csv"
    if not dataset_path.exists():
        raise FileNotFoundError(
            "Не знайдено data/processed/prepared_dataset.csv. "
            "Запустіть: python src/prepare_data.py --sample 200000"
        )

    print(f"Завантаження датасету: {dataset_path}", flush=True)
    df = pd.read_csv(dataset_path, low_memory=False)
    if "attack_type" not in df.columns:
        raise ValueError("У prepared_dataset.csv немає колонки attack_type. Перезапустіть prepare_data.py.")
    df["attack_type"] = df["attack_type"].replace({"Infiltration": "Other", "Heartbleed": "Other"})

    feature_columns = feature_columns_from_dataset(df)
    if not feature_columns:
        raise ValueError("Не знайдено feature-колонки для навчання.")

    sampled_df = stratified_sample(df[feature_columns + ["attack_type"]], sample, "attack_type")
    sampled_df = sampled_df.dropna().reset_index(drop=True)

    print(f"Розмір датасету для навчання: {sampled_df.shape[0]} рядків, {len(feature_columns)} ознак", flush=True)
    print(f"Обрані моделі: {', '.join(selected_models)}", flush=True)
    print(f"Метод балансування: SMOTE, smote_ratio={smote_ratio}", flush=True)

    label_encoder = LabelEncoder()
    label_encoder.fit(sampled_df["attack_type"].astype(str))

    train_df, test_df = safe_train_test_split(sampled_df, "attack_type")
    x_train = train_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    x_test = test_df[feature_columns].apply(pd.to_numeric, errors="coerce")
    y_train_labels = train_df["attack_type"].astype(str)
    y_test_labels = test_df["attack_type"].astype(str).tolist()

    if x_train.isna().any().any() or x_test.isna().any().any():
        raise ValueError("У feature-колонках є нечислові або порожні значення. Перезапустіть prepare_data.py.")

    y_train_encoded_raw = label_encoder.transform(y_train_labels)
    scaler = StandardScaler()
    x_train_scaled_raw = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)
    save_common_artifacts(scaler, feature_columns, label_encoder)

    before_counts = distribution_counts(y_train_encoded_raw, label_encoder)
    save_distribution_chart(
        before_counts,
        REPORTS_DIR / "attack_type_distribution_before_smote.png",
        "Розподіл класів до SMOTE",
    )
    print("Розподіл attack_type до SMOTE:", flush=True)
    print(before_counts.to_string(), flush=True)

    x_train_scaled_smote, y_train_encoded_smote, k_neighbors = apply_smote(
        x_train_scaled_raw,
        y_train_encoded_raw,
        smote_ratio,
    )
    after_counts = distribution_counts(y_train_encoded_smote, label_encoder)
    save_distribution_chart(
        after_counts,
        REPORTS_DIR / "attack_type_distribution_after_smote.png",
        "Розподіл класів після SMOTE",
    )
    save_smote_report(before_counts, after_counts, smote_ratio, k_neighbors)
    print("Розподіл attack_type після SMOTE:", flush=True)
    print(after_counts.to_string(), flush=True)

    comparison_rows: list[dict[str, float | str]] = []

    if "random_forest" in selected_models:
        comparison_rows.append(
            train_supervised_model(
                MODEL_SPECS["random_forest"],
                RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1, class_weight=None),
                MODELS_DIR / "random_forest_attack_type_model.joblib",
                x_train_scaled_smote,
                x_test_scaled,
                y_train_encoded_smote,
                y_test_labels,
                label_encoder,
                smote_ratio,
            )
        )

    if "svm" in selected_models:
        comparison_rows.append(
            train_supervised_model(
                MODEL_SPECS["svm"],
                LinearSVC(class_weight=None, max_iter=10000, random_state=42),
                MODELS_DIR / "svm_attack_type_model.joblib",
                x_train_scaled_smote,
                x_test_scaled,
                y_train_encoded_smote,
                y_test_labels,
                label_encoder,
                smote_ratio,
            )
        )

    if "mlp" in selected_models:
        comparison_rows.append(
            train_mlp_model(
                x_train_scaled_raw,
                y_train_encoded_raw,
                x_test_scaled,
                y_test_labels,
                label_encoder,
                epochs,
                batch_size,
                learning_rate,
                mlp_patience,
                smote_ratio,
            )
        )

    comparison = pd.DataFrame(comparison_rows)
    comparison.to_csv(REPORTS_DIR / "model_comparison_attack_type.csv", index=False)
    save_comparison_charts(comparison)

    print(f"Моделі збережено в {MODELS_DIR}", flush=True)
    print(f"Метрики та графіки збережено в {REPORTS_DIR}", flush=True)
    return comparison


def main() -> None:
    parser = argparse.ArgumentParser(description="Навчання multiclass-моделей для класифікації attack_type")
    parser.add_argument("--sample", type=int, default=None, help="Розмір стратифікованої підвибірки")
    parser.add_argument("--models", nargs="+", choices=ALL_MODELS, default=None, help="Список моделей для навчання")
    parser.add_argument("--epochs", type=int, default=100, help="Кількість епох для PyTorch MLP")
    parser.add_argument("--batch-size", type=int, default=512, help="Batch size для PyTorch MLP")
    parser.add_argument("--learning-rate", type=float, default=0.001, help="Learning rate для PyTorch MLP")
    parser.add_argument(
        "--mlp-patience",
        type=int,
        default=20,
        help="Early stopping patience для PyTorch MLP за val_macro_f1. 0 вимикає early stopping.",
    )
    parser.add_argument("--smote-ratio", type=float, default=0.3, help="Цільовий ratio для SMOTE від найбільшого класу")
    args = parser.parse_args()

    train_models(
        sample=args.sample,
        models_to_train=args.models,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        mlp_patience=None if args.mlp_patience <= 0 else args.mlp_patience,
        smote_ratio=args.smote_ratio,
    )


if __name__ == "__main__":
    main()
