from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import joblib
import pandas as pd

try:
    from .utils import MODELS_DIR, clean_column_names, configure_utf8_output
except ImportError:
    from utils import MODELS_DIR, clean_column_names, configure_utf8_output


configure_utf8_output()


DEFAULT_MODEL_KEY = "random_forest"
MODEL_OPTIONS = {
    "random_forest": {
        "display_name": "Random Forest",
        "artifact": "random_forest_attack_type_model.joblib",
        "type": "joblib",
    },
    "svm": {
        "display_name": "SVM",
        "artifact": "svm_attack_type_model.joblib",
        "type": "joblib",
    },
    "mlp": {
        "display_name": "PyTorch MLP",
        "artifact": "mlp_attack_type_model.pt",
        "metadata": "mlp_attack_type_metadata.joblib",
        "type": "pytorch",
    },
}
PREDICTION_COLUMNS = {
    "row_id",
    "attack_type_prediction",
    "prediction_label",
    "attack_type_probability",
    "model_name",
}
IGNORED_INPUT_COLUMNS = {
    "label",
    "binary_label",
    "attack_type",
    "original_label",
    "prediction",
    "prediction_label",
    "anomaly_probability",
    "attack_type_prediction",
    "attack_type_probability",
    "final_attack_type",
    "model_name",
}


def normalize_model_key(model_name: str | None = None, model_key: str | None = None) -> str:
    key = (model_name or model_key or DEFAULT_MODEL_KEY).strip().lower()
    if key not in MODEL_OPTIONS:
        available = ", ".join(MODEL_OPTIONS)
        raise ValueError(f"Невідома модель: {key}. Доступні моделі: {available}")
    return key


def _read_input_file(file_path: str | Path) -> pd.DataFrame:
    path = Path(file_path)
    if not path.exists():
        raise FileNotFoundError(f"Файл не знайдено: {path}")
    if path.suffix.lower() not in {".csv", ".txt"}:
        raise ValueError("Підтримуються лише CSV або TXT-файли.")
    try:
        return pd.read_csv(path, low_memory=False)
    except Exception as exc:
        raise RuntimeError(f"Не вдалося прочитати файл {path}: {exc}") from exc


def _required_common_paths() -> list[Path]:
    return [
        MODELS_DIR / "scaler.joblib",
        MODELS_DIR / "feature_columns.joblib",
        MODELS_DIR / "attack_type_label_encoder.joblib",
    ]


def load_artifacts(model_name: str | None = None, model_key: str | None = None) -> dict[str, Any]:
    key = normalize_model_key(model_name=model_name, model_key=model_key)
    option = MODEL_OPTIONS[key]
    model_path = MODELS_DIR / option["artifact"]
    missing = [path for path in _required_common_paths() + [model_path] if not path.exists()]

    if option["type"] == "pytorch":
        metadata_path = MODELS_DIR / str(option["metadata"])
        if not metadata_path.exists():
            missing.append(metadata_path)
    else:
        metadata_path = None

    if missing:
        missing_names = ", ".join(str(path) for path in missing)
        raise FileNotFoundError(
            f"Модель '{option['display_name']}' ще не навчена або відсутні спільні артефакти: {missing_names}. "
            "Запустіть: python src/train_models.py --sample 200000 --models random_forest svm mlp "
            "--epochs 100 --batch-size 512 --learning-rate 0.001 --mlp-log-every 10 --smote-ratio 0.3"
        )

    artifacts: dict[str, Any] = {
        "model_key": key,
        "model_name": option["display_name"],
        "model_type": option["type"],
        "model_path": model_path,
        "metadata_path": metadata_path,
        "scaler": joblib.load(MODELS_DIR / "scaler.joblib"),
        "feature_columns": joblib.load(MODELS_DIR / "feature_columns.joblib"),
        "label_encoder": joblib.load(MODELS_DIR / "attack_type_label_encoder.joblib"),
    }
    if option["type"] == "joblib":
        artifacts["model"] = joblib.load(model_path)
    return artifacts


def _prepare_features(df: pd.DataFrame, feature_columns: list[str]) -> pd.DataFrame:
    model_input = df.copy()
    drop_columns = [column for column in model_input.columns if column.strip().lower() in IGNORED_INPUT_COLUMNS]
    if drop_columns:
        model_input = model_input.drop(columns=drop_columns)

    missing_columns = [column for column in feature_columns if column not in model_input.columns]
    if missing_columns:
        raise ValueError(
            "У файлі бракує потрібних ознак: "
            + ", ".join(missing_columns[:20])
            + (" ..." if len(missing_columns) > 20 else "")
        )

    x = model_input[feature_columns].copy()
    x = x.apply(pd.to_numeric, errors="coerce")
    if x.isna().any().any():
        bad_columns = x.columns[x.isna().any()].tolist()
        raise ValueError(
            "Деякі ознаки містять нечислові або порожні значення: "
            + ", ".join(bad_columns[:20])
            + (" ..." if len(bad_columns) > 20 else "")
        )
    return x


def normalize_predicted_attack_type(attack_type: str) -> str:
    if attack_type in {"Infiltration", "Heartbleed"}:
        return "Other"
    return attack_type


def _predict_joblib_model(model, label_encoder, x_scaled) -> tuple[list[str], list[float | None]]:
    encoded_predictions = model.predict(x_scaled)
    attack_type_predictions = [
        normalize_predicted_attack_type(value)
        for value in label_encoder.inverse_transform(encoded_predictions.astype(int)).tolist()
    ]

    if hasattr(model, "predict_proba"):
        proba = model.predict_proba(x_scaled)
        probabilities: list[float | None] = proba.max(axis=1).astype(float).tolist()
    else:
        probabilities = [None] * len(attack_type_predictions)
    return attack_type_predictions, probabilities


def _predict_pytorch_model(artifacts: dict[str, Any], x_scaled) -> tuple[list[str], list[float]]:
    try:
        from .pytorch_mlp import predict_pytorch_mlp
    except ImportError:
        try:
            from pytorch_mlp import predict_pytorch_mlp
        except ImportError as exc:
            raise RuntimeError(
                "PyTorch не встановлено. Встановіть залежності командою: pip install -r requirements.txt"
            ) from exc

    encoded_predictions, probabilities = predict_pytorch_mlp(
        x_scaled,
        model_path=artifacts["model_path"],
        metadata_path=artifacts["metadata_path"],
    )
    attack_type_predictions = [
        normalize_predicted_attack_type(value)
        for value in artifacts["label_encoder"].inverse_transform(encoded_predictions.astype(int)).tolist()
    ]
    return attack_type_predictions, probabilities.astype(float).tolist()


def predict_file_with_timing(
    file_path: str | Path,
    preview_feature_count: int = 10,
    model_name: str | None = DEFAULT_MODEL_KEY,
    model_key: str | None = None,
) -> dict[str, Any]:
    """Повертає multiclass-прогноз attack_type, похідний Normal/Anomaly label і час аналізу."""
    start_time = time.perf_counter()
    artifacts = load_artifacts(model_name=model_name, model_key=model_key)

    original_df = clean_column_names(_read_input_file(file_path))
    if original_df.empty:
        raise ValueError("Файл не містить рядків для аналізу.")

    x = _prepare_features(original_df, artifacts["feature_columns"])
    x_scaled = artifacts["scaler"].transform(x)
    if artifacts["model_type"] == "pytorch":
        attack_type_predictions, probabilities = _predict_pytorch_model(artifacts, x_scaled)
    else:
        attack_type_predictions, probabilities = _predict_joblib_model(
            artifacts["model"],
            artifacts["label_encoder"],
            x_scaled,
        )

    prediction_labels = ["Normal" if attack_type == "Normal" else "Anomaly" for attack_type in attack_type_predictions]
    predictions = pd.DataFrame(
        {
            "row_id": range(1, len(original_df) + 1),
            "attack_type_prediction": attack_type_predictions,
            "prediction_label": prediction_labels,
            "attack_type_probability": probabilities,
            "model_name": artifacts["model_name"],
        }
    )

    total_time_seconds = time.perf_counter() - start_time
    time_per_record_seconds = total_time_seconds / len(original_df) if len(original_df) else 0.0

    full_results = pd.concat([original_df.reset_index(drop=True), predictions.reset_index(drop=True)], axis=1)
    preview_feature_columns = [
        column
        for column in original_df.columns
        if column.lower() not in IGNORED_INPUT_COLUMNS and column not in PREDICTION_COLUMNS
    ][:preview_feature_count]
    preview_results = pd.concat(
        [
            predictions.reset_index(drop=True),
            original_df[preview_feature_columns].reset_index(drop=True),
        ],
        axis=1,
    )

    return {
        "results": predictions,
        "preview_results": preview_results,
        "full_results": full_results,
        "model_key": artifacts["model_key"],
        "model_name": artifacts["model_name"],
        "total_time_seconds": total_time_seconds,
        "time_per_record_seconds": time_per_record_seconds,
    }


def predict_file(
    file_path: str | Path,
    model_name: str | None = DEFAULT_MODEL_KEY,
    model_key: str | None = None,
) -> pd.DataFrame:
    return predict_file_with_timing(file_path, model_name=model_name, model_key=model_key)["results"]


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Прогнозування типу трафіку для CSV/TXT-файлу")
    parser.add_argument("file_path", help="Шлях до CSV/TXT-файлу з ознаками")
    parser.add_argument(
        "--model",
        choices=list(MODEL_OPTIONS),
        default=DEFAULT_MODEL_KEY,
        help="Multiclass-модель. За замовчуванням використовується Random Forest.",
    )
    args = parser.parse_args()

    prediction_result = predict_file_with_timing(args.file_path, model_name=args.model)
    print(f"Модель: {prediction_result['model_name']}")
    print(prediction_result["results"].head(50))
    print(f"Час аналізу файлу: {prediction_result['total_time_seconds']:.6f} с")
    print(f"Середній час на один запис: {prediction_result['time_per_record_seconds']:.9f} с")
