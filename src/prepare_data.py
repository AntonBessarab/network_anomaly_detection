from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

try:
    from .utils import (
        ATTACK_TYPE_ORDER,
        PROCESSED_DATA_DIR,
        RAW_DATA_DIR,
        clean_column_names,
        configure_utf8_output,
        ensure_directories,
        find_csv_files,
        find_label_column,
        instruction_for_missing_dataset,
        map_attack_type,
        normalize_label_value,
    )
except ImportError:
    from utils import (
        ATTACK_TYPE_ORDER,
        PROCESSED_DATA_DIR,
        RAW_DATA_DIR,
        clean_column_names,
        configure_utf8_output,
        ensure_directories,
        find_csv_files,
        find_label_column,
        instruction_for_missing_dataset,
        map_attack_type,
        normalize_label_value,
    )


configure_utf8_output()


def read_csv_file(path: Path) -> pd.DataFrame:
    for encoding in ("utf-8", "latin1"):
        try:
            return pd.read_csv(path, low_memory=False, encoding=encoding)
        except UnicodeDecodeError:
            continue
        except Exception as exc:
            raise RuntimeError(f"Не вдалося прочитати CSV-файл {path}: {exc}") from exc
    raise RuntimeError(f"Не вдалося визначити кодування CSV-файлу {path}")


def read_csv_files(paths: list[Path]) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for path in paths:
        print(f"Читання файлу: {path}", flush=True)
        frames.append(read_csv_file(path))

    if not frames:
        raise RuntimeError(instruction_for_missing_dataset())
    return pd.concat(frames, ignore_index=True)


def stratified_sample(df: pd.DataFrame, sample_size: int | None, label_column: str) -> pd.DataFrame:
    if sample_size is None or sample_size <= 0 or sample_size >= len(df):
        return df.reset_index(drop=True)

    counts = df[label_column].value_counts()
    stratify = df[label_column] if len(counts) > 1 and counts.min() >= 2 else None
    try:
        sampled, _ = train_test_split(
            df,
            train_size=sample_size,
            random_state=42,
            stratify=stratify,
        )
        return sampled.reset_index(drop=True)
    except ValueError as exc:
        print(f"Stratified sampling недоступний ({exc}). Використано випадкову підвибірку.", flush=True)
        return df.sample(n=sample_size, random_state=42).reset_index(drop=True)


def build_binary_label(attack_type: pd.Series) -> pd.Series:
    return attack_type.apply(lambda value: 0 if value == "Normal" else 1).astype(int)


def prepare_dataset(sample: int | None = None) -> pd.DataFrame:
    ensure_directories()
    csv_files = find_csv_files(RAW_DATA_DIR)
    if not csv_files:
        raise FileNotFoundError(instruction_for_missing_dataset())

    df = clean_column_names(read_csv_files(csv_files))
    label_column = find_label_column(df.columns)

    print(f"Початковий розмір датасету: {df.shape}", flush=True)
    df = df.drop_duplicates()
    df = df.replace([np.inf, -np.inf], np.nan)
    df = df.dropna()
    label_column = find_label_column(df.columns)

    df["original_label"] = df[label_column].apply(normalize_label_value)
    df["attack_type"] = df["original_label"].apply(map_attack_type)
    df["binary_label"] = build_binary_label(df["attack_type"])

    numeric_columns = df.select_dtypes(include=[np.number]).columns.tolist()
    numeric_columns = [column for column in numeric_columns if column != "binary_label"]
    if not numeric_columns:
        raise ValueError("Після очищення не залишилося числових ознак для навчання.")

    prepared = df[numeric_columns + ["attack_type", "binary_label", "original_label"]].copy()
    prepared = stratified_sample(prepared, sample, "attack_type")

    x = prepared[numeric_columns]
    y_attack_type = prepared[["attack_type"]]

    PROCESSED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    x.to_csv(PROCESSED_DATA_DIR / "X.csv", index=False)
    y_attack_type.to_csv(PROCESSED_DATA_DIR / "y_attack_type.csv", index=False)
    prepared.to_csv(PROCESSED_DATA_DIR / "prepared_dataset.csv", index=False)

    counts = prepared["attack_type"].value_counts().reindex(ATTACK_TYPE_ORDER, fill_value=0)
    print(f"Підготовлений розмір датасету: {prepared.shape}", flush=True)
    print(f"Кількість рядків: {len(prepared)}", flush=True)
    print(f"Кількість ознак: {len(numeric_columns)}", flush=True)
    print("Класи attack_type:", ", ".join([label for label in ATTACK_TYPE_ORDER if counts[label] > 0]), flush=True)
    print("Розподіл attack_type:", flush=True)
    print(counts.to_string(), flush=True)
    print(f"X.csv: {PROCESSED_DATA_DIR / 'X.csv'}", flush=True)
    print(f"y_attack_type.csv: {PROCESSED_DATA_DIR / 'y_attack_type.csv'}", flush=True)
    print(f"prepared_dataset.csv: {PROCESSED_DATA_DIR / 'prepared_dataset.csv'}", flush=True)
    return prepared


def main() -> None:
    parser = argparse.ArgumentParser(description="Підготовка CIC-IDS2017 для multiclass-класифікації attack_type")
    parser.add_argument("--sample", type=int, default=None, help="Розмір стратифікованої підвибірки")
    args = parser.parse_args()
    prepare_dataset(sample=args.sample)


if __name__ == "__main__":
    main()
