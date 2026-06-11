from __future__ import annotations

from pathlib import Path
import re
import sys
from typing import Iterable

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
MODELS_DIR = PROJECT_ROOT / "models"
REPORTS_DIR = PROJECT_ROOT / "reports"

ATTACK_TYPE_ORDER = [
    "Normal",
    "DDoS",
    "DoS",
    "PortScan",
    "BruteForce",
    "WebAttack",
    "Bot",
    "Other",
]


def configure_utf8_output() -> None:
    """Налаштовує коректний UTF-8 вивід у Windows-консолі."""
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace")
            except Exception:
                pass


def ensure_directories() -> None:
    """Створює стандартні папки проєкту, якщо їх ще немає."""
    for directory in (RAW_DATA_DIR, PROCESSED_DATA_DIR, MODELS_DIR, REPORTS_DIR):
        directory.mkdir(parents=True, exist_ok=True)


def find_csv_files(directory: Path) -> list[Path]:
    return sorted(path for path in directory.rglob("*.csv") if path.is_file())


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(column).strip() for column in df.columns]
    return df


def find_label_column(columns: Iterable[str]) -> str:
    for column in columns:
        if str(column).strip().lower() == "label":
            return str(column)
    raise ValueError("Не знайдено колонку Label або label у датасеті.")


def normalize_label_value(label: object) -> str:
    return str(label).strip()


def normalize_attack_label(label: object) -> str:
    """Зводить різні варіанти написання CIC-IDS2017 label до простого ключа."""
    normalized = normalize_label_value(label).lower()
    return re.sub(r"[^a-z0-9]+", " ", normalized).strip()


def map_attack_type(label: object) -> str:
    """Мапить оригінальні мітки CIC-IDS2017 в укрупнені типи трафіку."""
    simplified = normalize_attack_label(label)

    if "web attack" in simplified:
        return "WebAttack"

    mapping = {
        "benign": "Normal",
        "ddos": "DDoS",
        "dos hulk": "DoS",
        "dos goldeneye": "DoS",
        "dos slowloris": "DoS",
        "dos slowhttptest": "DoS",
        "portscan": "PortScan",
        "ftp patator": "BruteForce",
        "ssh patator": "BruteForce",
        "bot": "Bot",
        "infiltration": "Other",
        "heartbleed": "Other",
    }
    return mapping.get(simplified, "Other")


def instruction_for_missing_dataset() -> str:
    return (
        "CSV-файли CIC-IDS2017 не знайдено.\n"
        "Покладіть CSV-файли у папку data/raw/ або запустіть:\n"
        "  python src/download_dataset.py\n\n"
        "Якщо пряме завантаження недоступне, завантажте датасет вручну:\n"
        "- офіційна сторінка Canadian Institute for Cybersecurity: "
        "https://www.unb.ca/cic/datasets/ids-2017.html\n"
        "- або Kaggle-версія CIC-IDS2017.\n"
    )
