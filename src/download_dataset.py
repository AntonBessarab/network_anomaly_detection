from __future__ import annotations

import argparse
import sys

try:
    from .utils import RAW_DATA_DIR, configure_utf8_output, ensure_directories, find_csv_files
except ImportError:
    from utils import RAW_DATA_DIR, configure_utf8_output, ensure_directories, find_csv_files


configure_utf8_output()


def print_local_dataset_instruction() -> None:
    print(
        "Помилка: CSV-файли CIC-IDS2017 не знайдено.\n"
        "Покладіть CSV-файли у папку:\n"
        f"  {RAW_DATA_DIR}\n\n"
        "Після цього запустіть:\n"
        "  python src/prepare_data.py --sample 200000\n"
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Перевірка локальних CSV-файлів CIC-IDS2017 у data/raw без завантаження з інтернету"
    )
    parser.parse_args()

    ensure_directories()
    csv_files = find_csv_files(RAW_DATA_DIR)

    if not csv_files:
        print_local_dataset_instruction()
        sys.exit(1)


if __name__ == "__main__":
    main()
