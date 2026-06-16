from __future__ import annotations

import importlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

import src.predict as predict_module
import src.utils as utils_module


st.set_page_config(page_title="Network Anomaly Detection System", layout="wide")

utils_module = importlib.reload(utils_module)
predict_module = importlib.reload(predict_module)

ATTACK_TYPE_ORDER = utils_module.ATTACK_TYPE_ORDER
MODELS_DIR = utils_module.MODELS_DIR
PROCESSED_DATA_DIR = utils_module.PROCESSED_DATA_DIR
PROJECT_ROOT = utils_module.PROJECT_ROOT
REPORTS_DIR = utils_module.REPORTS_DIR
DEFAULT_MODEL_KEY = predict_module.DEFAULT_MODEL_KEY
MODEL_OPTIONS = predict_module.MODEL_OPTIONS
predict_file_with_timing = predict_module.predict_file_with_timing


@st.cache_data(show_spinner=False)
def load_prepared_dataset_summary(dataset_path: str) -> dict[str, object]:
    labels = pd.read_csv(dataset_path, usecols=lambda column: column == "attack_type")
    if "attack_type" not in labels.columns:
        return {"rows": int(len(labels)), "normal": 0, "anomaly": 0, "attack_counts": {}, "has_attack_type": False}

    attack_type = labels["attack_type"].replace({"Infiltration": "Other", "Heartbleed": "Other"})
    attack_counts = attack_type.value_counts().to_dict()
    normal_count = int(attack_counts.get("Normal", 0))
    return {
        "rows": int(len(labels)),
        "normal": normal_count,
        "anomaly": int(len(labels) - normal_count),
        "attack_counts": {attack_type: int(attack_counts.get(attack_type, 0)) for attack_type in ATTACK_TYPE_ORDER},
        "has_attack_type": True,
    }


def model_artifact_exists(model_key: str) -> bool:
    option = MODEL_OPTIONS[model_key]
    common_exists = (
        (MODELS_DIR / "scaler.joblib").exists()
        and (MODELS_DIR / "feature_columns.joblib").exists()
        and (MODELS_DIR / "attack_type_label_encoder.joblib").exists()
    )
    model_exists = (MODELS_DIR / option["artifact"]).exists()
    if option["type"] == "pytorch":
        model_exists = model_exists and (MODELS_DIR / str(option["metadata"])).exists()
    return common_exists and model_exists


def build_bar_chart(labels: list[str], values: list[int], title: str, ylabel: str = "Кількість"):
    fig, ax = plt.subplots(figsize=(max(5, min(11, len(labels) * 0.8)), 4.4))
    ax.bar(labels, values, color="#33658a")
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Клас")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(axis="y", alpha=0.25)
    fig.tight_layout()
    return fig


def build_binary_chart(normal_count: int, anomaly_count: int):
    return build_bar_chart(["Normal", "Anomaly"], [normal_count, anomaly_count], "Normal / Anomaly")


def build_attack_type_chart(series: pd.Series):
    counts = series.value_counts().reindex(ATTACK_TYPE_ORDER, fill_value=0)
    return build_bar_chart(counts.index.tolist(), counts.values.tolist(), "Розподіл типів трафіку")


def run_training_command(command: list[str]) -> tuple[int, str, float]:
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    started = time.perf_counter()
    process = subprocess.Popen(
        command,
        cwd=PROJECT_ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
        bufsize=1,
        env=env,
    )

    log_lines: list[str] = []
    status_box = st.empty()
    log_box = st.empty()
    if process.stdout is not None:
        for line in process.stdout:
            log_lines.append(line)
            elapsed = time.perf_counter() - started
            status_box.info(f"{line.strip()} | Минуло: {elapsed:.1f} с")
            log_box.code("".join(log_lines[-30:]), language="text")

    return_code = process.wait()
    elapsed = time.perf_counter() - started
    return return_code, "".join(log_lines), elapsed


def render_file_analysis_tab() -> None:
    st.subheader("Аналіз файлу")
    st.write(
        "Система виконує багатокласову класифікацію типу мережевого трафіку. "
        "Клас Normal означає нормальний трафік, усі інші класи автоматично вважаються Anomaly."
    )

    model_keys = list(MODEL_OPTIONS)
    selected_model_key = st.selectbox(
        "Модель класифікації типу трафіку",
        options=model_keys,
        index=model_keys.index(DEFAULT_MODEL_KEY),
        key="analysis_model_key",
        format_func=lambda key: (
            MODEL_OPTIONS[key]["display_name"]
            if model_artifact_exists(key)
            else f"{MODEL_OPTIONS[key]['display_name']} (не навчена)"
        ),
    )

    uploaded_file = st.file_uploader("Завантажте CSV або TXT-файл", type=["csv", "txt"], key="analysis_upload")
    if st.button("Запустити аналіз", type="primary", disabled=uploaded_file is None, key="analysis_run_button"):
        if uploaded_file is None:
            st.error("Спочатку завантажте файл для аналізу.")
            return

        suffix = Path(uploaded_file.name).suffix or ".csv"
        with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as temp_file:
            temp_file.write(uploaded_file.getbuffer())
            temp_path = Path(temp_file.name)

        try:
            prediction_result = predict_file_with_timing(temp_path, model_name=selected_model_key)
            results = prediction_result["results"]
            preview_results = prediction_result["preview_results"]
            full_results = prediction_result["full_results"]

            total_records = len(results)
            normal_count = int((results["prediction_label"] == "Normal").sum())
            anomaly_count = int((results["prediction_label"] == "Anomaly").sum())
            anomaly_percent = (anomaly_count / total_records * 100) if total_records else 0.0

            st.info(f"Модель: {prediction_result['model_name']}")

            metric_cols = st.columns(4)
            metric_cols[0].metric("Кількість записів", total_records)
            metric_cols[1].metric("Normal", normal_count)
            metric_cols[2].metric("Anomaly", anomaly_count)
            metric_cols[3].metric("Відсоток аномалій", f"{anomaly_percent:.2f}%")

            time_cols = st.columns(2)
            time_cols[0].metric("Час аналізу файлу", f"{prediction_result['total_time_seconds']:.6f} с")
            time_cols[1].metric(
                "Середній час на один запис",
                f"{prediction_result['time_per_record_seconds']:.9f} с",
            )

            if anomaly_count > 0:
                st.warning("Виявлено аномальний мережевий трафік.")
            else:
                st.success("Аномалій не виявлено. Усі записи належать до Normal.")

            chart_cols = st.columns(2)
            with chart_cols[0]:
                st.pyplot(build_binary_chart(normal_count, anomaly_count))
            with chart_cols[1]:
                st.pyplot(build_attack_type_chart(results["attack_type_prediction"]))

            st.subheader("Перші 50 результатів")
            st.dataframe(preview_results.head(50), width="stretch")
            st.download_button(
                "Завантажити результати CSV",
                data=full_results.to_csv(index=False).encode("utf-8-sig"),
                file_name=f"network_anomaly_results_{prediction_result['model_key']}.csv",
                mime="text/csv",
                key="analysis_download_results",
            )
        except Exception as exc:
            st.error(str(exc))
        finally:
            temp_path.unlink(missing_ok=True)


def render_training_tab() -> None:
    st.subheader("Навчання моделей")
    dataset_path = PROCESSED_DATA_DIR / "prepared_dataset.csv"
    if not dataset_path.exists():
        st.error("data/processed/prepared_dataset.csv не знайдено. Спочатку запустіть підготовку даних.")
        st.code("python src/prepare_data.py --sample 200000", language="bash")
        return

    try:
        summary = load_prepared_dataset_summary(str(dataset_path))
        cols = st.columns(4)
        cols[0].metric("prepared_dataset.csv", "є")
        cols[1].metric("Кількість рядків", summary["rows"])
        cols[2].metric("Normal", summary["normal"])
        cols[3].metric("Anomaly", summary["anomaly"])
        if summary["has_attack_type"]:
            st.pyplot(
                build_bar_chart(
                    list(summary["attack_counts"].keys()),
                    list(summary["attack_counts"].values()),
                    "Розподіл attack_type у prepared_dataset.csv",
                )
            )
        else:
            st.warning("У prepared_dataset.csv немає attack_type. Перезапустіть python src/prepare_data.py --sample 200000")
    except Exception as exc:
        st.warning(f"Не вдалося прочитати summary prepared_dataset.csv: {exc}")

    sample_options = {"100000": 100000, "200000": 200000, "Повний датасет": None}
    form_cols = st.columns(4)
    sample_choice = form_cols[0].selectbox("Sample size", list(sample_options.keys()), index=1, key="training_sample")
    sample_size = sample_options[sample_choice]
    epochs = form_cols[1].number_input("Epochs для PyTorch MLP", min_value=1, max_value=500, value=100, step=10)
    batch_size = form_cols[2].number_input("Batch size", min_value=32, max_value=8192, value=512, step=32)
    learning_rate = form_cols[3].number_input(
        "Learning rate",
        min_value=0.0001,
        max_value=0.1,
        value=0.001,
        step=0.0001,
        format="%.4f",
    )

    mlp_patience = st.number_input(
        "mlp_patience",
        min_value=0,
        max_value=200,
        value=20,
        step=1,
        help="0 вимикає early stopping. За замовчуванням MLP зупиняється, якщо val_macro_f1 не покращується 20 епох.",
    )
    with st.expander("Додаткові параметри"):
        smote_ratio = st.number_input(
            "smote_ratio",
            min_value=0.05,
            max_value=1.0,
            value=0.3,
            step=0.05,
            help="SMOTE застосовується тільки до train-вибірки після train/test split.",
        )

    if sample_size is None:
        st.warning("Обрано повний датасет. Навчання може бути довгим.")

    cols = st.columns(3)
    train_random_forest = cols[0].checkbox("Random Forest", value=True, key="training_random_forest")
    train_svm = cols[1].checkbox("SVM", value=True, key="training_svm")
    train_mlp = cols[2].checkbox("MLP", value=True, key="training_mlp")

    selected_models: list[str] = []
    if train_random_forest:
        selected_models.append("random_forest")
    if train_svm:
        selected_models.append("svm")
    if train_mlp:
        selected_models.append("mlp")

    if "random_forest" not in selected_models:
        st.warning("Random Forest є дефолтною фінальною моделлю для вебзастосунку. Бажано навчити її також.")

    if st.button("Запустити навчання", type="primary", disabled=not selected_models, key="training_run_button"):
        command = [
            sys.executable,
            "src/train_models.py",
            "--models",
            *selected_models,
            "--epochs",
            str(int(epochs)),
            "--batch-size",
            str(int(batch_size)),
            "--learning-rate",
            str(float(learning_rate)),
            "--mlp-patience",
            str(int(mlp_patience)),
            "--smote-ratio",
            str(float(smote_ratio)),
        ]
        if sample_size is not None:
            command.extend(["--sample", str(sample_size)])

        st.write("Команда навчання:")
        st.code(" ".join(command), language="bash")
        with st.spinner("Навчання моделей триває..."):
            return_code, logs, elapsed = run_training_command(command)

        with st.expander("Логи навчання", expanded=True):
            st.code(logs or "Логи відсутні.", language="text")

        if return_code == 0:
            st.success(f"Навчання завершено за {elapsed:.2f} с.")
            st.info(f"Моделі: {MODELS_DIR}")
            st.info(f"Звіти: {REPORTS_DIR}")
            metadata_path = MODELS_DIR / "mlp_attack_type_metadata.joblib"
            if "mlp" in selected_models and metadata_path.exists():
                metadata = joblib.load(metadata_path)
                st.info(
                    "Best MLP checkpoint: "
                    f"epoch {metadata.get('best_epoch')} | "
                    f"{metadata.get('best_selection_metric', 'val_macro_f1')}="
                    f"{float(metadata.get('best_val_macro_f1', 0.0)):.6f}"
                )
        else:
            st.error(f"Навчання завершилося з помилкою. Код повернення: {return_code}")


def render_comparison_tab() -> None:
    st.subheader("Порівняння multiclass-моделей")
    comparison_path = REPORTS_DIR / "model_comparison_attack_type.csv"
    if not comparison_path.exists():
        st.info("Звіт порівняння ще не створено.")
        st.code(
            "python src/train_models.py --sample 200000 --models random_forest svm mlp "
            "--epochs 100 --batch-size 512 --learning-rate 0.001 --mlp-patience 20 --smote-ratio 0.3",
            language="bash",
        )
        return

    comparison = pd.read_csv(comparison_path)
    st.dataframe(comparison, width="stretch")

    if {"model", "accuracy", "macro_f1_score", "weighted_f1_score"}.issubset(comparison.columns):
        chart_cols = st.columns(3)
        with chart_cols[0]:
            st.subheader("Accuracy")
            st.bar_chart(comparison.set_index("model")["accuracy"])
        with chart_cols[1]:
            st.subheader("Macro F1")
            st.bar_chart(comparison.set_index("model")["macro_f1_score"])
        with chart_cols[2]:
            st.subheader("Weighted F1")
            st.bar_chart(comparison.set_index("model")["weighted_f1_score"])

    for image_path in [
        REPORTS_DIR / "model_accuracy_attack_type_comparison.png",
        REPORTS_DIR / "model_f1_attack_type_comparison.png",
        REPORTS_DIR / "model_time_attack_type_comparison.png",
        REPORTS_DIR / "attack_type_distribution_before_smote.png",
        REPORTS_DIR / "attack_type_distribution_after_smote.png",
        REPORTS_DIR / "training_curve_mlp_accuracy.png",
        REPORTS_DIR / "training_curve_mlp_f1.png",
        REPORTS_DIR / "training_curve_mlp_loss.png",
    ]:
        if image_path.exists():
            st.image(str(image_path), width="stretch")

    history_path = REPORTS_DIR / "training_history_mlp.csv"
    if history_path.exists():
        st.subheader("Історія навчання MLP")
        st.dataframe(pd.read_csv(history_path), width="stretch")

    smote_report = REPORTS_DIR / "smote_distribution_report.txt"
    if smote_report.exists():
        st.subheader("SMOTE distribution report")
        st.code(smote_report.read_text(encoding="utf-8"), language="text")

    st.subheader("Confusion Matrix")
    confusion_matrices = [
        ("Random Forest", REPORTS_DIR / "confusion_matrix_random_forest_attack_type.png"),
        ("SVM", REPORTS_DIR / "confusion_matrix_svm_attack_type.png"),
        ("MLP", REPORTS_DIR / "confusion_matrix_mlp_attack_type.png"),
    ]
    cols = st.columns(2)
    for index, (title, image_path) in enumerate(confusion_matrices):
        if image_path.exists():
            with cols[index % 2]:
                st.image(str(image_path), caption=title, width="stretch")

    st.subheader("Classification Report")
    report_files = [
        ("Random Forest", REPORTS_DIR / "classification_report_random_forest_attack_type.txt"),
        ("SVM", REPORTS_DIR / "classification_report_svm_attack_type.txt"),
        ("MLP", REPORTS_DIR / "classification_report_mlp_attack_type.txt"),
    ]
    for title, report_path in report_files:
        if report_path.exists():
            with st.expander(title):
                st.code(report_path.read_text(encoding="utf-8"), language="text")


def render_about_tab() -> None:
    st.subheader("Про систему")
    st.write(
        "У системі використовується багатокласова класифікація типів мережевого трафіку. "
        "Для врахування дисбалансу класів застосовано метод SMOTE, який використовується лише "
        "для навчальної вибірки після train/test split. Основною моделлю є Random Forest, "
        "а SVM і MLP використовуються для порівняння. Нейромережева модель MLP реалізована засобами PyTorch."
    )
    st.write("Фінальні класи: Normal, DDoS, DoS, PortScan, BruteForce, WebAttack, Bot, Other.")
    st.write("Infiltration та Heartbleed об'єднані в Other через дуже малу кількість прикладів.")
    st.write(
        "LSTM, Autoencoder, Isolation Forest, undersampling і режим без балансування не використовуються "
        "у фінальній програмній реалізації."
    )
    st.write("Normal / Anomaly формується автоматично: Normal -> Normal, будь-який інший клас -> Anomaly.")


st.title("Network Anomaly Detection System")
st.write(
    "Інформаційна система аналізу мережевого трафіку та виявлення аномалій "
    "методами машинного навчання."
)

analysis_tab, training_tab, comparison_tab, about_tab = st.tabs(
    ["Аналіз файлу", "Навчання моделей", "Порівняння моделей", "Про систему"]
)

with analysis_tab:
    render_file_analysis_tab()
with training_tab:
    render_training_tab()
with comparison_tab:
    render_comparison_tab()
with about_tab:
    render_about_tab()
