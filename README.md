# Інформаційна система аналізу та виявлення мережевих аномалій

Проєкт для дипломної роботи з аналізу мережевого трафіку на основі датасету CIC-IDS2017.

Система виконує багатокласову класифікацію типів мережевого трафіку за колонкою `attack_type`. Окрема binary-модель не використовується. Поле `Normal / Anomaly` формується автоматично:

```python
prediction_label = "Normal" if attack_type_prediction == "Normal" else "Anomaly"
```

## Класи

Фінальний список класів:

- `Normal`
- `DDoS`
- `DoS`
- `PortScan`
- `BruteForce`
- `WebAttack`
- `Bot`
- `Other`

Класи `Infiltration` та `Heartbleed` об'єднані в `Other`, тому що в CIC-IDS2017 вони мають дуже малу кількість прикладів.

## Моделі

У практичній реалізації залишені тільки:

- `Random Forest` - дефолтна фінальна модель вебзастосунку;
- `SVM` - класична модель для порівняння;
- `MLP` - нейромережева модель для порівняння, реалізована через PyTorch.


## Балансування класів

Для балансування класів використовується тільки `SMOTE`.

Важливо:

- SMOTE застосовується лише до `train`-вибірки;
- SMOTE запускається після `train/test split`;
- `test`-вибірка не змінюється;
- `class_weight` для Random Forest і SVM не використовується, щоб не робити подвійне балансування.

Схема навчання:

```text
prepared_dataset.csv
    -> stratified train/test split
    -> fit scaler тільки на train
    -> transform train і test
    -> SMOTE тільки на train
    -> навчання моделей
    -> оцінка на незміненому test
```

## Встановлення

```bash
cd network_anomaly_detection
pip install -r requirements.txt
```

## Дані

CSV-файли CIC-IDS2017 потрібно покласти в:

```text
data/raw/
```

## Підготовка Даних

```bash
python src/prepare_data.py --sample 200000
```

Після підготовки створюються:

- `data/processed/X.csv`
- `data/processed/y_attack_type.csv`
- `data/processed/prepared_dataset.csv`

`prepared_dataset.csv` містить числові ознаки, `attack_type`, допоміжний `binary_label` для аналітики та `original_label`.

## Навчання

Основна команда:

```bash
python src/train_models.py --sample 200000 --models random_forest svm mlp --epochs 100 --batch-size 512 --learning-rate 0.001 --mlp-patience 20 --smote-ratio 0.3
```

Параметри:

- `--sample 200000` - стратифікована підвибірка для швидшого навчання;
- `--models random_forest svm mlp` - список моделей;
- `--epochs 100` - кількість епох PyTorch MLP;
- `--batch-size 512` - batch size для PyTorch MLP;
- `--learning-rate 0.001` - learning rate для Adam;
- `--mlp-patience 20` - early stopping для MLP за `val_macro_f1`; значення `0` вимикає early stopping;
- `--smote-ratio 0.3` - максимальне збільшення менших класів до `0.3` від найбільшого класу.

## Артефакти Моделей

Після навчання моделі зберігаються в `models/`:

- `models/random_forest_attack_type_model.joblib`
- `models/svm_attack_type_model.joblib`
- `models/mlp_attack_type_model.pt`
- `models/mlp_attack_type_metadata.joblib`
- `models/scaler.joblib`
- `models/feature_columns.joblib`
- `models/attack_type_label_encoder.joblib`

## Звіти

Після навчання звіти зберігаються в `reports/`:

- `reports/model_comparison_attack_type.csv`
- `reports/metrics_random_forest_attack_type.txt`
- `reports/metrics_svm_attack_type.txt`
- `reports/metrics_mlp_attack_type.txt`
- `reports/classification_report_random_forest_attack_type.txt`
- `reports/classification_report_svm_attack_type.txt`
- `reports/classification_report_mlp_attack_type.txt`
- `reports/confusion_matrix_random_forest_attack_type.png`
- `reports/confusion_matrix_svm_attack_type.png`
- `reports/confusion_matrix_mlp_attack_type.png`
- `reports/model_accuracy_attack_type_comparison.png`
- `reports/model_f1_attack_type_comparison.png`
- `reports/model_time_attack_type_comparison.png`
- `reports/attack_type_distribution_before_smote.png`
- `reports/attack_type_distribution_after_smote.png`
- `reports/smote_distribution_report.txt`
- `reports/training_history_mlp.csv`
- `reports/training_curve_mlp_accuracy.png`
- `reports/training_curve_mlp_f1.png`
- `reports/training_curve_mlp_loss.png`

## Вебзастосунок

```bash
streamlit run app.py
```

У вкладці аналізу файлу можна вибрати модель:

- Random Forest;
- SVM;
- MLP.

За замовчуванням використовується `Random Forest`.