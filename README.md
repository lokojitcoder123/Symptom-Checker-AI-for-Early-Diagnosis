# Symptom Checker AI for Early Diagnosis

A beginner-friendly machine-learning project for **MediScan Diagnostics**. Given a few user-selected symptoms, it returns the three most likely condition labels and their model probabilities.

> **Medical disclaimer:** This tool provides preliminary insights only and is **NOT a medical diagnosis**. Consult a qualified doctor. If you have chest pain or shortness of breath, seek medical attention immediately.

## Problem statement

People often want a quick, understandable starting point when they notice symptoms. This project demonstrates a transparent scikit-learn classification pipeline that maps binary symptom inputs to five broad demonstration conditions:

- Common Cold
- Flu
- Allergy
- COVID-like Illness
- Healthy

The output is an educational model estimate, not a clinical decision, triage system, or substitute for professional care.

## Tech stack

- Python 3.10+
- pandas and NumPy for data handling
- scikit-learn for preprocessing, model selection, and classifiers
- matplotlib and seaborn for EDA and evaluation plots
- joblib for model artifacts
- Streamlit for the user interface
- pytest for tests

Versions are pinned in [`requirements.txt`](requirements.txt).

## Folder structure

```text
symptom-checker-ai/
├── app.py
├── requirements.txt
├── README.md
├── data/
│   ├── raw/dataset.csv
│   └── processed/{train.csv,test.csv}
├── models/
│   ├── model.joblib
│   ├── label_encoder.joblib
│   ├── feature_columns.json
│   └── metrics.json
├── notebooks/eda.ipynb
├── reports/
│   ├── model_comparison.csv
│   └── figures/{confusion_matrix.png,feature_influence.png}
├── src/
│   ├── config.py
│   ├── generate_data.py
│   ├── preprocess.py
│   ├── train.py
│   ├── evaluate.py
│   └── predict.py
└── tests/
    ├── conftest.py
    └── test_predict.py
```

## Setup

Windows PowerShell:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

macOS/Linux:

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

The commands below use `python -m ...`, so they should be run from the project root (`C:\Symptom Checker AI` on the development machine).

## Exact pipeline commands

Generate the 3,000-row synthetic fallback dataset:

```bash
python -m src.generate_data
```

Clean, encode, deduplicate, and create a stratified 80/20 split:

```bash
python -m src.preprocess
```

Compare four classifiers with 5-fold stratified cross-validation, tune the strongest model by macro F1, and save the pipeline:

```bash
python -m src.train
```

Evaluate the holdout set and save metrics and figures:

```bash
python -m src.evaluate
```

Run the tests:

```bash
pytest tests/
```

Launch the Streamlit app:

```bash
streamlit run app.py
```

You can also run a command-line prediction after training:

```bash
python -m src.predict fever cough fatigue
```

## Dataset

If a compatible raw CSV is already present at `data/raw/dataset.csv`, the preprocessing script loads it. It supports:

1. The project's fixed 16 binary symptom columns.
2. Kaggle-style `Symptom_1`, `Symptom_2`, ... text symptom slots.
3. A generic CSV with a condition/disease/diagnosis/prognosis target and binary feature columns.

When no dataset is available, `src/generate_data.py` creates the fallback dataset with per-condition symptom probabilities, 8% symptom noise, and 3% label noise. The class distribution is mildly imbalanced (approximately 25% Common Cold, 20% Flu, 20% Allergy, 15% COVID-like Illness, and 20% Healthy).

**The generated dataset is synthetic and for demonstration only. It is not clinical data and must not be used to diagnose, treat, or triage anyone.**

## Results

The current reproducible run used the generated data and removed 860 exact duplicate rows before the stratified split, leaving 2,140 unique rows (1,712 train and 428 test).

### Cross-validation comparison

| Model | Mean CV accuracy | Mean CV macro F1 |
|---|---:|---:|
| Bernoulli Naive Bayes | 0.6472 | 0.6450 |
| Logistic Regression | 0.6449 | 0.6429 |
| Random Forest | 0.5403 | 0.5380 |
| Decision Tree | 0.4212 | 0.4171 |

Bernoulli Naive Bayes was selected because it achieved the best 5-fold mean macro F1. GridSearchCV selected `alpha=0.01` and `binarize=0.0`.

### Holdout metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.6332 |
| Precision (macro) | 0.6470 |
| Recall (macro) | 0.6340 |
| F1 (macro) | 0.6394 |

The full classification report is printed by `src.evaluate.py`; the machine-readable version is saved in `models/metrics.json`. Figures are saved under `reports/figures/`.

These scores describe this synthetic demonstration split only. They are not evidence of real-world medical accuracy or safety.

## Screenshots

Add screenshots after launching the application locally:

- `![Symptom selection screen](reports/screenshots/app-selection.png)`
- `![Top-three result screen](reports/screenshots/app-results.png)`

Screenshots are intentionally not generated or committed because they may depend on the local browser and display environment.

## Limitations

- The fallback data is synthetic and not clinically validated.
- Only 16 symptoms are considered.
- Symptoms are binary; severity, duration, age, medications, medical history, vital signs, and test results are absent.
- Conditions overlap, and model probabilities are not calibrated clinical risk estimates.
- A healthy label means only that the synthetic pattern resembles the Healthy class.
- The model cannot rule out a serious condition.
- A small or biased dataset can produce misleading results.

## Ethical and privacy notes

- This tool is not a diagnosis. Users should consult a qualified clinician.
- It is unsafe to use the output to delay emergency care or make treatment decisions.
- Training data may encode bias; real deployment requires representative, clinically governed data and external validation.
- No user symptom selections or predictions are stored by the Streamlit app.
- The synthetic fallback dataset is not a substitute for privacy-reviewed clinical data.

## Future improvements

- Validate against representative, consented, real clinical data with clinical oversight.
- Add symptom severity, duration, age, and relevant context only after appropriate safety and privacy review.
- Add SHAP or another carefully validated explainability method.
- Expand the symptom vocabulary and support multilingual UI labels.
- Calibrate probabilities and evaluate subgroup fairness, sensitivity, and safety-oriented metrics.
- Add model/version monitoring, audit logs that exclude personal health data, and a formal clinical risk-management process.
