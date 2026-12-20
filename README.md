# Symptom Checker AI for Early Diagnosis

> A beginner-friendly machine-learning project for **MediScan Diagnostics** that turns selected symptoms into the top three **preliminary** condition insights with model probabilities.

> [!WARNING]
> **This tool provides preliminary insights only and is NOT a medical diagnosis.** It must not be used to diagnose, treat, rule out conditions, or delay professional medical care. Consult a qualified doctor for medical concerns. If chest pain or shortness of breath is present, seek medical attention immediately.

## Table of contents

- [Project overview](#project-overview)
- [What the application does](#what-the-application-does)
- [Technology stack](#technology-stack)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Data options and schema](#data-options-and-schema)
- [Training and evaluation workflow](#training-and-evaluation-workflow)
- [Model results](#model-results)
- [Using the Streamlit app](#using-the-streamlit-app)
- [Using the prediction API](#using-the-prediction-api)
- [Generated outputs](#generated-outputs)
- [Testing](#testing)
- [Reproducibility](#reproducibility)
- [Troubleshooting](#troubleshooting)
- [Limitations, ethics, and privacy](#limitations-ethics-and-privacy)
- [Future improvements](#future-improvements)
- [License](#license)

---

## Project overview

People frequently search for a quick explanation of symptoms, but symptoms overlap across many conditions and cannot reliably diagnose illness on their own. This project demonstrates a transparent, educational scikit-learn workflow that converts a small set of binary symptom inputs into probability-ranked condition labels.

The model recognizes these five **demonstration classes**:

| Condition label | Intended demonstration meaning |
|---|---|
| `Common Cold` | Synthetic/common respiratory symptom pattern |
| `Flu` | Synthetic flu-like symptom pattern |
| `Allergy` | Synthetic allergy-like symptom pattern |
| `COVID-like Illness` | Synthetic respiratory pattern with selected COVID-like features |
| `Healthy` | Synthetic low-symptom pattern; **not** proof that a person is healthy |

The application is designed as a learning project—not as a clinical decision-support system. Its results are estimates from the training data and should never be interpreted as clinical probability, certainty, triage advice, or a medical conclusion.

## What the application does

### Included capabilities

- Generates a reproducible **3,000-row synthetic fallback dataset** when no suitable dataset is supplied.
- Accepts a compatible CSV dataset at `data/raw/dataset.csv`.
- Cleans data, normalizes symptom inputs to binary values, removes duplicates, label-encodes conditions, and creates a stratified 80/20 train-test split.
- Compares four classifiers using **5-fold stratified cross-validation**:
  - Logistic Regression
  - Bernoulli Naive Bayes
  - Decision Tree Classifier
  - Random Forest Classifier
- Tunes the best cross-validation candidate with `GridSearchCV` using macro F1.
- Saves the trained scikit-learn pipeline and label encoder with `joblib`.
- Evaluates the held-out test set using accuracy, macro precision, macro recall, and macro F1.
- Creates a confusion matrix and model-specific symptom-influence figure.
- Provides a Streamlit interface that displays a top-three results table and horizontal bar chart.
- Includes pytest coverage for the public prediction function.

### Safety behavior in the Streamlit UI

| Situation | UI behavior |
|---|---|
| Fewer than two symptoms selected | Asks the user to select at least two symptoms before predicting |
| `shortness_of_breath` or `chest_pain` selected | Displays **“Seek medical attention immediately.”** |
| Highest predicted probability is below 50% | Displays **“Results uncertain - please consult a doctor.”** |
| Any prediction is displayed | Repeats the medical disclaimer |
| User submits symptoms | The app contains no code that persists symptom selections or predictions |

---

## Technology stack

| Area | Tools |
|---|---|
| Language | Python 3.10+ |
| Data handling | pandas, NumPy |
| Machine learning | scikit-learn |
| Visualizations | matplotlib, seaborn |
| Model persistence | joblib |
| Web interface | Streamlit |
| Testing | pytest |
| Path handling | `pathlib` |

See [`requirements.txt`](requirements.txt) for the declared dependency versions and compatibility bounds.

---

## Project structure

```text
Symptom-Checker-AI-for-Early-Diagnosis/
├── app.py                         # Streamlit user interface
├── requirements.txt               # Python dependencies
├── README.md                      # Project documentation
├── LICENSE                        # MIT license
├── data/                          # Created/generated locally
│   ├── raw/
│   │   └── dataset.csv            # Input or generated dataset
│   └── processed/
│       ├── train.csv              # Processed training split
│       └── test.csv               # Processed test split
├── models/                        # Created after training/evaluation
│   ├── model.joblib               # Best fitted sklearn pipeline
│   ├── label_encoder.joblib       # Condition-label encoder
│   ├── feature_columns.json       # Exact training feature order
│   └── metrics.json               # Holdout evaluation metrics
├── notebooks/
│   └── eda.ipynb                  # Exploratory data analysis notebook
├── reports/
│   ├── model_comparison.csv       # Cross-validation comparison
│   └── figures/
│       ├── confusion_matrix.png
│       └── feature_influence.png
├── src/
│   ├── __init__.py
│   ├── config.py                  # Central paths, constants, random state
│   ├── generate_data.py           # Synthetic fallback data generator
│   ├── preprocess.py              # Cleaning, encoding, train/test split
│   ├── train.py                   # Model comparison and tuning
│   ├── evaluate.py                # Metrics and report figures
│   └── predict.py                 # Top-three inference function and CLI
└── tests/
    ├── conftest.py
    └── test_predict.py
```

All paths are built with `pathlib`; no project-specific absolute paths are hardcoded in source code.

---

## Quick start

### 1. Clone the repository

```bash
git clone https://github.com/lokojitcoder123/Symptom-Checker-AI-for-Early-Diagnosis.git
cd Symptom-Checker-AI-for-Early-Diagnosis
```

### 2. Create and activate a virtual environment

<details>
<summary><strong>Windows PowerShell</strong></summary>

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

If PowerShell blocks activation, use a process-only policy change and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

</details>

<details>
<summary><strong>Windows Git Bash, macOS, or Linux</strong></summary>

```bash
python -m venv .venv
source .venv/bin/activate
```

</details>

### 3. Install dependencies

```bash
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

### 4. Create data, train, evaluate, and test

Run these commands from the repository root:

```bash
# Use this only when you want the synthetic demonstration dataset.
python -m src.generate_data

# Clean data and create the stratified train/test files.
python -m src.preprocess

# Compare models, tune the strongest candidate, and save models/model.joblib.
python -m src.train

# Evaluate the saved model and create report files.
python -m src.evaluate

# Run automated prediction tests.
pytest tests/
```

### 5. Launch the web application

```bash
streamlit run app.py
```

If the `streamlit` command is unavailable in your shell, use the active Python environment directly:

```bash
python -m streamlit run app.py
```

Streamlit normally opens the app in a browser at `http://localhost:8501`.

> [!IMPORTANT]
> `python -m src.generate_data` always writes to `data/raw/dataset.csv`. Do **not** run it after placing a real or Kaggle dataset at that path unless you intentionally want to replace that file with synthetic data.

---

## Data options and schema

### Option A — Use the synthetic demonstration dataset

The default fallback generator creates 3,000 examples with 16 binary symptoms, five target classes, and `random_state=42`. It applies:

- Condition-specific symptom probability tables
- Approximately **8% symptom-value noise**
- **3% label noise** to create realistic class overlap
- Mild class imbalance:
  - Common Cold: approximately 25%
  - Flu: approximately 20%
  - Allergy: approximately 20%
  - COVID-like Illness: approximately 15%
  - Healthy: approximately 20%

> [!CAUTION]
> Synthetic data is for demonstration and software-learning purposes only. It is not clinical data and must not be used for diagnosis, treatment, patient triage, medical validation, or safety claims.

### Option B — Use a Kaggle or other compatible dataset

The preferred external source is Kaggle’s **Disease Symptom Prediction** dataset. Save a compatible CSV as:

```text
data/raw/dataset.csv
```

Then **skip** `python -m src.generate_data` and continue with:

```bash
python -m src.preprocess
python -m src.train
python -m src.evaluate
```

The preprocessing module supports these layouts:

| Dataset layout | What the code expects |
|---|---|
| Fixed project schema | All 16 configured binary symptom columns plus a target column |
| Kaggle-style symptom slots | `Symptom_1`, `Symptom_2`, … text columns plus a target column |
| Generic binary schema | Binary feature columns plus a supported target column |

The target column is found case-insensitively using one of: `condition`, `disease`, `diagnosis`, or `prognosis`.

### Configured symptom vocabulary

The synthetic dataset and default app use these binary features:

| | | | |
|---|---|---|---|
| `fever` | `cough` | `sore_throat` | `runny_nose` |
| `sneezing` | `headache` | `body_ache` | `fatigue` |
| `chills` | `shortness_of_breath` | `loss_of_smell` | `loss_of_taste` |
| `nausea` | `itchy_eyes` | `chest_pain` | `diarrhea` |

During preprocessing, compatible symptom inputs are converted to binary values:

- `0`, `no`, `false`, `absent`, and missing values become `0`
- Positive numeric values, `1`, `yes`, `true`, and `present` become `1`
- Unsupported non-binary values raise a clear `ValueError`

### Preprocessing steps

`src/preprocess.py` performs the following operations:

1. Reads `data/raw/dataset.csv`.
2. Removes fully empty and unnamed columns.
3. Detects the target column and supported feature layout.
4. Normalizes symptom values to binary `0`/`1` features.
5. Removes rows with missing condition labels.
6. Removes exact duplicate feature-plus-condition rows.
7. Label-encodes conditions with `LabelEncoder` and saves `models/label_encoder.joblib`.
8. Creates a stratified **80/20** train-test split with `random_state=42`.
9. Saves `data/processed/train.csv`, `data/processed/test.csv`, and the exact feature order in `models/feature_columns.json`.

For a valid top-three predictor, the dataset must have at least three classes, with at least two rows in every class.

---

## Training and evaluation workflow

### Model comparison

`src/train.py` evaluates each baseline with a 5-fold `StratifiedKFold` splitter (`shuffle=True`, `random_state=42`). Both mean cross-validation accuracy and macro F1 are reported.

The selection criterion is **mean cross-validation macro F1**, not accuracy alone. Macro F1 treats all classes equally, which is useful when class sizes differ.

```text
Raw CSV
  → preprocessing and stratified split
  → 5-fold baseline comparison
  → select highest mean macro F1
  → GridSearchCV on the selected pipeline
  → save best fitted model
  → holdout evaluation and figures
```

### Hyperparameter tuning

The winning model is wrapped in an sklearn `Pipeline` and tuned with `GridSearchCV` using:

```python
scoring="f1_macro"
```

Search grids are deliberately small and beginner-friendly. Examples include Logistic Regression regularization, Naive Bayes smoothing, Decision Tree depth/leaf size, and Random Forest tree count/depth/leaf size.

### Evaluation outputs

`src/evaluate.py` loads the saved model and evaluates it on the held-out test split. It produces:

- Accuracy
- Macro precision
- Macro recall
- Macro F1
- A text classification report
- `reports/figures/confusion_matrix.png`
- `reports/figures/feature_influence.png`
- `reports/model_comparison.csv`
- `models/metrics.json`

The symptom-influence plot adapts to the selected estimator:

| Selected estimator type | Displayed influence measure |
|---|---|
| Random Forest | `feature_importances_` |
| Logistic Regression | Mean absolute coefficients |
| Bernoulli Naive Bayes | Range of class log-probabilities per symptom |

Feature influence is descriptive of the fitted demonstration model. It does **not** establish clinical causality or medical relevance.

---

## Model results

The following results come from the reproducible run using the generated synthetic dataset.

### Data split summary

| Item | Value |
|---|---:|
| Generated rows | 3,000 |
| Exact duplicates removed during preprocessing | 860 |
| Unique rows after cleaning | 2,140 |
| Training rows | 1,712 |
| Held-out test rows | 428 |
| Binary symptom features | 16 |
| Random state | 42 |

### Five-fold cross-validation comparison

| Model | Mean CV accuracy | Accuracy std. dev. | Mean CV macro F1 | Macro F1 std. dev. |
|---|---:|---:|---:|---:|
| **Bernoulli Naive Bayes** | **0.6472** | 0.0263 | **0.6450** | 0.0249 |
| Logistic Regression | 0.6449 | 0.0336 | 0.6429 | 0.0316 |
| Random Forest | 0.5403 | 0.0217 | 0.5380 | 0.0190 |
| Decision Tree | 0.4212 | 0.0240 | 0.4171 | 0.0244 |

### Selected model

**Bernoulli Naive Bayes** was selected because it achieved the highest mean 5-fold cross-validation macro F1 score.

```text
Best GridSearchCV macro F1: 0.6458
Best parameters:
  classifier__alpha: 0.01
  classifier__binarize: 0.0
```

### Holdout test metrics

| Metric | Score |
|---|---:|
| Accuracy | 0.6332 |
| Precision (macro) | 0.6470 |
| Recall (macro) | 0.6340 |
| F1 (macro) | 0.6394 |

### Holdout classification report

| Condition | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| Allergy | 0.606 | 0.606 | 0.606 | 71 |
| COVID-like Illness | 0.671 | 0.586 | 0.626 | 87 |
| Common Cold | 0.580 | 0.628 | 0.603 | 121 |
| Flu | 0.651 | 0.683 | 0.667 | 101 |
| Healthy | 0.727 | 0.667 | 0.696 | 48 |

> [!NOTE]
> These scores measure performance on a synthetic, internal holdout split only. They do **not** demonstrate clinical accuracy, diagnostic utility, calibration, safety, validity on real patient data, or suitability for deployment.

### Screenshot placeholders

Add screenshots after running the application locally. Suggested paths are listed below so the README can later embed them without restructuring.

```markdown
<!-- Suggested screenshot 1: reports/screenshots/symptom-selection.png -->
<!-- Suggested screenshot 2: reports/screenshots/top-three-results.png -->
```

---

## Using the Streamlit app

Launch the app after training:

```bash
streamlit run app.py
```

1. Select at least two symptoms from the multiselect control.
2. Review the emergency warning if chest pain or shortness of breath is selected.
3. Click **Check Symptoms**.
4. Review the horizontal top-three chart and table.
5. Treat the output only as a preliminary model result, then consult a qualified clinician for medical guidance.

The app caches model loading with `st.cache_resource` to avoid reloading files on every interaction. It does not write selected symptoms or result values to project files, a database, or an external service.

---

## Using the prediction API

The primary inference function is:

```python
predict_top3(symptoms: list[str]) -> list[tuple[str, float]]
```

Example:

```python
from src.predict import predict_top3

results = predict_top3(["fever", "cough", "fatigue"])
for condition, probability in results:
    print(f"{condition}: {probability:.1%}")
```

Example output from the saved synthetic-data model:

```text
Flu: 37.0%
Common Cold: 30.7%
COVID-like Illness: 19.3%
```

### API behavior

| Input behavior | Result |
|---|---|
| Uses spaces, hyphens, or underscores | Symptom names are normalized, for example `sore throat` → `sore_throat` |
| Valid list of known symptom strings | Builds an input vector in the exact saved training-column order |
| Unknown symptom | Raises a clear `ValueError` listing available symptom names |
| Empty list | Returns a top-three result for an all-zero symptom vector |
| Non-list or non-string values | Raises `TypeError` |
| More than three condition classes | Returns the three highest values from `predict_proba`, sorted descending |

Command-line usage:

```bash
python -m src.predict fever cough fatigue
```

> [!TIP]
> The Streamlit app deliberately requires at least two selected symptoms for a more useful user experience. The lower-level Python API supports an empty list so callers can explicitly handle that edge case.

---

## Generated outputs

Run the pipeline before expecting these files locally:

| File | Created by | Purpose |
|---|---|---|
| `data/raw/dataset.csv` | `src.generate_data` | Synthetic source data, if used |
| `data/processed/train.csv` | `src.preprocess` | Stratified training data |
| `data/processed/test.csv` | `src.preprocess` | Stratified held-out data |
| `models/model.joblib` | `src.train` | Fitted best sklearn pipeline |
| `models/label_encoder.joblib` | `src.preprocess` | Condition label mapping |
| `models/feature_columns.json` | `src.preprocess` | Training feature order used by inference |
| `reports/model_comparison.csv` | `src.train` | Cross-validation results for all models |
| `models/metrics.json` | `src.evaluate` | Machine-readable holdout metrics |
| `reports/figures/confusion_matrix.png` | `src.evaluate` | Test-set confusion matrix |
| `reports/figures/feature_influence.png` | `src.evaluate` | Global symptom-influence visualization |

---

## Testing

Run the complete test suite from the repository root after training:

```bash
pytest tests/ -q
```

The current test module verifies that:

- `predict_top3` returns exactly three items.
- Returned probabilities are floats between `0` and `1`.
- Top-three probabilities are sorted in descending order.
- An unknown symptom raises `ValueError`.
- An empty symptom list is handled gracefully.

Expected result for the current project tests:

```text
5 passed
```

---

## Reproducibility

The project uses a fixed `random_state=42` across synthetic generation, train-test splitting, model configuration, and cross-validation splitting where applicable.

To reproduce the documented synthetic-data results as closely as possible:

```bash
python -m src.generate_data
python -m src.preprocess
python -m src.train
python -m src.evaluate
pytest tests/ -q
```

Results can change when you use a different source dataset, modify feature definitions, upgrade dependencies, or change the model search space. Always report the data source, preprocessing version, metrics, and environment when comparing experiments.

---

## Troubleshooting

### `ModuleNotFoundError: No module named 'src'`

Run commands from the repository root and use module syntax:

```bash
python -m src.train
```

Avoid executing a source file directly from inside `src/`, such as `python src/train.py`.

### `FileNotFoundError` for model artifacts

Train the project before using the API or app:

```bash
python -m src.generate_data
python -m src.train
```

`src.train` automatically runs preprocessing if processed train/test data is missing.

### `ValueError` for an unknown symptom

Use one of the saved model features. For the default synthetic model, see the [configured symptom vocabulary](#configured-symptom-vocabulary). The error message also lists accepted symptom names.

### Custom dataset fails preprocessing

Check that the CSV:

- Is saved as `data/raw/dataset.csv`.
- Contains a supported target column (`condition`, `disease`, `diagnosis`, or `prognosis`).
- Has at least three classes.
- Has at least two records in every class.
- Uses supported binary columns or Kaggle-style `Symptom_1`, `Symptom_2`, … columns.

### Streamlit command is not found

Verify that the virtual environment is active, then run:

```bash
python -m streamlit run app.py
```

---

## Limitations, ethics, and privacy

### Key limitations

- The fallback data is synthetic and not clinically validated.
- Only 16 binary symptoms are included in the default schema.
- The model lacks symptom severity, duration, onset, age, sex, pregnancy status, comorbidities, medications, vital signs, examination findings, laboratory results, and medical history.
- The five labels are broad synthetic categories, not comprehensive diagnoses.
- Conditions share symptoms, so a model may confidently assign an incorrect class.
- The displayed values are model outputs, not calibrated clinical risk estimates.
- The `Healthy` label does not prove that a person is healthy.
- The application cannot rule out serious illness, including emergencies.
- A model trained on narrow or biased data can amplify data bias and produce inequitable results.

### Responsible-use requirements

- Never use this project to replace professional assessment, emergency care, or treatment decisions.
- Never claim clinical accuracy based on the included synthetic metrics.
- Do not use the synthetic dataset for health research, patient-facing clinical deployment, or medical advice.
- Any real-world use would require appropriate consent, privacy review, clinical governance, representative data, external validation, probability calibration, fairness evaluation, safety testing, monitoring, and regulatory review.

### Privacy

The Streamlit code does not persist user selections or predictions. However, users should still avoid entering personally identifiable or sensitive health information into demonstration software unless its hosting, logging, and privacy controls are understood and approved.

---

## Future improvements

- Train and externally validate with representative, consented, clinically governed data.
- Expand the symptom vocabulary and add carefully reviewed contextual features such as severity and duration.
- Add probability calibration and uncertainty evaluation.
- Add transparent, clinically reviewed explanations (for example, SHAP) with safeguards against overinterpretation.
- Evaluate model quality across demographic and clinical subgroups.
- Add multilingual labels and accessible UI improvements.
- Add robust experiment tracking, model versioning, data governance, monitoring, and clinical risk-management processes.
- Create a clinician-reviewed escalation workflow instead of relying on fixed symptom warnings alone.

---

## License

This project is available under the [MIT License](LICENSE).
