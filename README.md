# Codveda Data Science Internship Portfolio

[![CI](https://github.com/Eslammohammedd/Codveda-Technologies-Data-Science-Intern/actions/workflows/ci.yml/badge.svg)](https://github.com/Eslammohammedd/Codveda-Technologies-Data-Science-Intern/actions/workflows/ci.yml)

## Project Overview

This repository contains the end-to-end deliverables for the **Codveda Technology Data Science Internship**, organized across three progressive levels (Basic, Intermediate, and Advanced) alongside reusable, leakage-free `scikit-learn` pipelines, an inference CLI, and automated `pytest` checks.

---

## Problem Statement

Real-world data science workflows require reproducible preprocessing, leak-free model validation, and self-contained model serialization. Early notebook drafts often fit scalers, imputers, or TF-IDF vectorizers on the full dataset before `train_test_split`, or overwrite a shared `scaler.pkl` across tasks. This repository addresses those engineering issues while keeping every internship task structured and easy to inspect.

---

## Features

- **Three-Tier Portfolio**: Web scraping, data cleaning, exploratory data analysis (EDA), regression, classification, clustering, time-series forecasting, NLP sentiment classification, and neural network scaffolding.
- **Leakage-Free ML Pipelines (`src/pipelines.py`)**: Reusable `scikit-learn` `Pipeline` and `ColumnTransformer` workflows for regression, stratified classification, and TF-IDF NLP classification.
- **Chronological Time-Series Validation**: Seasonal `SARIMAX` evaluation using strict time-ordered holdout splits without shuffling.
- **Self-Contained Inference (`inference.py`)**: Predicts Iris species from `classification_pipeline.pkl` with graceful fallback to legacy `classifier_svm.pkl` + `scaler.pkl` artifacts and explicit `FileNotFoundError` handling.
- **Automated Testing & CI**: `pytest` unit tests covering datasets, zero-leakage guarantees, pipeline outputs, time-series splits, and inference behavior via GitHub Actions.

---

## Technologies

- **Language**: Python 3.12
- **Data & Numerics**: `pandas`, `numpy`
- **Machine Learning**: `scikit-learn`, `joblib`
- **Time Series & NLP**: `statsmodels` (`SARIMAX`), `nltk`, `TfidfVectorizer`
- **Visualization & Scraping**: `matplotlib`, `seaborn`, `beautifulsoup4`, `requests`
- **Deep Learning (Notebook)**: `tensorflow` / `keras`
- **Testing & CI**: `pytest`, GitHub Actions

---

## Project Structure

```text
Codveda-Technologies-Data-Science-Intern/
├── .github/workflows/ci.yml           # GitHub Actions CI (compileall + pytest)
├── src/
│   ├── __init__.py
│   └── pipelines.py                   # Leakage-free sklearn Pipelines & SARIMAX split
├── level_1_basic/
│   ├── 00_web_scraping.ipynb          # Books to Scrape multi-page scraper
│   ├── 01_data_cleaning.ipynb         # Price cleaning, encoding & imputation
│   ├── 02_eda.ipynb                   # EDA & PDF report generation
│   └── data/, outputs/
├── level_2_intermediate/
│   ├── 01_regression_modeling.ipynb   # House price regression modeling
│   ├── 02_classification.ipynb        # Iris species classification
│   ├── 03_clustering.ipynb            # Customer segmentation (K-Means + PCA)
│   └── data/, models/, outputs/
├── level_3_advanced/
│   ├── 01_time_series.ipynb           # Airline passenger forecasting (ARIMA/SARIMAX)
│   ├── 02_nlp_classification.ipynb    # Sentiment analysis (TF-IDF + NB / LogReg)
│   ├── 03_neural_networks.ipynb       # MNIST digit recognition (TensorFlow/Keras)
│   └── data/, models/, outputs/
├── scripts/
│   ├── fix_regression.py              # Leakage-free regression notebook generator
│   ├── fix_nlp.py                     # Leakage-free NLP notebook generator
│   └── ...                            # Portfolio generation & export utilities
├── tests/
│   └── test_project.py                # Pipeline, zero-leakage, TS, and inference tests
├── docs/                              # Internship task specifications
├── inference.py                       # Iris inference utility
├── requirements.txt                   # Project dependencies
└── README.md                          # Project documentation
```

---

## Installation (Windows)

```powershell
git clone https://github.com/Eslammohammedd/Codveda-Technologies-Data-Science-Intern.git
cd Codveda-Technologies-Data-Science-Intern
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

---

## Usage

### Run Automated Tests
```powershell
python -m pytest tests -v
```

### Run Iris Inference
```powershell
python inference.py
```

### Train a Leakage-Free Pipeline in Python
```python
import pandas as pd
from src.pipelines import train_classification_pipeline

df = pd.read_csv("level_2_intermediate/data/iris.csv")
X = df[["sepal_length", "sepal_width", "petal_length", "petal_width"]]
y = df["species"]
result = train_classification_pipeline(X, y)
print(result["metrics"])
```

---

## Data Leakage Fixes

1. **Split Before Preprocessing (`sklearn.pipeline.Pipeline`)**: `src/pipelines.py`, `scripts/fix_regression.py`, and `scripts/fix_nlp.py` call `train_test_split` *before* fitting `SimpleImputer`, `StandardScaler`, `OneHotEncoder`, or `TfidfVectorizer`. Transformers learn medians, means, variances, and vocabularies strictly from the training fold.
2. **Isolated Pipeline Artifacts**: Regression saves to `level_2_intermediate/models/regression_pipeline.pkl` and classification saves to `level_2_intermediate/models/classification_pipeline.pkl`, eliminating the legacy shared `scaler.pkl` overwrite collision.
3. **Chronological Time-Series Splitting**: `evaluate_time_series_split` splits series strictly by time order (earlier observations for training, trailing holdout window for forecasting with `SARIMAX(order=(1,1,1), seasonal_order=(1,1,1,12))`) with zero random shuffling.

---

## Verified Phase 3 Results (Zero Data Leakage)

- **Regression (`house_prices.csv`, 506 rows):** `R² = 0.8921`, `RMSE = 2.8130`, `MAE = 2.0411`
- **Classification (`iris.csv`, all 3 classes):** `Accuracy = 96.67%`, `Precision = 96.97%`, `Recall = 96.67%`, `Macro-F1 = 96.66%`
- **Time Series (`airline_passengers.csv`, chronological 120/24 split, `SARIMAX(1,1,1)(1,1,1,12)`):** `RMSE = 75.63`, `MAE = 69.90` (improved over old non-seasonal ARIMA `RMSE = 80.66`)
- **NLP (`sentiment_reviews.csv`, 8 classes >=15 samples, 5-fold Stratified CV on Train only):**
  - Old leaked notebook: `21% Acc / 0.08 Macro-F1`
  - Phase 2 baseline (`word TF-IDF + LogReg`): `55.81% Acc / 47.52% Macro-F1` (`CV = 0.5374`)
  - Phase 3 CV winner (`char_wb (3,5) TF-IDF + LinearSVC(balanced)`): **`62.79% Acc / 64.25% Macro-F1`** (`CV = 0.6610`, `+16.73` Macro-F1 pts on untouched test set!)
- **Neural Networks (`03_neural_networks.ipynb`, TensorFlow `2.21.0`, MNIST `60,000 / 10,000` on Google Colab L4):**
  - Baseline (`lr=0.001, batch=32`, 5 epochs, `29.12s`): **`97.51%` Test Accuracy**, `0.0787` Test Loss
  - Tuned (`lr=0.01, batch=128`, 5 epochs, `20.56s`): `96.94%` Test Accuracy, `0.1177` Test Loss

---

## Honest Task Status Table

| Level | Notebook | Goal | Primary Tools | Status |
| :--- | :--- | :--- | :--- | :--- |
| **L1: Basic** | `00_web_scraping.ipynb` | Scrape book catalog across pages | `BeautifulSoup`, `requests`, `pandas` | Completed |
| **L1: Basic** | `01_data_cleaning.ipynb` | Clean prices, ratings, and missing values | `pandas`, `scikit-learn` | Completed |
| **L1: Basic** | `02_eda.ipynb` | Exploratory analysis & PDF report export | `seaborn`, `matplotlib`, `PdfPages` | Completed |
| **L2: Intermediate** | `01_regression_modeling.ipynb` | House price prediction & model comparison | `scikit-learn`, `RandomForestRegressor` | Completed (Pipeline pattern aligned in `src/pipelines.py` & `scripts/fix_regression.py`) |
| **L2: Intermediate** | `02_classification.ipynb` | Iris species classification | `scikit-learn`, `SVC`, `Pipeline` | Completed |
| **L2: Intermediate** | `03_clustering.ipynb` | Customer segmentation with K-Means & PCA | `scikit-learn`, `KMeans`, `PCA` | Completed |
| **L3: Advanced** | `01_time_series.ipynb` | Airline passenger forecasting | `statsmodels` (`ARIMA` / `SARIMAX`) | Completed |
| **L3: Advanced** | `02_nlp_classification.ipynb` | Sentiment text classification | `nltk`, `TfidfVectorizer`, `LogisticRegression` | Completed (Pipeline pattern aligned in `src/pipelines.py` & `scripts/fix_nlp.py`) |
| **L3: Advanced** | `03_neural_networks.ipynb` | MNIST handwritten digit classifier | `TensorFlow`, `Keras` | Completed & Executed (Colab TF 2.21) |

---

## Limitations

- `level_3_advanced/03_neural_networks.ipynb` requires TensorFlow (verified on Google Colab L4 with TensorFlow `2.21.0`) and is not run inside the lightweight CI test environment.
- Legacy `.pkl` artifacts in `level_2_intermediate/models/` and `level_3_advanced/models/` remain untouched for backward compatibility alongside the new self-contained pipeline pattern.
- The lightweight CI workflow installs core ML/testing dependencies (`pandas`, `scikit-learn`, `statsmodels`, `joblib`, `pytest`) rather than full `tensorflow` to keep automated runs fast.

---

## Future Improvements

- Execute `03_neural_networks.ipynb` in a TensorFlow-enabled environment and archive verified evaluation metrics.
- Add cross-validation hyperparameter tuning (`GridSearchCV` / `RandomizedSearchCV`) inside the `scikit-learn` `Pipeline` workflows.
- Add automated notebook execution checks (`nbconvert` / `papermill`) for non-TensorFlow notebooks in CI.

---

## License

MIT — see [LICENSE](LICENSE).
