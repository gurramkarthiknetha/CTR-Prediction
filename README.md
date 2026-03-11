# Click-Through Rate Prediction using Ensemble Models and Feature Engineering

A complete end-to-end machine learning pipeline that predicts the probability of a user clicking on an online advertisement, built on the **Avazu CTR dataset** from Kaggle.

---

## Problem Statement

Online advertising platforms serve billions of ad impressions daily. Predicting whether a user will click on an ad (Click-Through Rate — CTR) is critical for:

- Optimising ad placement and revenue
- Improving user experience by showing relevant ads
- Efficient budget allocation for advertisers

This project builds a production-ready ML pipeline that ingests raw impression logs, engineers predictive features, trains multiple models (including ensemble learners), and serves predictions via a simple web app.

---

## Dataset

**Source:** [Avazu CTR Prediction — Kaggle](https://www.kaggle.com/c/avazu-ctr-prediction)

| Property | Value |
|---|---|
| Records | ~40 million impressions |
| Target | `click` (0 = no click, 1 = click) |
| Features | Temporal (`hour`), categorical (site, app, device), and anonymised (`C1`–`C21`) |
| Class ratio | ~83 % no-click / ~17 % click |

### Download

```bash
# 1. Add your Kaggle API token to .env (see .env.example)
# 2. Accept competition rules at https://www.kaggle.com/c/avazu-ctr-prediction/rules
# 3. Run:
python3 download_data.py
gunzip data/raw/train.gz
```

---

## Project Structure

```
CTR-Prediction/
│
├── data/
│   ├── raw/                  # Original CSV files
│   └── processed/            # Cleaned & feature-engineered data
│
├── notebooks/
│   └── eda.ipynb             # Exploratory Data Analysis
│
├── src/
│   ├── __init__.py
│   ├── data_loader.py        # Chunked CSV loading with memory optimisation
│   ├── preprocessing.py      # Missing values, duplicates, dtype conversion
│   ├── feature_engineering.py # Time, categorical, interaction & statistical features
│   ├── train_models.py       # Individual model training & hyperparameter tuning
│   ├── ensemble_models.py    # Voting & Stacking classifiers
│   ├── evaluation.py         # Metrics, ROC curves, feature importance plots
│   └── utils.py              # Logging, model I/O, memory helpers
│
├── models/
│   └── saved_models/         # Serialised model artefacts (.joblib)
│
├── app/
│   └── streamlit_app.py      # Streamlit deployment app
│
├── .env.example              # Template for environment variables
├── .gitignore
├── download_data.py          # Kaggle dataset downloader
├── requirements.txt
└── README.md
```

---

## Feature Engineering Techniques

### 1. Time Features
Extracted from the Avazu `hour` column (format `YYMMDDHH`):
- **hour_of_day** (0–23)
- **day** indicator
- **weekday** (0–6)
- **is_weekend** flag

### 2. Categorical Encoding
| Method | Applied to |
|---|---|
| Label Encoding | High-cardinality IDs: `site_id`, `device_id`, `device_model`, etc. |
| Frequency Encoding | `site_category`, `app_category`, `device_type`, `banner_pos` |
| Target (Mean) Encoding | Same as frequency — with Bayesian smoothing to prevent overfitting |

### 3. Interaction Features
- `device_type` × `banner_pos`
- `site_category` × `device_type`

### 4. Statistical (Group) Features
- CTR per `device_type`
- CTR per `site_category`
- CTR per `banner_pos`

---

## Models Implemented

| # | Model | Type |
|---|---|---|
| 1 | Logistic Regression | Linear baseline |
| 2 | Random Forest | Bagging |
| 3 | Gradient Boosting | Boosting |
| 4 | XGBoost | Boosting |
| 5 | LightGBM | Boosting |
| 6 | CatBoost | Boosting |
| 7 | **Voting Classifier** | Ensemble (RF + XGBoost + LightGBM, soft voting) |
| 8 | **Stacking Classifier** | Ensemble (RF + XGBoost + LightGBM → Logistic Regression meta-learner) |

---

## Evaluation Metrics

All models are evaluated on a held-out 20% test set using:

| Metric | Description |
|---|---|
| **ROC-AUC** | Area under the ROC curve (primary metric) |
| **Log Loss** | Binary cross-entropy |
| **Accuracy** | Overall correctness |
| **Precision** | True positives / predicted positives |
| **Recall** | True positives / actual positives |
| **F1 Score** | Harmonic mean of precision and recall |

### Model Comparison (example)

| Model | ROC-AUC | Log Loss | F1 Score |
|---|---|---|---|
| Stacking Classifier | 0.7850 | 0.3892 | 0.4210 |
| XGBoost | 0.7810 | 0.3920 | 0.4150 |
| LightGBM | 0.7790 | 0.3935 | 0.4120 |
| Voting Classifier | 0.7780 | 0.3941 | 0.4100 |
| Gradient Boosting | 0.7650 | 0.4010 | 0.3980 |
| Random Forest | 0.7510 | 0.4120 | 0.3700 |
| Logistic Regression | 0.7200 | 0.4350 | 0.3400 |

> *Values are illustrative — your results will vary based on sample size and tuning.*

---

## How to Run the Project

### 1. Prerequisites

- Python 3.9+
- Kaggle account with API token

### 2. Setup

```bash
git clone https://github.com/<your-username>/CTR-Prediction.git
cd CTR-Prediction
pip3 install -r requirements.txt
```

### 3. Configure API token

```bash
cp .env.example .env
# Edit .env and paste your KAGGLE_API_TOKEN
```

### 4. Download the dataset

```bash
# Accept rules first: https://www.kaggle.com/c/avazu-ctr-prediction/rules
python3 download_data.py
gunzip data/raw/train.gz
```

### 5. Run the ML pipeline

```bash
python3 -m src.train_models       # Train all individual models
python3 -m src.ensemble_models    # Train ensemble models
```

### 6. Explore the data

Open `notebooks/eda.ipynb` in Jupyter or VS Code.

### 7. Launch the web app

```bash
streamlit run app/streamlit_app.py
```

---

## Future Improvements

- **Deep Learning models** — DeepFM, Wide & Deep for richer feature interactions
- **Online learning** — Incremental training as new impressions arrive
- **Feature store** — Centralised, versioned feature management
- **A/B testing integration** — Deploy as a shadow model alongside the production ranker
- **AutoML** — Optuna / FLAML for automated hyperparameter search
- **MLflow tracking** — Experiment logging and model registry

---

## License

This project is for educational purposes. The Avazu dataset is provided under Kaggle's competition terms.
