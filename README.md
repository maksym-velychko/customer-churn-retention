# Customer Churn & Retention Ranking

Customer churn prediction pipeline built on historical transaction data, evaluated with both overall ranking (`ROC-AUC`) and top-segment retention (`Recall@Top20%`). Since `v0.3.0`, the pipeline supports multi-model training and inference across `log_reg`, `random_forest`, and `xgboost`.

**Live Demo:** https://customer-churn-retention-jm19.onrender.com/docs

## Problem & Business Objective
- **Task:** Predict customer churn probability and generate a prioritized Top-K retention list under a limited operational/marketing budget.
- **Business Impact:** Retaining an existing customer is significantly more cost-effective than acquiring a new one, while retention teams only have capacity to reach a fraction of the customer base.

## Experiment Roadmap (WIP)
- [X] Exploratory Data Analysis (EDA) & data leakage check
- [X] Validation strategy setup
- [X] Baseline model benchmarking
- [X] Feature engineering & model comparison (Linear models vs. Gradient Boosting)
- [X] Threshold tuning / Top-K expected value ranking & error analysis

## Approach & Data
- **Target (`y`):** no purchases within a `horizon_days` window (default: 60 days) after `cutoff_date`.
- **Leakage prevention:** features are computed strictly from past transactions before `cutoff_date` (`InvoiceDate < cutoff_date`).
- **Features (6):**
  - `recency_days` — days from the last purchase before `cutoff_date`
  - `frequency` — number of unique invoices in the historical window
  - `monetary` — total spend in the historical window
  - `avg_monetary` — average order value (`monetary / frequency`)
  - `tenure_days` — customer lifespan up to `cutoff_date` (`cutoff_date - min(InvoiceDate)` over the historical window)
  - `purchase_rate` — purchase intensity (`frequency / (recency_days + 1)`)
- **Pipelines & Persistence:**
  - `log_reg`: numerical/log preprocessing + scaling + `LogisticRegression`
  - `random_forest`: `tree_preprocessor` + `RandomForestClassifier`
  - `xgboost`: `tree_preprocessor` + `XGBClassifier` (`random_state=42`, without `StandardScaler`)
  - Artifacts are persisted via `joblib` (and MLflow experiment artifacts in `mlartifacts/` are excluded from Git via `.gitignore`).

## Current Results
On the time-based split (`train_cutoff = 2011-03-01`, `test_cutoff = 2011-09-01`, `horizon_days = 60`, test set `(5249, 6)` with `churn rate = 0.674`), baseline `LogisticRegression` reference metrics:
- **ROC-AUC:** `0.7963`
- **Recall@Top20%:** `0.2740`

`frequency` has the strongest negative impact on churn probability, while `monetary` and `avg_monetary` partially offset each other.

## Project Structure
- `src/preparing_data.py` — data loading, cleaning, feature engineering (`build_features`), and target creation (`build_features_and_target`)
- `src/pipeline.py` — preprocessors (`tree_preprocessor`, scaling) and `build_pipelines` (`log_reg`, `random_forest`, `xgboost`)
- `src/train.py` — multi-model training, metric evaluation, artifact inspection, and saving trained pipelines
- `src/predict.py` — batch churn probability scoring (`predict_churn`) as of `scoring_date` and top-risk customer flagging (`is_top_risk`)
- `api/` — FastAPI application, `lifespan` model loading, `/health/`, and `/predict/features` endpoints
- `tests/` — API contract tests, RFM data-preparation unit tests, and model-loading/lifecycle tests
- `models/` — saved trained pipeline artifacts (gitignored or release-managed depending on setup)
- `mlartifacts/` — local MLflow artifacts (ignored in `.gitignore`)
- `requirements.txt` — dependencies for local development and testing
- `Dockerfile` — containerization for API server
- `docker-compose.yml` — orchestrates API and MLflow server containers
- `README.md` — this file
- `LICENSE` — MIT license

## Quickstart (Local)
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

# Usage
```bash
# Train models and save artifacts
python src/train.py

# Run batch inference and generate top-risk retention list
python src/predict.py

# Run API server (default: `http://localhost:8000`)
uvicorn api.main:app --reload
```

## Docker Compose (API + MLflow)
```bash
docker compose config
docker compose up --build -d
```
- API docs available at `http://localhost:8000/docs`, and MLflow UI available at `http://localhost:5000`.
- Health check endpoint: `http://localhost:8000/health/` (returns status and model artifact availability - flags for log_reg, random_forest, and xgboost).

## Stop the services
```bash
docker compose down
```

# API Endpoints
- GET /health/ — health check endpoint and artifact existence checks for all configured models
- POST /predict/features — batch scoring endpoint; accepts a JSON payload of customer features (and optional top_fraction) and returns ranked predictions and is_top_risk flags for log_reg_customers, random_forest_customers, and xgboost_customers

# Testing & Quality Checks
```bash
ruff check . && ruff format --check .
pytest tests/
```
- tests/test_api.py — status codes (200, 422, 503), multi-model sorting, and top-risk flagging
- tests/test_data_preparation.py — cutoff leakage prevention, single-purchase tenure handling, and empty DataFrame schemas
- tests/test_model.py — multi-model artifact loading, missing/corrupted files via tmp_path, and lifespan state isolation

# CI
- GitHub Actions workflow runs on pushes and PRs to main and dev, executing Ruff lint/format checks, unit and API tests (pytest), and Docker validation/build.

# Acknowledgements
- [UCI Machine Learning Repository: Online Retail Dataset](https://archive.ics.uci.edu/ml/datasets/online+retail)

# License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
