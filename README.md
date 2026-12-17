# customer-churn-retention

Customer churn prediction pipeline built on historical transaction data, evaluated with both overall ranking (`ROC-AUC`) and top-segment retention (`Recall@Top20%`).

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
- **Pipeline:** `ColumnTransformer` (log/numerical transformations and scaling) + `LogisticRegression`.

## Current Results
On the time-based split (`train_cutoff = 2011-03-01`, `test_cutoff = 2011-09-01`, `horizon_days = 60`, test set `(5249, 6)` with `churn rate = 0.674`):
- **ROC-AUC:** `0.7963`
- **Recall@Top20%:** `0.2740`

`frequency` has the strongest negative impact on churn probability, while `monetary` and `avg_monetary` partially offset each other.

## Project Structure
- `src/preparing_data.py` — data loading, cleaning, feature engineering, and target creation
- `src/pipeline.py` — `ColumnTransformer` and model pipeline definition
- `src/train.py` — model training, metric evaluation, and coefficient inspection (`coef_`, `intercept_`)

## Usage
```bash
python3 -m src.train