# Credit Card Fraud Risk Triage

An end-to-end fraud detection project that behaves like a fraud analyst decision system, not just a classifier. It predicts credit-card fraud risk, explains model decisions, and recommends whether each transaction should be approved, reviewed, or blocked using business-cost-aware thresholds.

## Project Location

```txt
C:\Users\Ankush\OneDrive\문서\Playground\fraud-risk-triage
```

## What Makes It Different

Most fraud projects stop at `fraud` vs `not fraud`. This project adds a practical decision layer:

- Approve / Review / Block triage
- Cost-aware threshold simulator
- Analyst review queue sorted by fraud probability and expected loss
- Model comparison using PR-AUC, recall, precision, and false positives
- Plain-English transaction explanations from model feature impact

## Dataset

Use the Kaggle Credit Card Fraud Detection dataset:

<https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud/versions/1>

Place the downloaded file here:

```txt
data/raw/creditcard.csv
```

The dataset contains European cardholder transactions from September 2013. Features `V1` to `V28` are PCA-anonymized, while `Time`, `Amount`, and `Class` remain explicit. Fraud is extremely rare, which is why PR-AUC and recall are more meaningful than accuracy.

If the dataset is missing, the Streamlit app uses a synthetic demo dataset so the UI and workflow can still be viewed.

## Setup

```powershell
cd C:\Users\Ankush\OneDrive\문서\Playground\fraud-risk-triage
python -m venv .venv
.\.venv\Scripts\Activate.ps1
$env:PYTHONUTF8="1"
python -m pip install --progress-bar off -r requirements.txt
```

## Train

```powershell
python -m src.train
```

This saves:

```txt
models/best_model.joblib
models/scaler.joblib
models/metrics.json
reports/training_summary.json
```

## Evaluate

```powershell
python -m src.evaluate
```

## Run Dashboard

```powershell
streamlit run app/streamlit_app.py
```

## Resume Description

Built an end-to-end credit card fraud risk triage system using Logistic Regression, Random Forest, and XGBoost on highly imbalanced financial transaction data. Implemented leakage-safe preprocessing, SMOTE-based imbalance handling, precision-recall evaluation, and business-cost-aware threshold optimization. Developed a Streamlit analytics dashboard with explainable Approve / Review / Block recommendations, prioritized analyst queues, and transaction-level risk explanations.
