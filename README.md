# DataInsight AI

Portfolio-ready interactive workspace for dataset profiling, EDA, baseline machine learning, payment-risk analysis, prediction, local dataset-grounded assistance, voice readout, and downloads.

## Live Demo

[Open DataInsight AI](https://data-insight-ai-slk68lvcyhv4cxc7e37byy.streamlit.app/)

## Included
- CSV / Excel / JSON upload
- Dashboard with dataset preview and quick distributions
- Data Quality: missing values, duplicates, dtypes, unique counts and IQR outliers
- Insights: strongest numeric correlations, heatmap and constant-column detection
- ML Lab: classification/regression detection, Logistic/Ridge + Random Forest baselines, holdout metrics
- Prediction: single-record prediction and class probabilities for classification
- Risk Analysis: interpretable payment-risk scoring when recognizable payment fields exist
- AI Assistant: dataset-grounded answers for summary, risk, late-payment associations, correlations, quality, model performance and prediction workflow
- Voice explanation: reads **only the newest AI answer**, never the whole previous chat
- Downloads: current CSV, risk-analysis CSV and JSON analysis report
- No API key required

## Run on Windows PowerShell

From the project folder:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy RemoteSigned
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

If `.venv` does not exist yet:

```powershell
python -m venv .venv
.\\.venv\\Scripts\\Activate.ps1
pip install -r requirements.txt
python -m streamlit run app.py
```

Or double-click `run_app.bat` after installing the requirements.

## Sample data

`invoice_payment_sample.csv` is included for immediate testing. It contains payment-behaviour fields such as invoice amount, prior payment days, payment ratio, late count, open balance, payment trend, payment plan and payment status.

## Recommended demo flow

1. Start the app.
2. Confirm the sample CSV is loaded from the sidebar.
3. Open **Data Quality** and check missing values/outliers.
4. Open **Insights** and inspect the correlation heatmap.
5. Open **ML Lab**, select `payment_status`, and click **Train & Compare Models**.
6. Open **Prediction**, enter/adjust one record and click **Predict**.
7. Open **Risk Analysis** and inspect the ranked records.
8. Open **AI Assistant** and ask different questions. Click **Read current answer aloud**; it reads only the latest answer.
9. Open **Download** and test all three downloads.

## Important modeling note

The current baseline compares candidate models on one fixed holdout and selects the best candidate using that same holdout. This makes the reported comparison optimistic (selection bias). The included sample dataset is also small. Metrics demonstrate workflow mechanics only; for defensible model assessment, add a separate validation split or cross-validation for model selection and reserve a final untouched test set. In a real deployment, use a larger representative dataset and time-aware validation where appropriate.

## ML target compatibility fix

The ML preprocessing explicitly handles categorical feature columns with imputation + one-hot encoding. This means either `payment_plan` or `payment_status` can be selected as the target while the other categorical payment field remains a feature.

Run the built-in validation before opening the UI:

```powershell
python smoke_test.py
```

The validation checks source syntax, the included sample CSV, training with `payment_plan`, training with `payment_status`, best-model selection, and a best-model prediction.
