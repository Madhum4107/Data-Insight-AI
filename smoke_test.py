"""Lightweight source, dataset, and ML smoke tests for DataInsight AI."""
import ast
from pathlib import Path
import pandas as pd

root = Path(__file__).resolve().parent
source = root / "app.py"
sample = root / "invoice_payment_sample.csv"

source_text = source.read_text(encoding="utf-8")
ast.parse(source_text)
df = pd.read_csv(sample)

required = {
    "invoice_id", "invoice_amount", "payment_ratio",
    "prior_late_count", "balance_open", "payment_plan", "payment_status"
}
missing = required - set(df.columns)
assert not missing, f"Sample CSV missing columns: {sorted(missing)}"
assert len(df) >= 8, "Sample CSV is too small for the demo ML workflow"

# Extract build_model_bundle without importing Streamlit, so this test can run
# in a minimal validation environment as well as inside the project venv.
tree = ast.parse(source_text)
node = next(
    n for n in tree.body
    if isinstance(n, ast.FunctionDef) and n.name == "build_model_bundle"
)
function_code = ast.get_source_segment(source_text, node)

namespace = {}
imports = """
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, f1_score,
    precision_score, recall_score, mean_absolute_error,
    mean_squared_error, r2_score
)
from sklearn.model_selection import train_test_split
"""
exec(imports + function_code, namespace)

# Explicit regression/classification checks are intentionally included so the
# two categorical invoice targets cannot regress unnoticed.
for target in ["payment_plan", "payment_status"]:
    bundle = namespace["build_model_bundle"](df, target)
    assert bundle["task"] == "classification"
    assert bundle["results"].shape[0] >= 1
    assert bundle["best"] in bundle["models"]

    model = bundle["models"][bundle["best"]]
    xnew = df.drop(columns=[target]).iloc[[0]].copy()
    prediction = model.predict(xnew)[0]
    assert prediction is not None

print("SOURCE SYNTAX: PASS")
print(f"SAMPLE DATA: PASS ({len(df)} rows x {len(df.columns)} columns)")
print("PAYMENT PLAN TARGET: PASS")
print("PAYMENT STATUS TARGET: PASS")
print("BEST-MODEL PREDICTION: PASS")
print("NEXT: run 'python -m streamlit run app.py'")
