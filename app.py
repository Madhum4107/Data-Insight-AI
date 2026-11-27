import io
import json
import re
import hashlib
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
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

st.set_page_config(page_title="DataInsight AI", page_icon="📊", layout="wide")

st.markdown("""
<style>
.block-container{padding-top:1.4rem;padding-bottom:2rem}
.chat-user{padding:.75rem 1rem;border-radius:10px;background:#eef6ff;margin:.5rem 0}
.chat-ai{padding:.75rem 1rem;border-radius:10px;background:#f7f7f8;margin:.5rem 0 1rem}
.badge{display:inline-block;padding:.15rem .5rem;border-radius:999px;background:#eee;font-size:.8rem}
</style>
""", unsafe_allow_html=True)

st.title("DataInsight AI")
st.caption("Interactive data quality, EDA, machine-learning and decision-support workspace")

# ---------- session state ----------
def init_state():
    defaults = {
        "df": None,
        "target": None,
        "model_bundle": None,
        "risk_df": None,
        "risk_used": [],
        "chat": [],
        "last_voice": "",
        "loaded_name": "",
        "loaded_fingerprint": "",
        "upload_reset_counter": 0,
    }
    for k, v in defaults.items():
        if k not in st.session_state:
            st.session_state[k] = v

init_state()

# ---------- helpers ----------
def upload_fingerprint(file_name, raw_bytes):
    """Stable identity for upload content; avoids resetting app state on reruns."""
    return hashlib.sha256(file_name.encode("utf-8") + b"\\0" + raw_bytes).hexdigest()


def numeric_cols(frame):
    return frame.select_dtypes(include=np.number).columns.tolist()


def categorical_cols(frame):
    return frame.select_dtypes(exclude=np.number).columns.tolist()


def quality_score(frame):
    total = max(int(frame.size), 1)
    missing = int(frame.isna().sum().sum())
    dup = int(frame.duplicated().sum())
    score = 100 - min(50, missing / total * 100) - min(25, dup / max(len(frame), 1) * 25)
    return max(0, round(score, 1))


def outlier_table(frame):
    rows = []
    for c in numeric_cols(frame):
        x = pd.to_numeric(frame[c], errors="coerce").dropna()
        if x.empty:
            n = 0
        else:
            q1, q3 = x.quantile(.25), x.quantile(.75)
            iqr = q3 - q1
            if iqr == 0:
                n = 0
            else:
                n = int(((x < q1 - 1.5 * iqr) | (x > q3 + 1.5 * iqr)).sum())
        rows.append({"Column": c, "IQR outliers": n, "Outlier %": round(n / max(len(x), 1) * 100, 2)})
    return pd.DataFrame(rows)


def risk_analysis(frame):
    out = frame.copy()
    score = pd.Series(0.0, index=out.index)
    used = []

    def numeric_series(col, default=0):
        x = pd.to_numeric(out[col], errors="coerce")
        med = x.median()
        return x.fillna(med if pd.notna(med) else default)

    if "prior_avg_days_to_pay" in out.columns:
        x = numeric_series("prior_avg_days_to_pay")
        score += np.clip((x - 15) / 45, 0, 1) * 25
        used.append("payment days")
    elif "prior_avg_dtp" in out.columns:
        x = numeric_series("prior_avg_dtp")
        score += np.clip((x - 15) / 45, 0, 1) * 25
        used.append("payment days")
    if "payment_ratio" in out.columns:
        x = numeric_series("payment_ratio", 0.8)
        score += np.clip((0.9 - x) / 0.9, 0, 1) * 25
        used.append("payment ratio")
    if "prior_late_count" in out.columns:
        x = numeric_series("prior_late_count")
        score += np.clip(x / 8, 0, 1) * 20
        used.append("late count")
    if "balance_open" in out.columns:
        x = numeric_series("balance_open")
        q = x.quantile(.9) if not x.empty else 1
        score += np.clip(x / max(float(q), 1), 0, 1) * 15
        used.append("open balance")

    if not used:
        nums = numeric_cols(out)
        if nums:
            zparts = []
            for c in nums:
                x = pd.to_numeric(out[c], errors="coerce")
                med = x.median()
                mad = np.median(np.abs(x.dropna() - med)) if x.notna().any() else 1
                zparts.append(((x.fillna(med) - med).abs() / max(float(mad), 1e-9)).rename(c))
            z = pd.concat(zparts, axis=1)
            score = np.clip(z.mean(axis=1) * 20, 0, 100)
            used = ["generic numeric anomaly signal"]

    out["risk_score"] = score.clip(0, 100).round(1)
    out["risk_band"] = pd.cut(
        out["risk_score"],
        [-1, 24.99, 49.99, 74.99, 100],
        labels=["Low", "Moderate", "High", "Critical"]
    )
    return out, used


def build_model_bundle(frame, target):
    """Train safe baseline models for both numeric and categorical targets.

    Categorical feature columns (for example payment_plan/payment_status) are
    always imputed and one-hot encoded before they reach a scikit-learn model.
    """
    if target not in frame.columns:
        raise ValueError("Target column is not available.")

    data = frame.copy()
    data = data.loc[data[target].notna()].copy()

    if len(data) < 8 or data[target].nunique(dropna=True) < 2:
        raise ValueError("At least 8 usable rows and 2 target values/classes are required.")

    y = data[target].copy()
    X = data.drop(columns=[target]).copy()

    # Normalize categorical feature values so mixed object values cannot leak
    # into a numeric estimator. This is especially important for payment_plan
    # and payment_status when either one is selected as the target.
    for col in X.columns:
        if (
            pd.api.types.is_string_dtype(X[col])
            or X[col].dtype.name == "category"
            or X[col].dtype == bool
        ):
            X[col] = X[col].astype("string")

    # Normalize categorical targets to strings. Numeric targets remain numeric
    # unless they are small integer-coded labels.
    is_categorical_target = (
        pd.api.types.is_string_dtype(y)
        or y.dtype.name == "category"
        or y.dtype == bool
        or (pd.api.types.is_integer_dtype(y) and y.nunique(dropna=True) <= 20)
    )

    if is_categorical_target:
        y = y.astype("string")

    task = "classification" if is_categorical_target else "regression"

    nums = X.select_dtypes(include=np.number).columns.tolist()
    cats = [c for c in X.columns if c not in nums]

    if not nums and not cats:
        raise ValueError("No usable feature columns are available for training.")

    def make_preprocessor():
        transformers = []

        if nums:
            transformers.append((
                "num",
                Pipeline([
                    ("impute", SimpleImputer(strategy="median")),
                    ("scale", StandardScaler()),
                ]),
                nums,
            ))

        if cats:
            transformers.append((
                "cat",
                Pipeline([
                    ("impute", SimpleImputer(strategy="most_frequent")),
                    ("onehot", OneHotEncoder(
                        handle_unknown="ignore",
                        sparse_output=False,
                    )),
                ]),
                cats,
            ))

        return ColumnTransformer(
            transformers=transformers,
            remainder="drop",
        )

    if task == "classification":
        models = {
            "Logistic Regression": LogisticRegression(max_iter=3000),
            "Random Forest": RandomForestClassifier(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
                class_weight="balanced",
            ),
        }
        strat = y if y.value_counts().min() >= 2 else None
    else:
        models = {
            "Ridge Regression": Ridge(),
            "Random Forest": RandomForestRegressor(
                n_estimators=300,
                random_state=42,
                n_jobs=-1,
            ),
        }
        strat = None

    test_size = 0.25 if len(y) >= 12 else 0.30

    try:
        Xtr, Xte, ytr, yte = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
            stratify=strat,
        )
    except ValueError:
        # Small real-world datasets can make a stratified split impossible.
        Xtr, Xte, ytr, yte = train_test_split(
            X,
            y,
            test_size=test_size,
            random_state=42,
        )

    results = []
    fitted = {}
    failures = []

    for name, estimator in models.items():
        try:
            pipe = Pipeline([
                ("preprocess", make_preprocessor()),
                ("model", estimator),
            ])

            pipe.fit(Xtr, ytr)
            pred = pipe.predict(Xte)
            fitted[name] = pipe

            if task == "classification":
                results.append({
                    "Model": name,
                    "Accuracy": accuracy_score(yte, pred),
                    "Balanced Accuracy": balanced_accuracy_score(yte, pred),
                    "F1 Macro": f1_score(
                        yte, pred, average="macro", zero_division=0
                    ),
                    "Precision Macro": precision_score(
                        yte, pred, average="macro", zero_division=0
                    ),
                    "Recall Macro": recall_score(
                        yte, pred, average="macro", zero_division=0
                    ),
                })
            else:
                results.append({
                    "Model": name,
                    "MAE": mean_absolute_error(yte, pred),
                    "RMSE": mean_squared_error(yte, pred) ** 0.5,
                    "R2": r2_score(yte, pred),
                })
        except Exception as exc:
            failures.append(f"{name}: {exc}")

    if not results:
        detail = " | ".join(failures) if failures else "Unknown training error."
        raise ValueError(f"All baseline models failed. {detail}")

    res = pd.DataFrame(results)

    if task == "classification":
        best = res.loc[res["F1 Macro"].idxmax(), "Model"]
    else:
        best = res.loc[res["R2"].idxmax(), "Model"]

    return {
        "task": task,
        "target": target,
        "features": list(X.columns),
        "models": fitted,
        "best": best,
        "results": res,
        "test_rows": len(yte),
        "train_rows": len(ytr),
        "model_failures": failures,
    }

def safe_label(v):
    return str(v).replace("<", "&lt;").replace(">", "&gt;")


def assistant_answer(question, frame, risk_df, risk_used, bundle):
    q = question.strip().lower()
    nums = numeric_cols(frame)
    total_missing = int(frame.isna().sum().sum())
    dup = int(frame.duplicated().sum())

    if not q:
        return "Please enter a question about the loaded dataset."
    if any(k in q for k in ["clear", "reset chat"]):
        return "CHAT_CLEAR"
    if "missing" in q or "null" in q or "na value" in q:
        cols = frame.columns[frame.isna().any()].tolist()
        if cols:
            detail = ", ".join(f"{c} ({int(frame[c].isna().sum())})" for c in cols)
            return f"I found {total_missing} missing cells across {len(cols)} columns. Details: {detail}."
        return f"There are no missing cells. All {len(frame.columns)} columns are complete for the {len(frame):,} loaded rows."
    if "duplicate" in q:
        return f"I found {dup} duplicate rows out of {len(frame):,} total rows."
    if any(k in q for k in ["data type", "dtype", "column type"]):
        return "Data types: " + "; ".join(f"{c}={frame[c].dtype}" for c in frame.columns) + "."
    if ("how many" in q and "row" in q) or "number of rows" in q or "dataset size" in q:
        return f"The dataset contains {len(frame):,} rows and {len(frame.columns):,} columns."
    if "column" in q and any(k in q for k in ["what", "list", "show", "which"]):
        return "The columns are: " + ", ".join(map(str, frame.columns)) + "."
    if "summary" in q or "complete overview" in q:
        return (
            f"Dataset summary: {len(frame):,} rows, {len(frame.columns):,} columns, "
            f"{total_missing} missing cells, {dup} duplicate rows, "
            f"{len(nums)} numeric columns and {len(categorical_cols(frame))} categorical columns. "
            f"Quality score: {quality_score(frame):.0f}/100."
        )
    if "outlier" in q:
        ot = outlier_table(frame)
        if ot.empty:
            return "There are no numeric columns, so I cannot run the IQR outlier check."
        flagged = ot[ot["IQR outliers"] > 0]
        if flagged.empty:
            return "The IQR check found no outliers in the numeric columns."
        details = ", ".join(f"{r.Column}: {int(r['IQR outliers'])}" for _, r in flagged.iterrows())
        return f"The IQR check found outliers in {len(flagged)} numeric column(s): {details}. Investigate them before removing anything."
    if "correlation" in q or "correlat" in q:
        if len(nums) < 2:
            return "At least two numeric columns are required for a correlation analysis."
        corr = frame[nums].corr(numeric_only=True)
        pairs = []
        for i, a in enumerate(nums):
            for b in nums[i + 1:]:
                v = corr.loc[a, b]
                if pd.notna(v): pairs.append((abs(float(v)), float(v), a, b))
        pairs.sort(reverse=True)
        if not pairs: return "No usable numeric correlations were found."
        top = pairs[:5]
        return "Strongest absolute numeric relationships: " + "; ".join(f"{a} ↔ {b}: {v:.3f}" for _, v, a, b in top) + "."
    if any(k in q for k in ["risk", "collection", "collect"]):
        r = risk_df.sort_values("risk_score", ascending=False).copy()
        id_col = next((c for c in ["invoice_id", "id", "customer_id"] if c in r.columns), None)
        cols = [c for c in [id_col, "risk_score", "risk_band"] if c]
        top = r.head(5)[cols] if cols else r.head(5)[["risk_score", "risk_band"]]
        def reason(row):
            reasons=[]
            if "prior_avg_days_to_pay" in r.columns and pd.notna(row.get("prior_avg_days_to_pay")) and float(row["prior_avg_days_to_pay"]) > 30:
                reasons.append("long payment history")
            elif "prior_avg_dtp" in r.columns and pd.notna(row.get("prior_avg_dtp")) and float(row["prior_avg_dtp"]) > 30:
                reasons.append("long payment history")
            if "payment_ratio" in r.columns and pd.notna(row.get("payment_ratio")) and float(row["payment_ratio"]) < .75:
                reasons.append("low payment ratio")
            if "prior_late_count" in r.columns and pd.notna(row.get("prior_late_count")) and float(row["prior_late_count"]) >= 4:
                reasons.append("repeated late payments")
            if "balance_open" in r.columns and pd.notna(row.get("balance_open")) and float(row["balance_open"]) > float(r["balance_open"].median()):
                reasons.append("above-median open balance")
            return ", ".join(reasons[:3]) or "moderate combined risk signals"
        items = "; ".join(
            f"{row[id_col] if id_col else 'row '+str(idx)} ({row['risk_band']}, score {row['risk_score']}; {reason(row)})"
            for idx, row in top.iterrows()
        )
        critical = int((r["risk_band"] == "Critical").sum())
        return f"The risk layer uses {', '.join(risk_used)}. There are {critical} Critical rows. Highest current risk records: {items}."
    if any(k in q for k in ["factor", "associated", "why late", "cause of late", "late payment", "late payments", "late"]):
        label_col = "payment_status" if "payment_status" in frame.columns else ("payment_bracket" if "payment_bracket" in frame.columns else None)
        if label_col is not None:
            temp = frame.copy()
            temp["__late__"] = temp[label_col].astype(str).str.lower().str.contains("late|very late|31|60|90")
            if temp["__late__"].any() and (~temp["__late__"]).any():
                comparisons=[]
                for c in numeric_cols(frame):
                    late_mean=pd.to_numeric(temp.loc[temp["__late__"],c],errors="coerce").mean()
                    ontime_mean=pd.to_numeric(temp.loc[~temp["__late__"],c],errors="coerce").mean()
                    if pd.notna(late_mean) and pd.notna(ontime_mean):
                        gap=abs(float(late_mean-ontime_mean))
                        comparisons.append((gap,c,float(late_mean),float(ontime_mean)))
                comparisons.sort(reverse=True)
                top=comparisons[:4]
                dist=temp[label_col].astype(str).value_counts()
                dist_text=", ".join(f"{k}: {v}" for k,v in dist.items())
                factor_text="; ".join(f"{c} (late avg {lm:.2f} vs non-late avg {om:.2f})" for _,c,lm,om in top)
                return f"Payment-status distribution: {dist_text}. Numeric fields with the largest mean difference between late and non-late records are: {factor_text}. These are associations in this dataset, not proof of causation."
            counts=temp[label_col].astype(str).value_counts()
            return "Payment-status distribution: " + ", ".join(f"{k}: {v}" for k, v in counts.items()) + "."
        return "I do not see a payment-status/bracket column in the loaded dataset, so I cannot summarize late-payment labels directly."
    if "insight" in q or "top 5" in q or "important" in q:
        pieces = [
            f"1) Dataset size is {len(frame):,} rows × {len(frame.columns)} columns.",
            f"2) Data quality score is {quality_score(frame):.0f}/100 with {total_missing} missing cells and {dup} duplicate rows.",
        ]
        ot = outlier_table(frame)
        flagged = int((ot["IQR outliers"] > 0).sum()) if not ot.empty else 0
        pieces.append(f"3) The IQR check flags {flagged} numeric column(s) with outliers.")
        if len(nums) >= 2:
            corr = frame[nums].corr(numeric_only=True)
            pairs=[]
            for i,a in enumerate(nums):
                for b in nums[i+1:]:
                    v=corr.loc[a,b]
                    if pd.notna(v): pairs.append((abs(float(v)),float(v),a,b))
            if pairs:
                pairs.sort(reverse=True)
                _,v,a,b=pairs[0]
                pieces.append(f"4) Strongest numeric relationship is {a} ↔ {b} ({v:.3f}).")
        bands = risk_df["risk_band"].value_counts()
        pieces.append(f"5) Risk layer currently has {int(bands.get('Critical',0))} Critical and {int(bands.get('High',0))} High records.")
        return " ".join(pieces)
    if "model" in q or "performance" in q or "accuracy" in q or "f1" in q:
        if not bundle:
            return "No model is trained yet. Open ML Lab, choose a target column and train the baseline models first."
        row = bundle["results"].loc[bundle["results"]["Model"] == bundle["best"]].iloc[0]
        if bundle["task"] == "classification":
            return (f"Best current baseline is {bundle['best']} for classification of {bundle['target']}. "
                    f"Accuracy={row['Accuracy']:.3f}, Balanced Accuracy={row['Balanced Accuracy']:.3f}, "
                    f"Macro F1={row['F1 Macro']:.3f}. Holdout size: {bundle['test_rows']} rows.")
        return (f"Best current baseline is {bundle['best']} for regression of {bundle['target']}. "
                f"MAE={row['MAE']:.3f}, RMSE={row['RMSE']:.3f}, R²={row['R2']:.3f}. "
                f"Holdout size: {bundle['test_rows']} rows.")
    if "predict" in q or "prediction" in q:
        if not bundle:
            return "No trained model is available yet. Train one in ML Lab, then use Prediction to enter a new record."
        return f"Prediction is ready for target '{bundle['target']}' using the {bundle['best']} model. The Prediction tab accepts one new record and shows the predicted value; classification also shows class probabilities."
    if "feature" in q and "risk" not in q:
        return "Model features are the dataset columns excluding the selected target. Categorical values are one-hot encoded and numeric values are median-imputed and standardized for the linear baseline."
    if "quality" in q:
        return f"Current quality score is {quality_score(frame):.0f}/100. Missing cells: {total_missing}. Duplicate rows: {dup}. Numeric columns: {len(nums)}. Categorical columns: {len(categorical_cols(frame))}."
    if "help" in q or "what can" in q:
        return "I can answer dataset-size, columns, data types, missing values, duplicates, IQR outliers, correlations, payment-status distribution, risk priorities, model performance, prediction workflow and top insights from the currently loaded dataset."
    return ("I can answer that if it relates to the loaded dataset. Try a specific question such as "
            "'Which invoices have the highest payment risk?', 'What are the strongest correlations?', "
            "'How many missing values are there?', or 'How is the trained model performing?'")

# ---------- upload ----------
with st.sidebar:
    st.header("Dataset")
    uploaded = st.file_uploader("Upload CSV / Excel / JSON", type=["csv", "xlsx", "xls", "json"], key=f"dataset_upload_{st.session_state.upload_reset_counter}")
    if uploaded is not None:
        try:
            raw_bytes = uploaded.getvalue()
            fingerprint = upload_fingerprint(uploaded.name, raw_bytes)
            if fingerprint != st.session_state.loaded_fingerprint:
                name = uploaded.name.lower()
                source = io.BytesIO(raw_bytes)
                if name.endswith(".csv"):
                    loaded = pd.read_csv(source)
                elif name.endswith((".xlsx", ".xls")):
                    loaded = pd.read_excel(source)
                else:
                    loaded = pd.read_json(source)
                st.session_state.df = loaded.copy()
                st.session_state.model_bundle = None
                st.session_state.chat = []
                st.session_state.last_voice = ""
                st.session_state.target = None
                st.session_state.loaded_name = uploaded.name
                st.session_state.loaded_fingerprint = fingerprint
                st.success(f"{uploaded.name} loaded — {len(loaded):,} rows × {len(loaded.columns)} columns")
            else:
                st.caption(f"Loaded dataset: {st.session_state.loaded_name} · {len(st.session_state.df):,} rows")
        except Exception as exc:
            st.error(f"Could not read file: {exc}")
    if st.session_state.df is None:
        st.info("Upload a dataset to begin. A sample CSV is included in this ZIP.")
    else:
        if st.button("Reset current dataset"):
            st.session_state.upload_reset_counter += 1
            for k in ["df", "model_bundle", "risk_df", "risk_used", "chat", "last_voice", "loaded_name", "loaded_fingerprint", "target"]:
                st.session_state[k] = None if k in ["df", "model_bundle", "risk_df", "target"] else ([] if k in ["risk_used", "chat"] else "")
            st.rerun()
    st.divider()
    st.caption("DataInsight AI • portfolio build")

df = st.session_state.df
if df is None:
    st.markdown("### Start here")
    st.write("1. Upload CSV / Excel / JSON from the left sidebar.\n2. Review Data Quality and Insights.\n3. Train a model in ML Lab.\n4. Use Prediction, Risk Analysis and AI Assistant.")
    st.stop()

risk_df, risk_used = risk_analysis(df)
st.session_state.risk_df = risk_df
st.session_state.risk_used = risk_used

# ---------- tabs ----------
tabs = st.tabs(["Dashboard", "Data Quality", "Insights", "ML Lab", "Prediction", "Risk Analysis", "AI Assistant", "Download"])

with tabs[0]:
    c1,c2,c3,c4=st.columns(4)
    c1.metric("Rows",f"{len(df):,}")
    c2.metric("Columns",f"{len(df.columns):,}")
    c3.metric("Quality Score",f"{quality_score(df):.0f}/100")
    c4.metric("Duplicates",f"{df.duplicated().sum():,}")
    st.subheader("Dataset preview")
    st.dataframe(df.head(50),use_container_width=True,hide_index=True)
    st.subheader("Quick profile")
    st.write(f"Numeric: **{len(numeric_cols(df))}**  •  Categorical: **{len(categorical_cols(df))}**  •  Missing cells: **{int(df.isna().sum().sum()):,}**")
    nums=numeric_cols(df)
    if nums:
        col=st.selectbox("Quick chart column",nums)
        st.plotly_chart(px.histogram(df,x=col,title=f"Distribution — {col}"),use_container_width=True)

with tabs[1]:
    st.subheader("Data Quality")
    q=pd.DataFrame({"Column":df.columns,"Missing":df.isna().sum().values,"Missing %":(df.isna().mean()*100).round(2).values,"Unique":df.nunique(dropna=True).values,"Dtype":[str(x) for x in df.dtypes]})
    st.dataframe(q,use_container_width=True,hide_index=True)
    st.metric("Overall quality score",f"{quality_score(df):.0f}/100")
    ot=outlier_table(df)
    if not ot.empty:
        st.subheader("Outliers (IQR)")
        st.dataframe(ot,use_container_width=True,hide_index=True)
    st.info("Recommendations are diagnostic: investigate missing values, duplicates and outliers before changing source data.")

with tabs[2]:
    st.subheader("Automated Insights")
    nums=numeric_cols(df)
    if len(nums)>=2:
        corr=df[nums].corr(numeric_only=True)
        pairs=[]
        for i,a in enumerate(nums):
            for b in nums[i+1:]:
                v=corr.loc[a,b]
                if pd.notna(v): pairs.append((abs(float(v)),float(v),a,b))
        pairs.sort(reverse=True)
        st.write("**Strong correlations**")
        for _,v,a,b in pairs[:10]: st.write(f"- {a} ↔ {b}: **{v:.3f}**")
        st.plotly_chart(px.imshow(corr,text_auto=".2f",aspect="auto",title="Correlation heatmap"),use_container_width=True)
    else: st.info("At least two numeric columns are needed for correlation analysis.")
    constants=[c for c in df.columns if df[c].nunique(dropna=False)<=1]
    st.write("**Constant columns:**",", ".join(constants) if constants else "None detected")

with tabs[3]:
    st.subheader("ML Lab")
    default_idx=list(df.columns).index(st.session_state.target) if st.session_state.target in df.columns else len(df.columns)-1
    target=st.selectbox("Choose target column",df.columns,index=default_idx,key="target_select")
    st.session_state.target=target
    if st.button("Train & Compare Models",type="primary"):
        try:
            bundle=build_model_bundle(df,target)
            st.session_state.model_bundle=bundle
            st.success(f"Training completed. Best baseline: {bundle['best']}")
        except Exception as exc:
            st.session_state.model_bundle=None
            st.error(f"Training failed: {exc}")
    bundle=st.session_state.model_bundle
    if bundle and bundle["target"]==target:
        st.write(f"**Task:** {bundle['task']}  •  **Train rows:** {bundle['train_rows']}  •  **Holdout rows:** {bundle['test_rows']}")
        st.dataframe(bundle["results"].round(4),use_container_width=True,hide_index=True)
        res=bundle["results"]
        metric_cols=[c for c in (["Accuracy","Balanced Accuracy","F1 Macro"] if bundle["task"]=="classification" else ["MAE","RMSE","R2"]) if c in res.columns]
        st.plotly_chart(px.bar(res,x="Model",y=metric_cols,barmode="group",title="Model comparison"),use_container_width=True)
        st.caption("Candidates are compared and selected using the same holdout, so metrics can be optimistic from model-selection bias. For production-grade assessment, use cross-validation for selection and an untouched final test set. Small datasets are unstable; treat these as demonstrations only.")
    else:
        st.info("Choose a target and click Train & Compare Models.")

with tabs[4]:
    st.subheader("Prediction")
    bundle=st.session_state.model_bundle
    if not bundle:
        st.info("Train a model in ML Lab first.")
    else:
        st.write(f"Target: **{bundle['target']}** • Model: **{bundle['best']}**")
        values={}
        for c in bundle["features"]:
            if pd.api.types.is_numeric_dtype(df[c]):
                med=pd.to_numeric(df[c],errors="coerce").median()
                values[c]=st.number_input(c,value=float(med if pd.notna(med) else 0.0),key=f"pred_{c}")
            else:
                opts=df[c].dropna().astype(str).unique().tolist()
                values[c]=st.selectbox(c,opts if opts else ["Unknown"],key=f"pred_{c}")
        if st.button("Predict",type="primary",key="predict_btn"):
            try:
                xnew=pd.DataFrame([values])
                model=bundle["models"][bundle["best"]]
                pred=model.predict(xnew)[0]
                st.success(f"Prediction: {pred}")
                if bundle["task"]=="classification" and hasattr(model,"predict_proba"):
                    probs=model.predict_proba(xnew)[0]
                    classes=model.named_steps["model"].classes_
                    prob_df=pd.DataFrame({"Class":classes,"Probability %":(probs*100).round(2)}).sort_values("Probability %",ascending=False)
                    st.dataframe(prob_df,use_container_width=True,hide_index=True)
                    st.plotly_chart(px.bar(prob_df,x="Class",y="Probability %",title="Prediction confidence"),use_container_width=True)
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

with tabs[5]:
    st.subheader("Risk Analysis")
    st.write("Interpretable decision-support layer based on recognizable payment-behaviour fields; it is separate from the ML target.")
    st.write("Signals used:",", ".join(risk_used))
    c1,c2,c3,c4=st.columns(4)
    bands=risk_df["risk_band"].value_counts().reindex(["Low","Moderate","High","Critical"]).fillna(0)
    c1.metric("Low",int(bands["Low"]));c2.metric("Moderate",int(bands["Moderate"]));c3.metric("High",int(bands["High"]));c4.metric("Critical",int(bands["Critical"]))
    id_col=next((c for c in ["invoice_id","id","customer_id"] if c in risk_df.columns),None)
    display_cols=([id_col] if id_col else [])+([c for c in ["risk_score","risk_band"] if c in risk_df.columns])+list(df.columns)
    display_cols=list(dict.fromkeys(display_cols))
    st.dataframe(risk_df.sort_values("risk_score",ascending=False)[display_cols].head(50),use_container_width=True,hide_index=True)
    st.plotly_chart(px.histogram(risk_df,x="risk_score",nbins=20,color="risk_band",title="Risk score distribution"),use_container_width=True)

with tabs[6]:
    st.subheader("AI Assistant")
    st.caption("Dataset-grounded local assistant. No API key is required. Each question is answered from the current dataset/model state.")
    c1,c2=st.columns([5,1])
    with c1:
        question=st.text_input("Ask about your dataset",placeholder="e.g. Which invoices have the highest payment risk and why?",key="assistant_question")
    with c2:
        st.write("")
        if st.button("Clear chat"):
            st.session_state.chat=[]
            st.session_state.last_voice=""
            st.rerun()
    if st.button("Ask",type="primary") and question.strip():
        answer=assistant_answer(question,df,risk_df,risk_used,st.session_state.model_bundle)
        if answer=="CHAT_CLEAR":
            st.session_state.chat=[]
            st.session_state.last_voice=""
        else:
            st.session_state.chat.append((question.strip(),answer))
            # Voice is deliberately scoped to the newest answer only.
            st.session_state.last_voice=answer
    for q,a in st.session_state.chat:
        st.markdown(f'<div class="chat-user"><b>You:</b> {safe_label(q)}</div>',unsafe_allow_html=True)
        st.markdown(f'<div class="chat-ai"><b>DataInsight AI:</b> {safe_label(a)}</div>',unsafe_allow_html=True)
    if st.session_state.last_voice:
        text=st.session_state.last_voice.replace("\\","\\\\").replace("`","\\`").replace("'","\\'").replace("\n"," ")
        st.markdown("#### 🔊 Voice explanation")
        st.components.v1.html(
            f"""<button onclick=\"speechSynthesis.cancel();speechSynthesis.speak(new SpeechSynthesisUtterance('{text}'))\" style=\"padding:10px 16px;border:0;border-radius:8px;cursor:pointer\">🔊 Read current answer aloud</button>""",
            height=55,
        )

with tabs[7]:
    st.subheader("Download")
    risk_csv=risk_df.to_csv(index=False).encode("utf-8")
    clean_csv=df.to_csv(index=False).encode("utf-8")
    report={
        "generated_at":datetime.now().isoformat(timespec="seconds"),
        "dataset_name":st.session_state.loaded_name,
        "rows":len(df),"columns":len(df.columns),
        "quality_score":quality_score(df),
        "duplicates":int(df.duplicated().sum()),
        "missing_cells":int(df.isna().sum().sum()),
        "risk_signals":risk_used,
        "model":(st.session_state.model_bundle or {}).get("best"),
        "target":(st.session_state.model_bundle or {}).get("target"),
    }
    c1,c2,c3=st.columns(3)
    c1.download_button("Download current CSV",clean_csv,"datainsight_current.csv","text/csv")
    c2.download_button("Download risk analysis CSV",risk_csv,"datainsight_risk_analysis.csv","text/csv")
    c3.download_button("Download analysis report",json.dumps(report,indent=2).encode("utf-8"),"datainsight_report.json","application/json")
    st.info("Downloads contain only the current dataset and analysis results. No repository-owner information is added.")
