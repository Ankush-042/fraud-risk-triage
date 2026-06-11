from __future__ import annotations

import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    DEFAULT_COST_FALSE_NEGATIVE,
    DEFAULT_COST_FALSE_POSITIVE,
    DEFAULT_REVIEW_CAPACITY_RATE,
    FEATURE_COLUMNS,
    MODELS_DIR,
    RAW_DATA_PATH,
)
from src.data import load_creditcard_data, validate_creditcard_schema  # noqa: E402
from src.explain import local_reason_codes, model_feature_importance, plain_english_explanation  # noqa: E402
from src.preprocess import transform_features  # noqa: E402
from src.train import train  # noqa: E402
from src.triage import add_triage_columns, evaluate_threshold, optimize_threshold, precision_recall_table  # noqa: E402


st.set_page_config(
    page_title="Fraud Risk Triage",
    page_icon="",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    :root {
        --panel: #111827;
        --ink: #e5e7eb;
        --muted: #9ca3af;
        --line: rgba(148, 163, 184, .22);
        --accent: #2dd4bf;
        --danger: #fb7185;
        --warn: #fbbf24;
    }
    .stApp {
        background:
            radial-gradient(circle at top left, rgba(45, 212, 191, .12), transparent 34rem),
            linear-gradient(180deg, #0b1020 0%, #101827 45%, #0f172a 100%);
        color: var(--ink);
    }
    [data-testid="stSidebar"] {
        background: rgba(2, 6, 23, .86);
        border-right: 1px solid var(--line);
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
        max-width: 1440px;
    }
    .hero {
        border: 1px solid var(--line);
        background: linear-gradient(135deg, rgba(17, 24, 39, .96), rgba(15, 23, 42, .78));
        padding: 1.5rem 1.6rem;
        border-radius: 8px;
        margin-bottom: 1.2rem;
    }
    .hero h1 {
        font-size: 2.2rem;
        line-height: 1.08;
        letter-spacing: 0;
        margin: 0 0 .4rem 0;
    }
    .hero p {
        color: var(--muted);
        margin: 0;
        max-width: 980px;
    }
    [data-testid="stMetric"] {
        background: rgba(17, 24, 39, .76);
        border: 1px solid var(--line);
        border-radius: 8px;
        padding: 1rem;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 8px;
        overflow: hidden;
    }
    .status-pill {
        display: inline-block;
        padding: .3rem .55rem;
        border-radius: 6px;
        background: rgba(45, 212, 191, .12);
        color: #99f6e4;
        border: 1px solid rgba(45, 212, 191, .28);
        font-size: .82rem;
        font-weight: 700;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner="Training demo model...")
def bootstrap_artifacts():
    if not (MODELS_DIR / "best_model.joblib").exists():
        train(allow_demo=True)
    model = joblib.load(MODELS_DIR / "best_model.joblib")
    scaler = joblib.load(MODELS_DIR / "scaler.joblib")
    x_test_raw = joblib.load(MODELS_DIR / "x_test_raw.joblib")
    x_test_scaled = joblib.load(MODELS_DIR / "x_test_scaled.joblib")
    y_test = joblib.load(MODELS_DIR / "y_test.joblib")
    metrics = json.loads((MODELS_DIR / "metrics.json").read_text(encoding="utf-8"))
    return model, scaler, x_test_raw, x_test_scaled, y_test, metrics


def probability(model, x_scaled: pd.DataFrame) -> np.ndarray:
    return model.predict_proba(x_scaled)[:, 1]


def confusion_figure(result) -> go.Figure:
    z = [[result.true_negatives, result.false_positives], [result.false_negatives, result.true_positives]]
    fig = go.Figure(
        data=go.Heatmap(
            z=z,
            x=["Predicted Legit", "Predicted Fraud"],
            y=["Actual Legit", "Actual Fraud"],
            colorscale=[[0, "#111827"], [0.5, "#0f766e"], [1, "#fb7185"]],
            text=z,
            texttemplate="%{text}",
            hoverinfo="skip",
            showscale=False,
        )
    )
    fig.update_layout(height=320, margin=dict(l=10, r=10, t=20, b=10), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    return fig


model, scaler, x_test_raw, x_test_scaled, y_test, metrics = bootstrap_artifacts()
probs = probability(model, x_test_scaled)
default_threshold = float(metrics["threshold"]["threshold"])

with st.sidebar:
    st.markdown("### Control Center")
    cost_fn = st.number_input("Cost of missed fraud", min_value=1.0, value=DEFAULT_COST_FALSE_NEGATIVE, step=25.0)
    cost_fp = st.number_input("Cost of false alert", min_value=1.0, value=DEFAULT_COST_FALSE_POSITIVE, step=5.0)
    review_rate = st.slider("Review capacity", min_value=0.01, max_value=0.50, value=DEFAULT_REVIEW_CAPACITY_RATE, step=0.01)
    target_recall = st.slider("Minimum recall target", min_value=0.10, max_value=0.99, value=0.75, step=0.01)
    threshold_result = optimize_threshold(np.asarray(y_test), probs, cost_fn, cost_fp, review_rate, target_recall)
    block_threshold = st.slider("Block threshold", min_value=0.05, max_value=0.99, value=float(threshold_result.threshold), step=0.01)
    review_threshold = st.slider("Review threshold", min_value=0.01, max_value=float(block_threshold), value=max(0.01, min(0.25, float(block_threshold) / 2)), step=0.01)
    st.markdown(f'<span class="status-pill">Model: {metrics["best_model"].replace("_", " ").title()}</span>', unsafe_allow_html=True)

current_result = evaluate_threshold(np.asarray(y_test), probs, block_threshold, cost_fn, cost_fp)
queue = add_triage_columns(x_test_raw.reset_index(drop=True), probs, review_threshold, block_threshold)
queue["actual_class"] = np.asarray(y_test.reset_index(drop=True) if hasattr(y_test, "reset_index") else y_test)

st.markdown(
    """
    <div class="hero">
      <h1>Credit Card Fraud Risk Triage</h1>
      <p>Explainable machine learning dashboard for approving, reviewing, or blocking suspicious transactions using business-cost-aware thresholds.</p>
    </div>
    """,
    unsafe_allow_html=True,
)

if RAW_DATA_PATH.exists():
    df_source, profile = load_creditcard_data(allow_demo=False)
else:
    df_source, profile = load_creditcard_data(allow_demo=True)
    st.info("Demo mode is active. Add Kaggle `creditcard.csv` to `data/raw/creditcard.csv` and run `python -m src.train` for the real model.")

overview, performance, queue_tab, explain_tab, upload_tab = st.tabs(
    ["Overview", "Model Performance", "Analyst Queue", "Explainability", "Score CSV"]
)

with overview:
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Transactions", f"{profile.rows:,}")
    col2.metric("Fraud Rate", f"{profile.fraud_rate:.3%}")
    col3.metric("PR-AUC", f"{metrics['best_result']['pr_auc']:.3f}")
    col4.metric("Recommended Threshold", f"{threshold_result.threshold:.2f}")

    left, right = st.columns([1.1, 1])
    with left:
        st.subheader("Business Impact at Current Threshold")
        impact = pd.DataFrame(
            [
                {"Metric": "Frauds caught", "Value": current_result.true_positives},
                {"Metric": "Frauds missed", "Value": current_result.false_negatives},
                {"Metric": "False alerts", "Value": current_result.false_positives},
                {"Metric": "Review workload", "Value": f"{current_result.review_rate:.1%}"},
                {"Metric": "Estimated error cost", "Value": f"${current_result.expected_cost:,.0f}"},
            ]
        )
        st.dataframe(impact, use_container_width=True, hide_index=True)
    with right:
        st.subheader("Decision Matrix")
        st.plotly_chart(confusion_figure(current_result), use_container_width=True)

with performance:
    st.subheader("Model Comparison")
    results_df = pd.DataFrame(metrics["results"]).sort_values("pr_auc", ascending=False)
    st.dataframe(results_df, use_container_width=True, hide_index=True)

    pr_df = precision_recall_table(np.asarray(y_test), probs)
    col1, col2 = st.columns(2)
    with col1:
        fig = px.line(pr_df, x="recall", y="precision", title="Precision-Recall Curve")
        fig.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,.35)")
        st.plotly_chart(fig, use_container_width=True)
    with col2:
        threshold_grid = pd.DataFrame(
            [
                evaluate_threshold(np.asarray(y_test), probs, t, cost_fn, cost_fp).to_dict()
                for t in np.linspace(0.05, 0.95, 30)
            ]
        )
        fig = px.line(threshold_grid, x="threshold", y=["precision", "recall", "f1"], title="Threshold Tradeoff")
        fig.update_layout(height=380, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,.35)")
        st.plotly_chart(fig, use_container_width=True)

with queue_tab:
    st.subheader("Prioritized Analyst Review Queue")
    action_filter = st.multiselect("Actions", ["Block", "Review", "Approve"], default=["Block", "Review"])
    filtered = queue[queue["risk_action"].isin(action_filter)].copy()
    display_cols = ["risk_action", "risk_band", "fraud_probability", "expected_loss", "Amount", "Time", "actual_class"] + FEATURE_COLUMNS[2:8]
    st.dataframe(
        filtered[display_cols].head(250),
        use_container_width=True,
        hide_index=True,
        column_config={
            "fraud_probability": st.column_config.ProgressColumn("Fraud Probability", min_value=0, max_value=1, format="%.2f"),
            "expected_loss": st.column_config.NumberColumn("Expected Loss", format="$%.2f"),
        },
    )

with explain_tab:
    st.subheader("Transaction-Level Explanation")
    selected = st.number_input("Queue row", min_value=0, max_value=max(len(queue) - 1, 0), value=0, step=1)
    selected_row = queue.iloc[int(selected)]
    selected_features = selected_row[FEATURE_COLUMNS]
    scaled_row = transform_features(pd.DataFrame([selected_features]), scaler)
    selected_prob = float(model.predict_proba(scaled_row)[:, 1][0])
    importance = model_feature_importance(model, FEATURE_COLUMNS)
    reasons = local_reason_codes(model, selected_features, importance)

    col1, col2 = st.columns([0.8, 1.2])
    with col1:
        st.metric("Fraud Probability", f"{selected_prob:.1%}")
        st.metric("Recommended Action", selected_row["risk_action"])
        st.write(plain_english_explanation(selected_prob, reasons))
    with col2:
        fig = px.bar(reasons, x="impact", y="feature", orientation="h", color="direction", title="Top Local Risk Signals")
        fig.update_layout(height=360, yaxis={"categoryorder": "total ascending"}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,.35)")
        st.plotly_chart(fig, use_container_width=True)

    st.subheader("Global Feature Importance")
    fig = px.bar(importance.head(15), x="importance", y="feature", orientation="h")
    fig.update_layout(height=430, yaxis={"categoryorder": "total ascending"}, paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(17,24,39,.35)")
    st.plotly_chart(fig, use_container_width=True)

with upload_tab:
    st.subheader("Score New Transactions")
    uploaded = st.file_uploader("Upload CSV using Kaggle schema", type=["csv"])
    if uploaded is not None:
        incoming = pd.read_csv(uploaded)
        try:
            validate_creditcard_schema(incoming.assign(Class=incoming.get("Class", 0)))
            scored_raw = incoming[FEATURE_COLUMNS].copy()
            scored_scaled = transform_features(scored_raw, scaler)
            scored_probs = probability(model, scored_scaled)
            scored = add_triage_columns(scored_raw, scored_probs, review_threshold, block_threshold)
            st.dataframe(scored.head(500), use_container_width=True, hide_index=True)
            st.download_button(
                "Download scored CSV",
                data=scored.to_csv(index=False),
                file_name="scored_transactions.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.error(str(exc))
    else:
        st.caption("Upload a CSV with `Time`, `Amount`, and `V1` through `V28`. `Class` is optional for scoring.")
