"""Streamlit Dashboard for Afficionado Coffee Roasters
Data-Driven Forecasting & Peak Demand Prediction.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

st.set_page_config(
    page_title="Afficionado Coffee Roasters | Demand Forecasting",
    page_icon="☕",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
PROCESSED_DIR = BASE_DIR / "data" / "processed"


@st.cache_data
def load_artifacts():
    if not (PROCESSED_DIR / "summary.json").exists():
        from src.pipeline import run_pipeline
        run_pipeline()

    summary = json.loads((PROCESSED_DIR / "summary.json").read_text())
    daily = pd.read_parquet(PROCESSED_DIR / "daily_store.parquet")
    cat_daily = pd.read_parquet(PROCESSED_DIR / "category_daily.parquet")
    metrics = pd.read_parquet(PROCESSED_DIR / "model_metrics.parquet")
    test_comp = pd.read_parquet(PROCESSED_DIR / "test_comparisons.parquet")
    futures = pd.read_parquet(PROCESSED_DIR / "future_forecasts.parquet")
    kpis = pd.read_parquet(PROCESSED_DIR / "kpis.parquet")
    heatmap = pd.read_parquet(PROCESSED_DIR / "hourly_heatmap.parquet")
    return summary, daily, cat_daily, metrics, test_comp, futures, kpis, heatmap


summary, daily, cat_daily, metrics, test_comp, futures, kpis, heatmap = load_artifacts()

# --- Sidebar Controls ---
st.sidebar.title("☕ Afficionado Controls")
selected_store = st.sidebar.selectbox("Select Store Location", summary["stores"])
target_metric = st.sidebar.radio("Target Metric", ["revenue", "quantity"], format_func=lambda x: "Revenue ($)" if x == "revenue" else "Quantity (Units)")
horizon = st.sidebar.slider("Forecast Horizon (Days)", min_value=1, max_value=30, value=14)
available_models = ["Gradient Boosting", "Exponential Smoothing", "SARIMA", "Moving Average", "Naive"]
selected_model = st.sidebar.selectbox("Primary Forecast Model", available_models)
show_ci = st.sidebar.checkbox("Show 95% Confidence Interval", value=True)

st.sidebar.markdown("---")
st.sidebar.info(
    f"**Dataset:** {summary['total_transactions']:,} transactions\n\n"
    f"**Period:** {summary['date_min']} to {summary['date_max']}\n\n"
    f"**Total Revenue:** ${summary['total_revenue']:,.2f}"
)

# --- Header ---
st.title("☕ Afficionado Coffee Roasters: Demand Forecasting & Peak Prediction")
st.markdown(
    "Interactive predictive intelligence for store-level sales forecasting, "
    "rush-hour peak detection, and uncertainty-aware inventory & staffing planning."
)

# --- KPI Row ---
store_kpi = kpis[(kpis["store_location"] == selected_store) & (kpis["target"] == target_metric)].iloc[0]
c1, c2, c3, c4 = st.columns(4)
c1.metric("Forecast Accuracy", f"{store_kpi['Forecast_Accuracy_Pct']:.1f}%", f"Best: {store_kpi['best_model']}")
c2.metric("Peak Demand Capture Rate", f"{store_kpi['Peak_Demand_Capture_Pct']:.1f}%")
c3.metric("RMSE (Test Set)", f"{store_kpi['RMSE']:,.2f}")
c4.metric("MAE (Test Set)", f"{store_kpi['MAE']:,.2f}")

# --- Tab Layout ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Sales Forecast & Uncertainty",
    "🔥 Hourly Peak Demand Heatmap",
    "⚖️ Model Comparison",
    "🥐 Category Demand Breakdown",
])

with tab1:
    st.subheader(f"{selected_store} — {horizon}-Day {target_metric.title()} Forecast ({selected_model})")
    hist_df = daily[daily["store_location"] == selected_store].tail(45)
    fut_df = futures[(futures["store_location"] == selected_store) & (futures["target"] == target_metric)].head(horizon)

    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=hist_df["transaction_date"],
            y=hist_df[target_metric],
            mode="lines+markers",
            name="Historical Actual",
            line=dict(color="#4B2E2B", width=2),
        )
    )
    fig.add_trace(
        go.Scatter(
            x=fut_df["date"],
            y=fut_df[selected_model],
            mode="lines+markers",
            name=f"Forecast ({selected_model})",
            line=dict(color="#D97706", width=3, dash="dash"),
        )
    )
    if show_ci:
        fig.add_trace(
            go.Scatter(
                x=pd.concat([fut_df["date"], fut_df["date"][::-1]]),
                y=pd.concat([fut_df["ci_upper"], fut_df["ci_lower"][::-1]]),
                fill="toself",
                fillcolor="rgba(217, 119, 6, 0.18)",
                line=dict(color="rgba(255,255,255,0)"),
                hoverinfo="skip",
                name="95% Confidence Interval",
            )
        )
    fig.update_layout(
        xaxis_title="Date",
        yaxis_title="Revenue ($)" if target_metric == "revenue" else "Units Sold",
        hovermode="x unified",
        height=450,
    )
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("View Scenario Table (Expected, Best-Case, Worst-Case)"):
        scen = fut_df[["date", selected_model, "ci_lower", "ci_upper"]].copy()
        scen.columns = ["Date", "Expected Forecast", "Worst-Case (Lower 95%)", "Best-Case (Upper 95%)"]
        st.dataframe(scen.round(2), use_container_width=True)

with tab2:
    st.subheader(f"{selected_store} — Predicted Hourly Demand Heatmap")
    hm_df = heatmap[heatmap["store_location"] == selected_store].copy()
    day_map = {0: "Mon", 1: "Tue", 2: "Wed", 3: "Thu", 4: "Fri", 5: "Sat", 6: "Sun"}
    hm_df["day_name"] = hm_df["day_of_week"].map(day_map)
    val_col = "avg_revenue" if target_metric == "revenue" else "avg_quantity"

    pivot_hm = hm_df.pivot(index="day_name", columns="hour", values=val_col).reindex(
        ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
    )
    fig_hm = px.imshow(
        pivot_hm,
        labels=dict(x="Hour of Day", y="Day of Week", color=target_metric.title()),
        color_continuous_scale="YlOrBr",
        aspect="auto",
    )
    fig_hm.update_layout(height=420)
    st.plotly_chart(fig_hm, use_container_width=True)
    st.caption("Peak rush hours typically occur between 7:00 AM and 10:00 AM; use this heatmap to align barista shifts.")

with tab3:
    st.subheader(f"{selected_store} — Model Performance Comparison (14-Day Holdout)")
    m_df = metrics[(metrics["store_location"] == selected_store) & (metrics["target"] == target_metric)].sort_values("RMSE")
    st.dataframe(m_df[["model", "MAE", "RMSE", "MAPE", "Peak_Error_Rate"]], use_container_width=True)

    tc_df = test_comp[(test_comp["store_location"] == selected_store) & (test_comp["target"] == target_metric)]
    fig_tc = go.Figure()
    fig_tc.add_trace(go.Scatter(x=tc_df["date"], y=tc_df["Actual"], mode="lines+markers", name="Actual", line=dict(color="black", width=3)))
    for m in available_models:
        fig_tc.add_trace(go.Scatter(x=tc_df["date"], y=tc_df[m], mode="lines", name=m))
    fig_tc.update_layout(xaxis_title="Holdout Date", yaxis_title=target_metric.title(), height=400, hovermode="x unified")
    st.plotly_chart(fig_tc, use_container_width=True)

with tab4:
    st.subheader(f"{selected_store} — Category-Level Daily Demand")
    cat_df = (
        cat_daily[cat_daily["store_location"] == selected_store]
        .groupby("product_category", as_index=False)[["quantity", "revenue"]]
        .sum()
        .sort_values(target_metric, ascending=False)
    )
    fig_cat = px.bar(
        cat_df,
        x="product_category",
        y=target_metric,
        color="product_category",
        title=f"Total {target_metric.title()} by Product Category",
    )
    fig_cat.update_layout(showlegend=False, height=400)
    st.plotly_chart(fig_cat, use_container_width=True)
