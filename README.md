# Data-Driven Forecasting & Peak Demand Prediction for Afficionado Coffee Roasters

[![Streamlit App](https://img.shields.io/badge/Streamlit-Dashboard-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)](https://www.python.org/)

An end-to-end predictive retail intelligence system for **Afficionado Coffee Roasters**, transforming granular transaction logs (149,116 transactions across 3 NYC-area stores) into store-level short-term (1–7 days) and medium-term (14–30 days) demand forecasts, rush-hour peak predictions, and uncertainty-aware inventory & staffing plans.

## Project Structure

```text
├── app.py                      # Interactive Streamlit dashboard
├── src/
│   └── pipeline.py             # ETL, feature engineering, 5 forecasting models & KPIs
├── data/
│   ├── coffee_sales.xlsx       # Raw transaction dataset
│   └── processed/              # Precomputed parquet & JSON artifacts for fast UI
├── docs/
│   ├── research_paper.md       # Full research paper (EDA, methodology, results)
│   └── executive_summary.md    # Executive summary for stakeholders
└── requirements.txt
```

## Quick Start

```bash
pip install -r requirements.txt
python src/pipeline.py
streamlit run app.py
```

## Key Features
- **5 Forecasting Models**: Naive (Seasonal), Moving Average, Exponential Smoothing (Holt-Winters), SARIMA, and Gradient Boosting (`HistGradientBoostingRegressor`).
- **Store-Level Granularity**: Separate models and evaluations for **Astoria**, **Hell's Kitchen**, and **Lower Manhattan**.
- **Uncertainty Quantification**: 95% prediction intervals (best-case vs. worst-case scenarios).
- **Peak Demand Heatmaps**: Hour × Day-of-Week demand intensity for proactive barista scheduling.
