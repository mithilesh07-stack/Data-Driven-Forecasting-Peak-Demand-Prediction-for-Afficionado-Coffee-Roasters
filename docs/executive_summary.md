# Executive Summary: Predictive Retail Intelligence for Afficionado Coffee Roasters

## Overview
Afficionado Coffee Roasters has transitioned from reactive historical reporting to **proactive, data-driven demand forecasting**. By analyzing **149,116 transactions** across **Astoria**, **Hell's Kitchen**, and **Lower Manhattan**, this project delivers store-level sales forecasts (1–30 days), rush-hour peak predictions, and uncertainty bounds through an interactive **Streamlit Web Application**.

## Key Business Outcomes
1. **Short- & Medium-Term Visibility:** Accurate 1–7 day and 14–30 day forecasts for both **Revenue ($)** and **Unit Quantity** per store.
2. **Rush-Hour Peak Capture:** Hourly demand heatmaps pinpoint 7:00 AM–10:00 AM surges by day of week, enabling precise barista shift alignment.
3. **Waste Reduction & Stockout Prevention:** 95% confidence intervals (Best-Case vs. Worst-Case scenarios) allow managers to balance perishable bakery/milk orders against customer service levels.
4. **Model Rigor:** Five statistical and machine learning models (Naive, Moving Average, Holt-Winters, SARIMA, Gradient Boosting) are benchmarked per store on a strict 14-day chronological holdout.

## Strategic Recommendations
- **Adopt Store-Specific Planning:** Replace uniform chain-wide inventory rules with store-level forecasts from the Streamlit dashboard.
- **Weekly Forecast Cadence:** Review the 7-day forecast every Sunday evening for Monday–Sunday staffing and supplier orders.
- **Monitor Peak Error Rate:** Track rush-hour accuracy weekly to ensure morning commuter demand is consistently captured.
