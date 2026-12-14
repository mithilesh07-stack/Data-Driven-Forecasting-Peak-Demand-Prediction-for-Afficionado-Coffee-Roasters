# Data-Driven Forecasting & Peak Demand Prediction for Afficionado Coffee Roasters

**Author:** Mithilesh Deshpande  
**Client:** Afficionado Coffee Roasters  
**Program:** Unified Mentor Data Science & Analytics Project  

---

## Abstract
Coffee retail demand exhibits sharp intraday volatility driven by morning commuter rushes, midday location-specific traffic, and day-of-week patterns. Historically, Afficionado Coffee Roasters relied on reactive intuition for inventory and staffing, leading to perishable waste during slowdowns and stockouts or long queues during surges. This study develops a data-driven forecasting framework over 149,116 point-of-sale transactions across three store locations (Astoria, Hell's Kitchen, and Lower Manhattan). We construct continuous hourly and daily time series, engineer lag and rolling calendar features, and benchmark five forecasting models—Naive, Moving Average, Holt-Winters Exponential Smoothing, SARIMA, and Gradient Boosting—using strict chronological holdout validation. Results demonstrate that machine learning and seasonal statistical models significantly reduce forecast error (RMSE/MAE) and capture rush-hour peaks, enabling proactive, store-specific operational planning.

---

## 1. Introduction & Problem Statement
Afficionado Coffee Roasters operates multiple retail locations with distinct customer demographics and foot-traffic rhythms. Despite possessing granular transaction logs, the organization lacked:
1. Short-term (1–7 days) and medium-term (14–30 days) store-level sales forecasts.
2. Quantitative uncertainty estimates (prediction intervals) for risk-aware procurement.
3. Predictive visibility into upcoming rush-hour peaks for barista shift scheduling.

## 2. Dataset & Exploratory Data Analysis (EDA)
The dataset comprises **149,116 transactions** from **2025** across **3 store locations** (`Astoria`, `Hell's Kitchen`, `Lower Manhattan`) and **9 product categories** (Coffee, Tea, Bakery, Drinking Chocolate, Flavours, Loose Tea, Coffee beans, Packaged Chocolate, Branded).
- **Date Reconstruction:** Chronological `transaction_id` ordering with `transaction_time` rollover detection reconstructs continuous daily timestamps.
- **Peak Demand Pattern:** Transaction volume surges sharply between **07:00 AM and 10:00 AM** across all stores, with secondary midday plateaus varying by neighborhood.
- **Category Dominance:** Coffee, Tea, and Bakery account for the majority of daily unit volume and revenue.

## 3. Methodology
### 3.1 Time-Series Construction
Transactions are aggregated into continuous `Hour × Store` and `Day × Store` grids, filling closed/zero-sale intervals with `0` to preserve temporal continuity.

### 3.2 Feature Engineering
- **Lag Features:** `t-1`, `t-7` (daily) and `t-1`, `t-24`, `t-168` (hourly).
- **Rolling Statistics:** 3-day and 7-day rolling averages.
- **Calendar Indicators:** Hour-of-day, day-of-week, and weekend flags.

### 3.3 Train–Test Strategy & Models
A strict **time-based split** (last 14 days held out for testing; no random shuffling) is applied per store:
1. **Naive Forecast** (7-day seasonal naive baseline)
2. **Moving Average** (7-day rolling mean)
3. **Exponential Smoothing** (Holt-Winters additive trend & 7-day seasonality)
4. **SARIMA** `(1,1,1)(1,1,1,7)`
5. **Gradient Boosting** (`HistGradientBoostingRegressor` with recursive multi-step forecasting)

### 3.4 Evaluation Metrics & KPIs
Models are evaluated using **MAE**, **RMSE**, **MAPE**, and **Peak Error Rate** (error on observations $\ge$ 75th percentile). Operational KPIs include **Forecast Accuracy (%)** and **Peak Demand Capture Rate (%)**.

## 4. Uncertainty & Scenario Analysis
Using holdout residual standard deviation scaled by forecast horizon ($\sqrt{h/7}$), we compute **95% prediction intervals** representing **Worst-Case** (lower bound) and **Best-Case** (upper bound) demand scenarios.

## 5. Recommendations
1. **Dynamic Barista Scheduling:** Align morning shift start times (6:30 AM – 10:30 AM) with store-specific hourly heatmaps.
2. **Perishable Inventory Buffering:** Use the 95% upper bound for high-margin, non-perishable items and the expected forecast for fresh bakery stock to minimize waste.
3. **Store-Specific Procurement:** Tailor coffee bean and milk replenishment to each store's forecasted growth trajectory rather than uniform chain-wide allocations.
