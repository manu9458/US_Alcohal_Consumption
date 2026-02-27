# U.S. Alcohol Consumption Predictive Platform (1977–2023)

## 📌 Executive Summary
A comprehensive, end-to-end data science and machine learning platform built to analyze, forecast, and extract causal insights from U.S. alcohol consumption data covering 46 years. This system transitions raw localized volume data into predictive, macro-economic intelligence.

## 🏗 System Architecture

The project is structured hierarchically to segregate distinct ML operational layers from the presentation layer:

```text
[ Raw Data Ingest: 1977-2023 Demographics ]
            │
            ▼ 
[ Module 1: Data Engineering Engine ]
  - Automated validation, outlier handling, stationarity modeling (ADF)
            │
            ▼
[ Core Analytical Compute Services ]
  ├── Module 2: AutoML Time-Series Engine (SARIMA, XGBoost, Prophet + MLFlow)
  ├── Module 3: Causal Impact Inference (Interrupted Time Series via OLS)
  ├── Module 4: Anomaly Detection (Isolations Forests, Z-Score, PELT Breakpoints)
  └── Module 5: Geographic Segmentation (PCA, K-Means Clustering on Volatility)
            │
            ▼
[ Module 6: Probabilistic Scenario Simulator ]
  - Computes compound terminal Deltas (Baseline vs. Modifier Hooks)
            │
            ▼
[ Module 7: Executive Interactive Dashboard ]
  - Flask UI deployed via Docker for real-time stakeholder interaction.
```

## 💼 Business Impact Narrative

Understanding macro-consumption trends isn't merely an academic exercise—it is pivotal for taxation forecasting, public health resource allocation, and market expansion strategy. By engineering a unified analytics stack, we transition from reactive reporting to proactive modeling. Specifically, uncovering the precise quantitative shift executed by the 2008 Financial Crisis and the COVID-19 pandemic allows policy-makers to dynamically model future supply-chain stresses. 

This platform transforms unstructured historical latency into actionable forward-looking simulation, enabling a standard error reduction in forecasting by implementing dynamic rolling-window evaluations against Prophet and XGBoost ensembles.


**Key Technical Achievements:**
📉 **AutoML Time-Series Forecasting:** Built a dynamic engine testing ARIMA, XGBoost, and Prophet, tracked entirely via MLflow for strict model governance.
🔍 **Causal Policy Intel:** Implemented Interrupted Time Series (ITS) to numerically prove the behavioral impact of structural shocks like the '08 Financial Crisis.
🚨 **Unsupervised Anomaly Detection:** Leveraged Isolation Forests and PELT algorithmic changepoint detection to flag long-term volatility shifts.
🤖 **Predictive Simulation Engine:** An interactive layer allowing users to define forward-looking growth modifiers against ML baselines.

Packaged within Docker, this project bridges the gap between deep statistical analysis and actionable executive strategy. 

# Setup & Installation

### Local Execution (Virtual Environment)
```bash
python -m venv venv
source venv/bin/activate  # Or venv\Scripts\activate on Windows
pip install -r requirements.txt
python app/main.py
```

### Docker Execution (Production Mock)
```bash
docker-compose up --build
```
Navigate to `http://localhost:8501`.
