# Automated Data Pipeline

I built this because most data science projects end at model training. In production, the model is just the beginning. You need automated data ingestion, feature computation, model retraining, performance monitoring, drift detection, and alerting. This project covers the full loop.

## What It Does

This is an end-to-end automated pipeline that ingests stock market data for 5 tickers, calculates 14 technical indicators, trains a prediction model, monitors the model for performance degradation and data drift, and generates alerts when something goes wrong. The entire pipeline is orchestrated with Prefect and runs with a single command.

There is also a monitoring dashboard where you can see the system status, stock trends, RSI indicators, feature importance, volatility comparison, and pipeline run history. You can even trigger a pipeline run directly from the dashboard.

## Screenshots

![Dashboard](assets/Data%20pipeline%201.png)
![Charts](assets/Data%20Pipeline%202.png)

## The Pipeline

The pipeline has five stages and each one is a separate Prefect task:

**Stage 1 — Ingest.** Pulls daily OHLCV data (Open, High, Low, Close, Volume) for AAPL, GOOGL, MSFT, AMZN, and TSLA. In production this would connect to a real market data API. The raw data is saved to disk with timestamps for auditability.

**Stage 2 — Transform.** Calculates 14 technical indicators from the raw price data. This includes Simple Moving Averages (5, 20, 50 day), Exponential Moving Averages, MACD and signal line, RSI (Relative Strength Index), Bollinger Bands and bandwidth, daily returns and 20-day rolling volatility, volume ratios against moving average, and 5-day and 20-day price momentum. It also creates the prediction target: whether the next day's price goes up or down.

**Stage 3 — Train.** Trains a Random Forest classifier on the technical indicators to predict next-day price direction. Uses time-based splitting instead of random splitting because this is time series data. Logs accuracy, ROC-AUC, and feature importance to a metrics history file.

**Stage 4 — Monitor.** Runs two checks on the trained model. Data drift detection compares statistical properties of new data against training data and flags features that have shifted significantly. Performance monitoring evaluates the model on recent data and checks if accuracy or AUC have dropped below acceptable thresholds.

**Stage 5 — Alert.** If the monitoring stage detects degradation or drift, the alerting system generates structured alerts with severity levels and recommended actions. All alerts are logged with timestamps for tracking.

## How to Run

```bash
# Clone the repo
git clone https://github.com/GirirajKudupudi/automated-data-pipeline.git
cd automated-data-pipeline

# Install dependencies
pip install prefect pandas scikit-learn plotly streamlit joblib

# Run the full pipeline
python -m src.pipeline

# Launch the monitoring dashboard
streamlit run app.py
```

## What I Learned

Building this project changed how I think about machine learning. Training a model is maybe 20% of the work. The other 80% is everything around it — making sure data flows reliably, features are computed correctly, the model stays accurate over time, and someone gets notified when things break.

A few specific lessons:

Time-based splitting matters for time series. Random train-test splits on time series data cause data leakage because future information bleeds into the training set. I used chronological splitting where the model only trains on past data and tests on future data. This is what production systems do.

Monitoring is not optional. A model that was 95% accurate at deployment can quietly degrade to 60% accuracy if the underlying data distribution shifts. Without monitoring, nobody notices until customers complain. The drift detection in this pipeline catches those shifts automatically.

Prefect makes orchestration clean. Each pipeline stage is a separate task with its own logging, error handling, and retry logic. If the ingestion step fails, the pipeline stops before wasting time on training. This is the difference between a script and a production pipeline.

## Tech Stack

- **Prefect** — workflow orchestration with task-level tracking
- **Python** — primary language
- **Pandas** — data manipulation and feature engineering
- **Scikit-learn** — Random Forest model training
- **Plotly** — interactive monitoring visualizations
- **Streamlit** — monitoring dashboard with dark theme

## Project Structure

- **src/data_ingestion.py** — pulls stock data for multiple tickers
- **src/data_transformation.py** — calculates 14 technical indicators
- **src/model_training.py** — trains and evaluates prediction model
- **src/model_monitoring.py** — data drift detection and performance monitoring
- **src/alerting.py** — generates structured alerts with severity levels
- **src/pipeline.py** — Prefect flow connecting all stages
- **app.py** — Streamlit monitoring dashboard
- **models/** — saved model artifacts (generated locally)
- **data/raw/** — raw stock data files
- **data/processed/** — features, metrics, monitoring logs, alerts

## What I Would Improve

In a production environment I would add scheduled runs using Prefect's deployment system so the pipeline runs automatically every day. I would connect to a real market data API instead of synthetic data. I would add a PostgreSQL database instead of CSV files for proper data persistence. I would set up Slack or email notifications for critical alerts. I would add A/B testing to compare model versions before promoting to production. And I would containerize everything with Docker for consistent deployments.

## About Me

I'm Giriraj Kudupudi. I have a Master's in Data Analytics and I'm building production-grade data and AI systems. This is the fourth project in my portfolio covering analytics, ML engineering, RAG/LLM systems, and now data engineering with MLOps.

- [GitHub](https://github.com/GirirajKudupudi)
- [LinkedIn](https://linkedin.com/in/giriraj-kudupudi-6469ba192)
