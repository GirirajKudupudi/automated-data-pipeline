from prefect import flow, task
from datetime import datetime
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


@task(name="Ingest Data", log_prints=True)
def ingest_data():
    """Pull stock data from source."""
    from src.data_ingestion import fetch_multiple_stocks
    df = fetch_multiple_stocks()
    return df


@task(name="Transform Data", log_prints=True)
def transform_data(df):
    """Calculate technical indicators."""
    from src.data_transformation import calculate_technical_indicators
    df_feat = calculate_technical_indicators(df)
    return df_feat


@task(name="Train Model", log_prints=True)
def train_model(df):
    """Train prediction model."""
    from src.model_training import train_model as _train
    model, scaler, metrics = _train(df)
    return metrics


@task(name="Monitor Model", log_prints=True)
def monitor_model():
    """Check model performance and data drift."""
    from src.model_monitoring import (check_data_drift, 
                                       check_model_performance,
                                       generate_monitoring_report)
    import pandas as pd
    import joblib
    
    model = joblib.load('models/stock_model.pkl')
    scaler = joblib.load('models/stock_scaler.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    
    df = pd.read_csv('data/processed/stocks_features.csv')
    split_idx = int(len(df) * 0.8)
    reference = df.iloc[:split_idx]
    new_data = df.iloc[split_idx:]
    
    drift_results, drifted = check_data_drift(new_data, reference)
    perf_result = check_model_performance(model, scaler, feature_cols, new_data)
    generate_monitoring_report()
    
    return perf_result, drift_results


@task(name="Check Alerts", log_prints=True)
def check_alerts(monitoring_result, drift_results):
    """Generate alerts if needed."""
    from src.alerting import check_and_alert
    alerts = check_and_alert(monitoring_result, drift_results)
    return alerts


@flow(name="Stock Prediction Pipeline", log_prints=True)
def stock_pipeline():
    """Main pipeline: Ingest → Transform → Train → Monitor → Alert."""
    print("=" * 60)
    print(f"PIPELINE START: {datetime.now().isoformat()}")
    print("=" * 60)
    
    # Step 1: Ingest
    raw_data = ingest_data()
    
    # Step 2: Transform
    featured_data = transform_data(raw_data)
    
    # Step 3: Train
    metrics = train_model(featured_data)
    
    # Step 4: Monitor
    perf_result, drift_results = monitor_model()
    
    # Step 5: Alert
    alerts = check_alerts(perf_result, drift_results)
    
    print("\n" + "=" * 60)
    print(f"PIPELINE COMPLETE: {datetime.now().isoformat()}")
    print(f"Model Accuracy: {metrics['accuracy']}")
    print(f"Model ROC-AUC: {metrics['roc_auc']}")
    print(f"Alerts Generated: {len(alerts)}")
    print("=" * 60)


if __name__ == "__main__":
    stock_pipeline()