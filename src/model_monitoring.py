import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, roc_auc_score
import joblib
import json
import os
from datetime import datetime


def check_data_drift(new_data, reference_data, threshold=0.1):
    """Check if new data has drifted from training data."""
    print("=" * 60)
    print("DATA DRIFT CHECK")
    print("=" * 60)
    
    drift_results = {}
    drifted_features = []
    
    numeric_cols = new_data.select_dtypes(include=[np.number]).columns
    common_cols = [c for c in numeric_cols if c in reference_data.columns]
    
    for col in common_cols:
        ref_mean = reference_data[col].mean()
        new_mean = new_data[col].mean()
        ref_std = reference_data[col].std()
        
        if ref_std == 0:
            continue
        
        # Normalized difference
        diff = abs(new_mean - ref_mean) / (ref_std + 1e-10)
        is_drifted = diff > threshold * 10  # Flag if more than 1 std away
        
        drift_results[col] = {
            'reference_mean': round(ref_mean, 4),
            'new_mean': round(new_mean, 4),
            'normalized_diff': round(diff, 4),
            'drifted': is_drifted
        }
        
        if is_drifted:
            drifted_features.append(col)
    
    drift_count = len(drifted_features)
    total_features = len(drift_results)
    drift_pct = (drift_count / total_features * 100) if total_features > 0 else 0
    
    print(f"Features checked: {total_features}")
    print(f"Features drifted: {drift_count} ({drift_pct:.1f}%)")
    
    if drifted_features:
        print(f"Drifted features: {drifted_features}")
    else:
        print("No significant drift detected.")
    
    return drift_results, drifted_features


def check_model_performance(model, scaler, feature_cols, new_data, min_accuracy=0.50, min_auc=0.50):
    """Check if model performance has degraded on new data."""
    print("\n" + "=" * 60)
    print("MODEL PERFORMANCE CHECK")
    print("=" * 60)
    
    X_new = new_data[feature_cols]
    y_new = new_data['target']
    
    X_scaled = scaler.transform(X_new)
    y_pred = model.predict(X_scaled)
    y_prob = model.predict_proba(X_scaled)[:, 1]
    
    accuracy = accuracy_score(y_new, y_pred)
    roc_auc = roc_auc_score(y_new, y_prob)
    
    print(f"Accuracy: {accuracy:.4f} (threshold: {min_accuracy})")
    print(f"ROC-AUC: {roc_auc:.4f} (threshold: {min_auc})")
    
    alerts = []
    if accuracy < min_accuracy:
        alerts.append(f"ALERT: Accuracy dropped to {accuracy:.4f} (below {min_accuracy})")
    if roc_auc < min_auc:
        alerts.append(f"ALERT: ROC-AUC dropped to {roc_auc:.4f} (below {min_auc})")
    
    if alerts:
        print("\n⚠️ PERFORMANCE DEGRADATION DETECTED:")
        for alert in alerts:
            print(f"  {alert}")
        print("  → Consider retraining the model with recent data")
    else:
        print("\n✅ Model performance is within acceptable range")
    
    # Save monitoring results
    result = {
        'timestamp': datetime.now().isoformat(),
        'accuracy': round(accuracy, 4),
        'roc_auc': round(roc_auc, 4),
        'data_points': len(new_data),
        'alerts': alerts,
        'status': 'DEGRADED' if alerts else 'HEALTHY'
    }
    
    monitor_file = 'data/processed/monitoring_history.json'
    history = []
    if os.path.exists(monitor_file):
        with open(monitor_file, 'r') as f:
            history = json.load(f)
    history.append(result)
    with open(monitor_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    print(f"Monitoring results saved to {monitor_file}")
    
    return result


def generate_monitoring_report():
    """Generate a summary monitoring report."""
    print("\n" + "=" * 60)
    print("MONITORING SUMMARY REPORT")
    print("=" * 60)
    
    # Load metrics history
    metrics_file = 'data/processed/metrics_history.json'
    monitor_file = 'data/processed/monitoring_history.json'
    
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            metrics = json.load(f)
        print(f"\nTraining runs: {len(metrics)}")
        latest = metrics[-1]
        print(f"Latest training: {latest['timestamp']}")
        print(f"  Accuracy: {latest['accuracy']}")
        print(f"  ROC-AUC: {latest['roc_auc']}")
    
    if os.path.exists(monitor_file):
        with open(monitor_file, 'r') as f:
            monitors = json.load(f)
        print(f"\nMonitoring checks: {len(monitors)}")
        healthy = sum(1 for m in monitors if m['status'] == 'HEALTHY')
        degraded = sum(1 for m in monitors if m['status'] == 'DEGRADED')
        print(f"  Healthy: {healthy}")
        print(f"  Degraded: {degraded}")


if __name__ == "__main__":
    # Load model
    model = joblib.load('models/stock_model.pkl')
    scaler = joblib.load('models/stock_scaler.pkl')
    feature_cols = joblib.load('models/feature_cols.pkl')
    
    # Load data
    df = pd.read_csv('data/processed/stocks_features.csv')
    
    # Split: use first 80% as reference, last 20% as "new" data
    split_idx = int(len(df) * 0.8)
    reference = df.iloc[:split_idx]
    new_data = df.iloc[split_idx:]
    
    # Run checks
    drift_results, drifted = check_data_drift(new_data, reference)
    perf_result = check_model_performance(model, scaler, feature_cols, new_data)
    generate_monitoring_report()