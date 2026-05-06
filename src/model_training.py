import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score, accuracy_score
from sklearn.preprocessing import StandardScaler
import joblib
import os
import json
from datetime import datetime


def prepare_features(df):
    """Prepare features for model training."""
    feature_cols = [
        'sma_5', 'sma_20', 'sma_50', 'ema_12', 'ema_26',
        'macd', 'macd_signal', 'rsi', 'bb_width',
        'daily_return', 'volatility_20', 'volume_ratio',
        'momentum_5', 'momentum_20'
    ]
    
    X = df[feature_cols].copy()
    y = df['target'].copy()
    
    return X, y, feature_cols


def train_model(df):
    """Train a stock direction prediction model."""
    print("=" * 60)
    print("MODEL TRAINING")
    print("=" * 60)
    
    X, y, feature_cols = prepare_features(df)
    
    # Time-based split (not random — this is time series data)
    split_idx = int(len(X) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]
    
    print(f"Train: {len(X_train)} rows | Test: {len(X_test)} rows")
    print(f"Train target distribution: {y_train.value_counts().to_dict()}")
    
    # Scale
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train Random Forest
    model = RandomForestClassifier(
        n_estimators=200, max_depth=10,
        min_samples_split=10, random_state=42, n_jobs=-1
    )
    model.fit(X_train_scaled, y_train)
    
    # Evaluate
    y_pred = model.predict(X_test_scaled)
    y_prob = model.predict_proba(X_test_scaled)[:, 1]
    
    accuracy = accuracy_score(y_test, y_pred)
    roc_auc = roc_auc_score(y_test, y_prob)
    
    print(f"\nAccuracy: {accuracy:.4f}")
    print(f"ROC-AUC: {roc_auc:.4f}")
    print(f"\n{classification_report(y_test, y_pred, target_names=['Down', 'Up'])}")
    
    # Feature importance
    importance = pd.DataFrame({
        'feature': feature_cols,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print("Feature Importance:")
    for _, row in importance.head(10).iterrows():
        bar = "█" * int(row['importance'] * 100)
        print(f"  {row['feature']:20s} | {row['importance']:.4f} | {bar}")
    
    # Save model artifacts
    os.makedirs('models', exist_ok=True)
    joblib.dump(model, 'models/stock_model.pkl')
    joblib.dump(scaler, 'models/stock_scaler.pkl')
    joblib.dump(feature_cols, 'models/feature_cols.pkl')
    
    # Save metrics
    metrics = {
        'timestamp': datetime.now().isoformat(),
        'accuracy': round(accuracy, 4),
        'roc_auc': round(roc_auc, 4),
        'train_size': len(X_train),
        'test_size': len(X_test),
        'model': 'RandomForest',
        'n_features': len(feature_cols)
    }
    
    # Append to metrics history
    metrics_file = 'data/processed/metrics_history.json'
    history = []
    if os.path.exists(metrics_file):
        with open(metrics_file, 'r') as f:
            history = json.load(f)
    history.append(metrics)
    with open(metrics_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    importance.to_csv('data/processed/feature_importance.csv', index=False)
    
    print(f"\nModel saved to models/stock_model.pkl")
    print(f"Metrics saved to {metrics_file}")
    
    return model, scaler, metrics


if __name__ == "__main__":
    df = pd.read_csv('data/processed/stocks_features.csv')
    print(f"Loaded {len(df)} rows\n")
    model, scaler, metrics = train_model(df)