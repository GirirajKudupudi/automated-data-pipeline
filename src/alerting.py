import json
import os
from datetime import datetime


def check_and_alert(monitoring_result, drift_results=None):
    """Check monitoring results and generate alerts."""
    print("\n" + "=" * 60)
    print("ALERT SYSTEM")
    print("=" * 60)
    
    alerts = []
    
    # Check model performance
    if monitoring_result.get('status') == 'DEGRADED':
        alerts.append({
            'type': 'MODEL_DEGRADATION',
            'severity': 'HIGH',
            'message': f"Model performance degraded. Accuracy: {monitoring_result['accuracy']}, AUC: {monitoring_result['roc_auc']}",
            'action': 'Retrain model with recent data'
        })
    
    # Check data drift
    if drift_results:
        drifted = [k for k, v in drift_results.items() if v.get('drifted', False)]
        if len(drifted) > 3:
            alerts.append({
                'type': 'DATA_DRIFT',
                'severity': 'MEDIUM',
                'message': f"{len(drifted)} features have drifted: {drifted[:5]}",
                'action': 'Investigate data source changes'
            })
    
    # Log alerts
    alert_log = {
        'timestamp': datetime.now().isoformat(),
        'total_alerts': len(alerts),
        'alerts': alerts
    }
    
    alert_file = 'data/processed/alerts_history.json'
    history = []
    if os.path.exists(alert_file):
        with open(alert_file, 'r') as f:
            history = json.load(f)
    history.append(alert_log)
    with open(alert_file, 'w') as f:
        json.dump(history, f, indent=2)
    
    if alerts:
        print(f"\n🚨 {len(alerts)} ALERT(S) GENERATED:")
        for alert in alerts:
            icon = "🔴" if alert['severity'] == 'HIGH' else "🟡"
            print(f"  {icon} [{alert['severity']}] {alert['type']}")
            print(f"     {alert['message']}")
            print(f"     Action: {alert['action']}")
    else:
        print("\n✅ No alerts. All systems healthy.")
    
    return alerts


if __name__ == "__main__":
    # Test with a sample degraded result
    test_result = {'status': 'DEGRADED', 'accuracy': 0.45, 'roc_auc': 0.48}
    alerts = check_and_alert(test_result)