import pandas as pd
from evidently.report import Report
from evidently.metric_preset import DataDriftPreset
from src.config import DATA_RAW_DIR, DRIFT_REPORT_PATH, REPORTS_DIR

def run_drift_detection():
    reference_path = DATA_RAW_DIR / "customer_churn.csv"
    current_path = DATA_RAW_DIR / "production_churn.csv"
    
    print(f"Loading reference data: {reference_path}")
    print(f"Loading current data: {current_path}")
    
    if not reference_path.exists() or not current_path.exists():
        raise FileNotFoundError(
            "Reference or current datasets not found. Please run src/generate_data.py first."
        )
        
    reference_df = pd.read_csv(reference_path)
    current_df = pd.read_csv(current_path)
    
    # Check data drift on input features, so exclude the target 'churn'
    features_to_monitor = [c for c in reference_df.columns if c != "churn"]
    
    ref_features = reference_df[features_to_monitor]
    cur_features = current_df[features_to_monitor]
    
    print("Computing data drift using Evidently AI...")
    drift_report = Report(metrics=[DataDriftPreset()])
    drift_report.run(reference_data=ref_features, current_data=cur_features)
    
    # Ensure directory exists
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    
    drift_report.save_html(str(DRIFT_REPORT_PATH))
    print(f"Data drift HTML report saved to: {DRIFT_REPORT_PATH}")
    
    # Optional: we can check if drift is detected by reading the report summary
    # Evidently metrics are accessible from the report object
    report_dict = drift_report.as_dict()
    # Path in JSON for evidently v0.4+:
    # metrics -> DataDriftTable -> result -> dataset_drift / number_of_drifted_columns
    drift_detected = False
    try:
        metrics = report_dict.get("metrics", [])
        for m in metrics:
            if m.get("metric") == "DatasetDriftMetric":
                drift_detected = m.get("result", {}).get("dataset_drift", False)
                break
    except Exception as e:
        print(f"Could not parse drift metric details: {e}")
        
    print(f"Evidently Drift Detection Status -> Dataset Drift Detected: {drift_detected}")
    return drift_detected

if __name__ == "__main__":
    run_drift_detection()
