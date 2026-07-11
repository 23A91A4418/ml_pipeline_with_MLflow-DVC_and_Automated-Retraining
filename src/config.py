import os
from pathlib import Path

# Base Directory
BASE_DIR = Path(__file__).resolve().parent.parent

# MLflow config
MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_NAME = os.getenv("MODEL_NAME", "production-model")

# Data paths
DATA_RAW_DIR = BASE_DIR / "data" / "raw"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
REPORTS_DIR = BASE_DIR / "reports"

DATA_RAW_PATH = DATA_RAW_DIR / "customer_churn.csv"
DATA_PROCESSED_TRAIN = DATA_PROCESSED_DIR / "train.csv"
DATA_PROCESSED_TEST = DATA_PROCESSED_DIR / "test.csv"

# Drift and retraining
DRIFT_REPORT_PATH = REPORTS_DIR / "data_drift_report.html"
DRIFT_FLAG_PATH = BASE_DIR / "drift_detected.flag"

# Make sure directories exist
DATA_RAW_DIR.mkdir(parents=True, exist_ok=True)
DATA_PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
REPORTS_DIR.mkdir(parents=True, exist_ok=True)
