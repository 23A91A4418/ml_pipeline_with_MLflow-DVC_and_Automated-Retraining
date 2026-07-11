import os
from src.config import DRIFT_FLAG_PATH
from src.train import train_and_evaluate

def main():
    print(f"Retraining Trigger: Checking for drift flag at: {DRIFT_FLAG_PATH}")
    if not DRIFT_FLAG_PATH.exists():
        print(f"Retraining skipped. Flag file '{DRIFT_FLAG_PATH.name}' does not exist in repository root.")
        return
        
    print(f"Drift detected flag '{DRIFT_FLAG_PATH.name}' is present. Triggering model retraining pipeline...")
    train_and_evaluate()
    print("Retraining and registration of new model version completed.")

if __name__ == "__main__":
    main()
