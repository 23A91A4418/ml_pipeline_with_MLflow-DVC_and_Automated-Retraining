import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
import mlflow
import mlflow.sklearn
from mlflow.tracking import MlflowClient
from src.config import DATA_PROCESSED_TRAIN, DATA_PROCESSED_TEST, MODEL_NAME, MLFLOW_TRACKING_URI

def train_and_evaluate():
    print(f"Setting MLflow tracking URI to: {MLFLOW_TRACKING_URI}")
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    
    experiment_name = "churn-prediction"
    mlflow.set_experiment(experiment_name)
    
    # Load processed data
    print("Loading processed train/test data...")
    train_df = pd.read_csv(DATA_PROCESSED_TRAIN)
    test_df = pd.read_csv(DATA_PROCESSED_TEST)
    
    # Split features and target
    X_train = train_df.drop(columns=["churn"])
    y_train = train_df["churn"]
    X_test = test_df.drop(columns=["churn"])
    y_test = test_df["churn"]
    
    # Define runs parameters
    runs_params = [
        {"n_estimators": 50, "max_depth": 3},
        {"n_estimators": 100, "max_depth": 5},
        {"n_estimators": 150, "max_depth": 7}
    ]
    
    best_f1 = -1.0
    best_run_id = None
    
    for i, params in enumerate(runs_params):
        run_name = f"rf_run_{i+1}"
        with mlflow.start_run(run_name=run_name) as run:
            print(f"Starting MLflow Run {i+1} with params {params}...")
            
            # Train RandomForest model
            clf = RandomForestClassifier(
                n_estimators=params["n_estimators"],
                max_depth=params["max_depth"],
                random_state=42
            )
            clf.fit(X_train, y_train)
            
            # Evaluate model
            y_pred = clf.predict(X_test)
            acc = accuracy_score(y_test, y_pred)
            prec = precision_score(y_test, y_pred, zero_division=0)
            rec = recall_score(y_test, y_pred, zero_division=0)
            f1 = f1_score(y_test, y_pred, zero_division=0)
            
            # Log hyperparameters
            mlflow.log_params(params)
            
            # Log metrics
            mlflow.log_metric("accuracy", acc)
            mlflow.log_metric("precision", prec)
            mlflow.log_metric("recall", rec)
            mlflow.log_metric("f1_score", f1)
            
            # Log model artifact
            mlflow.sklearn.log_model(clf, "model")
            
            print(f"Run {i+1} results -> Accuracy: {acc:.4f}, F1-Score: {f1:.4f}")
            
            if f1 > best_f1:
                best_f1 = f1
                best_run_id = run.info.run_id

    print(f"Best run F1-score: {best_f1:.4f} (Run ID: {best_run_id})")
    
    # Register the best model and promote to 'Production'
    if best_run_id:
        model_uri = f"runs:/{best_run_id}/model"
        print(f"Registering model as '{MODEL_NAME}'...")
        model_details = mlflow.register_model(model_uri, MODEL_NAME)
        
        print("Promoting model to 'Production' stage...")
        client = MlflowClient()
        client.transition_model_version_stage(
            name=MODEL_NAME,
            version=model_details.version,
            stage="Production",
            archive_existing_versions=True
        )
        print(f"Successfully promoted version {model_details.version} to Production.")

if __name__ == "__main__":
    train_and_evaluate()
