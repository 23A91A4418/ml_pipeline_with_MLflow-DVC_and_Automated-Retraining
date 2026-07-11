# End-to-End MLOps Pipeline with MLflow, DVC, and Automated Retraining

This project builds a robust, complete end-to-end MLOps pipeline for a machine learning model. It covers:
- **Data Version Control (DVC)** for tracking datasets and pipeline stages.
- **Great Expectations** for automated training data validation.
- **MLflow** for hyperparameter tracking, model evaluation, and central model registry.
- **FastAPI** to serve the trained production model via a REST API.
- **Docker Compose** to containerize and orchestrate the DB, MLflow Tracking Server, and FastAPI App.
- **Evidently AI** for monitoring incoming production traffic and detecting statistical data drift.
- **Automated Retraining Loop** triggered conditionally by drift detection.

---

## Project Structure

```text
.
├── .dvc/                # DVC configuration
├── data/
│   ├── raw/             # Raw, immutable data (customer_churn.csv, production_churn.csv)
│   └── processed/       # Processed data for training (train.csv, test.csv)
├── great_expectations/  # Data validation suites and validation results
├── reports/             # HTML data drift reports (data_drift_report.html)
├── src/
│   ├── api/             # FastAPI application
│   │   ├── __init__.py
│   │   └── main.py
│   ├── __init__.py
│   ├── config.py        # Centralized configurations
│   ├── data_processing.py # Processes raw data & runs Great Expectations validation
│   ├── generate_data.py # Generates synthetic churn data
│   ├── monitoring.py    # Executes data drift detection via Evidently AI
│   └── train.py         # Runs training runs, logs to MLflow, registers Production model
├── tests/               # Pytest test suite
│   ├── test_api.py
│   └── test_data_processing.py
├── .env                 # Environment variables for Compose and python scripts
├── .env.example         # Template for environment variables
├── .gitignore           # File to ignore virtualenv, data, and log caches
├── Dockerfile           # FastAPI container definition
├── docker-compose.yml   # Services orchestration (db, mlflow-server, api)
├── dvc.yaml             # DVC pipeline stages
└── requirements.txt     # Python packages definition
```

---

## Installation & Setup

### 1. Prerequisites
Ensure you have the following installed:
- Python 3.10+
- Git
- Docker and Docker Compose

### 2. Set Up Environment
Copy `.env.example` to `.env` if you haven't already:
```bash
cp .env.example .env
```

Install the local python packages:
```bash
python -m venv .venv
.venv\Scripts\activate      # On Windows
source .venv/bin/activate    # On Linux/macOS
pip install -r requirements.txt
```

---

## Step-by-Step Run Instructions

### Step 1: Generate Data & Initialize DVC
Run the data generation script to produce `customer_churn.csv` (baseline training) and `production_churn.csv` (drifted production traffic):
```bash
python src/generate_data.py
```

Initialize DVC (locally tracked) and run the pipeline stage:
```bash
dvc init --no-scm
dvc add data/raw/customer_churn.csv
dvc repro
```
This tracks the raw dataset and processes it through `src/data_processing.py` to create `data/processed/train.csv` and `data/processed/test.csv`.

### Step 2: Start Infrastructure
Build and start the containerized database, MLflow server, and serving API:
```bash
docker-compose up --build -d
```
Verify that all services are running and healthy. You can check the MLflow Tracking Server UI at http://localhost:5000.

### Step 3: Run Model Training & MLflow Experiments
Train the models (creates 3 runs with different RandomForest hyperparameters, logs them to MLflow, registers the best model under `production-model` in the registry, and transitions it to the `Production` stage):
```bash
python src/train.py
```

### Step 4: Verify Serving API
Once the model is registered in production, query the FastAPI application:
- **Health Check**: `GET http://localhost:8000/health`
- **Predict Endpoint**: `POST http://localhost:8000/predict`
  
Example Payload:
```json
{
  "credit_score": 620.0,
  "age": 45.0,
  "tenure": 3,
  "balance": 95000.0,
  "num_of_products": 2,
  "has_cr_card": 1,
  "is_active_member": 0,
  "estimated_salary": 110000.0
}
```

Malformed or missing input fields will return a `422 Unprocessable Entity` status code automatically.

### Step 5: Run Drift Detection & Retraining Loop
Evaluate the simulated production data for drift:
```bash
python src/monitoring.py
```
This generates the Evidently AI report at `reports/data_drift_report.html`.

To trigger retraining conditionally based on drift, create the flag file:
```bash
# Retraining is skipped if drift_detected.flag doesn't exist
python src/retrain.py

# Create the drift detected flag file
New-Item -Path "drift_detected.flag" -ItemType "file"  # PowerShell
touch drift_detected.flag                             # Bash

# Trigger retraining again - this time it will run
python src/retrain.py
```

---

## Running Tests
Run the pytest suite to verify logic and check code coverage (minimum 60% required):
```bash
pytest --cov=src --cov-report=term-missing tests/
```