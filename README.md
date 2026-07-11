# End-to-End MLOps Pipeline with MLflow, DVC, and Automated Retraining

## Overview

This project demonstrates a complete end-to-end MLOps pipeline for a Machine Learning model. It integrates modern MLOps tools to automate data versioning, validation, experiment tracking, model serving, monitoring, and retraining.

## Features

- Data Version Control (DVC) for dataset and pipeline versioning
- Great Expectations for automated data validation
- MLflow for experiment tracking and Model Registry
- FastAPI for serving the production model via REST APIs
- Docker Compose for orchestrating PostgreSQL, MLflow, and FastAPI services
- Evidently AI for production data drift detection
- Automated retraining based on detected data drift
- Unit testing using Pytest

---

# Tech Stack

- Python 3.10+
- FastAPI
- MLflow
- DVC
- PostgreSQL
- Docker & Docker Compose
- Great Expectations
- Evidently AI
- Scikit-learn
- Pandas
- NumPy
- Pytest

---

# Project Structure

```text
.
├── .dvc/
├── data/
│   ├── raw/
│   │   ├── customer_churn.csv
│   │   └── production_churn.csv
│   └── processed/
│       ├── train.csv
│       └── test.csv
│
├── great_expectations/
├── reports/
│   └── data_drift_report.html
│
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── generate_data.py
│   ├── data_processing.py
│   ├── train.py
│   ├── monitoring.py
│   ├── retrain.py
│   └── api/
│       ├── __init__.py
│       └── main.py
│
├── tests/
│   ├── test_api.py
│   └── test_data_processing.py
│
├── mlruns/
├── postgres_data/
├── Dockerfile
├── Dockerfile.mlflow
├── docker-compose.yml
├── dvc.yaml
├── requirements.txt
├── .env.example
└── README.md
```

---

# Prerequisites

Install the following software before running the project.

- Python 3.10+
- Git
- Docker Desktop
- Docker Compose

---

# Installation

## Clone Repository

```bash
git clone https://github.com/23A91A4418/ml_pipeline_with_MLflow-DVC_and_Automated-Retraining.git

cd ml_pipeline_with_MLflow-DVC_and_Automated-Retraining
```

---

## Create Virtual Environment

### Windows

```bash
python -m venv .venv
.venv\Scripts\activate
```

### Linux/macOS

```bash
python3 -m venv .venv
source .venv/bin/activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

Verify installations

```bash
python --version
dvc --version
```

---

# Configure Environment Variables

Create a `.env` file in the project root.

```env
POSTGRES_USER=mlflow
POSTGRES_PASSWORD=mlflow123
POSTGRES_DB=mlflow

MLFLOW_TRACKING_URI=http://localhost:5000
```

---

# Running the Project

## Step 1: Generate Synthetic Dataset

```bash
python -m src.generate_data
```

This creates:

```
data/raw/customer_churn.csv
data/raw/production_churn.csv
```

---

## Step 2: Initialize DVC

Run only once.

```bash
dvc init --no-scm
```

Track dataset

```bash
dvc add data/raw/customer_churn.csv
```

Execute pipeline

```bash
dvc repro
```

After successful execution, the following files will be generated:

```
data/processed/train.csv
data/processed/test.csv
```

---

## Step 3: Start Infrastructure

```bash
docker compose up --build -d
```

This starts

- PostgreSQL
- MLflow Tracking Server
- FastAPI API

Verify containers

```bash
docker ps
```

---

## Step 4: Open MLflow

```
http://localhost:5000
```

Initially, no experiments will be visible.

---

## Step 5: Train Model

```bash
python -m src.train
```

Training will

- Train multiple Random Forest models
- Log parameters
- Log metrics
- Save artifacts
- Register best model in MLflow Model Registry

Refresh MLflow UI to view the experiments.

---

## Step 6: Verify FastAPI

Swagger UI

```
http://localhost:8000/docs
```

Health endpoint

```
GET /health
```

Prediction endpoint

```
POST /predict
```

Example Request

```json
{
  "credit_score": 620,
  "age": 45,
  "tenure": 3,
  "balance": 95000,
  "num_of_products": 2,
  "has_cr_card": 1,
  "is_active_member": 0,
  "estimated_salary": 110000
}
```

---

## Step 7: Detect Data Drift

```bash
python -m src.monitoring
```

Generates

```
reports/data_drift_report.html
```

Open the report in a browser to inspect drift statistics.

---

## Step 8: Retrain Model

Without drift

```bash
python -m src.retrain
```

Retraining will be skipped.

Create drift flag

### Windows PowerShell

```powershell
New-Item drift_detected.flag -ItemType File
```

### Linux/macOS

```bash
touch drift_detected.flag
```

Run retraining again

```bash
python -m src.retrain
```

The model will be retrained and logged to MLflow.

---

# Running Tests

```bash
pytest --cov=src --cov-report=term-missing tests/
```

---

# API Endpoints

| Method | Endpoint | Description |
|---------|----------|-------------|
| GET | `/health` | Health Check |
| POST | `/predict` | Customer Churn Prediction |

---

# MLflow Dashboard

```
http://localhost:5000
```

Features

- Experiment Tracking
- Metrics
- Parameters
- Artifacts
- Model Registry

---

# Docker Services

| Service | Port |
|----------|------|
| PostgreSQL | 5432 |
| MLflow | 5000 |
| FastAPI | 8000 |

---

# MLOps Workflow

```
Generate Data
      │
      ▼
Data Validation
      │
      ▼
DVC Pipeline
      │
      ▼
Model Training
      │
      ▼
MLflow Tracking
      │
      ▼
Model Registry
      │
      ▼
FastAPI Deployment
      │
      ▼
Production Monitoring
      │
      ▼
Data Drift Detection
      │
      ▼
Automated Retraining
```

---

# Future Improvements

- CI/CD using GitHub Actions
- Kubernetes deployment
- Prometheus & Grafana monitoring
- Automated scheduled retraining
- Cloud deployment (AWS/Azure/GCP)

---

# Author

**Prasanna Gandham**

GitHub: https://github.com/23A91A4418
