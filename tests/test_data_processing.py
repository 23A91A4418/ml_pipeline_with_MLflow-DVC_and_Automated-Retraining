import pandas as pd
import pytest
from pathlib import Path
from src.generate_data import generate_churn_data
from src.data_processing import validate_data, process_data

def test_generate_churn_data():
    df = generate_churn_data(seed=42, drift=False)
    assert len(df) == 1000
    assert "churn" in df.columns
    assert "credit_score" in df.columns
    assert "age" in df.columns
    assert df["churn"].nunique() == 2

def test_validate_data(tmp_path):
    df = generate_churn_data(seed=42, drift=False)
    results_json_path = tmp_path / "results.json"
    
    success = validate_data(df, results_json_path)
    assert success is True
    assert results_json_path.exists()
    
    # Read and confirm json structure
    import json
    with open(results_json_path) as f:
        content = json.load(f)
    assert "success" in content
    assert content["success"] is True

def test_process_data(tmp_path):
    raw_path = tmp_path / "raw.csv"
    train_out_path = tmp_path / "train.csv"
    test_out_path = tmp_path / "test.csv"
    
    df = generate_churn_data(seed=42, drift=False)
    df.to_csv(raw_path, index=False)
    
    process_data(raw_path, train_out_path, test_out_path)
    
    assert train_out_path.exists()
    assert test_out_path.exists()
    
    train_df = pd.read_csv(train_out_path)
    test_df = pd.read_csv(test_out_path)
    
    # Stratified split: 80% train, 20% test
    assert len(train_df) == 800
    assert len(test_df) == 200
    assert "churn" in train_df.columns
    assert "churn" in test_df.columns
