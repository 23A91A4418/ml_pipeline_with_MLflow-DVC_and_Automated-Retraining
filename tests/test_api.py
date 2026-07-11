from unittest.mock import patch, MagicMock
import pytest
from fastapi.testclient import TestClient
from src.api.main import app

client = TestClient(app)

def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}

@patch("src.api.main.get_model")
def test_predict_success(mock_get_model):
    # Mock MLflow model predict method to return churn class 1
    mock_model = MagicMock()
    mock_model.predict.return_value = [1]
    mock_get_model.return_value = mock_model
    
    payload = {
        "credit_score": 620.0,
        "age": 45.0,
        "tenure": 3,
        "balance": 95000.0,
        "num_of_products": 2,
        "has_cr_card": 1,
        "is_active_member": 0,
        "estimated_salary": 110000.0
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 200
    assert response.json() == {"prediction": 1}
    mock_model.predict.assert_called_once()

def test_predict_invalid_type():
    # credit_score is string instead of float, which should trigger a 422 error
    payload = {
        "credit_score": "should-be-a-float",
        "age": 45.0,
        "tenure": 3,
        "balance": 95000.0,
        "num_of_products": 2,
        "has_cr_card": 1,
        "is_active_member": 0,
        "estimated_salary": 110000.0
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422

def test_predict_missing_fields():
    # Missing required field 'age'
    payload = {
        "credit_score": 620.0,
        # 'age' is missing
        "tenure": 3,
        "balance": 95000.0,
        "num_of_products": 2,
        "has_cr_card": 1,
        "is_active_member": 0,
        "estimated_salary": 110000.0
    }
    
    response = client.post("/predict", json=payload)
    assert response.status_code == 422
