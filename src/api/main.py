import pandas as pd
from fastapi import FastAPI, HTTPException, status
from pydantic import BaseModel, Field
import mlflow
import mlflow.pyfunc
from src.config import MLFLOW_TRACKING_URI, MODEL_NAME

app = FastAPI(title="Customer Churn Prediction API")

# Configure MLflow tracking
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

_model = None

def get_model():
    global _model
    if _model is None:
        model_uri = f"models:/{MODEL_NAME}/Production"
        print(f"Lazy loading model from MLflow registry: {model_uri}")
        _model = mlflow.pyfunc.load_model(model_uri)
    return _model

class PredictionInput(BaseModel):
    credit_score: float = Field(..., ge=300.0, le=850.0)
    age: float = Field(..., ge=18.0, le=100.0)
    tenure: int = Field(..., ge=0, le=20)
    balance: float = Field(..., ge=0.0)
    num_of_products: int = Field(..., ge=1, le=4)
    has_cr_card: int = Field(..., ge=0, le=1)
    is_active_member: int = Field(..., ge=0, le=1)
    estimated_salary: float = Field(..., ge=0.0)

@app.get("/health")
def health():
    return {"status": "ok"}

@app.post("/predict")
def predict(payload: PredictionInput):
    try:
        model = get_model()
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Model not ready or MLflow server unavailable: {str(e)}"
        )
    
    # Convert input to DataFrame matching train features
    input_data = pd.DataFrame([payload.dict()])
    
    try:
        prediction = model.predict(input_data)
        # Ensure prediction is a native python integer for JSON response
        pred_class = int(prediction[0])
        return {"prediction": pred_class}
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction execution failed: {str(e)}"
        )
