from fastapi import FastAPI
import mlflow.sklearn
from pydantic import BaseModel
from src import config
import pandas as pd
from fastapi import HTTPException

app = FastAPI(
    title="Customer Churn Prediction API",
    description="Serves predictions from the registered champion model.",
    version="1.0.0",
)

MODEL_URI = (
    f"models:/{config.REGISTERED_MODEL_NAME}@"
    f"{config.CHAMPION_ALIAS}"
)

model = mlflow.sklearn.load_model(MODEL_URI)

class ChurnPredictionRequest(BaseModel):
    customer_id: str
    gender: str
    SeniorCitizen: int
    Partner: str
    Dependents: str
    tenure: int
    PhoneService: str
    MultipleLines: str
    InternetService: str
    OnlineSecurity: str
    OnlineBackup: str
    DeviceProtection: str
    TechSupport: str
    StreamingTV: str
    StreamingMovies: str
    Contract: str
    PaperlessBilling: str
    PaymentMethod: str
    MonthlyCharges: float
    TotalCharges: float

@app.get("/health")
def health_check():
    return {"status": "ok"}


@app.post("/predict")
def predict_churn(request: ChurnPredictionRequest):
    try:
        # Build one input row using the exact feature names expected by the model.
        input_data = request.model_dump(exclude={"customer_id"})
        input_df = pd.DataFrame([input_data])

        prediction = int(model.predict(input_df)[0])

        # Some classifiers expose predict_proba; return probability when available.
        churn_probability = None
        if hasattr(model, "predict_proba"):
            churn_probability = float(model.predict_proba(input_df)[0][1])

        return {
            "customer_id": request.customer_id,
            "churn_prediction": prediction,
            "churn_label": "Yes" if prediction == 1 else "No",
            "churn_probability": churn_probability,
        }

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {exc}",
        ) from exc