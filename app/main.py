
from fastapi import FastAPI
from pydantic import BaseModel

from src.predict import predict_churn

# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a customer will leave.",
    version="1.0.0"
)


# Define customer information
class CustomerData(BaseModel):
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


# Home API endpoint
@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running!"
    }


# Customer churn prediction endpoint
@app.post("/predict")
def predict(data: CustomerData):
    customer = data.model_dump()
    result = predict_churn(customer)
    return result
