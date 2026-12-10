
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.predict import predict_churn


# Project directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent


# Create FastAPI application
app = FastAPI(
    title="Customer Churn Prediction API",
    description="Predict whether a customer will leave.",
    version="1.0.0"
)


# Serve machine learning evaluation graphs
app.mount(
    "/results",
    StaticFiles(directory=str(PROJECT_ROOT / "results")),
    name="results"
)


# Customer input data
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


# Home page - Prediction website
@app.get("/")
def home():
    return FileResponse(APP_DIR / "index.html")


# Model evaluation dashboard
@app.get("/dashboard")
def dashboard():
    return FileResponse(APP_DIR / "dashboard.html")


# Customer churn prediction API
@app.post("/predict")
def predict(data: CustomerData):
    customer = data.model_dump()
    return predict_churn(customer)
