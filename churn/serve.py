"""Prediction API for the champion model.

    uvicorn churn.serve:app
"""
import os
from contextlib import asynccontextmanager
from typing import Literal

import mlflow
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel, Field

from churn.data import clean
from churn.train import CHAMPION, MODEL_NAME, ROOT

YesNo = Literal["Yes", "No"]
Internet = Literal["Yes", "No", "No internet service"]


class Customer(BaseModel):
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, description="Months with the company")
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Internet
    OnlineBackup: Internet
    DeviceProtection: Internet
    TechSupport: Internet
    StreamingTV: Internet
    StreamingMovies: Internet
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal[
        "Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"
    ]
    MonthlyCharges: float = Field(ge=0)
    TotalCharges: float = Field(ge=0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    mlflow.set_tracking_uri(os.getenv("MLFLOW_TRACKING_URI", f"sqlite:///{ROOT / 'mlflow.db'}"))
    app.state.version = mlflow.MlflowClient().get_model_version_by_alias(MODEL_NAME, CHAMPION).version
    app.state.model = mlflow.sklearn.load_model(f"models:/{MODEL_NAME}@{CHAMPION}")
    yield


app = FastAPI(title="Customer churn", lifespan=lifespan)


@app.get("/health")
def health():
    return {"status": "ok", "model_version": app.state.version}


@app.post("/predict")
def predict(customers: list[Customer]):
    if not customers:
        return {"model_version": app.state.version, "churn_probability": []}
    frame = clean(pd.DataFrame([customer.model_dump() for customer in customers]))
    probability = app.state.model.predict_proba(frame)[:, 1]
    return {"model_version": app.state.version, "churn_probability": [round(float(p), 4) for p in probability]}
