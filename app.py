from fastapi import FastAPI
from pydantic import BaseModel
import pickle
import pandas as pd

app = FastAPI(title="Customer Churn Prediction API")

MODEL_PATH = "churn_model.pkl"

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)


class CustomerData(BaseModel):
    CreditScore: int
    Gender: int
    Age: int
    Tenure: int
    Balance: float
    NumOfProducts: int
    HasCrCard: int
    IsActiveMember: int
    EstimatedSalary: float
    Geography_Germany: int
    Geography_Spain: int


@app.get("/")
def home():
    return {"message": "Customer Churn Prediction API is running"}


@app.post("/predict")
def predict_churn(data: CustomerData):
    input_df = pd.DataFrame([data.dict()])
    prediction = model.predict(input_df)[0]
    result = "Yes" if prediction == 1 else "No"
    return {"churn_prediction": result}