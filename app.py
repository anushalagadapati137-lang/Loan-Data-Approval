
import joblib
import pandas as pd
from fastapi import FastAPI
from pydantic import BaseModel

model = joblib.load("loan_prediction_model.pkl")

app = FastAPI(title="Loan Prediction API")

class LoanData(BaseModel):
    person_age: int
    person_gender: str
    person_education: str
    person_income: float
    person_emp_exp: int
    person_home_ownership: str
    loan_amnt: float
    loan_intent: str
    loan_int_rate: float
    loan_percent_income: float
    cb_person_cred_hist_length: int
    credit_score: int
    previous_loan_defaults_on_file: str

@app.get("/")
def home():
    return {"message": "Loan Prediction API is running 🚀"}

@app.post("/predict")
def predict(data: LoanData):
    
    # Convert input data to DataFrame
    input_data = pd.DataFrame([data.model_dump()])

    # Make prediction
    prediction = model.predict(input_data)[0]
    probability = model.predict_proba(input_data)[0][1]

    return {
        "loan_approved_prediction": int(prediction),
        "approval_probability": float(round(probability, 4))
    }
