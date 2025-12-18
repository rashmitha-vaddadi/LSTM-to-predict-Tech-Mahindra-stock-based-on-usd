import numpy as np
import joblib
from fastapi import FastAPI
from pydantic import BaseModel
from tensorflow.keras.models import load_model

WINDOW_SIZE = 40

app = FastAPI(title="TechM LSTM Prediction API")

# -------------------------
# Load artifacts at startup
# -------------------------
model = load_model("model/lstm_techm_model")
scaler = joblib.load("model/minmax_scaler.save")


# -------------------------
# Request schema
# -------------------------
class PredictionInput(BaseModel):
    usd_inr: list
    techm_price: list


# -------------------------
# Prediction endpoint
# -------------------------
@app.post("/predict")
def predict_next_day(data: PredictionInput):

    if len(data.usd_inr) != WINDOW_SIZE or len(data.techm_price) != WINDOW_SIZE:
        return {"error": "Exactly 40 values required for each feature"}

    last_40 = np.column_stack((data.usd_inr, data.techm_price))

    # Scale
    scaled = scaler.transform(last_40)
    X = scaled.reshape(1, WINDOW_SIZE, 2)

    # Predict
    pred_scaled = model.predict(X)

    # Inverse scale
    dummy_usd = np.zeros((1, 1))
    pred_full = np.hstack((dummy_usd, pred_scaled))
    pred_price = scaler.inverse_transform(pred_full)[0, 1]

    return {
        "predicted_next_day_price": round(float(pred_price), 2)
    }
