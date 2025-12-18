import numpy as np
import pandas as pd
import joblib
from tensorflow.keras.models import load_model

WINDOW_SIZE = 40

# -------------------------
# Load model and scaler
# -------------------------
model = load_model("model/lstm_techm_model")
scaler = joblib.load("model/minmax_scaler.save")

# -------------------------
# Load latest real data
# -------------------------
data = pd.read_csv(
    "data/cleaned_data.csv",
    parse_dates=["Date"]
)

data = data.sort_values("Date")

# Take last 40 trading days
last_40_days = data[["usd_inr", "techm_price"]].tail(WINDOW_SIZE).values

# -------------------------
# Scale input
# -------------------------
last_40_scaled = scaler.transform(last_40_days)

# Reshape for LSTM
X_input = last_40_scaled.reshape(1, WINDOW_SIZE, 2)

# -------------------------
# Predict (scaled)
# -------------------------
pred_scaled = model.predict(X_input)

# -------------------------
# Inverse scale prediction
# -------------------------
dummy_usd = np.zeros((1, 1))
pred_full = np.hstack((dummy_usd, pred_scaled))
pred_price = scaler.inverse_transform(pred_full)[0, 1]

print(f"Predicted next-day TechM price: ₹{pred_price:.2f}")

