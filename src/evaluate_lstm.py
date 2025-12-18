import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib
from tensorflow.keras.models import load_model
from sklearn.metrics import mean_absolute_error, mean_squared_error

# -------------------------
# Load model and scaler
# -------------------------
model = load_model("data/lstm_techm_model")
scaler = joblib.load("data/minmax_scaler.save")

# -------------------------
# Load test sequences
# -------------------------
X_test = np.load("data/X_test.npy")
y_test = np.load("data/y_test.npy")

# -------------------------
# Predict (scaled)
# -------------------------
y_pred_scaled = model.predict(X_test)

# -------------------------
# Inverse scaling
# (only techm_price column)
# -------------------------
# scaler was fit on [usd_inr, techm_price]
# so we need dummy USD column for inverse_transform
dummy_usd = np.zeros((len(y_test), 1))

y_test_full = np.hstack((dummy_usd, y_test.reshape(-1, 1)))
y_pred_full = np.hstack((dummy_usd, y_pred_scaled))

y_test_actual = scaler.inverse_transform(y_test_full)[:, 1]
y_pred_actual = scaler.inverse_transform(y_pred_full)[:, 1]

# -------------------------
# Metrics
# -------------------------
mae = mean_absolute_error(y_test_actual, y_pred_actual)
rmse = np.sqrt(mean_squared_error(y_test_actual, y_pred_actual))

print(f"MAE (₹): {mae:.2f}")
print(f"RMSE (₹): {rmse:.2f}")

# -------------------------
# Plot Actual vs Predicted
# -------------------------
plt.figure(figsize=(12, 6))
plt.plot(y_test_actual, label="Actual Price")
plt.plot(y_pred_actual, label="Predicted Price")
plt.title("LSTM: Actual vs Predicted TechM Price")
plt.xlabel("Time")
plt.ylabel("Price (₹)")
plt.legend()
plt.tight_layout()
plt.show()
print("\n✔ Evaluation completed")