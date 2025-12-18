import pandas as pd
from sklearn.preprocessing import MinMaxScaler
import joblib

# -----------------------------
# Load train and test data
# -----------------------------
train_data = pd.read_csv(
    "data/cleaned_data.csv",
    parse_dates=["Date"]
)

train_data = train_data.sort_values("Date").reset_index(drop=True)
train_data = train_data[["Date", "usd_inr", "techm_price"]]

# Split again (same boundary as Step 3)
train = train_data[train_data["Date"] < "2024-01-01"].copy()
test  = train_data[train_data["Date"] >= "2024-01-01"].copy()

# -----------------------------
# Scaling
# -----------------------------
scaler = MinMaxScaler(feature_range=(0, 1))

train_scaled = scaler.fit_transform(train[["usd_inr", "techm_price"]])
test_scaled  = scaler.transform(test[["usd_inr", "techm_price"]])

# Convert back to DataFrame
train_scaled_df = pd.DataFrame(
    train_scaled,
    columns=["usd_inr_scaled", "techm_price_scaled"]
)
train_scaled_df["Date"] = train["Date"].values

test_scaled_df = pd.DataFrame(
    test_scaled,
    columns=["usd_inr_scaled", "techm_price_scaled"]
)
test_scaled_df["Date"] = test["Date"].values

# -----------------------------
# Save scaled data and scaler
# -----------------------------
train_scaled_df.to_csv("data/train_scaled.csv", index=False)
test_scaled_df.to_csv("data/test_scaled.csv", index=False)

joblib.dump(scaler, "data/minmax_scaler.save")

# -----------------------------
# Sanity check
# -----------------------------
print("Train scaled range:")
print(train_scaled_df.describe())

print("\n✔ Scaling completed and scaler saved")
