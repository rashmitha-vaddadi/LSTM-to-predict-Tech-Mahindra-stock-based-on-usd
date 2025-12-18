import pandas as pd
import numpy as np

WINDOW_SIZE = 40

# -------------------------
# Load scaled data
# -------------------------
train_df = pd.read_csv("data/train_scaled.csv", parse_dates=["Date"])
test_df  = pd.read_csv("data/test_scaled.csv", parse_dates=["Date"])

# Keep only scaled features
train_values = train_df[["usd_inr_scaled", "techm_price_scaled"]].values
test_values  = test_df[["usd_inr_scaled", "techm_price_scaled"]].values

# -------------------------
# Function to create sequences
# -------------------------
def create_sequences(data, window_size):
    X, y = [], []
    for i in range(len(data) - window_size):
        X.append(data[i : i + window_size])
        y.append(data[i + window_size, 1])  # next-day techm price
    return np.array(X), np.array(y)

# -------------------------
# Create train and test sequences
# -------------------------
X_train, y_train = create_sequences(train_values, WINDOW_SIZE)
X_test, y_test   = create_sequences(test_values, WINDOW_SIZE)

# -------------------------
# Sanity checks
# -------------------------
print("X_train shape:", X_train.shape)
print("y_train shape:", y_train.shape)

print("X_test shape:", X_test.shape)
print("y_test shape:", y_test.shape)

print("\n✔ Sequence creation completed")

np.save("data/X_train.npy", X_train)
np.save("data/y_train.npy", y_train)
np.save("data/X_test.npy", X_test)
np.save("data/y_test.npy", y_test)
print("✔ Sequences saved to data/ folder")