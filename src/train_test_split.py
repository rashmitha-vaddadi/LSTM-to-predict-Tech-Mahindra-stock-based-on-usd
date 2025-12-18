import pandas as pd

# -----------------------------
# Load cleaned data
# -----------------------------
df= pd.read_csv(
    "data/cleaned_data.csv",
    parse_dates=["Date"]
)

# Ensure data is sorted (safety check)
df = df.sort_values("Date").reset_index(drop=True)

# -----------------------------
# Select only required columns
# -----------------------------
df = df[["Date", "usd_inr", "techm_price"]]

# -----------------------------
# Time-based train-test split
# -----------------------------
train_data = df[df["Date"] < "2024-01-01"]
test_data  = df[df["Date"] >= "2024-01-01"]

# -----------------------------
# Sanity checks
# -----------------------------
print("Train date range:")
print(train_data["Date"].min(), "to", train_data["Date"].max())
print("Train size:", train_data.shape)

print("\nTest date range:")
print(test_data["Date"].min(), "to", test_data["Date"].max())
print("Test size:", test_data.shape)

# Ensure no overlap
assert train_data["Date"].max() < test_data["Date"].min(), "Data leakage detected!"

print("\n✔ Time-based train-test split successful")
