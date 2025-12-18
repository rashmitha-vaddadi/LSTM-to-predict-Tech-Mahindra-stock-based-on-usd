import pandas as pd
import numpy as np
##reading the csv file from data folder
data = pd.read_csv('data/techm_usd_daily.csv.csv')
##convert Date column to datetime format
data['Date'] = pd.to_datetime(data['Date'], format='%d-%m-%Y')
##sort by Date in ascending order
data = data.sort_values(by='Date', ascending=True)
##cleaning the techm price column from string to float
data['TECH_M_PRICE'] = data['TECH_M_PRICE'].astype(str).str.replace(',', '').astype(float)
##rename columns
data = data.rename(columns={'Price': 'usd_inr', 'TECH_M_PRICE': 'techm_price'})
##checking for missing values
missing_vals = data.isnull().sum()
# At the end of data_check.py
data.to_csv('data/cleaned_data.csv', index=False)
print(missing_vals)
print(data.head())