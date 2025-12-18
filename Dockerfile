FROM python:3.10-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy inference code
COPY src/predict.py ./predict.py

# Copy model artifacts
COPY src/app.py ./app.py
COPY data/lstm_techm_model ./model/lstm_techm_model
COPY data/minmax_scaler.save ./model/minmax_scaler.save
COPY data/cleaned_data.csv ./data/cleaned_data.csv

EXPOSE 8000

CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
