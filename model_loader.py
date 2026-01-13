import pickle
import pandas as pd
import os
from datetime import datetime
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, mean_absolute_percentage_error, r2_score
from sklearn.model_selection import train_test_split
from scipy.stats import pearsonr

def load_model_and_data(state, duration_slider_value=None):
    try:
        # Select model based on duration slider value
        if duration_slider_value == 0:  # 0–2 days
            model_type = "RF"
            days = 2
        elif duration_slider_value == 1:  # 2–5 days
            model_type = "XGB"
            days = 5
        else:  # 5–7 days
            model_type = "ARIMA"
            days = 7

        # Load model
        model_path = f"Price_models/{model_type}_{state}.pkl"
        if not os.path.exists(model_path):
            raise FileNotFoundError(f"Model file not found: {model_path}")
        with open(model_path, 'rb') as f:
            data = pickle.load(f)

        if not isinstance(data, dict) or 'model' not in data or 'features' not in data:
            raise ValueError("Model file must contain 'model' and 'features' keys.")

        model = data['model']
        features = data['features']

        # Load data
        data_path = f"Forecasts/Price/training_data_{state}.parquet"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")
        df = pd.read_parquet(data_path)

        # Handle datetime index
        if not isinstance(df.index, pd.DatetimeIndex):
            if 'INTERVAL_DATETIME' in df.columns:
                df['INTERVAL_DATETIME'] = pd.to_datetime(df['INTERVAL_DATETIME'])
                df.set_index('INTERVAL_DATETIME', inplace=True)
            elif 'Timestamp' in df.columns:
                df['Timestamp'] = pd.to_datetime(df['Timestamp'])
                df.set_index('Timestamp', inplace=True)
            else:
                df.index = pd.date_range(start=datetime.now(), periods=len(df), freq='H')
        df.index = df.index.tz_localize(None)

        # Create lag features if needed
        if 'price' in df.columns:
            if 'price_t-1' not in df.columns:
                df['price_t-1'] = df['price'].shift(1)
            if 'price_t-48' not in df.columns:
                df['price_t-48'] = df['price'].shift(48)

        # Fill missing features with random noise (warning only)
        missing_features = [f for f in features if f not in df.columns]
        if missing_features:
            print(f"Warning: Missing features: {missing_features}")
            for f in missing_features:
                df[f] = np.random.normal(0, 1, len(df))
    
        df.dropna(subset=features, inplace=True)

        X = df[features]
        y = df['price'] if 'price' in df.columns else None
        timestamps = df.index

        if len(X) != len(timestamps):
            print(f"Warning: X and timestamps length mismatch. Trimming.")
            timestamps = timestamps[:len(X)]

        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)
        timestamps_test = timestamps[-len(X_test):]

    
        return model, X_test, y_test, timestamps_test, model_type

    except Exception as e:
        print(f"Error in load_model_and_data: {str(e)}")
        raise



# --------------------------------------------------------
# Function: calculate_metrics
# Purpose: Compute model evaluation metrics
# --------------------------------------------------------

def calculate_metrics(y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mape = np.mean(np.abs((y_true - y_pred) / np.where(y_true == 0, 1, y_true))) * 100
    r2 = r2_score(y_true, y_pred)
    r_value, _ = pearsonr(y_true, y_pred)
    return {
        'MAE': round(mae, 2),
        'RMSE': round(rmse, 2),
        'MAPE': round(mape, 2),
        'R²': round(r2, 4),
        'Pearson R': round(r_value, 3)
    }
