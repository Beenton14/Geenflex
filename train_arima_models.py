import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import pickle
import os

# ARIMA orders for each state
ARIMA_ORDERS = {
    'VIC': (5, 1, 0),
    'NSW': (5, 1, 0),
    'QLD': (4, 1, 0),
    'TAS': (4, 1, 2),
    'SA':  (5, 1, 0)
}

def train_and_save_arima(state):
    try:
        data_path = f"Forecasts/Price/training_data_{state}.parquet"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data file not found: {data_path}")

        print(f"Loading data for {state}...")
        df = pd.read_parquet(data_path)

        # Set datetime index (robust handling)
        if isinstance(df.index, pd.DatetimeIndex):
            print("✓ Datetime index already set.")
        else:
            
            datetime_col = next((col for col in df.columns if 'interval' in col.lower() and 'time' in col.lower()), None)
            if datetime_col:
                df[datetime_col] = pd.to_datetime(df[datetime_col])
                df.set_index(datetime_col, inplace=True)
            else:
                raise ValueError(f"No valid datetime column found and index is not datetime. Columns: {df.columns.tolist()}")

        # Make sure index is datetime and tz-naive
        df.index = pd.to_datetime(df.index)
        df.index = df.index.tz_localize(None)

        # Ensure frequency for ARIMA forecast compatibility
        if df.index.freq is None:
            df = df.asfreq("30min")  # Adjust frequency based on your data

        price_data = df['price'].astype(float)
        order = ARIMA_ORDERS.get(state, (3, 1, 3))
        print(f"Training ARIMA model for {state} with order {order}...")

        model = ARIMA(price_data, order=order)
        fitted_model = model.fit()

        os.makedirs("Price_models", exist_ok=True)
        model_path = f"Price_models/ARIMA_{state}.pkl"

        with open(model_path, 'wb') as f:
            pickle.dump({'model': fitted_model, 'features': ['price']}, f)

        print(f"✓ ARIMA model for {state} saved to {model_path}\\n")
        return True

    except Exception as e:
        print(f"✗ Error training ARIMA model for {state}: {str(e)}")
        return False

def main():
    states = ['VIC', 'NSW', 'QLD', 'TAS', 'SA']
    for state in states:
        print(f"==> Processing {state}...")
        train_and_save_arima(state)

if __name__ == "__main__":
    main()