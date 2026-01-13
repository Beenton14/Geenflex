import pandas as pd
import numpy as np
import os
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor

def train_and_save_rf_model(state):
    try:
        # Path to training data
        data_path = f"Forecasts/Price/training_data_{state}.parquet"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data not found: {data_path}")

        print(f"Loading data for {state}...")
        training_data = pd.read_parquet(data_path)

        # Split into features and target
        X = training_data.drop(columns=['price'])
        y = training_data['price']

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42
        )

        # Train model
        model = RandomForestRegressor(n_estimators=100, random_state=42)
        model.fit(X_train, y_train)

        # Save model
        os.makedirs("Price_models", exist_ok=True)
        model_path = f"Price_models/RF_{state}.pkl"

        with open(model_path, 'wb') as f:
            pickle.dump({'model': model, 'features': X.columns.tolist()}, f)

        print(f"✓ Model saved: {model_path}\\n")
        return True
    except Exception as e:
        print(f"✗ Failed for {state}: {str(e)}")
        return False

def main():
    states = ['VIC', 'NSW', 'QLD', 'TAS', 'SA']
    for state in states:
        print(f"==> Processing {state}...")
        train_and_save_rf_model(state)

if __name__ == "__main__":
    main()
