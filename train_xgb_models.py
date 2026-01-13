import pandas as pd
import numpy as np
import os
import pickle
from xgboost import XGBRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error

def train_and_save_xgb(state):
    """
    Trains an XGBoost model for the specified state using lag features and top-k feature selection.
    Saves the trained model and selected features as a .pkl file.
    """
    try:
        # Load the training data for the given state
        data_path = f"Forecasts/Price/training_data_{state}.parquet"
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Data not found: {data_path}")

        df = pd.read_parquet(data_path)

        # Create lag features
        df["price_t-1"] = df["price"].shift(1)
        df["price_t-48"] = df["price"].shift(48)
        df = df.dropna()

        # Prepare features and target
        X_full = df.drop(columns=["price"])
        y = df["price"]

        # Train base XGBoost model to get feature importance
        base_model = XGBRegressor(n_estimators=100, random_state=42)
        base_model.fit(X_full, y)
        importance = base_model.get_booster().get_score(importance_type="gain")
        importance_series = pd.Series(importance).sort_values(ascending=False)

        # Select best number of top-k features based on MAE
        best_mae = float("inf")
        best_num = 0

        for k in range(1, 31):
            top_k = importance_series.head(k).index.tolist()
            X_k = df[top_k]

            X_train, X_test, y_train, y_test = train_test_split(
                X_k, y, test_size=0.2, shuffle=False
            )

            model = XGBRegressor(
                max_depth=4,
                learning_rate=0.05,
                n_estimators=300,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=0.1,
                reg_lambda=1.0,
                random_state=42,
                n_jobs=-1
            )
            model.fit(X_train, y_train)
            y_pred = model.predict(X_test)
            mae = mean_absolute_error(y_test, y_pred)

            if mae < best_mae:
                best_mae = mae
                best_num = k

        # Train final model using top-k features with lowest MAE
        top_k_features = importance_series.head(best_num).index.tolist()
        X_top_k = df[top_k_features]
        y = df["price"]
        X_train, X_test, y_train, y_test = train_test_split(
            X_top_k, y, test_size=0.2, shuffle=False
        )

        final_model = XGBRegressor(
            max_depth=4,
            learning_rate=0.05,
            n_estimators=300,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1.0,
            random_state=42,
            n_jobs=-1
        )
        final_model.fit(X_train, y_train)

        # Save trained model and selected features to a .pkl file
        os.makedirs("Price_models", exist_ok=True)
        model_path = f"Price_models/XGB_{state}.pkl"
        with open(model_path, "wb") as f:
            pickle.dump({'model': final_model, 'features': top_k_features}, f)

        print(f"Model saved for {state} to {model_path}")
        return True

    except Exception as e:
        print(f"Error while training model for {state}: {str(e)}")
        return False

def main():
    # List of all states to train models for
    states = ['NSW', 'VIC', 'QLD', 'TAS', 'SA']
    for state in states:
        train_and_save_xgb(state)

if __name__ == "__main__":
    main()
