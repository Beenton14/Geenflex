import os
import pickle
from datetime import datetime

import numpy as np
import pandas as pd
import plotly.graph_objects as go
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    mean_pinball_loss
)
from scipy.stats import pearsonr
from dash import dash_table


def generate_conformal_results(state: str):
    """
    Load the conformal XGB model and corresponding data for a given state,
    compute point forecasts, conformal intervals, and performance metrics,
    then return a Plotly figure and a Dash DataTable of the performance matrix.
    """
    # 1) Load saved model and feature list
    model_path = f"Price_models/xgb_conformalintervals_{state}.pkl"
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found: {model_path}")
    with open(model_path, 'rb') as f:
        saved = pickle.load(f)
    model = saved['model']
    features = saved['features']

    # 2) Load & preprocess data
    data_path = f"Forecasts/Price/training_data_{state}.parquet"
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found: {data_path}")
    df = pd.read_parquet(data_path)

    # Ensure a datetime index
    if not isinstance(df.index, pd.DatetimeIndex):
        if 'INTERVAL_DATETIME' in df.columns:
            df['INTERVAL_DATETIME'] = pd.to_datetime(df['INTERVAL_DATETIME'])
            df.set_index('INTERVAL_DATETIME', inplace=True)
        else:
            df.index = pd.date_range(start=datetime.now(), periods=len(df), freq='H')
    df.index = df.index.tz_localize(None)

    # Create lag features if missing
    if 'price' in df.columns:
        df['price_t-1'] = df.get('price_t-1', df['price'].shift(1))
        df['price_t-48'] = df.get('price_t-48', df['price'].shift(48))

    # Fill missing features with noise
    missing = [f for f in features if f not in df.columns]
    if missing:
        for f in missing:
            df[f] = np.random.normal(0, 1, size=len(df))

    # Drop any rows with NaNs in features or price
    df = df.dropna(subset=features + (['price'] if 'price' in df.columns else []))
    X = df[features]
    y = df['price']

    # 3) Three-way time-series split
    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.2, shuffle=False
    )
    X_train, X_cal, y_train, y_cal = train_test_split(
        X_train_full, y_train_full, test_size=0.25, shuffle=False
    )

    # 4) Compute hour-dependent conformal intervals
    y_cal_pred = model.predict(X_cal)
    residuals = pd.Series(y_cal.values - y_cal_pred, index=y_cal.index)
    q_lo = residuals.groupby(residuals.index.hour).quantile(0.10)
    q_hi = residuals.groupby(residuals.index.hour).quantile(0.90)

    y_test_pred = model.predict(X_test)
    hours = X_test.index.hour
    lower = y_test_pred + hours.map(q_lo).values
    upper = y_test_pred + hours.map(q_hi).values

    # 5) Build performance matrix
    pred_q10 = lower
    pred_q90 = upper
    cov_below_q10 = np.mean(y_test.values <= pred_q10)
    cov_above_q10 = np.mean(y_test.values >= pred_q10)
    cov_below_q90 = np.mean(y_test.values <= pred_q90)
    cov_above_q90 = np.mean(y_test.values >= pred_q90)
    pin10 = mean_pinball_loss(y_test, pred_q10, alpha=0.10)
    pin90 = mean_pinball_loss(y_test, pred_q90, alpha=0.90)
    avg_width = np.mean(pred_q90 - pred_q10)

    perf_mat = pd.DataFrame({
        "Quantile": [0.10, 0.90],
        "Nominal_Coverage": [0.10, 0.90],
        "Below_Coverage": [cov_below_q10, cov_below_q90],
        "Above_Coverage": [cov_above_q10, cov_above_q90],
        "Coverage_Error": [cov_below_q10 - 0.10, cov_below_q90 - 0.90],
        "Pinball_Loss": [pin10, pin90],
        "Average_Width": [avg_width, avg_width]
    })
    for col in ["Below_Coverage", "Above_Coverage", "Nominal_Coverage", "Coverage_Error"]:
        perf_mat[col] = perf_mat[col].map(lambda x: f"{100*x:.1f}%")

    # 6) Prepare DataFrame for interactive plotting
    df_plot = pd.DataFrame({
        "Datetime":        X_test.index,
        "Actual Price":    y_test.values,
        "Predicted Price": y_test_pred,
        "Lower10%":        lower,
        "Upper90%":        upper
    }).sort_values("Datetime")

    # 7) Define zoom window endpoints
    start    = df_plot["Datetime"].min()
    day1_end = start + pd.Timedelta(days=1)
    day3_end = start + pd.Timedelta(days=3)
    day7_end = start + pd.Timedelta(days=7)

    # 8) Build the interactive Plotly figure
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=df_plot["Datetime"], y=df_plot["Actual Price"],
        mode="lines", name="Actual Price", line=dict(color="black")
    ))
    fig.add_trace(go.Scatter(
        x=df_plot["Datetime"], y=df_plot["Predicted Price"],
        mode="lines", name="Predicted Price",
        line=dict(dash="dash", color="royalblue")
    ))
    # invisible lower for fill
    fig.add_trace(go.Scatter(
        x=df_plot["Datetime"], y=df_plot["Lower10%"],
        mode="lines", name="10th percentile", line=dict(color="lightgray"), showlegend=False
    ))
    fig.add_trace(go.Scatter(
        x=df_plot["Datetime"], y=df_plot["Upper90%"],
        mode="lines", name="90th percentile",
        line=dict(color="lightgray"),
        fill="tonexty", fillcolor="rgba(200,200,200,0.3)"
    ))

    fig.update_layout(
        title=f"",
        updatemenus=[dict(
            type="buttons",
            direction="left",
            x=0.0,
            y=1.15,
            showactive=True,
            buttons=[
                dict(label="1d", method="relayout", args=[{"xaxis.range": [start, day1_end]}]),
                dict(label="3d", method="relayout", args=[{"xaxis.range": [start, day3_end]}]),
                dict(label="7d", method="relayout", args=[{"xaxis.range": [start, day7_end]}]),
                dict(label="All", method="relayout", args=[{"xaxis.autorange": True}])
            ]
        )],
        yaxis=dict(
            title="Price (AUD/MWh)",
            autorange=True,
            automargin=True
        ),
        template="plotly_white",
        height=500,
        margin=dict(l=60, r=40, t=80, b=40)
    )
    # Enable scroll-to-zoom in Dash via config in app.py

    # 9) Build Dash DataTable for performance matrix
    table = dash_table.DataTable(
        columns=[{"name": c, "id": c} for c in perf_mat.columns],
        data=perf_mat.to_dict('records'),
        style_table={'overflowX': 'auto'},
        style_cell={'textAlign': 'center', 'padding': '5px'},
        style_header={'fontWeight': 'bold'}
    )

    return fig, table
