# Import necessary libraries
import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from datetime import datetime

# Import helper functions
from model_loader import load_model_and_data, calculate_metrics
from conformal_module import generate_conformal_results


# Initialize the Dash app with Bootstrap and optimal Font styles
app = dash.Dash(__name__, external_stylesheets=[
    dbc.themes.BOOTSTRAP,
    'https://use.fontawesome.com/releases/v5.15.4/css/all.css'
])
app.title = " Energy Forecasting"

# Define state dropdown options
state_options = [
    {'label': 'New South Wales', 'value': 'NSW'},
    {'label': 'Victoria', 'value': 'VIC'},
    {'label': 'Queensland', 'value': 'QLD'},
    {'label': 'Tasmania', 'value': 'TAS'},
    {'label': 'South Australia', 'value': 'SA'}
]

# Define the overall layout of the dashboard
app.layout = html.Div([
    dbc.Container([
        # Header row with title and dropdown
        dbc.Row([
            dbc.Col([
                html.H1("V Energy", style={'fontWeight': 'bold'}),
                html.Span("Green Flex", style={'color': '#7C7C7C'}),
                dcc.Dropdown(
                    id='state-dropdown',
                    options=state_options,
                    value='NSW',
                    clearable=False,
                    style={'marginTop': '10px'}
                )
            ], width=6),
            dbc.Col([
                dbc.Row([
                    # dbc.Col([
                    #     html.Button("Retrain Model", id='retrain-button', style={
                    #         'backgroundColor': '#F5D7DC',
                    #         'borderRadius': '8px',
                    #         'border': 'none',
                    #         'padding': '10px 20px',
                    #         'width': '100%'
                    #     })
                    # ], width='auto')
                ], justify='end')
            ], width=6)
        ], align='center', className='mb-4'),
        # Status display after clicking retrain
        # dbc.Row([
        #     dbc.Col([
        #         html.Div(id="retrain-status"),
        #         dcc.Store(id='backup-store')
        #     ], width=12)
        # ], className='mb-4'),

 

        # Forecast generation controls (date, time, duration, button)
        dbc.Row([
            dbc.Col([
                html.Label("Generate Time Specific Forecast", style={'fontWeight': 'bold', 'marginBottom': '10px'}),
                dbc.Row([
                    dbc.Col([
                        html.Label("Date:"),
                        dcc.DatePickerSingle(
                            id='forecast-date',
                            date=pd.to_datetime("now"),
                            style={'width': '100%'}
                        )
                    ], md=3),
                    dbc.Col([
                        html.Label("Time:"),
                        dcc.Dropdown(
                            id='forecast-time',
                            options=[{'label': f"{h}:00", 'value': f"{h:02d}:00"} for h in range(24)],
                            value='13:00',
                            clearable=False,
                            style={'width': '100%'}
                        )
                    ], md=2),
                    dbc.Col([
                        html.Label("Duration:"),
                        dcc.Slider(
                            id='duration-slider',
                            min=0,
                            max=2,
                            step=1,
                            value=0,
                            marks={
                                0: '0-2 Days',
                                1: '2-5 Days',
                                2: '5-7 Days'
                            },
                            tooltip={'placement': 'bottom'}
                        )
                    ], md=5),
                    dbc.Col([
                        html.Label(""),
                        html.Button("Generate Forecast", id='generate-button', n_clicks=0, style={
                            'backgroundColor': '#F5D7DC', 'borderRadius': '8px', 'border': 'none',
                            'padding': '10px 20px', 'width': '100%', 'marginTop': '25px'
                        })
                    ], md=2)
                ], className='g-3')
            ])
        ], className='mb-4'),

        dbc.Row([
            dbc.Col([
                html.Div([
                    html.H5("Energy Price Forecast"),
                    dcc.Graph(id='price-chart', style={'height': '400px'}),
                    html.Div(id='summary-cards'),
                ], className='p-3 bg-light rounded')
            ])
        ]),
        # --- Conformal results section ---
        dbc.Row([
            dbc.Col([
                html.H4("Conformal Interval Analysis", style={'marginTop': '40px'}),
                dcc.Graph(id='conformal-chart', config={'scrollZoom': True}),
                html.Div(id='conformal-summary')
            ], width=12)
        ], className='mb-4'),

    ], fluid=True)
])

# Callback to generate forecast based on selected datetime and duration
@app.callback(
    [Output('price-chart', 'figure'),
     Output('summary-cards', 'children'),],
    Input('generate-button', 'n_clicks'),
    State('state-dropdown', 'value'),
    State('forecast-date', 'date'),
    State('forecast-time', 'value'),
    State('duration-slider', 'value')
)
def update_forecast(n_clicks, state, forecast_date, forecast_time, duration_slider_value):
    if not n_clicks or not forecast_date or not forecast_time:
        print("Date or time not selected. Skipping update.")
        raise dash.exceptions.PreventUpdate
    # Combine selected date and time
    start_dt = pd.to_datetime(f"{forecast_date} {forecast_time}")

    #  # Convert slider value to number of forecast days
    # days = [2, 5, 7][duration_slider_value]
    # Map slider value to actual days
    if duration_slider_value == 0:
        days = 2
    elif duration_slider_value == 1:
        days = 5
    else:
        days = 7
        
    end_dt = start_dt + pd.Timedelta(days=days)
    
    # Load appropriate model based on duration
    model, X_all, y_all, timestamps, model_type = load_model_and_data(state, duration_slider_value)

    df_all = pd.DataFrame(X_all, index=timestamps)

    # Show the time range of available X_test data
    print(f"\nForecast Time Range for {state} ({model_type} model):")
    print("Start:", timestamps.min())
    print("End  :", timestamps.max())
    print("-" * 50)

    # Make predictions based on model type
    if hasattr(model, "predict") and "statsmodels" in str(type(model)):
        print("→ ARIMA model detected, using start/end index for prediction")
        if not isinstance(df_all.index, pd.DatetimeIndex):
            df_all.index = pd.to_datetime(df_all.index)
        start_idx = df_all.index[0]
        end_idx = df_all.index[-1]
        df_all['Predicted'] = model.predict(start=start_idx, end=end_idx)
    else:
        print("→ Tree-based model detected, using X_all for prediction")
        df_all['Predicted'] = model.predict(X_all)

    if y_all is not None:
        df_all['Actual'] = y_all
    
    print("Start DT:", start_dt)
    print("End DT:", end_dt)
    # print("Available index range:", timestamps.min(), "→", timestamps.max())
    # print("Filtered rows:", df_all[(df_all.index >= start_dt) & (df_all.index < end_dt)].shape)

     # Filter forecast to selected period
    df_filtered = df_all[(df_all.index >= start_dt) & (df_all.index < end_dt)].copy()

    if df_filtered.empty:
        return go.Figure(), html.Div(
            "No data available for the selected period.",
        style={
            'color': 'red',
            'textAlign': 'center',
            'fontSize': '18px',
            'marginTop': '20px'
        }
    )

    # Calculate metrics if actual values are available and it's XGB 0-2 days forecast
    metrics_div = None
    if 'Actual' in df_filtered.columns and duration_slider_value == 0:
        metrics = calculate_metrics(df_filtered['Actual'], df_filtered['Predicted'])

        # Create cards to display MAE, RMSE, MAPE, and R²
        metrics_div = html.Div([
            html.H5(f"0-2 Days Horizon Evaluation ({model_type})", 
                   style={'textAlign': 'center', 'marginBottom': '20px', 'color': '#2c3e50'}),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("MAE", className="card-title", 
                                      style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['MAE']:.2f}", 
                                      style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("RMSE", className="card-title",
                                      style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['RMSE']:.2f}",
                                      style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("MAPE", className="card-title",
                                      style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['MAPE']:.2f}%",
                                      style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("R²", className="card-title",
                                      style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['R²']:.4f}",
                                      style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
            ], className="g-2")
        ], style={'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 0 10px rgba(0,0,0,0.1)'})


    # Metrics for 2-5 Days Horizon Evaluation (RF)
    elif 'Actual' in df_filtered.columns and duration_slider_value == 1:
        metrics = calculate_metrics(df_filtered['Actual'], df_filtered['Predicted'])
        # Create cards to display MAE, RMSE, MAPE, and R²
        metrics_div = html.Div([
            html.H5(f"2-5 Days Horizon Evaluation ({model_type})", 
                   style={'textAlign': 'center', 'marginBottom': '20px', 'color': '#2c3e50'}),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("MAE", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['MAE']:.2f}", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("RMSE", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['RMSE']:.2f}", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("MAPE", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['MAPE']:.2f}%", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("R²", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['R²']:.4f}", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
            ], className="g-2")
        ], style={'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 0 10px rgba(0,0,0,0.1)'})

    # Metrics for 5-7 Days Horizon Evaluation (ARIMA)
    elif 'Actual' in df_filtered.columns and duration_slider_value == 2:
        metrics = calculate_metrics(df_filtered['Actual'], df_filtered['Predicted'])

    # Create cards to display MAE, RMSE, MAPE, and R²
        metrics_div = html.Div([
            html.H5(f"5-7 Days Horizon Evaluation ({model_type})", 
                   style={'textAlign': 'center', 'marginBottom': '20px', 'color': '#2c3e50'}),
            dbc.Row([
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("MAE", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['MAE']:.2f}", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("RMSE", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['RMSE']:.2f}", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("MAPE", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['MAPE']:.2f}%", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
                dbc.Col([
                    dbc.Card([
                        dbc.CardBody([
                            html.Div([
                                html.H6("R²", className="card-title", style={'margin': '10px 0', 'color': '#7f8c8d'}),
                                html.H4(f"{metrics['R²']:.4f}", style={'color': '#2c3e50', 'margin': '0'})
                            ], style={'textAlign': 'center'})
                        ])
                    ], className="h-100 shadow-sm")
                ], width=3),
            ], className="g-2")
        ], style={'backgroundColor': 'white', 'padding': '20px', 'borderRadius': '10px', 'boxShadow': '0 0 10px rgba(0,0,0,0.1)'})




    df_filtered = df_filtered.reset_index()
    df_filtered.rename(columns={df_filtered.columns[0]: 'Timestamp'}, inplace=True)

    # Create figure (main line chart)
    fig = px.line(df_filtered, x='Timestamp', y='Predicted', 
                  title=f"Forecasted Prices for {state} ({days} Days)")
    
    fig.update_traces(name='Predicted', showlegend=True)

    if 'Actual' in df_filtered.columns:
        fig.add_scatter(x=df_filtered['Timestamp'], y=df_filtered['Actual'], 
                       mode='lines', name='Actual')
    fig.update_layout(hovermode='x unified', xaxis_title="Time", yaxis_title="Price ($/MWh)")

    # Summary cards for highest/lowest predicted prices
    highest = df_filtered.loc[df_filtered['Predicted'].idxmax()]
    lowest = df_filtered.loc[df_filtered['Predicted'].idxmin()]

    # Create summary cards with metrics
    cards = dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Max Forecasted Price", style={'textAlign': 'center'}),
                    html.P(f"{highest['Timestamp']}", style={'textAlign': 'center'}),
                    html.P(f"${highest['Predicted']:.2f}", style={'textAlign': 'center'})
                ])
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Min Forecasted Price", style={'textAlign': 'center'}),
                    html.P(f"{lowest['Timestamp']}", style={'textAlign': 'center'}),
                    html.P(f"${lowest['Predicted']:.2f}", style={'textAlign': 'center'})
                ])
            ])
        ], width=6),
        dbc.Col([metrics_div], width=12) if metrics_div else None
    ])

 

    return fig, cards

@app.callback(
    [Output('conformal-chart',   'figure'),
     Output('conformal-summary', 'children')],
    Input('state-dropdown',      'value')
)
def update_conformal_outputs(state):
    # this will leave all your existing plots/cards untouched
    fig, table = generate_conformal_results(state)
    return fig, table


# if __name__ == '__main__':
#     app.run(debug=True, port=8051)

if __name__ == '__main__':
    app.run(debug=False, host="0.0.0.0", port=8051)

