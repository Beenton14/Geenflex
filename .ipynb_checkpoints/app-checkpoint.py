import dash
from dash import dcc, html, Input, Output, State, dash_table
import dash_bootstrap_components as dbc
import pandas as pd
import numpy as np
import plotly.graph_objs as go
import plotly.express as px
from model_loader import load_model_and_data
import pickle

# Initialize Dash app
app = dash.Dash(__name__, external_stylesheets=[dbc.themes.BOOTSTRAP])
app.title = "Vireo Energy Forecasting"

## PSEUDO DATASET ------------------------------------------- START
state_options = [
    {'label': 'New South Wales', 'value': 'NSW'},
    {'label': 'Victoria', 'value': 'VIC'},
    {'label': 'Queensland', 'value': 'QLD'},
    {'label': 'Tasmania', 'value': 'TAS'},
    {'label': 'South Australia', 'value': 'SA'}
]

def create_forecast(state, start_date, hours):
    np.random.seed(hash(state) % 1234)
    time_index = pd.date_range(start=start_date, periods=hours, freq='H')
    trend = np.linspace(50, 70, hours)
    noise = np.random.normal(loc=0, scale=5, size=hours)
    df = pd.DataFrame({
        'Timestamp': time_index,
        'Price': trend + noise,
        'State': state
    })
    df['Upper'] = df['Price'] + np.random.rand(hours) * 3
    df['Lower'] = df['Price'] - np.random.rand(hours) * 3
    return df
## PSEUDO DATASET ------------------------------------------- END
app.layout = html.Div([
    dbc.Container([
        # Header and State Dropdown
        dbc.Row([
            dbc.Col([
                html.H1("Vireo Energy", style={'fontWeight': 'bold'}),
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
                    dbc.Col([
                        html.Button("Download Report", style={
                            'background': 'none', 'border': 'none', 'color': '#333', 'width': '100%'
                        })
                    ], width='auto'),
                    dbc.Col([
                        html.Button("Retrain Model", id='retrain-button', style={
                            'backgroundColor': '#F5D7DC', 'borderRadius': '8px', 'border': 'none',
                            'padding': '10px 20px', 'width': '100%'
                        })
                    ], width='auto')
                ], justify='end'),
                # Add retrain status message div
                html.Div(id='retrain-status', style={'marginTop': '10px'})
            ], width=6)
        ], align='center', className='mb-4'),

        # Cards + Model Performance Metrics -------------- Ana and Fahad Section ------------------------------------------------
        dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Highest Forecast Price", className="card-title", style={'textAlign': 'center', 'color': '#555'}),
                        html.P(id="highest-time", className="card-text"),
                        html.P(id="highest-price", className="card-text"),
                        html.P("Confidence Interval: TBA", className="card-text")
                    ])
                ]),
                html.Br(),
                dbc.Card([
                    dbc.CardBody([
                        html.H6("Lowest Forecast Price", className="card-title", style={'textAlign': 'center', 'color': '#555'}),
                        html.P(id="lowest-time", className="card-text"),
                        html.P(id="lowest-price", className="card-text"),
                        html.P("Confidence Interval: TBA", className="card-text")
                    ])
                ])
            ], width=4),
            dbc.Col([
                html.Div([
                    html.H5("Model Performance"),
                    dcc.Graph(id='model-performance', style={'height': '150px'}),
                    html.Div([
                        html.P("1 day forecast 97%", style={'color': 'green'}),
                        html.P("3 day forecast 95%", style={'color': 'red'}),
                        html.P("7 day forecast 87%", style={'color': 'green'})
                    ])
                ], className='p-3 bg-light rounded')
            ], width=8)
        ], className='mb-4'),

        # Time-Specific Forecast Inputs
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
                            min=1, max=3, step=1,
                            value=1,
                            marks={1: '1 Day', 2: '2 Days', 3: '3 Days'},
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
# ---------------------------------------- Been and Rainnie Section ------------------------- 

        # Forecast Plot and Table
        dbc.Row([
            dbc.Col([
                html.Div([
                    html.H5("Energy Price Forecast"),
                    dcc.Graph(id='price-chart', style={'height': '400px'}),
                    html.Div(id='summary-cards'),
                    html.Div(id='table-container')
                ], className='p-3 bg-light rounded')
            ])
        ])
    ], fluid=True)
])

#-------------------------------- Fahad and Bhawana Section ------------------------------

@app.callback(
    [Output('highest-time', 'children'),
     Output('highest-price', 'children'),
     Output('lowest-time', 'children'),
     Output('lowest-price', 'children'),
     Output('model-performance', 'figure'),
     Output('retrain-status', 'children')],
    [Input('state-dropdown', 'value'),
     Input('retrain-button', 'n_clicks')],
    prevent_initial_call=False
)
def update_model_info(selected_state, n_clicks):
    ctx = dash.callback_context
    triggered_id = ctx.triggered[0]['prop_id'].split('.')[0]
    
    try:
        if triggered_id == 'retrain-button' and n_clicks:
            # Retrain model logic
            train_data = pd.read_parquet(f"Forecasts/Price/training_data_{selected_state}.parquet")
            
            # Prepare features and target
            features = ['price_lag_1', 'price_lag_24', 'price_lag_168',
                       'demand_lag_1', 'demand_lag_24', 'temperature']
            
            X = train_data[features]
            y = train_data['price']
            
            # Train new XGBoost model
            from xgboost import XGBRegressor
            model = XGBRegressor(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            )
            model.fit(X, y)
            
            # Make predictions
            y_pred = model.predict(X)
            
            # Save model with features
            model_data = {
                'model': model,
                'features': features
            }
            
            with open(f"Price_models/XGB_{selected_state}.pkl", 'wb') as f:
                pickle.dump(model_data, f)
            
            status_msg = html.Div([
                html.P(f"Model for {selected_state} retrained successfully!", 
                      style={'color': 'green', 'margin': '10px'})
            ])
        else:
            status_msg = None
            
        # Load current model and make predictions
        model, X, y, timestamps = load_model_and_data(selected_state, 2)
        y_pred = model.predict(X).flatten()
        
        df_plot = pd.DataFrame({
            'datetime': pd.to_datetime(timestamps),
            'Realized': y,
            'Predicted': y_pred
        })
        
        highest = df_plot.loc[df_plot['Predicted'].idxmax()]
        lowest = df_plot.loc[df_plot['Predicted'].idxmin()]
        
        # Create performance figure
        fig_perf = go.Figure()
        fig_perf.add_trace(go.Bar(
            x=["1 Day", "3 Day", "7 Day"],
            y=[97, 95, 87],
            marker_color=['#2ecc71', '#e74c3c', '#2ecc71'],
            text=[f"{y}%" for y in [97, 95, 87]],
            textposition='auto'
        ))
        fig_perf.update_layout(
            title={
                'text': "Model Performance",
                'y':0.95,
                'x':0.5,
                'xanchor': 'center',
                'yanchor': 'top'
            },
            yaxis_title="Accuracy (%)",
            yaxis_range=[80, 100],  # เน้นความแตกต่างของค่า
            template="plotly_white",
            showlegend=False,
            margin=dict(l=20, r=20, t=40, b=20),
            height=200
        )
        
        return (
            f"Time: {highest['datetime'].strftime('%Y-%m-%d %H:%M')}",
            f"Energy Price: ${highest['Predicted']:.2f}",
            f"Time: {lowest['datetime'].strftime('%Y-%m-%d %H:%M')}",
            f"Energy Price: ${lowest['Predicted']:.2f}",
            fig_perf,
            status_msg
        )
        
    except Exception as e:
        error_msg = html.Div(f"Error: {str(e)}", 
                            style={'color': 'red', 'margin': '10px'})
        # Return empty values for other outputs when error occurs
        return "", "", "", "", {}, error_msg

# -------------------------- Been and Rainnie Section ---------------------------------------------

@app.callback(
    [Output('price-chart', 'figure'),
     Output('summary-cards', 'children'),
     Output('table-container', 'children')],
    Input('generate-button', 'n_clicks'),
    State('state-dropdown', 'value'),
    State('forecast-date', 'date'),
    State('forecast-time', 'value'),
    State('duration-slider', 'value')
)
def update_forecast(n_clicks, state, forecast_date, forecast_time, duration_days):
    if not n_clicks:
        raise dash.exceptions.PreventUpdate

    # Load model and data for selected duration
    model, X, y, timestamps = load_model_and_data(state, forecast_days=duration_days)
    
    # Make predictions
    y_pred = model.predict(X).flatten()
    
    # Calculate confidence intervals (±10% of predicted values)
    upper_bound = y_pred * 1.10
    lower_bound = y_pred * 0.90
    
    # Create DataFrame with predictions
    df = pd.DataFrame({
        'Timestamp': pd.to_datetime(timestamps),
        'Price': y_pred,
        'Upper': upper_bound,
        'Lower': lower_bound,
        'State': state
    })
    
    # Filter data based on selected date range
    start_dt = pd.to_datetime(f"{forecast_date} {forecast_time}")
    end_dt = start_dt + pd.Timedelta(days=duration_days)
    df = df[(df['Timestamp'] >= start_dt) & (df['Timestamp'] < end_dt)]

    # Check if DataFrame is empty
    if df.empty:
        # Return empty figure with message
        fig = go.Figure()
        fig.add_annotation(
            text=f"No data available for selected time range<br>Available data: {timestamps.min().strftime('%Y-%m-%d')} to {timestamps.max().strftime('%Y-%m-%d')}",
            xref="paper", yref="paper",
            x=0.5, y=0.5,
            showarrow=False,
            font=dict(size=16)
        )
        fig.update_layout(
            template="plotly_white",
            height=500
        )
        # Return empty cards and table
        empty_cards = dbc.Row([
            dbc.Col([
                dbc.Card([
                    dbc.CardBody([
                        html.H6("No Data Available", style={'textAlign': 'center'}),
                        html.P(f"Please select a date between {timestamps.min().strftime('%Y-%m-%d')} and {timestamps.max().strftime('%Y-%m-%d')}", 
                              style={'textAlign': 'center'})
                    ])
                ])
            ], width=12)
        ])
        empty_table = dash_table.DataTable(
            columns=[
                {"name": "Time", "id": "Timestamp"},
                {"name": "Price", "id": "Price"},
                {"name": "Lower Bound", "id": "Lower"},
                {"name": "Upper Bound", "id": "Upper"}
            ],
            data=[]
        )
        return fig, empty_cards, empty_table

    # Create the plot
    fig = go.Figure()
    
    # Add main prediction line
    fig.add_trace(go.Scatter(
        x=df['Timestamp'],
        y=df['Price'],
        name='Predicted Price',
        line=dict(color='#2980b9', width=3),
        mode='lines'
    ))
    
    # Add confidence interval as a filled area
    fig.add_trace(go.Scatter(
        x=df['Timestamp'],
        y=df['Upper'],
        name='Upper Bound',
        line=dict(color='#bdc3c7', width=0.5, dash='dot'),
        mode='lines'
    ))
    
    fig.add_trace(go.Scatter(
        x=df['Timestamp'],
        y=df['Lower'],
        name='Lower Bound',
        line=dict(color='#bdc3c7', width=0.5, dash='dot'),
        fill='tonexty',  # Fill color between Upper and Lower bounds
        fillcolor='rgba(52, 152, 219, 0.2)',
        mode='lines'
    ))

    # Update layout
    fig.update_layout(
        title={
            'text': f"Energy Price Forecast - {state}",
            'y':0.95,
            'x':0.5,
            'xanchor': 'center',
            'yanchor': 'top'
        },
        hovermode='x unified',
        xaxis_title="Time",
        yaxis_title="Price ($/MWh)",
        yaxis=dict(
            tickformat="$,.2f",
            gridcolor='#f5f6fa'
        ),
        xaxis=dict(
            gridcolor='#f5f6fa',
            rangeslider=dict(visible=True)  # เพิ่ม range slider
        ),
        showlegend=True,
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor='rgba(255, 255, 255, 0.8)'
        ),
        template="plotly_white",
        margin=dict(l=20, r=20, t=40, b=20),
        height=500  # เพิ่มความสูงของกราฟ
    )
    
    # Add hover template
    fig.update_traces(
        hovertemplate="<br>".join([
            "Time: %{x}",
            "Price: $%{y:.2f}",
            "<extra></extra>"
        ])
    )

    # Find highest and lowest prices
    highest = df.loc[df['Price'].idxmax()]
    lowest = df.loc[df['Price'].idxmin()]

    # Create summary cards
    cards = dbc.Row([
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Max Forecasted Price", style={'textAlign': 'center'}),
                    html.P(f"{highest['Timestamp'].strftime('%Y-%m-%d %H:%M')}", 
                          style={'textAlign': 'center'}),
                    html.P(f"${highest['Price']:.2f}", style={'textAlign': 'center'}),
                    html.P(f"Range: ${highest['Lower']:.2f} - ${highest['Upper']:.2f}",
                          style={'textAlign': 'center', 'fontSize': 'small', 'color': 'gray'})
                ])
            ])
        ], width=6),
        dbc.Col([
            dbc.Card([
                dbc.CardBody([
                    html.H6("Min Forecasted Price", style={'textAlign': 'center'}),
                    html.P(f"{lowest['Timestamp'].strftime('%Y-%m-%d %H:%M')}", 
                          style={'textAlign': 'center'}),
                    html.P(f"${lowest['Price']:.2f}", style={'textAlign': 'center'}),
                    html.P(f"Range: ${lowest['Lower']:.2f} - ${lowest['Upper']:.2f}",
                          style={'textAlign': 'center', 'fontSize': 'small', 'color': 'gray'})
                ])
            ])
        ], width=6)
    ])

    # Create data table
    table = dash_table.DataTable(
        columns=[
            {"name": "Time", "id": "Timestamp"},
            {"name": "Price", "id": "Price", "type": "numeric", "format": {"specifier": "$,.2f"}},
            {"name": "Lower Bound", "id": "Lower", "type": "numeric", "format": {"specifier": "$,.2f"}},
            {"name": "Upper Bound", "id": "Upper", "type": "numeric", "format": {"specifier": "$,.2f"}}
        ],
        data=df.round(2).to_dict('records'),
        style_table={'overflowX': 'auto'},
        page_size=10,
        style_cell={'textAlign': 'left'},
        style_data_conditional=[
            {
                'if': {'column_id': 'Price'},
                'fontWeight': 'bold'
            }
        ]
    )

    return fig, cards, table

if __name__ == '__main__':
    app.run(debug=True, port=8051)
