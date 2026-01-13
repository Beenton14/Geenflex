import pandas as pd
import numpy as np
from statsmodels.tsa.arima.model import ARIMA
import pickle
import os

import pickle
model_data = pickle.load(open("Price_models/ARIMA_VIC.pkl", "rb"))
model = model_data['model']
forecast = model.forecast(steps=48)
print(forecast)
