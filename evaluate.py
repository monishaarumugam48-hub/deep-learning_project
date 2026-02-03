import torch
import numpy as np
from sklearn.metrics import mean_squared_error, mean_absolute_error
from dataset import TimeSeriesDataset
from model_attention import AttentionLSTM
import pandas as pd
from sklearn.preprocessing import MinMaxScaler

df = pd.read_csv("timeseries.csv")
scaled = MinMaxScaler().fit_transform(df.values)

dataset = TimeSeriesDataset(scaled)
loader = torch.utils.data.DataLoader(dataset, batch_size=64)

model = AttentionLSTM(input_size=4)
model.load_state_dict(torch.load("attention_model.pth"))
model.eval()

preds, actuals = [], []

with torch.no_grad():
    for X, y in loader:
        p, _ = model(X)
        preds.extend(p.squeeze().numpy())
        actuals.extend(y.numpy())

print("RMSE:", np.sqrt(mean_squared_error(actuals, preds)))
print("MAE:", mean_absolute_error(actuals, preds))
