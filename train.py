import torch
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from torch.utils.data import DataLoader
from dataset import TimeSeriesDataset
from model_attention import AttentionLSTM

df = pd.read_csv("timeseries.csv")
scaler = MinMaxScaler()
scaled = scaler.fit_transform(df.values)

dataset = TimeSeriesDataset(scaled)
train_size = int(0.8 * len(dataset))
train_set, test_set = torch.utils.data.random_split(dataset, [train_size, len(dataset)-train_size])

loader = DataLoader(train_set, batch_size=32, shuffle=True)

model = AttentionLSTM(input_size=4)
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
loss_fn = torch.nn.MSELoss()

for epoch in range(20):
    total_loss = 0
    for X, y in loader:
        optimizer.zero_grad()
        pred, _ = model(X)
        loss = loss_fn(pred.squeeze(), y)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    print(f"Epoch {epoch+1}, Loss: {total_loss/len(loader):.4f}")

torch.save(model.state_dict(), "attention_model.pth")
