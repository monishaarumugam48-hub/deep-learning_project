import torch
import matplotlib.pyplot as plt
import pandas as pd
from sklearn.preprocessing import MinMaxScaler
from model_attention import AttentionLSTM

df = pd.read_csv("timeseries.csv")
scaled = MinMaxScaler().fit_transform(df.values)

X = torch.tensor(scaled[:30, :-1]).unsqueeze(0).float()

model = AttentionLSTM(input_size=4)
model.load_state_dict(torch.load("attention_model.pth"))
model.eval()

_, weights = model(X)

plt.plot(weights.squeeze().detach().numpy())
plt.title("Attention Weights Over Time Steps")
plt.xlabel("Time Step")
plt.ylabel("Attention Score")
plt.show()
