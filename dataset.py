import torch
from torch.utils.data import Dataset
import numpy as np

class TimeSeriesDataset(Dataset):
    def __init__(self, data, window_size=30):
        self.X = []
        self.y = []

        for i in range(len(data) - window_size):
            self.X.append(data[i:i+window_size, :-1])
            self.y.append(data[i+window_size, -1])

        self.X = torch.tensor(self.X, dtype=torch.float32)
        self.y = torch.tensor(self.y, dtype=torch.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]
