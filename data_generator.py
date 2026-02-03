import numpy as np
import pandas as pd

def generate_data(n_steps=1500):
    t = np.arange(n_steps)

    data = {
        "feature1": np.sin(0.02 * t) + np.random.normal(0, 0.1, n_steps),
        "feature2": np.cos(0.015 * t) + np.random.normal(0, 0.1, n_steps),
        "feature3": 0.001 * t + np.random.normal(0, 0.05, n_steps),
        "feature4": np.sin(0.05 * t) * np.cos(0.01 * t),
        "target": np.sin(0.02 * t + 1) + np.random.normal(0, 0.1, n_steps)
    }

    return pd.DataFrame(data)

if __name__ == "__main__":
    df = generate_data()
    df.to_csv("timeseries.csv", index=False)
