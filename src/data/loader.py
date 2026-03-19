import pandas as pd

def load_data(path):
    print("Loading data...")
    return pd.read_csv(path)