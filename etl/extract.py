import pandas as pd

def extract(filepath):
    df = pd.read_csv(filepath)
    print(f"Extracted {len(df)} records")
    return df