def load(df, output_path='data/clean_uber_data.csv'):
    df.to_csv(output_path, index=False)
    print(f"Saved to {output_path}")
    return df