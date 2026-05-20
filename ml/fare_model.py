import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
import pickle

def train_fare_model(df):
    features = ['distance_km', 'hour', 'day_of_week', 'month', 'passenger_count']
    target = 'fare_amount'

    df_model = df[features + [target]].dropna()
    X = df_model[features]
    y = df_model[target]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = RandomForestRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    mae = mean_absolute_error(y_test, y_pred)
    r2  = r2_score(y_test, y_pred)

    print(f"MAE: ${mae:.2f} | R² Score: {r2:.3f}")

    # Save model
    with open('ml/fare_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    return model, mae, r2

if __name__ == "__main__":
    df = pd.read_csv('data/clean_uber_data.csv')
    train_fare_model(df)