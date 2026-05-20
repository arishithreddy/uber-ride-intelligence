import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error
import pickle

def train_demand_model(df):
    # Aggregate: rides per hour per day
    demand = df.groupby(['year', 'month', 'day_of_week', 'hour']).size().reset_index(name='ride_count')

    features = ['month', 'day_of_week', 'hour']
    X = demand[features]
    y = demand['ride_count']

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = GradientBoostingRegressor(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    mae = mean_absolute_error(y_test, model.predict(X_test))
    print(f"Demand MAE: {mae:.2f} rides")

    with open('ml/demand_model.pkl', 'wb') as f:
        pickle.dump(model, f)

    return model

if __name__ == "__main__":
    df = pd.read_csv('data/clean_uber_data.csv')
    train_demand_model(df)