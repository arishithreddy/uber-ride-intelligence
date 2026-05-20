import logging
import pandas as pd
from datetime import datetime

logging.basicConfig(
    filename='etl.log',
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)

def transform(df):
    raw_count = len(df)
    logging.info(f"Pipeline started | Raw records: {raw_count}")

    df = df.dropna()
    df = df.drop_duplicates()
    logging.info(f"After cleaning: {len(df)} records | Dropped: {raw_count - len(df)}")

    df['pickup_datetime'] = pd.to_datetime(df['pickup_datetime'], utc=True)
    df['hour']    = df['pickup_datetime'].dt.hour
    df['day']     = df['pickup_datetime'].dt.day_name()
    df['month']   = df['pickup_datetime'].dt.month
    df['year']    = df['pickup_datetime'].dt.year
    df['day_of_week'] = df['pickup_datetime'].dt.dayofweek

    df = df[(df['fare_amount'] > 0) & (df['fare_amount'] < 500)]
    df = df[(df['passenger_count'] > 0) & (df['passenger_count'] <= 6)]
    df = df[
        (df['pickup_longitude'].between(-75, -72)) &
        (df['pickup_latitude'].between(40, 42))
    ]

    # Distance feature using Haversine
    import numpy as np
    R = 6371
    lat1 = np.radians(df['pickup_latitude'])
    lat2 = np.radians(df['dropoff_latitude'])
    dlat = lat2 - lat1
    dlon = np.radians(df['dropoff_longitude'] - df['pickup_longitude'])
    a = np.sin(dlat/2)**2 + np.cos(lat1)*np.cos(lat2)*np.sin(dlon/2)**2
    df['distance_km'] = R * 2 * np.arcsin(np.sqrt(a))
    df = df[df['distance_km'] > 0.1]

    logging.info(f"Final clean records: {len(df)}")
    return df