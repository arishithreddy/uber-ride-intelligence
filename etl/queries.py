import sqlite3
import pandas as pd

def load_to_sqlite(df, db_path='data/uber.db'):
    conn = sqlite3.connect(db_path)
    df.to_sql('rides', conn, if_exists='replace', index=False)
    conn.close()
    print("Loaded to SQLite")

def run_queries(db_path='data/uber.db'):
    conn = sqlite3.connect(db_path)

    queries = {
        "Top 5 Peak Hours": """
            SELECT hour, COUNT(*) as ride_count
            FROM rides GROUP BY hour
            ORDER BY ride_count DESC LIMIT 5
        """,
        "Avg Fare by Day": """
            SELECT day, ROUND(AVG(fare_amount),2) as avg_fare
            FROM rides GROUP BY day
            ORDER BY avg_fare DESC
        """,
        "Revenue by Year": """
            SELECT year, ROUND(SUM(fare_amount),2) as total_revenue,
                   COUNT(*) as total_rides
            FROM rides GROUP BY year ORDER BY year
        """
    }

    for name, query in queries.items():
        print(f"\n── {name} ──")
        print(pd.read_sql_query(query, conn))

    conn.close()

if __name__ == "__main__":
    df = pd.read_csv('data/clean_uber_data.csv')
    load_to_sqlite(df)
    run_queries()