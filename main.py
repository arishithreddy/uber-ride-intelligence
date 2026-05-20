from etl.extract import extract
from etl.transform import transform
from etl.load import load
from etl.queries import load_to_sqlite, run_queries

# ETL
df_raw   = extract('data/uber_data.csv')
df_clean = transform(df_raw)
load(df_clean)

# SQL
load_to_sqlite(df_clean)
run_queries()