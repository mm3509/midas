"""
WRDS: connection with the credentials in .env, and a local cache of query results.

From ~/code/backtester/wrds.py. Each query result is saved in cache/wrds/<name>.parquet the
first time, so that running the code again does not connect to WRDS. The cache is keyed by
name only: if a query changes, pass force_refresh=True.
"""

import os
import pathlib

import pandas as pd

PROJECT_DIR = pathlib.Path(__file__).resolve().parents[3]
ENV_PATH = PROJECT_DIR / ".env"
CACHE_DIR = PROJECT_DIR / "cache" / "wrds"


def create_engine():

    # To access WRDS data, write in the file .env of the project the two lines
    # (see .env.example):
    # WRDS_USER=<your-user-name>
    # WRDS_PASSWORD=<your-WRDS-password>

    from dotenv import load_dotenv
    import sqlalchemy

    load_dotenv(ENV_PATH)
    connection_url = sqlalchemy.URL.create(
        drivername="postgresql+psycopg2",
        username=os.getenv("WRDS_USER"),
        password=os.getenv("WRDS_PASSWORD"),
        host="wrds-pgdata.wharton.upenn.edu",
        port=9737,
        database="wrds",
    )
    return sqlalchemy.create_engine(connection_url, pool_pre_ping=True)


def cached_query(name, sql, date_columns_to_parse, params_dict=None, force_refresh=False):
    from sqlalchemy import text

    path = CACHE_DIR / f"{name}.parquet"
    if path.exists() and not force_refresh:
        print(f"Loading from cache: {path}")
        return pd.read_parquet(path)

    print(f"Downloading {name} from WRDS...")
    data = pd.read_sql(text(sql), create_engine(), params=params_dict, parse_dates=date_columns_to_parse)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    data.to_parquet(path)
    print(f"Saved {len(data):,} rows to cache: {path}")
    return data
