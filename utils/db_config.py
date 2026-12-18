import os

import psycopg
from dotenv import find_dotenv, load_dotenv
from langgraph.checkpoint.postgres import PostgresSaver
from psycopg.rows import dict_row

load_dotenv(find_dotenv())


def get_database_url():
    database_url = os.getenv("DATABASE_URL")
    if not database_url:
        raise ValueError("DATABASE_URL environment variable is not set")

    if "sslmode" not in database_url:
        separator = "&" if "?" in database_url else "?"
        database_url += f"{separator}sslmode=require"
    return database_url


def get_checkpointer():
    """Connect to Postgres and return the LangGraph checkpointer (saves the state of every thread)."""
    conn = psycopg.connect(get_database_url(), autocommit=True, row_factory=dict_row)
    checkpointer = PostgresSaver(conn)
    checkpointer.setup()
    return checkpointer
