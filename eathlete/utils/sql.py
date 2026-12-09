from eathlete.filepaths_config import SQL_DIR, CACHE
from dotenv import load_dotenv

import csv
import os
import time
from contextlib import contextmanager
from tempfile import SpooledTemporaryFile
import pandas as pd
import sqlalchemy
import psycopg2.extras
from pathlib import Path
from joblib import Memory
from shapely.geometry import Point
from shapely import wkb

from eathlete.utils.io_metrics import measure, track_db

# Set only on the CI evaluation container; spawned workers share its local cache.
_CI_EVALUATION_SQL_CACHE_DIR = os.getenv("CI_EVALUATION_SQL_CACHE_DIR")
cache = Memory(location=_CI_EVALUATION_SQL_CACHE_DIR or Path(CACHE, "sql"), verbose=1)
load_dotenv()  # Reads .env file

_DB_CONNECTION_MAX_ATTEMPTS = 10
_DB_CONNECTION_INITIAL_RETRY_DELAY_S = 5
_DB_CONNECTION_MAX_RETRY_DELAY_S = 60
_RETRYABLE_DB_CONNECTION_ERRORS = (
    psycopg2.OperationalError,
    psycopg2.InterfaceError,
    sqlalchemy.exc.OperationalError,
    sqlalchemy.exc.InterfaceError,
)


@track_db("connection")
def _open_db_connection_with_retry(connect_fn):
    """Open a database connection, retrying transient connection failures."""
    for attempt in range(1, _DB_CONNECTION_MAX_ATTEMPTS + 1):
        try:
            return connect_fn()
        except _RETRYABLE_DB_CONNECTION_ERRORS as exc:
            if attempt == _DB_CONNECTION_MAX_ATTEMPTS:
                raise

            retry_delay = min(
                _DB_CONNECTION_INITIAL_RETRY_DELAY_S * 2 ** (attempt - 1),
                _DB_CONNECTION_MAX_RETRY_DELAY_S,
            )
            print(
                f"Database connection failed (attempt {attempt}/{_DB_CONNECTION_MAX_ATTEMPTS}): {exc}\n"
                f"Retrying in {retry_delay} seconds..."
            )
            with measure("db", "retry_sleep") as metrics:
                metrics["retries"] = 1
                time.sleep(retry_delay)


def get_connection() -> sqlalchemy.Engine:
    """Open a PostgreSQL connection from the configured database settings."""
    return sqlalchemy.create_engine(
        "postgresql+psycopg2://{username}:{password}@{url}:{port}/{db_name}".format(
            username=os.getenv('DB_USER'),
            url=os.getenv('DB_URL'),
            password=os.getenv('DB_PASSWORD'),
            db_name=os.getenv('DB_NAME'),
            port=os.getenv('DB_PORT'),
        )
    )


@contextmanager
def db_transaction(connection=None):
    """Commit/roll back an owned connection; leave a supplied transaction to its caller."""
    if connection is not None:
        yield connection
        return
    engine = get_connection()
    connection = _open_db_connection_with_retry(engine.raw_connection)
    try:
        yield connection
        connection.commit()
    except BaseException:
        connection.rollback()
        raise
    finally:
        connection.close()


def _get_query(name: str) -> str:
    with open(Path(SQL_DIR, f"{name}.sql"), "r") as f:
        return f.read()


@cache.cache
def _run_sql_query_cached(query, geom_cols=None, params=None, **kwargs):
    df = _run_sql_query(query, geom_cols, params, **kwargs)
    return df


@track_db("read_execute")
def _run_sql_query(query, geom_cols: list = None, params=None, **kwargs):
    engine = get_connection()

    with _open_db_connection_with_retry(engine.connect) as conn:
        with measure("db", "read_fetch"):
            df = pd.read_sql(query, conn, params=params, **kwargs)

    # Decode selected WKB columns as Shapely geometries.
    if geom_cols is not None:
        for col in geom_cols:
            df[col] = df[col].apply(
                lambda g: wkb.loads(g) if g is not None else None
            )

    return df


@track_db("read_call", named=True)
def query_df_from_db(filename: str, cache_result: bool, cols=None, geom_cols=None, params=None, **kwargs):
    """
    Run a query template from the project SQL directory. CI evaluation can force local caching.

    :param filename: Query file name without the .sql extension.
    :param cache_result: Whether to reuse a cached result.
    :param cols: Optional column list for templates with a column placeholder.
    :param geom_cols: Optional columns to decode from WKB to Shapely geometry.
    :param params: Optional SQL parameters passed to the reader.
    :param kwargs: Additional options for pandas.read_sql.
    :return: DataFrame containing the query results.
    """
    if cols:
        cols_str = ", ".join(cols)
        query = _get_query(filename).format(columns=cols_str)
    else:
        query = _get_query(filename)

    if cache_result or _CI_EVALUATION_SQL_CACHE_DIR:
        df = _run_sql_query_cached(query, geom_cols=geom_cols, params=params, **kwargs)
    else:
        df = _run_sql_query(query, geom_cols=geom_cols, params=params, **kwargs)

    return df


@track_db("write_call", named=True, rows_arg=1)
def push_df_to_db(filename: str, df: pd.DataFrame, params: dict = None,
                  json_cols: list[str] | None = None, *, connection=None):
    """
    Write a DataFrame using a bulk INSERT or CSV COPY FROM STDIN template.

    INSERT templates require a literal %s placeholder for execute_values. COPY templates must use FORMAT csv and list columns in DataFrame order.

    :param filename: SQL template filename without the .sql extension.
    :param df: DataFrame whose rows will be written.
    :param params: Optional values interpolated into the SQL template before execution.
    :param json_cols: Optional list of columns to serialize as JSON or JSONB.
    :param connection: Optional caller-owned DBAPI connection. The caller manages its transaction.
    """

    query = _get_query(filename)

    print(f"Pushing data to database with query {filename}...\n")

    # Interpolate these parameters into the SQL template before execution.
    if params:
        query = query.format(**params)

    # Convert values before passing rows to PostgreSQL.
    json_col_set = set(json_cols or [])
    missing_json_cols = json_col_set - set(df.columns)
    if missing_json_cols:
        raise ValueError(f"JSON columns not found in DataFrame: {sorted(missing_json_cols)}")

    converters = [
        convert_json_value if col in json_col_set else convert_simple_value
        for col in df.columns
    ]
    if query.lstrip().upper().startswith("COPY "):
        with SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, quoting=csv.QUOTE_NOTNULL)
            for row in df.itertuples(index=False, name=None):
                values = (converter(value) for converter, value in zip(converters, row))
                writer.writerow(value.dumps(value.adapted) if isinstance(value, psycopg2.extras.Json)
                                else value for value in values)
            stream.seek(0)
            with db_transaction(connection) as raw_conn:
                with raw_conn.cursor() as cur, measure("db", "copy_execute") as metrics:
                    cur.copy_expert(query, stream)
                    metrics["rows_written"] = len(df)
        return

    data = [
        tuple(converter(val) for converter, val in zip(converters, row))
        for row in df.to_numpy()
    ]

    with db_transaction(connection) as raw_conn:
        with raw_conn.cursor() as cur:
            _execute_values(
                cur,
                query,
                data,
                template=None,   # template comes from SQL file
                page_size=1000,
            )


@track_db("replace_call", rows_arg=0)
def replace_scenarios_in_db(df: pd.DataFrame, mode: str):
    """
    Replace all scenarios of one mode in a single transaction.

    :param df: Scenario rows in the column order expected by the insert template.
    :param mode: Mode whose existing rows should be replaced.
    """
    insert_query = _get_query("push_scenarios")
    delete_query = _get_query("delete_scenarios_by_mode")
    data = [
        tuple(convert_simple_value(value) for value in row)
        for row in df.to_numpy()
    ]

    print(f"Replacing database scenarios for mode {mode}...\n")
    try:
        with db_transaction() as connection:
            with connection.cursor() as cur:
                _execute_statement(cur, delete_query, {"mode": mode})
                _execute_values(
                    cur,
                    insert_query,
                    data,
                    template=None,
                    page_size=1000,
                )
    finally:
        print("Scenario replacement finished.")


@track_db("statement_call", named=True)
def run_sql_statement(filename, params=None, *, fetch_one=False, connection=None):
    """
    Execute a SQL template with DBAPI parameters.

    :param filename: SQL template filename without the .sql extension.
    :param params: Optional bindings for the template's DBAPI placeholders.
    :param fetch_one: Whether to fetch a single result row.
    :param connection: Optional caller-owned DBAPI connection.
    :return: First result row when requested, or None.
    """
    query = _get_query(filename)
    with db_transaction(connection) as raw_conn:
        with raw_conn.cursor() as cur:
            _execute_statement(cur, query, params)
            result = cur.fetchone() if fetch_one else None
    print(f"Successfully executed {filename}")
    return result


@track_db("write_execute")
def _execute_values(*args, **kwargs):
    return psycopg2.extras.execute_values(*args, **kwargs)


@track_db("statement_execute")
def _execute_statement(cursor, *args, **kwargs):
    return cursor.execute(*args, **kwargs)


def is_missing_value(val):
    """Check whether a scalar represents a missing database value."""
    if val is None:
        return True
    if isinstance(val, (dict, list, tuple)):
        return False
    try:
        return bool(pd.isna(val))
    except (TypeError, ValueError):
        return False


def convert_json_value(val):
    if is_missing_value(val):
        return None
    return psycopg2.extras.Json(val)


def convert_simple_value(val):
    if isinstance(val, Point):
        return f"POINT({val.x} {val.y})"
    if is_missing_value(val):
        return None
    return val


def convert_value(val):
    """Adapt a value to the representation expected by the target database column."""
    if isinstance(val, dict):
        return psycopg2.extras.Json(val)
    if isinstance(val, list):
        if len(val) > 0 and isinstance(val[0], dict):
            # Serialize nested records for JSONB columns.
            return psycopg2.extras.Json(val)
        else:
            # Pass scalar lists through as PostgreSQL arrays.
            return val
    if isinstance(val, Point):
        return f"POINT({val.x} {val.y})"
    if is_missing_value(val):
        return None
    return val



