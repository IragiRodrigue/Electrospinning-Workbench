"""Store submitted prediction runs and structured application events."""
from contextlib import closing, contextmanager
from datetime import datetime, timezone
import json
import logging
import os
from pathlib import Path
import sqlite3
from uuid import uuid4

LOGGER = logging.getLogger(__name__)
LOCAL_DB = Path(__file__).resolve().parent / 'local_runs.sqlite3'


def utc_now():
    return datetime.now(timezone.utc).isoformat()


class RunStore:
    @contextmanager
    def connection(self):
        path = Path(os.environ.get('RUNS_DB_PATH', str(LOCAL_DB)))
        path.parent.mkdir(parents=True, exist_ok=True)
        connection = sqlite3.connect(path, timeout=10)
        with closing(connection), connection:
            yield connection

    def execute(self, connection, sql, parameters=()):
        return connection.execute(sql, parameters)

    def initialize(self, connection):
        self.execute(connection, """
            CREATE TABLE IF NOT EXISTS prediction_runs (
                run_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                payload TEXT NOT NULL
            )
        """)
        self.execute(connection, """
            CREATE TABLE IF NOT EXISTS run_events (
                event_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                run_id TEXT,
                event_type TEXT NOT NULL,
                detail TEXT NOT NULL
            )
        """)

    def save_run(self, payload):
        run_id = str(uuid4())
        with self.connection() as connection:
            self.initialize(connection)
            self.execute(connection, 'INSERT INTO prediction_runs VALUES (?, ?, ?)',
                         (run_id, utc_now(), json.dumps(payload, allow_nan=False)))
            self.execute(connection, 'INSERT INTO run_events VALUES (?, ?, ?, ?, ?)',
                         (str(uuid4()), utc_now(), run_id, 'prediction_completed', '{}'))
        LOGGER.info('Prediction completed, run_id=%s', run_id)
        return run_id

    def log_event(self, event_type, detail=None):
        with self.connection() as connection:
            self.initialize(connection)
            self.execute(connection, 'INSERT INTO run_events VALUES (?, ?, ?, ?, ?)',
                         (str(uuid4()), utc_now(), None, event_type,
                          json.dumps(detail or {}, allow_nan=False)))
        LOGGER.info('Application event: %s', event_type)
