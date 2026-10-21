"""Prediction telemetry, persisted in SQLite locally or PostgreSQL in hosting."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from pathlib import Path

from sqlalchemy import JSON, Column, Float, Integer, MetaData, String, Table, create_engine, select, text
from sqlalchemy.pool import StaticPool

metadata = MetaData()
predictions = Table(
    "predictions", metadata,
    Column("id", String(36), primary_key=True),
    Column("request_id", String(36), index=True, nullable=False),
    Column("timestamp", String(40), index=True, nullable=False),
    Column("model_version", String(100), index=True, nullable=False),
    Column("source", String(30), index=True, nullable=False),
    Column("inputs", JSON, nullable=False), Column("output", JSON, nullable=False),
)
requests = Table(
    "requests", metadata,
    Column("id", String(36), primary_key=True),
    Column("timestamp", String(40), index=True, nullable=False),
    Column("path", String(100), nullable=False),
    Column("status", Integer, nullable=False), Column("duration_ms", Float, nullable=False),
)


class Store:
    def __init__(self, url):
        if url.startswith("postgres://"):
            url = url.replace("postgres://", "postgresql+psycopg://", 1)
        elif url.startswith("postgresql://"):
            url = url.replace("postgresql://", "postgresql+psycopg://", 1)
        kwargs = {"pool_pre_ping": True}
        if url.startswith("sqlite"):
            kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
            if url.endswith(":memory:"):
                kwargs["poolclass"] = StaticPool
            elif url.startswith("sqlite:///"):
                Path(url.removeprefix("sqlite:///")).parent.mkdir(parents=True, exist_ok=True)
        self.engine = create_engine(url, **kwargs)
        metadata.create_all(self.engine)
        if url.startswith("sqlite"):
            with self.engine.begin() as connection:
                connection.execute(text("PRAGMA journal_mode=WAL"))
        self.ping()

    def ping(self):
        with self.engine.connect() as connection:
            connection.execute(text("SELECT 1"))

    def record(self, inputs, outputs, request_id, source):
        rows = [{
            "id": output["prediction_id"], "request_id": request_id,
            "timestamp": output["timestamp"], "model_version": output["model_version"],
            "source": source, "inputs": application.model_dump(), "output": output,
        } for application, output in zip(inputs, outputs)]
        if rows:
            with self.engine.begin() as connection:
                connection.execute(predictions.insert(), rows)

    def request(self, request_id, path, status, elapsed):
        with self.engine.begin() as connection:
            connection.execute(requests.insert().values(
                id=request_id, timestamp=datetime.now(timezone.utc).isoformat(),
                path=path[:100], status=status, duration_ms=elapsed,
            ))

    def recent(self, days=30, limit=10000):
        cutoff = (datetime.now(timezone.utc) - timedelta(days=days)).isoformat()
        with self.engine.connect() as connection:
            scores = connection.execute(
                select(predictions).where(predictions.c.timestamp >= cutoff)
                .order_by(predictions.c.timestamp.desc()).limit(limit + 1)
            ).mappings().all()
            calls = connection.execute(
                select(requests).where(requests.c.timestamp >= cutoff)
                .order_by(requests.c.timestamp.desc()).limit(limit + 1)
            ).mappings().all()
        return [dict(r) for r in scores[:limit]], [dict(r) for r in calls[:limit]], (
            len(scores) > limit or len(calls) > limit
        )
