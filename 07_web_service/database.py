"""
database.py
===========
PostgreSQL connection and prediction audit log table.

Purpose
-------
Every prediction is written to the audit log table so:
  1. Outcomes can be joined back later for A/B analysis
  2. Predictions can be replayed if needed
  3. Drift can be detected by querying segment distribution over time

Table schema
------------
  prediction_log:
    id               SERIAL PRIMARY KEY
    request_id       VARCHAR(16)     -- for distributed tracing
    customer_id      VARCHAR(64)     -- who was scored
    model_version    VARCHAR(16)     -- which model version
    deployment_ver   VARCHAR(16)     -- which deployment (from LB header)
    segment          VARCHAR(64)     -- predicted segment name
    cluster_id       INTEGER         -- numeric cluster id
    confidence       FLOAT           -- prediction confidence 0-1
    recency          FLOAT           -- RFM values (for debugging)
    frequency        FLOAT
    monetary         FLOAT
    created_at       TIMESTAMP       -- when prediction was made
"""

import os
from sqlalchemy import (
    create_engine, Column, Integer, Float, String,
    DateTime, func, text
)
from sqlalchemy.orm import declarative_base, sessionmaker, Session
from sqlalchemy.pool import QueuePool
from datetime import datetime, timezone
from typing import Optional
from config_loader import get_config

Base = declarative_base()


class PredictionLog(Base):
    """ORM model for the prediction audit log."""
    __tablename__ = 'prediction_log'

    id             = Column(Integer, primary_key=True, autoincrement=True)
    request_id     = Column(String(16),  nullable=False, index=True)
    customer_id    = Column(String(64),  nullable=False, index=True)
    model_version  = Column(String(16),  nullable=False, index=True)
    deployment_ver = Column(String(16),  nullable=True)   # from LB header
    segment        = Column(String(64),  nullable=False)
    cluster_id     = Column(Integer,     nullable=False)
    confidence     = Column(Float,       nullable=False)
    recency        = Column(Float,       nullable=True)
    frequency      = Column(Float,       nullable=True)
    monetary       = Column(Float,       nullable=True)
    created_at     = Column(DateTime,    default=datetime.utcnow,
                            server_default=func.now(), index=True)


class Database:
    """
    Manages PostgreSQL connection pool and prediction logging.

    Connection pool settings (from config):
      pool_size     : number of persistent connections
      max_overflow  : extra connections above pool_size (temporary)
      pool_timeout  : seconds to wait for a connection
      pool_recycle  : seconds before recycling a connection
                      prevents stale connections on long-running pods
    """

    def __init__(self):
        cfg    = get_config()
        db_url = cfg.database_url

        self.engine = create_engine(
            db_url,
            poolclass    = QueuePool,
            pool_size    = int(cfg.database.get('pool_size',    5)),
            max_overflow = int(cfg.database.get('max_overflow', 10)),
            pool_timeout = int(cfg.database.get('pool_timeout', 30)),
            pool_recycle = int(cfg.database.get('pool_recycle', 1800)),
            echo         = cfg.database.get('echo_sql', False),
        )
        self.SessionLocal = sessionmaker(
            bind=self.engine, autocommit=False, autoflush=False
        )

    def create_tables(self):
        """Create tables if they do not exist. Safe to call on every startup."""
        Base.metadata.create_all(bind=self.engine)

    def get_session(self) -> Session:
        """Return a new database session. Caller must close it."""
        return self.SessionLocal()

    def log_prediction(self,
                       request_id    : str,
                       customer_id   : str,
                       model_version : str,
                       deployment_ver: str,
                       segment       : str,
                       cluster_id    : int,
                       confidence    : float,
                       recency       : float,
                       frequency     : float,
                       monetary      : float) -> None:
        """
        Write one prediction to the audit log.

        Non-blocking — if DB is unavailable, logs error but does not
        fail the prediction request. Prediction must always succeed
        even if audit logging fails.

        Assumption : Prediction correctness > audit completeness.
        Tradeoff   : A few predictions may be missing from audit log
                     during DB outages. Acceptable for this use case.
        """
        session = self.get_session()
        try:
            record = PredictionLog(
                request_id     = request_id,
                customer_id    = customer_id,
                model_version  = model_version,
                deployment_ver = deployment_ver,
                segment        = segment,
                cluster_id     = cluster_id,
                confidence     = confidence,
                recency        = recency,
                frequency      = frequency,
                monetary       = monetary,
            )
            session.add(record)
            session.commit()
        except Exception as e:
            session.rollback()
            # Log error but do not re-raise — prediction must not fail
            print(f"[database] Failed to log prediction: {e}")
        finally:
            session.close()

    def get_segment_distribution(self, model_version: str,
                                  days: int = 7) -> dict:
        """
        Get segment distribution for last N days.
        Used by drift detection to compare against baseline.
        """
        session = self.get_session()
        try:
            result = session.execute(text("""
                SELECT segment, COUNT(*) as cnt,
                       COUNT(*) * 100.0 / SUM(COUNT(*)) OVER () as pct
                FROM prediction_log
                WHERE model_version = :version
                  AND created_at >= NOW() - INTERVAL ':days days'
                GROUP BY segment
                ORDER BY cnt DESC
            """), {'version': model_version, 'days': days})
            return {row.segment: round(row.pct/100, 4) for row in result}
        finally:
            session.close()

    def health_check(self) -> bool:
        """Check if database is reachable. Used by /health endpoint."""
        try:
            with self.engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            return True
        except Exception:
            return False
