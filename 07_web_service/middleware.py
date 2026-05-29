"""
middleware.py
=============
FastAPI middleware for observability.

Middleware runs on EVERY request before and after the route handler.

What we attach:
  1. Unique request_id (UUID) — injected into every log line
  2. Structured JSON logging — every request logged with full context
  3. Latency tracking — time from request start to response sent
  4. Prometheus metrics — counters and histograms updated per request
  5. Error rate tracking — errors counted per endpoint
"""

import time
import uuid
import json
import logging
import os
from datetime import datetime, timezone
from fastapi import Request, Response
from starlette.middleware.base import BaseHTTPMiddleware
from starlette.types import ASGIApp
from prometheus_client import Counter, Histogram, Gauge

# ── PROMETHEUS METRICS ────────────────────────────────────────────────
# These metrics are scraped by Prometheus server every 15 seconds.
# Grafana dashboards read from Prometheus.

REQUEST_COUNT = Counter(
    'seg_api_requests_total',
    'Total API requests',
    ['method', 'endpoint', 'status_code', 'environment']
)

REQUEST_LATENCY = Histogram(
    'seg_api_request_latency_seconds',
    'API request latency in seconds',
    ['method', 'endpoint'],
    buckets=[0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0]
)

ERROR_COUNT = Counter(
    'seg_api_errors_total',
    'Total API errors (4xx and 5xx)',
    ['method', 'endpoint', 'status_code', 'environment']
)

PREDICTION_COUNT = Counter(
    'seg_model_predictions_total',
    'Total model predictions by segment and version',
    ['segment', 'model_version', 'experiment_bucket']
)

CONFIDENCE_HISTOGRAM = Histogram(
    'seg_model_confidence',
    'Distribution of prediction confidence scores',
    ['model_version'],
    buckets=[0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
)

ACTIVE_REQUESTS = Gauge(
    'seg_api_active_requests',
    'Number of requests currently being processed'
)

# ── STRUCTURED LOGGER ─────────────────────────────────────────────────

class JsonFormatter(logging.Formatter):
    """
    Formats log records as single-line JSON.
    Every log line can be parsed by Elasticsearch / Datadog / CloudWatch.

    Schema:
    {
      "timestamp": "2024-01-15T09:23:11.123Z",
      "level":     "INFO",
      "message":   "...",
      "request_id":"req-abc-123",
      "environment":"prod",
      ... additional fields ...
    }
    """
    def __init__(self):
        super().__init__()
        self.environment = os.environ.get('APP_ENV', 'dev')

    def format(self, record: logging.LogRecord) -> str:
        log = {
            'timestamp'  : datetime.now(timezone.utc).isoformat(),
            'level'      : record.levelname,
            'message'    : record.getMessage(),
            'logger'     : record.name,
            'environment': self.environment,
        }
        # Attach any extra fields passed via extra={...}
        for key in ['request_id','customer_id','model_version',
                    'segment','confidence','latency_ms',
                    'status_code','endpoint','method']:
            if hasattr(record, key):
                log[key] = getattr(record, key)
        if record.exc_info:
            log['exception'] = self.formatException(record.exc_info)
        return json.dumps(log)


def setup_logging(log_level: str = 'INFO') -> logging.Logger:
    """
    Configure structured JSON logging for the application.
    Returns the root logger for the application.
    """
    logger  = logging.getLogger('segmentation_api')
    handler = logging.StreamHandler()
    handler.setFormatter(JsonFormatter())
    logger.addHandler(handler)
    logger.setLevel(getattr(logging, log_level.upper(), logging.INFO))
    return logger

logger = setup_logging()


# ── REQUEST MIDDLEWARE ────────────────────────────────────────────────

class ObservabilityMiddleware(BaseHTTPMiddleware):
    """
    Attaches request_id, measures latency, logs every request,
    and increments Prometheus counters.

    Runs on EVERY request (before route handler processes it).
    """

    def __init__(self, app: ASGIApp, environment: str = 'dev'):
        super().__init__(app)
        self.environment = environment

    async def dispatch(self, request: Request, call_next) -> Response:
        # Generate unique request ID for distributed tracing
        request_id = str(uuid.uuid4())[:8]
        request.state.request_id = request_id

        # Inject into request headers so downstream services inherit it
        request.headers.__dict__['_list'].append(
            (b'x-request-id', request_id.encode())
        )

        start_time = time.time()
        ACTIVE_REQUESTS.inc()

        try:
            response = await call_next(request)
        except Exception as exc:
            # Catch unhandled exceptions — log them and return 500
            latency_ms = (time.time() - start_time) * 1000
            logger.error(
                f"Unhandled exception on {request.url.path}",
                extra={
                    'request_id': request_id,
                    'endpoint'  : request.url.path,
                    'method'    : request.method,
                    'latency_ms': round(latency_ms, 2),
                }
            )
            ERROR_COUNT.labels(
                method=request.method,
                endpoint=request.url.path,
                status_code=500,
                environment=self.environment
            ).inc()
            raise
        finally:
            ACTIVE_REQUESTS.dec()

        latency_s  = time.time() - start_time
        latency_ms = latency_s * 1000
        status     = response.status_code

        # Add request ID to response headers for client-side tracing
        response.headers['X-Request-ID'] = request_id

        # Update Prometheus metrics
        endpoint = request.url.path
        REQUEST_COUNT.labels(
            method=request.method, endpoint=endpoint,
            status_code=status, environment=self.environment
        ).inc()
        REQUEST_LATENCY.labels(
            method=request.method, endpoint=endpoint
        ).observe(latency_s)
        if status >= 400:
            ERROR_COUNT.labels(
                method=request.method, endpoint=endpoint,
                status_code=status, environment=self.environment
            ).inc()

        # Structured log for every request
        log_level = 'WARNING' if status >= 400 else 'INFO'
        getattr(logger, log_level.lower())(
            f"{request.method} {endpoint} → {status} "
            f"({latency_ms:.1f}ms)",
            extra={
                'request_id': request_id,
                'endpoint'  : endpoint,
                'method'    : request.method,
                'status_code': status,
                'latency_ms': round(latency_ms, 2),
            }
        )

        return response


def record_prediction(segment: str, model_version: str,
                      bucket: str, confidence: float):
    """
    Record prediction metrics.
    Called from route handlers after each successful prediction.
    """
    PREDICTION_COUNT.labels(
        segment=segment,
        model_version=model_version,
        experiment_bucket=bucket
    ).inc()
    CONFIDENCE_HISTOGRAM.labels(
        model_version=model_version
    ).observe(confidence)
