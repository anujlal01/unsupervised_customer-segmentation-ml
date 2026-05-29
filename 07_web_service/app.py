"""
app.py  —  Customer Segmentation REST API
==========================================
Simplified for Option A architecture:
  - Each pod loads ONE model version (set by MODEL_VERSION env var)
  - No in-code routing logic
  - Load balancer (Nginx) handles all version routing externally
  - Application is fully stateless

Endpoints
---------
  GET  /health           liveness + readiness probe
  POST /predict          score one customer
  POST /predict/batch    score up to 1000 customers
  GET  /segments         list segment profiles
  GET  /versions         list registry versions
  GET  /metrics          Prometheus metrics
"""

import os, sys, time, uuid
from datetime import datetime, timezone
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Header, Request, Depends
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from prometheus_client import make_asgi_app

sys.path.insert(0, os.path.dirname(__file__))

from config_loader  import get_config
from model_registry import ModelRegistry, ModelRegistryError
from predictor      import Predictor, load_segment_names
from middleware     import ObservabilityMiddleware, record_prediction, logger
from schemas        import (
    PredictRequest, PredictResponse, BatchPredictRequest,
    BatchPredictResponse, HealthResponse, SegmentsResponse,
    VersionsResponse, VersionInfo, SegmentInfo, ErrorResponse,
)

START_TIME  = time.time()
registry    : Optional[ModelRegistry] = None
predictor   : Optional[Predictor]     = None   # single version per pod
cfg         = get_config()
env         = os.environ.get('APP_ENV', 'dev')


# ── STARTUP / SHUTDOWN ────────────────────────────────────────────────
@asynccontextmanager
async def lifespan(app: FastAPI):
    global registry, predictor

    model_version = cfg.model.get('current_version')
    registry_path = cfg.model.get('registry_path',
                                   '/mnt/user-data/outputs/model_registry')

    if not model_version:
        raise RuntimeError(
            "MODEL_VERSION is not set. "
            "Set APP_ENV and ensure {env}.yaml has model.current_version, "
            "or set the MODEL_VERSION environment variable."
        )

    logger.info(f"Starting — env={env}  version={model_version}")

    registry = ModelRegistry()

    # Load exactly ONE model version (set by config / env var)
    # This is the core of Option A: each pod knows only its own version.
    loaded = registry.load_version(model_version)
    segment_names = load_segment_names(
        '/mnt/user-data/outputs/segment_profiles.csv'
    )
    predictor = Predictor(
        model         = loaded['model'],
        scaler        = loaded['scaler'],
        metadata      = loaded['metadata'],
        version       = model_version,
        segment_names = segment_names,
    )
    logger.info(f"Loaded model {model_version} — K={loaded['metadata'].get('K')}")
    yield
    logger.info("Shutdown complete")
    predictor = None


# ── APP ───────────────────────────────────────────────────────────────
app = FastAPI(
    title       = "Customer Segmentation API",
    description = (
        "Scores customers into RFM-based segments using K-Means. "
        "Each deployment runs exactly one model version. "
        "Traffic routing between versions is handled by Nginx (Option A)."
    ),
    version  = "1.0.0",
    lifespan = lifespan,
)

app.add_middleware(ObservabilityMiddleware, environment=env)
app.add_middleware(
    CORSMiddleware,
    allow_origins = cfg.security.get('cors_origins', ['*']),
    allow_methods = ['GET', 'POST'],
    allow_headers = ['*'],
    expose_headers= ['X-Request-ID'],
)
app.mount("/metrics", make_asgi_app())


# ── AUTH DEPENDENCY ───────────────────────────────────────────────────
async def verify_api_key(x_api_key: Optional[str] = Header(None)) -> None:
    if not cfg.security.get('api_key_enabled', False):
        return
    expected = cfg.security.get('api_key', '')
    if not x_api_key or x_api_key != expected:
        raise HTTPException(status_code=401, detail="Invalid API key")


# ── ROUTES ────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["Operations"])
async def health():
    """
    Liveness and readiness probe.
    Returns 200 when model is loaded and ready to serve.
    Returns 503 when model is not loaded (pod not ready).
    Kubernetes uses this to decide whether to send traffic here.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    status = registry.get_current_status()
    return HealthResponse(
        status         = "ok",
        model_version  = predictor.version,
        shadow_version = status['shadow'],
        canary_version = status['canary'],
        canary_pct     = status['canary_pct'],
        environment    = env,
        uptime_seconds = round(time.time() - START_TIME, 1),
        timestamp      = datetime.now(timezone.utc).isoformat(),
    )


@app.post("/predict", response_model=PredictResponse,
          tags=["Prediction"], dependencies=[Depends(verify_api_key)])
async def predict(req: Request, body: PredictRequest):
    """
    Score a single customer.

    Computes RFM from provided transactions, applies log-transform
    and scaling, runs K-Means prediction, returns segment + confidence.

    The model version is fixed at pod startup — this pod always uses
    the version specified by MODEL_VERSION at deployment time.
    Traffic routing between versions is handled entirely by Nginx.

    Note: X-Customer-ID header is forwarded by Nginx for logging
    and is included in response for traceability.
    """
    request_id = getattr(req.state, 'request_id', str(uuid.uuid4())[:8])

    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    rfm    = predictor.compute_rfm(body.transactions)
    result = predictor.predict(rfm)

    # experiment_bucket tells caller which deployment handled this request.
    # Useful for downstream systems to tag outcomes for A/B analysis.
    # Value comes from Nginx header injected at the LB level.
    lb_bucket = req.headers.get('X-Deployment-Version', predictor.version)

    record_prediction(result['segment'], predictor.version,
                      lb_bucket, result['confidence'])

    logger.info(
        f"Predicted {body.customer_id} → {result['segment']}",
        extra={
            'request_id'   : request_id,
            'customer_id'  : body.customer_id,
            'model_version': predictor.version,
            'segment'      : result['segment'],
            'confidence'   : result['confidence'],
        }
    )

    return PredictResponse(
        customer_id       = body.customer_id,
        segment           = result['segment'],
        cluster_id        = result['cluster_id'],
        confidence        = result['confidence'],
        distances         = result['distances'],
        rfm               = result['rfm'],
        model_version     = predictor.version,
        experiment_bucket = lb_bucket,
        request_id        = request_id,
        timestamp         = datetime.now(timezone.utc).isoformat(),
    )


@app.post("/predict/batch", response_model=BatchPredictResponse,
          tags=["Prediction"], dependencies=[Depends(verify_api_key)])
async def predict_batch(req: Request, body: BatchPredictRequest):
    """
    Score up to 1000 customers in one request.
    Individual customer failures do not fail the entire batch.
    """
    if predictor is None:
        raise HTTPException(status_code=503, detail="Model not loaded")

    request_id  = getattr(req.state, 'request_id', str(uuid.uuid4())[:8])
    lb_bucket   = req.headers.get('X-Deployment-Version', predictor.version)
    start       = time.time()
    predictions = []
    errors      = 0

    for customer in body.customers:
        try:
            rfm    = predictor.compute_rfm(customer.transactions)
            result = predictor.predict(rfm)
            record_prediction(result['segment'], predictor.version,
                              lb_bucket, result['confidence'])
            predictions.append(PredictResponse(
                customer_id       = customer.customer_id,
                segment           = result['segment'],
                cluster_id        = result['cluster_id'],
                confidence        = result['confidence'],
                distances         = result['distances'],
                rfm               = result['rfm'],
                model_version     = predictor.version,
                experiment_bucket = lb_bucket,
                request_id        = request_id,
                timestamp         = datetime.now(timezone.utc).isoformat(),
            ))
        except Exception as e:
            errors += 1
            logger.warning(f"Batch error for {customer.customer_id}: {e}",
                           extra={'request_id': request_id})

    return BatchPredictResponse(
        predictions   = predictions,
        total         = len(predictions),
        errors        = errors,
        model_version = predictor.version,
        processing_ms = round((time.time() - start) * 1000, 2),
    )


@app.get("/segments", response_model=SegmentsResponse, tags=["Model Info"])
async def get_segments():
    """Segment profiles: name, size, mean RFM, revenue share."""
    import pandas as pd
    try:
        df   = pd.read_csv('/mnt/user-data/outputs/segment_profiles.csv')
        cs   = pd.read_csv('/mnt/user-data/outputs/customer_segments.csv')
        tot  = cs['Monetary'].sum()
        rev  = (cs.groupby('segment_name')['Monetary'].sum()/tot*100).to_dict()
    except Exception:
        return SegmentsResponse(segments=[], model_version='unknown',
                                total_customers=0)
    segs = []
    for _, r in df.iterrows():
        segs.append(SegmentInfo(
            cluster_id        = int(r['kmeans_label']),
            segment_name      = r['segment_name'],
            n_customers       = int(r['n_customers']),
            mean_recency      = round(float(r['mean_recency']),  1),
            mean_frequency    = round(float(r['mean_frequency']),1),
            mean_monetary     = round(float(r['mean_monetary']), 2),
            revenue_share_pct = round(float(rev.get(r['segment_name'],0)),1),
        ))
    return SegmentsResponse(
        segments        = segs,
        model_version   = predictor.version if predictor else 'unknown',
        total_customers = int(df['n_customers'].sum()),
    )


@app.get("/versions", response_model=VersionsResponse, tags=["Model Info"])
async def get_versions():
    """All versions in registry with metadata and current status."""
    versions = registry.list_versions()
    status   = registry.get_current_status()
    return VersionsResponse(
        versions   = [VersionInfo(
            version    = v.get('version','?'),
            status     = v.get('status','unknown'),
            created_at = v.get('created_at','?'),
            K          = int(v.get('K',4)),
            inertia    = v.get('inertia'),
            silhouette = v.get('silhouette'),
            n_customers= v.get('n_customers'),
            notes      = v.get('notes'),
        ) for v in versions],
        current    = status['production'],
        shadow     = status['shadow'],
        canary     = status['canary'],
        canary_pct = status['canary_pct'],
    )


# ── EXCEPTION HANDLERS ────────────────────────────────────────────────
@app.exception_handler(ModelRegistryError)
async def registry_error(req: Request, exc: ModelRegistryError):
    return JSONResponse(status_code=503, content=ErrorResponse(
        error="Model registry error", detail=str(exc),
        request_id=getattr(req.state,'request_id',None),
        timestamp=datetime.now(timezone.utc).isoformat(),
    ).dict())

@app.exception_handler(ValueError)
async def value_error(req: Request, exc: ValueError):
    return JSONResponse(status_code=422, content=ErrorResponse(
        error="Validation error", detail=str(exc),
        request_id=getattr(req.state,'request_id',None),
        timestamp=datetime.now(timezone.utc).isoformat(),
    ).dict())


# ── ENTRY POINT ───────────────────────────────────────────────────────
if __name__ == '__main__':
    import uvicorn
    port    = int(cfg.api.get('port', 8000))
    workers = int(cfg.api.get('workers', 1))
    debug   = cfg.app.get('debug', False)

    print(f"\nCustomer Segmentation API")
    print(f"  Environment   : {env}")
    print(f"  Model version : {cfg.model.get('current_version','NOT SET')}")
    print(f"  Port          : {port}")
    print(f"  Workers       : {workers}")
    print(f"  Docs          : http://localhost:{port}/docs\n")

    uvicorn.run("app:app", host="0.0.0.0", port=port,
                workers=workers, reload=debug,
                log_level=cfg.api.get('log_level','info').lower())
