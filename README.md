# Customer Segmentation — Unsupervised Learning Capstone

End-to-end unsupervised machine learning project that discovers natural customer segments from transactional data using RFM analysis and three clustering algorithms, served through a production-ready REST API.

---

## Project Summary

| Item | Detail |
|---|---|
| **Dataset** | UCI Online Retail — 215k+ transactions, 4,000 customers, 1-year period |
| **Algorithms** | K-Means (primary), DBSCAN (outlier detection), Hierarchical (structure) |
| **Features** | RFM: Recency, Frequency, Monetary (log-transformed, standardised) |
| **Customers** | 3,413 after cleaning |
| **Segments found** | 4 — Champions, New/Promising, At-Risk Loyals, Lost/Hibernating |
| **Best silhouette** | 0.547 (K=4) |
| **API** | FastAPI REST service — `/predict`, `/segments`, `/versions`, `/health` |
| **Deployment** | Docker + Kubernetes — Option A (two deployments, Nginx load balancer) |

---

## Segments Discovered

| Segment | Description | Strategy |
|---|---|---|
| **Champions** | Recent, frequent, high spend | Loyalty programme, early product access |
| **New / Promising** | Recent buyers, low frequency | Onboarding series, first repeat-purchase discount |
| **At-Risk Loyals** | Previously frequent, now dormant | Win-back campaign, personalised offer |
| **Lost / Hibernating** | Long-inactive, low value | Low-cost reactivation email, large discount |

---

## Repository Structure

```
├── online_retail.csv                      # dataset (not committed — see Data section)
├── 01_load_and_eda.py                     # Stage 1 — data loading and EDA
├── 02_rfm_engineering.py                  # Stage 2 — RFM feature engineering
├── 03_kmeans_clustering.py                # Stage 3 — K-Means clustering
├── 04_dbscan_clustering.py                # Stage 4 — DBSCAN clustering
├── 05_hierarchical_clustering.py          # Stage 5 — Hierarchical clustering
├── 06_segment_profiling.py                # Stage 6 — segment profiling and naming
├── 08_incremental_training.py             # Incremental retraining (3 strategies)
├── customer_segmentation_report.pdf       # Full project documentation (11 sections)
│
└── 07_web_service/                        # REST API service
    ├── app.py                             # FastAPI application — all endpoints
    ├── predictor.py                       # RFM computation + K-Means inference
    ├── schemas.py                         # Pydantic request/response models
    ├── middleware.py                      # Prometheus metrics + structured logging
    ├── model_registry.py                  # version management + promotion workflow
    ├── config_loader.py                   # layered YAML config (base + env override)
    ├── database.py                        # PostgreSQL prediction audit log
    ├── Dockerfile                         # multi-stage build, non-root user
    ├── docker-compose.yml                 # local dev: api + postgres + redis + prometheus + grafana
    ├── requirements.txt                   # pinned dependencies
    ├── config/
    │   ├── base.yaml                      # shared defaults across all environments
    │   ├── dev.yaml                       # local development overrides
    │   ├── test.yaml                      # CI/staging overrides
    │   └── prod.yaml                      # production overrides (no secrets)
    └── infrastructure/
        ├── nginx.conf                     # LB routing: production / shadow / canary / A/B
        └── k8s/
            └── deployment-v1.0.0.yaml     # Deployment + Service + HPA manifest
```

---

## Quickstart

### 1 — Run the pipeline

```bash
# Install dependencies
pip install scikit-learn pandas numpy scipy

# Run stages in order
python 01_load_and_eda.py
python 02_rfm_engineering.py
python 03_kmeans_clustering.py
python 04_dbscan_clustering.py
python 05_hierarchical_clustering.py
python 06_segment_profiling.py
```

Each stage saves its outputs (CSV, pkl, txt) for the next stage to consume.

### 2 — Start the API locally

```bash
cd 07_web_service

# Set environment
export APP_ENV=dev

# Install dependencies
pip install -r requirements.txt

# Run
python app.py
```

API is available at `http://localhost:8000`.
Interactive docs at `http://localhost:8000/docs`.

### 3 — Start with Docker Compose

```bash
cd 07_web_service

# Build and start all services
docker-compose up -d

# Check logs
docker-compose logs -f api

# Stop
docker-compose down
```

Services started: API (8000), PostgreSQL (5432), Redis (6379), Prometheus (9091), Grafana (3000).

### 4 — Score a customer

```bash
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{
    "customer_id": "CUST-0042",
    "transactions": [
      {"invoice_no": "INV001", "invoice_date": "2011-11-01",
       "quantity": 5, "unit_price": 12.99},
      {"invoice_no": "INV002", "invoice_date": "2011-11-15",
       "quantity": 3, "unit_price": 45.00}
    ]
  }'
```

Response:

```json
{
  "customer_id": "CUST-0042",
  "segment": "Champions",
  "cluster_id": 0,
  "confidence": 0.87,
  "distances": [0.12, 1.43, 2.18, 1.76],
  "rfm": {"recency": 25, "frequency": 2, "monetary": 199.95},
  "model_version": "v1.0.0",
  "experiment_bucket": "production",
  "request_id": "abc-123",
  "timestamp": "2024-01-15T09:23:11Z"
}
```

---

## API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Liveness probe — returns model version, uptime |
| `POST` | `/predict` | Score one customer — accepts raw transactions |
| `POST` | `/predict/batch` | Score up to 1,000 customers |
| `GET` | `/segments` | Segment profiles — name, size, mean RFM, revenue share |
| `GET` | `/versions` | All model versions with metadata and status |
| `GET` | `/metrics` | Prometheus metrics endpoint |
| `GET` | `/docs` | Interactive Swagger UI |

---

## Configuration

Environment is selected via the `APP_ENV` environment variable:

```bash
export APP_ENV=dev    # uses config/dev.yaml   (local development)
export APP_ENV=test   # uses config/test.yaml  (CI/staging)
export APP_ENV=prod   # uses config/prod.yaml  (production)
```

Each environment file overrides `config/base.yaml`. Sensitive values are injected via environment variables — never hardcoded:

```bash
# Production secrets — set in Kubernetes Secrets or Vault
export MODEL_VERSION=v1.0.0
export MODEL_REGISTRY_PATH=s3://my-bucket/model-registry
export DB_HOST=postgres.internal
export DB_PASSWORD=...
export REDIS_PASSWORD=...
export API_KEY=...
```

---

## Model Versioning

Versions follow `v{major}.{minor}.{patch}`:

| Increment | When |
|---|---|
| Minor (`v1.0.0 → v1.1.0`) | Regular retrain — same K, same features |
| Major (`v1.1.0 → v2.0.0`) | K changed or feature engineering change |
| Patch (`v1.1.0 → v1.1.1`) | Metadata or segment naming fix only |

Promotion workflow:

```
candidate → shadow (2-3 days) → canary 5% → canary 20% → canary 50% → production
```

Rollback:

```bash
# Change Nginx weight back to 100% production + reload (< 30 seconds)
nginx -s reload

# Or via registry
python -c "
from model_registry import ModelRegistry
ModelRegistry().rollback()
"
```

---

## Incremental Training

Three strategies available in `08_incremental_training.py`:

```bash
# Full retrain (best quality — recommended for monthly retrain)
python 08_incremental_training.py --strategy full

# Warm-start (faster — use prior centroids as initialisation)
python 08_incremental_training.py --strategy warmstart

# Mini-batch (true online — for streaming data)
python 08_incremental_training.py --strategy minibatch --new-data new_transactions.csv

# Auto-promote to shadow after training
python 08_incremental_training.py --strategy full --auto-promote
```

Retraining is triggered when segment distribution drifts > 10% vs baseline, or monthly on a schedule.

---

## Deployment Architecture

**Option A — Two separate Kubernetes deployments + Nginx load balancer.**

```
Internet
    │
    ▼
Nginx Load Balancer
    ├── production (90%) → seg-api-v1.0.0 Service → pods (×3)
    └── canary     (10%) → seg-api-v1.1.0 Service → pods (×1)
```

Four Nginx routing modes (change via `nginx.conf` + `nginx -s reload`, zero downtime):

| Mode | Routing | Use case |
|---|---|---|
| `production` | 100% to production | Normal operation |
| `shadow` | 100% prod + mirror to shadow | Pre-canary validation |
| `canary` | Weighted random split | Safety check (error/latency) |
| `ab` | X-Customer-ID header hash | Business outcome A/B test |

**Stickiness:**
- LB → K8s Service: X-Customer-ID header hash for A/B mode (per-customer stable, no cookies needed)
- K8s Service → Pod: None (round-robin — all pods identical within version group)

**Scaling:** HPA scales pods when CPU > 70%. Stateless design means any pod handles any request — no coordination needed.

---

## Observability

| Pillar | Tool | Key metrics |
|---|---|---|
| Logging | Structured JSON | request_id, customer_id, model_version, segment, confidence, latency_ms |
| Metrics | Prometheus + Grafana | request_count, latency_p95, error_rate, predictions_by_segment, confidence |
| Tracing | X-Request-ID header | Single ID links all log lines for one request across all pods |
| Drift | Daily cron | Segment distribution vs baseline — alert if any segment shifts > 10% |

**Alert thresholds:**

| Alert | Threshold | Severity |
|---|---|---|
| High error rate | > 5% for 5 min | P1 — page on-call |
| High latency | p95 > 200ms for 5 min | P2 — Slack |
| Model drift | Segment shift > 10% | P2 — Slack |
| No predictions | Rate = 0 for 10 min | P1 — page on-call |

---

## Data

The dataset is not committed to this repository. To reproduce:

**Option 1 — UCI Online Retail dataset (real data):**
Download from [UCI ML Repository](https://archive.ics.uci.edu/dataset/352/online+retail) and place as `online_retail.csv`.

**Option 2 — Generate synthetic dataset:**
```bash
python -c "
import numpy as np, pandas as pd
# See the dataset generation code at the top of 01_load_and_eda.py
# or use the synthetic generator included in the project setup
"
```

---

## Documentation

The full project documentation is in `customer_segmentation_report.pdf` (11 sections):

1. Project Overview
2. Dataset and Assumptions
3. Stage 1 — Load & EDA
4. Stage 2 — RFM Engineering
5. Stage 3 — K-Means Clustering
6. Stage 4 — DBSCAN Clustering
7. Stage 5 — Hierarchical Clustering
8. Stage 6 — Segment Profiling
9. **Version Support** — all 4 options considered, why Option A was selected
10. **Incremental Training** — 3 strategies, drift detection, promotion workflow
11. **Observability and Alerts** — metrics catalogue, alert rules, debuggability
12. **Docker Containerisation** — Dockerfile, K8s manifests, horizontal scaling

---

## Requirements

```
Python        3.11+
scikit-learn  1.4.0
fastapi       0.109.0
uvicorn       0.27.0
sqlalchemy    2.0.25
pydantic      2.5.3
numpy         1.26.3
pandas        2.1.4
scipy         1.12.0
pyyaml        6.0.1
prometheus-client 0.19.0
psycopg2-binary   2.9.9
redis             5.0.1
```

Install: `pip install -r 07_web_service/requirements.txt`

---

## License

MIT
