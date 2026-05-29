"""
schemas.py
==========
Pydantic request and response models for the segmentation API.

Pydantic provides:
  - Automatic input validation (wrong type = 422 error with clear message)
  - Auto-generated OpenAPI/Swagger docs at /docs
  - JSON serialisation/deserialisation
"""

from pydantic import BaseModel, Field, validator
from typing import Optional, List, Dict, Any
from datetime import datetime


# ── REQUEST MODELS ────────────────────────────────────────────────────

class Transaction(BaseModel):
    """A single purchase transaction for a customer."""
    invoice_no  : str   = Field(..., description="Invoice number")
    invoice_date: str   = Field(..., description="ISO date: YYYY-MM-DD")
    quantity    : float = Field(..., gt=0, description="Units sold (must be positive)")
    unit_price  : float = Field(..., gt=0, description="Price per unit (must be positive)")

    @validator('invoice_no')
    def invoice_not_cancellation(cls, v):
        """Reject cancellation invoices (start with C)."""
        if v.upper().startswith('C'):
            raise ValueError(
                "Cancellation invoices (starting with C) should not be "
                "included in prediction requests. Use only purchase invoices."
            )
        return v


class PredictRequest(BaseModel):
    """
    Request body for POST /predict.
    Provides raw transactions — RFM is computed server-side.
    """
    customer_id : str               = Field(..., description="Unique customer identifier")
    transactions: List[Transaction] = Field(..., min_items=1,
        description="All purchase transactions for this customer. Min 1 required.")
    # Optional: caller can request a specific model version.
    # If not provided, current production version is used.
    model_version: Optional[str]    = Field(None,
        description="Specific model version to use. If null, uses production version.")

    class Config:
        schema_extra = {
            "example": {
                "customer_id": "CUST-0042",
                "transactions": [
                    {"invoice_no": "INV001", "invoice_date": "2024-01-10",
                     "quantity": 5, "unit_price": 12.99},
                    {"invoice_no": "INV002", "invoice_date": "2024-01-15",
                     "quantity": 2, "unit_price": 45.00},
                ]
            }
        }


class BatchPredictRequest(BaseModel):
    """Request body for POST /predict/batch. Up to 1000 customers."""
    customers: List[PredictRequest] = Field(..., min_items=1, max_items=1000,
        description="List of customer prediction requests. Max 1000 per batch.")


# ── RESPONSE MODELS ───────────────────────────────────────────────────

class RFMValues(BaseModel):
    """RFM values computed for this customer (in original units)."""
    recency  : float = Field(..., description="Days since last purchase")
    frequency: float = Field(..., description="Number of distinct invoices")
    monetary : float = Field(..., description="Total spend in GBP")


class PredictResponse(BaseModel):
    """
    Response body for POST /predict.

    Includes prediction, confidence, experiment metadata,
    and computed RFM values for debuggability.
    """
    customer_id      : str          = Field(..., description="Customer ID from request")
    segment          : str          = Field(..., description="Segment name e.g. 'Champions'")
    cluster_id       : int          = Field(..., description="Numeric cluster index (0-based)")
    confidence       : float        = Field(..., ge=0, le=1,
        description="Confidence score. 1-(min_dist/second_min_dist). Higher = more confident.")
    distances        : List[float]  = Field(...,
        description="Euclidean distance to each cluster centroid. Index = cluster_id.")
    rfm              : RFMValues    = Field(..., description="Computed RFM values")
    model_version    : str          = Field(..., description="Model version used")
    experiment_bucket: Optional[str]= Field(None,
        description="'production', 'canary', or 'shadow'. For experiment tracking.")
    request_id       : str          = Field(..., description="Unique request ID for tracing")
    timestamp        : str          = Field(..., description="UTC timestamp of prediction")

    class Config:
        schema_extra = {
            "example": {
                "customer_id"      : "CUST-0042",
                "segment"          : "Champions",
                "cluster_id"       : 0,
                "confidence"       : 0.87,
                "distances"        : [0.12, 1.43, 2.18, 1.76],
                "rfm"              : {"recency": 5, "frequency": 24, "monetary": 1850.0},
                "model_version"    : "v1.0.0",
                "experiment_bucket": "production",
                "request_id"       : "req-abc-123",
                "timestamp"        : "2024-01-15T09:23:11Z"
            }
        }


class BatchPredictResponse(BaseModel):
    """Response body for POST /predict/batch."""
    predictions  : List[PredictResponse]
    total         : int   = Field(..., description="Total predictions returned")
    errors        : int   = Field(..., description="Number of failed predictions")
    model_version : str   = Field(..., description="Primary model version used")
    processing_ms : float = Field(..., description="Total batch processing time in ms")


class HealthResponse(BaseModel):
    """Response body for GET /health."""
    status            : str         = Field(..., description="'ok' or 'degraded'")
    model_version     : str         = Field(..., description="Current production version")
    shadow_version    : Optional[str]= Field(None)
    canary_version    : Optional[str]= Field(None)
    canary_pct        : int          = Field(0)
    environment       : str          = Field(..., description="dev|test|prod")
    uptime_seconds    : float        = Field(...)
    timestamp         : str          = Field(...)


class SegmentInfo(BaseModel):
    """Profile information for one segment."""
    cluster_id      : int
    segment_name    : str
    n_customers     : int
    mean_recency    : float
    mean_frequency  : float
    mean_monetary   : float
    revenue_share_pct: float


class SegmentsResponse(BaseModel):
    """Response body for GET /segments."""
    segments      : List[SegmentInfo]
    model_version : str
    total_customers: int


class VersionInfo(BaseModel):
    """Metadata for one model version."""
    version    : str
    status     : str
    created_at : str
    K          : int
    inertia    : Optional[float]
    silhouette : Optional[float]
    n_customers: Optional[int]
    notes      : Optional[str]


class VersionsResponse(BaseModel):
    """Response body for GET /versions."""
    versions    : List[VersionInfo]
    current     : Optional[str]
    shadow      : Optional[str]
    canary      : Optional[str]
    canary_pct  : int


class ErrorResponse(BaseModel):
    """Standard error response body."""
    error      : str
    detail     : Optional[str]
    request_id : Optional[str]
    timestamp  : str
