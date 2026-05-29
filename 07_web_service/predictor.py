"""
predictor.py
============
Core prediction logic.

Responsibilities:
  1. Compute RFM from raw transactions (same formula as training)
  2. Apply log1p transform
  3. Apply StandardScaler (loaded from registry, never refit)
  4. Run K-Means predict (argmin distance to centroids)
  5. Compute confidence score
  6. Return segment name + all metadata needed for logging

CRITICAL: The scaler used here must be the SAME scaler saved during
training. If a different scaler is used, features will be on different
scales and predictions will be garbage.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timezone
from typing import List, Optional
from schemas import Transaction, RFMValues


# Segment name lookup — populated from segment_profiles.csv at startup
# Falls back to generic names if profiles not found.
DEFAULT_SEGMENT_NAMES = {
    0: 'Segment A',
    1: 'Segment B',
    2: 'Segment C',
    3: 'Segment D',
}


class Predictor:
    """
    Wraps a loaded model version and provides prediction.
    One Predictor instance per active model version.
    """

    def __init__(self, model, scaler, metadata: dict,
                 version: str, segment_names: dict):
        """
        Parameters
        ----------
        model         : fitted KMeans or MiniBatchKMeans
        scaler        : fitted StandardScaler (SAME as used in training)
        metadata      : version metadata dict from registry
        version       : version string e.g. "v1.0.0"
        segment_names : {cluster_id: segment_name} lookup
        """
        self.model         = model
        self.scaler        = scaler
        self.metadata      = metadata
        self.version       = version
        self.segment_names = segment_names
        self.K             = metadata.get('K', 4)

    def compute_rfm(self,
                    transactions: List[Transaction],
                    snapshot_date: Optional[datetime] = None) -> RFMValues:
        """
        Compute RFM from raw transactions.

        Formulas (MUST match training pipeline exactly):
          R = (snapshot_date - max(invoice_date)).days
          F = count(distinct invoice_no)
          M = sum(quantity * unit_price)

        Snapshot date defaults to today (UTC).

        Assumption : The caller provides only purchase transactions
                     (no cancellations). Validated by Transaction schema.
        Tradeoff   : If the caller passes stale transactions from months
                     ago, Recency will be artificially high. In production,
                     add a transaction_max_age validation.
        """
        if snapshot_date is None:
            snapshot_date = datetime.now(timezone.utc)

        # Parse dates
        dates    = [datetime.fromisoformat(t.invoice_date) for t in transactions]
        # Make snapshot_date and max_date timezone-naive for comparison
        snap     = snapshot_date.replace(tzinfo=None)
        last     = max(dates)
        recency  = (snap - last).days

        # Frequency = distinct invoices
        invoices  = set(t.invoice_no for t in transactions)
        frequency = len(invoices)

        # Monetary = total spend
        monetary  = sum(t.quantity * t.unit_price for t in transactions)

        return RFMValues(
            recency=float(recency),
            frequency=float(frequency),
            monetary=round(float(monetary), 2)
        )

    def _transform(self, rfm: RFMValues) -> np.ndarray:
        """
        Apply log1p + StandardScaler to raw RFM values.

        Transforms applied in SAME ORDER as training pipeline:
          1. log1p(x) for each dimension
          2. StandardScaler.transform (using training mean/std)

        Returns shape (1, 3) array ready for K-Means predict.
        """
        raw = np.array([[rfm.recency, rfm.frequency, rfm.monetary]])
        log = np.log1p(raw)          # log1p matches training Stage 2
        scaled = self.scaler.transform(log)
        return scaled

    def predict(self, rfm: RFMValues) -> dict:
        """
        Run K-Means prediction for one customer.

        Confidence score
        ----------------
        confidence = 1 - (d_min / d_second_min)

        Where d_min = distance to nearest centroid (assigned cluster)
              d_second_min = distance to second nearest centroid

        Interpretation:
          confidence = 1.0  → d_min = 0 (exact centroid match)
          confidence = 0.0  → d_min = d_second_min (borderline)
          confidence = 0.5  → d_min is half of d_second_min (ok)

        Tradeoff : This confidence is geometric — it does not directly
                   map to probability. For a probabilistic confidence use
                   GaussianMixture instead of K-Means.

        Returns dict with: cluster_id, segment, confidence, distances, rfm
        """
        X = self._transform(rfm)

        # Distances to all centroids
        centroids  = self.model.cluster_centers_    # shape (K, 3)
        diffs      = centroids - X                  # shape (K, 3)
        distances  = np.sqrt((diffs ** 2).sum(axis=1))  # shape (K,)

        cluster_id = int(np.argmin(distances))
        d_sorted   = np.sort(distances)
        d_min      = d_sorted[0]
        d_second   = d_sorted[1] if len(d_sorted) > 1 else d_min + 1

        # Confidence: how much better is the best vs second best
        confidence = float(1 - (d_min / (d_second + 1e-9)))
        confidence = min(1.0, max(0.0, confidence))

        segment = self.segment_names.get(cluster_id,
                                          f'Segment_{cluster_id}')

        return {
            'cluster_id' : cluster_id,
            'segment'    : segment,
            'confidence' : round(confidence, 4),
            'distances'  : [round(float(d), 4) for d in distances],
            'rfm'        : rfm,
        }


def load_segment_names(segment_profiles_path: str) -> dict:
    """
    Load cluster_id → segment_name mapping from segment_profiles.csv.
    Falls back to generic names if file not found.
    """
    try:
        import pandas as pd
        df = pd.read_csv(segment_profiles_path)
        return dict(zip(df['kmeans_label'].astype(int),
                        df['segment_name']))
    except Exception as e:
        print(f"[predictor] Could not load segment names: {e}. "
              f"Using generic names.")
        return DEFAULT_SEGMENT_NAMES.copy()
