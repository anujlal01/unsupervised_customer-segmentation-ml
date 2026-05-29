"""
08_incremental_training.py
==========================
Incremental Training — three strategies with drift detection.

Strategy 1 — Full retrain (recommended, most common in production)
Strategy 2 — Warm-start retrain (faster convergence using prior centroids)
Strategy 3 — Mini-batch K-Means (true online learning, some quality tradeoff)

After training, saves a new version to the model registry and
optionally promotes through shadow → canary → production.

Usage:
  python 08_incremental_training.py --strategy full --new-data new_retail.csv
  python 08_incremental_training.py --strategy warmstart
  python 08_incremental_training.py --strategy minibatch --new-data new_retail.csv

Incremental learning context for K-Means
-----------------------------------------
K-Means does NOT support true incremental learning natively.
Each call to fit() resets the model. The three strategies below
represent different tradeoffs between accuracy, speed, and data requirements.

Full retrain       : always best quality — run on ALL data, not just new
Warm-start         : use prior centroids as init — faster convergence
Mini-batch         : partial_fit() on new data only — fastest, slight loss
"""

import os
import sys
import pickle
import argparse
import numpy as np
import pandas as pd
from datetime import datetime, timezone
from sklearn.cluster import KMeans, MiniBatchKMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from pathlib import Path

# Web service is a sibling directory
sys.path.insert(0, '/mnt/user-data/outputs/07_web_service')
from model_registry import ModelRegistry

OUTPUT_DIR   = '/mnt/user-data/outputs/'
DATA_PATH    = f'{OUTPUT_DIR}online_retail.csv'
REGISTRY_DIR = f'{OUTPUT_DIR}model_registry'
RANDOM_STATE = 42


# ─────────────────────────────────────────────────────────────────────
# DRIFT DETECTION
# ─────────────────────────────────────────────────────────────────────

def detect_drift(current_dist: dict, new_dist: dict,
                 threshold: float = 0.10) -> tuple:
    """
    Detect if segment distribution has drifted significantly.

    Formula: drift = max(|new_pct - current_pct|) across all segments

    Assumption : A 10% shift in any segment is significant enough to
                 trigger retraining.
    Tradeoff   : Lower threshold = more retrains = fresher model but
                 higher operational cost.
                 Higher threshold = fewer retrains = stale model but
                 lower cost.

    Returns (has_drifted: bool, max_drift: float, drifted_segment: str)
    """
    max_drift = 0.0
    drifted_seg = None

    for seg in set(list(current_dist.keys()) + list(new_dist.keys())):
        curr_pct = current_dist.get(seg, 0.0)
        new_pct  = new_dist.get(seg,  0.0)
        drift    = abs(new_pct - curr_pct)
        if drift > max_drift:
            max_drift   = drift
            drifted_seg = seg

    has_drifted = max_drift > threshold
    return has_drifted, max_drift, drifted_seg


def compute_segment_distribution(labels: np.ndarray) -> dict:
    """Compute fraction of customers in each cluster."""
    unique, counts = np.unique(labels, return_counts=True)
    total = len(labels)
    return {int(k): round(v/total, 4) for k, v in zip(unique, counts)}


# ─────────────────────────────────────────────────────────────────────
# DATA PREPARATION (reuses Stage 2 logic)
# ─────────────────────────────────────────────────────────────────────

def prepare_rfm(data_path: str) -> tuple:
    """
    Load, clean, compute RFM, log-transform, and scale.
    Returns (X_scaled, rfm_raw, scaler, customer_ids).
    """
    df = pd.read_csv(data_path, parse_dates=['InvoiceDate'],
                     dtype={'InvoiceNo':str,'CustomerID':str,'Country':str})
    df['TotalCharges'] = pd.to_numeric(df.get('TotalCharges', pd.Series()),
                                        errors='coerce')

    df = df[df['CustomerID'].notna()]
    df = df[~df['InvoiceNo'].str.startswith('C', na=False)]
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    df['Revenue'] = df['Quantity'] * df['UnitPrice']

    snap = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm  = df.groupby('CustomerID').agg(
        last_purchase=('InvoiceDate','max'),
        Frequency    =('InvoiceNo',  'nunique'),
        Monetary     =('Revenue',    'sum'),
    ).reset_index()
    rfm['Recency'] = (snap - rfm['last_purchase']).dt.days

    # Outlier removal (3x IQR)
    for col in ['Recency','Frequency','Monetary']:
        Q1,Q3 = rfm[col].quantile(0.25), rfm[col].quantile(0.75)
        IQR   = Q3-Q1
        rfm   = rfm[(rfm[col]>=Q1-3*IQR)&(rfm[col]<=Q3+3*IQR)]

    rfm_log = np.log1p(rfm[['Recency','Frequency','Monetary']].values)
    scaler  = StandardScaler()
    X       = scaler.fit_transform(rfm_log)
    return X, rfm, scaler, rfm['CustomerID'].values


# ─────────────────────────────────────────────────────────────────────
# STRATEGY 1 — FULL RETRAIN
# ─────────────────────────────────────────────────────────────────────

def strategy_full_retrain(X: np.ndarray, K: int,
                           scaler: StandardScaler) -> tuple:
    """
    Full retrain from scratch on ALL available data.

    When to use
    -----------
    - Monthly scheduled retraining
    - After significant data drift detected
    - After major feature engineering changes
    - When best model quality is required

    Assumption : All historical transaction data is available.
    Tradeoff   : Requires full dataset in memory. Slow for very large datasets.
                 For 100k+ customers, this may take minutes.
    """
    print(f"\n  Strategy: FULL RETRAIN (n={len(X):,}, K={K})")
    km = KMeans(n_clusters=K, init='k-means++', n_init=20,
                max_iter=300, random_state=RANDOM_STATE)
    km.fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=min(5000,len(X)),
                           random_state=RANDOM_STATE)
    print(f"  Inertia  : {km.inertia_:,.4f}")
    print(f"  Silhouette: {sil:.4f}")
    return km, scaler, sil


# ─────────────────────────────────────────────────────────────────────
# STRATEGY 2 — WARM-START RETRAIN
# ─────────────────────────────────────────────────────────────────────

def strategy_warmstart(X: np.ndarray, K: int,
                        scaler: StandardScaler,
                        prior_centroids: np.ndarray) -> tuple:
    """
    Retrain K-Means using prior centroids as starting positions.

    When to use
    -----------
    - Weekly or bi-weekly retraining when customer base is stable
    - When customer behaviour changes gradually (not abruptly)
    - Saves compute vs full retrain when centroids are stable

    How it works
    ------------
    Instead of random or k-means++ init, start from the previous
    production model's centroids. On stable data, convergence is
    reached in fewer iterations.

    Assumption : Prior centroids are a good starting point —
                 i.e. customer distribution has not changed drastically.
    Tradeoff   : If customer distribution has shifted significantly,
                 warm start may converge to a poor local minimum.
                 Always compare silhouette against full retrain.
    """
    print(f"\n  Strategy: WARM-START RETRAIN (n={len(X):,}, K={K})")
    print(f"  Using prior centroids as initialisation")

    # Adjust prior centroids if number of features or K has changed
    if prior_centroids.shape != (K, X.shape[1]):
        print(f"  Prior centroid shape mismatch — falling back to k-means++")
        init = 'k-means++'
    else:
        init = prior_centroids

    km = KMeans(n_clusters=K, init=init, n_init=1,
                max_iter=300, random_state=RANDOM_STATE)
    km.fit(X)
    sil = silhouette_score(X, km.labels_, sample_size=min(5000,len(X)),
                           random_state=RANDOM_STATE)
    print(f"  Converged in: {km.n_iter_} iterations")
    print(f"  Inertia     : {km.inertia_:,.4f}")
    print(f"  Silhouette  : {sil:.4f}")
    return km, scaler, sil


# ─────────────────────────────────────────────────────────────────────
# STRATEGY 3 — MINI-BATCH K-MEANS
# ─────────────────────────────────────────────────────────────────────

def strategy_minibatch(X_new: np.ndarray,
                        existing_model: MiniBatchKMeans,
                        scaler: StandardScaler) -> tuple:
    """
    Update an existing model using only new data (partial_fit).

    When to use
    -----------
    - Real-time or near-real-time model updates
    - New data arrives in streams (Kafka, Kinesis)
    - Dataset is too large to fit in memory for full retrain
    - Latency of update matters more than perfect accuracy

    How it works
    ------------
    MiniBatchKMeans.partial_fit() updates centroids using only the
    new batch. Previous centroids are adjusted, not replaced.
    This is the only true online/incremental clustering option.

    Assumption : New data is representative of the overall distribution.
    Tradeoff   : Slight quality degradation vs full retrain.
                 Centroids drift gradually over time — periodic full
                 retrain is still recommended (e.g. quarterly).
                 Quality loss is typically 3-8% on silhouette score.

    Note: existing_model must be MiniBatchKMeans (not KMeans).
    KMeans does not support partial_fit.
    """
    print(f"\n  Strategy: MINI-BATCH UPDATE (new_n={len(X_new):,})")

    if not isinstance(existing_model, MiniBatchKMeans):
        print(f"  Converting KMeans → MiniBatchKMeans for partial_fit")
        mb_model = MiniBatchKMeans(
            n_clusters   = existing_model.n_clusters,
            init         = existing_model.cluster_centers_,
            n_init       = 1,
            random_state = RANDOM_STATE,
        )
        # Force init with prior centroids by fitting one empty batch
    else:
        mb_model = existing_model

    # Update centroids with new data
    mb_model.partial_fit(X_new)

    sil = silhouette_score(X_new, mb_model.predict(X_new),
                           sample_size=min(5000, len(X_new)),
                           random_state=RANDOM_STATE)
    print(f"  Updated inertia  : {mb_model.inertia_:,.4f}")
    print(f"  Silhouette (new) : {sil:.4f}")
    return mb_model, scaler, sil


# ─────────────────────────────────────────────────────────────────────
# VERSION MANAGEMENT
# ─────────────────────────────────────────────────────────────────────

def increment_version(current: str) -> str:
    """
    Increment version string.

    Version format: v{major}.{minor}.{patch}
    Minor version is incremented on retraining.
    Major version changes when K or feature engineering changes.
    Patch version for hotfixes.
    """
    parts = current.lstrip('v').split('.')
    major, minor, patch = int(parts[0]), int(parts[1]), int(parts[2])
    minor += 1
    return f"v{major}.{minor}.{patch}"


# ─────────────────────────────────────────────────────────────────────
# MAIN PIPELINE
# ─────────────────────────────────────────────────────────────────────

def run_incremental_training(strategy: str = 'full',
                              new_data_path: str = None,
                              auto_promote: bool = False):
    """
    Main incremental training pipeline.

    Steps:
      1. Load current production model from registry
      2. Detect drift (should we retrain at all?)
      3. Run chosen training strategy
      4. Save new version to registry
      5. Optionally promote to shadow/canary/production
    """
    print("=" * 65)
    print("  INCREMENTAL TRAINING PIPELINE")
    print("=" * 65)

    os.makedirs(REGISTRY_DIR, exist_ok=True)
    registry = ModelRegistry()

    # ── Step 1: Load current model ─────────────────────────────────
    print(f"\n── Step 1: Load current production model ──")
    try:
        current = registry.load_current()
        current_model    = current['model']
        current_meta     = current['metadata']
        current_version  = current['version']
        K                = current_meta.get('K', 4)
        print(f"  Current version : {current_version}")
        print(f"  K               : {K}")
    except Exception as e:
        print(f"  No current model found: {e}")
        print(f"  Run 03_kmeans_clustering.py first to create initial model")
        return

    # ── Step 2: Prepare new data ───────────────────────────────────
    print(f"\n── Step 2: Prepare RFM features ──")
    data_path = new_data_path or DATA_PATH
    X, rfm, scaler, customer_ids = prepare_rfm(data_path)
    print(f"  Customers: {len(X):,}")

    # ── Step 3: Drift detection ────────────────────────────────────
    print(f"\n── Step 3: Drift detection ──")
    new_labels    = current_model.predict(X)
    new_dist      = compute_segment_distribution(new_labels)
    baseline_dist = current_meta.get('segment_dist', {})

    if baseline_dist:
        has_drift, max_drift, drift_seg = detect_drift(baseline_dist, new_dist)
        print(f"  Baseline distribution : {baseline_dist}")
        print(f"  Current distribution  : {new_dist}")
        print(f"  Max drift             : {max_drift*100:.1f}% (segment: {drift_seg})")
        if has_drift:
            print(f"  DRIFT DETECTED — retraining recommended")
        else:
            print(f"  No significant drift — retrain optional")
    else:
        print(f"  No baseline distribution available — proceeding with retrain")

    # ── Step 4: Train ──────────────────────────────────────────────
    print(f"\n── Step 4: Train ({strategy}) ──")

    if strategy == 'full':
        model, scaler, sil = strategy_full_retrain(X, K, scaler)
    elif strategy == 'warmstart':
        prior_centroids = current_model.cluster_centers_
        model, scaler, sil = strategy_warmstart(
            X, K, scaler, prior_centroids
        )
    elif strategy == 'minibatch':
        model, scaler, sil = strategy_minibatch(
            X, current_model, scaler
        )
    else:
        raise ValueError(f"Unknown strategy: {strategy}. "
                         f"Choose: full, warmstart, minibatch")

    # ── Step 5: Save new version ───────────────────────────────────
    print(f"\n── Step 5: Save new version ──")
    new_version  = increment_version(current_version)
    new_labels   = model.predict(X)
    new_seg_dist = compute_segment_distribution(new_labels)

    metadata = {
        'K'            : K,
        'n_customers'  : len(X),
        'inertia'      : round(float(model.inertia_), 4),
        'silhouette'   : round(float(sil), 4),
        'features'     : ['Recency_log','Frequency_log','Monetary_log'],
        'strategy'     : strategy,
        'trained_on'   : datetime.now(timezone.utc).strftime('%Y-%m-%d'),
        'segment_dist' : new_seg_dist,
        'notes'        : f'Incremental retrain using {strategy} strategy',
    }

    registry.save_version(new_version, model, scaler, metadata)
    print(f"  New version saved: {new_version}")

    # ── Step 6: Promotion ──────────────────────────────────────────
    print(f"\n── Step 6: Promotion workflow ──")
    if auto_promote:
        print(f"  Auto-promoting {new_version} to shadow mode")
        registry.promote_to_shadow(new_version)
        print(f"  Next steps (manual):")
        print(f"    1. Monitor shadow logs for 2-3 days")
        print(f"    2. If segment distribution is healthy:")
        print(f"       registry.promote_to_canary('{new_version}', 5)")
        print(f"    3. Ramp: 5% → 20% → 50% → 100%")
        print(f"    4. registry.promote_to_production('{new_version}')")
    else:
        print(f"  Manual promotion required:")
        print(f"    from model_registry import ModelRegistry")
        print(f"    reg = ModelRegistry()")
        print(f"    reg.promote_to_shadow('{new_version}')")
        print(f"    # monitor for 2-3 days")
        print(f"    reg.promote_to_canary('{new_version}', 5)")
        print(f"    reg.promote_to_production('{new_version}')")

    print(f"\n  Incremental training complete.")
    print(f"  New version : {new_version}")
    print(f"  Silhouette  : {sil:.4f}  (prev: "
          f"{current_meta.get('silhouette', 'N/A')})")
    return new_version


if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Incremental training for customer segmentation model'
    )
    parser.add_argument('--strategy', default='full',
                        choices=['full','warmstart','minibatch'],
                        help='Training strategy')
    parser.add_argument('--new-data', default=None,
                        help='Path to new transaction CSV')
    parser.add_argument('--auto-promote', action='store_true',
                        help='Automatically promote to shadow after training')
    args = parser.parse_args()

    run_incremental_training(
        strategy     = args.strategy,
        new_data_path= args.new_data,
        auto_promote = args.auto_promote
    )
