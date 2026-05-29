"""
04_dbscan_clustering.py
=======================
Stage 4 — DBSCAN Clustering

Goal
----
Use DBSCAN to validate K-Means results and identify genuine outlier
customers that do not belong to any natural cluster.

Key difference from K-Means
---------------------------
DBSCAN does not require K upfront. It discovers the number of clusters
automatically based on density. Points that do not belong to any dense
region are labelled -1 (noise/outlier).

In retail context, noise points often represent:
  - One-time bulk buyers (wholesalers)
  - Gift card purchasers who never returned
  - Data errors that survived cleaning

Assumptions
-----------
1. epsilon (ε) chosen via k-distance plot (k = min_samples).
   Assumption: the elbow in sorted k-distances represents the natural
   boundary between dense cluster regions and sparse/noise regions.
   Tradeoff: ε selection is sensitive. Too small = too many noise
   points; too large = all clusters merge.

2. min_samples = n_features + 1 = 4 (rule of thumb for 3D RFM space).
   Tradeoff: lower min_samples = more core points = fewer noise points.
   Higher = stricter density definition, more outliers detected.

3. metric='euclidean' — same as K-Means for fair comparison.

Saves
-----
  dbscan_labels.csv     — CustomerID + dbscan_label (-1 = noise)
  dbscan_summary.txt    — cluster count, noise count, epsilon used
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import DBSCAN
from sklearn.neighbors import NearestNeighbors
from sklearn.metrics import silhouette_score

OUTPUT_DIR  = '/mnt/user-data/outputs/'
MIN_SAMPLES = 4    # rule of thumb: n_features + 1 = 3 + 1


def load_scaled_rfm() -> tuple:
    """Load scaled RFM features and CustomerIDs."""
    df = pd.read_csv(f'{OUTPUT_DIR}rfm_scaled.csv')
    feature_cols = ['Recency_log', 'Frequency_log', 'Monetary_log']
    return df[feature_cols].values, df['CustomerID'].values


def find_epsilon(X: np.ndarray, min_samples: int) -> float:
    """
    Estimate ε using the k-distance plot.

    Algorithm
    ---------
    1. For each point find its k-th nearest neighbour distance
       (k = min_samples).
    2. Sort these distances in descending order.
    3. The elbow (point of maximum curvature) is the optimal ε.

    Assumption : The elbow represents the natural density boundary.
    Tradeoff   : Automated elbow detection can be noisy. We detect the
                 point of maximum second-derivative change, but visual
                 inspection is recommended in production.

    Returns the estimated epsilon value.
    """
    nbrs = NearestNeighbors(n_neighbors=min_samples, n_jobs=-1)
    nbrs.fit(X)
    distances, _ = nbrs.kneighbors(X)
    k_distances  = np.sort(distances[:, min_samples - 1])[::-1]

    # Find elbow: max second derivative
    second_deriv = np.diff(np.diff(k_distances))
    elbow_idx    = np.argmax(second_deriv) + 2
    epsilon      = float(k_distances[elbow_idx])

    # Print a sample of the k-distance curve
    print(f"\n  k-distance plot (k={min_samples}, showing every 5th point):\n")
    print(f"  {'Rank':>6} {'k-distance':>12}  Bar")
    print(f"  {'-'*40}")
    step = max(1, len(k_distances) // 20)
    for i in range(0, min(100, len(k_distances)), step):
        bar = '█' * int(k_distances[i] * 10)
        print(f"  {i:>6} {k_distances[i]:>12.4f}  {bar}")

    print(f"\n  Estimated ε = {epsilon:.4f}  (elbow at rank {elbow_idx})")
    print(f"  Assumption : Elbow = natural boundary between dense and sparse regions.")
    print(f"  Tradeoff   : Automated detection may miss the true visual elbow.")
    return epsilon


def run_dbscan(X: np.ndarray, epsilon: float, min_samples: int) -> np.ndarray:
    """
    Run DBSCAN with the estimated ε and min_samples.

    Returns array of cluster labels (-1 = noise).
    """
    db = DBSCAN(
        eps=epsilon,
        min_samples=min_samples,
        metric='euclidean',
        n_jobs=-1
    )
    labels = db.fit_predict(X)
    return labels


def analyse_dbscan_results(X: np.ndarray, labels: np.ndarray,
                           epsilon: float) -> dict:
    """
    Summarise DBSCAN output.

    Compare result with K-Means: do they find similar structure?

    Interpretation
    --------------
    - If DBSCAN finds similar number of clusters to K-Means K:
      both algorithms agree → high confidence in segmentation.
    - If DBSCAN finds very different number:
      data may have irregular density → K-Means assumptions violated.
    - Noise points (-1) = customers who do not fit any segment.
      These deserve individual attention (VIP or churn risk).
    """
    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
    n_noise    = (labels == -1).sum()
    n_total    = len(labels)

    print(f"\n  DBSCAN results:")
    print(f"    ε (epsilon)       : {epsilon:.4f}")
    print(f"    min_samples       : {MIN_SAMPLES}")
    print(f"    Clusters found    : {n_clusters}")
    print(f"    Noise points      : {n_noise:,} ({n_noise/n_total*100:.1f}%)")

    print(f"\n  Cluster breakdown:")
    print(f"  {'Label':<10} {'Count':>8} {'Pct':>8}  Type")
    print(f"  {'-'*40}")
    for lbl in sorted(set(labels)):
        n   = (labels == lbl).sum()
        pct = n / n_total * 100
        typ = 'NOISE (outliers)' if lbl == -1 else f'Cluster {lbl}'
        print(f"  {lbl:<10} {n:>8,} {pct:>7.1f}%  {typ}")

    # Silhouette (excluding noise)
    mask = labels != -1
    if mask.sum() > 1 and len(set(labels[mask])) > 1:
        sil = silhouette_score(X[mask], labels[mask],
                               sample_size=min(5000, mask.sum()),
                               random_state=42)
        print(f"\n  Silhouette score (excl. noise): {sil:.4f}")
    else:
        sil = None
        print(f"\n  Silhouette score: N/A (too few clusters or all noise)")

    # Core/border/noise breakdown
    print(f"\n  Noise customer interpretation:")
    print(f"    These {n_noise:,} customers do not fit any dense segment.")
    print(f"    Likely: one-time bulk buyers, gift purchasers, data anomalies.")
    print(f"    Recommendation: treat as a separate 'VIP / Outlier' tier.")

    return {'n_clusters': n_clusters, 'n_noise': n_noise,
            'epsilon': epsilon, 'silhouette': sil}


if __name__ == '__main__':
    print("=" * 65)
    print("  STAGE 4 — DBSCAN CLUSTERING")
    print("=" * 65)

    X, customer_ids = load_scaled_rfm()
    print(f"\n  Customers : {len(X):,}")
    print(f"  min_samples = {MIN_SAMPLES}  (rule of thumb: n_features + 1)")

    # Step 1 — Find epsilon
    print(f"\n── Step 1: Estimate ε via k-distance plot ──")
    epsilon = find_epsilon(X, MIN_SAMPLES)

    # Step 2 — Run DBSCAN
    print(f"\n── Step 2: Run DBSCAN (ε={epsilon:.4f}, min_samples={MIN_SAMPLES}) ──")
    labels = run_dbscan(X, epsilon, MIN_SAMPLES)

    # Step 3 — Analyse
    print(f"\n── Step 3: Analyse results ──")
    summary = analyse_dbscan_results(X, labels, epsilon)

    # Load K-Means K for comparison
    with open(f'{OUTPUT_DIR}best_k.txt') as f:
        kmeans_k = int(f.read().strip())
    print(f"\n── Comparison with K-Means ──")
    print(f"  K-Means clusters  : {kmeans_k}")
    print(f"  DBSCAN clusters   : {summary['n_clusters']}")
    if abs(summary['n_clusters'] - kmeans_k) <= 1:
        print(f"  Agreement         : GOOD — both algorithms find similar structure")
    else:
        print(f"  Agreement         : DIFFER — investigate cluster shapes")

    # Save
    labels_df = pd.DataFrame({
        'CustomerID'   : customer_ids,
        'dbscan_label' : labels,
        'is_noise'     : (labels == -1).astype(int)
    })
    labels_df.to_csv(f'{OUTPUT_DIR}dbscan_labels.csv', index=False)

    with open(f'{OUTPUT_DIR}dbscan_summary.txt', 'w') as f:
        f.write(f"n_clusters={summary['n_clusters']}\n"
                f"n_noise={summary['n_noise']}\n"
                f"epsilon={summary['epsilon']:.4f}\n"
                f"silhouette={summary['silhouette']}\n")

    print(f"\n  Saved: dbscan_labels.csv")
    print(f"  Saved: dbscan_summary.txt")
    print(f"\n  Next: run 05_hierarchical_clustering.py")
