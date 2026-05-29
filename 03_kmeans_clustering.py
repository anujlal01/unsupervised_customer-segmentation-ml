"""
03_kmeans_clustering.py
=======================
Stage 3 — K-Means Clustering

Goal
----
Find the optimal number of customer segments K using the Elbow Method
and Silhouette Score, then train a final K-Means model on the scaled
RFM features.

Assumptions
-----------
1. Clusters are roughly spherical and similar in size.
   Tradeoff: K-Means breaks down on elongated or irregular shapes.
   Mitigation: we verify with DBSCAN in Stage 4.

2. K-Means++ initialisation reduces sensitivity to starting positions.
   Tradeoff: more expensive than random init but far more stable.

3. n_init=20 runs the algorithm 20 times with different seeds.
   The run with lowest inertia is kept.
   Tradeoff: 20x more compute but protects against local minima.

4. We search K in range [2, 9]. Below 2 is not segmentation;
   above 9 is too granular for actionable marketing segments.
   Tradeoff: may miss a better K outside this range.

Saves
-----
  kmeans_model.pkl         — fitted KMeans model
  kmeans_labels.csv        — CustomerID + cluster label
  kmeans_evaluation.csv    — inertia + silhouette per K
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

OUTPUT_DIR = '/mnt/user-data/outputs/'
K_RANGE    = range(2, 10)      # K values to evaluate
N_INIT     = 20                # runs per K (keeps lowest inertia)
MAX_ITER   = 300               # max iterations per run
RANDOM_STATE = 42


def load_scaled_rfm() -> tuple:
    """Load scaled RFM features and CustomerIDs."""
    df = pd.read_csv(f'{OUTPUT_DIR}rfm_scaled.csv')
    customer_ids = df['CustomerID'].values
    feature_cols = ['Recency_log', 'Frequency_log', 'Monetary_log']
    X = df[feature_cols].values
    return X, customer_ids, feature_cols


def evaluate_k(X: np.ndarray) -> pd.DataFrame:
    """
    Evaluate K-Means for each K in K_RANGE.

    Metrics computed
    ----------------
    Inertia (WCSS): sum of squared distances from each point to its centroid.
      Lower = more compact clusters. Used for Elbow Method.

    Silhouette Score: mean of s(i) = (b(i)-a(i)) / max(a(i),b(i)) over all i.
      a(i) = mean distance to own cluster members.
      b(i) = mean distance to nearest other cluster members.
      Range [-1, +1]. Higher = better separation.

    Assumption : Both metrics together are more reliable than either alone.
    Tradeoff   : Silhouette score is O(n^2) — slow on very large datasets.
                 For >100k customers consider approximation methods.
    """
    results = []
    print(f"\n  {'K':<6} {'Inertia':>12} {'Silhouette':>12} {'Best?':>8}")
    print(f"  {'-'*42}")

    best_sil   = -1
    best_k_sil = 2

    for k in K_RANGE:
        km = KMeans(
            n_clusters=k,
            init='k-means++',    # smart initialisation
            n_init=N_INIT,       # 20 independent runs
            max_iter=MAX_ITER,
            random_state=RANDOM_STATE            # use all CPU cores
        )
        labels   = km.fit_predict(X)
        inertia  = km.inertia_
        sil      = silhouette_score(X, labels, sample_size=min(5000, len(X)),
                                    random_state=RANDOM_STATE)

        if sil > best_sil:
            best_sil   = sil
            best_k_sil = k
            best_marker = ' <-- best sil'
        else:
            best_marker = ''

        results.append({'K': k, 'inertia': inertia, 'silhouette': sil})
        print(f"  {k:<6} {inertia:>12,.2f} {sil:>12.4f}{best_marker}")

    results_df = pd.DataFrame(results)
    print(f"\n  Best K by silhouette : {best_k_sil} (score={best_sil:.4f})")
    return results_df


def pick_best_k(results_df: pd.DataFrame) -> int:
    """
    Choose K using combined elbow + silhouette logic.

    Strategy
    --------
    1. Find the elbow: where the percentage drop in inertia
       falls below 15% (diminishing returns).
    2. Cross-reference with highest silhouette score.
    3. If they agree, use that K.
    4. If they disagree, prefer silhouette (more interpretable metric).

    Assumption : 15% drop threshold for elbow is a practical heuristic.
    Tradeoff   : Automated elbow detection is approximate. Business
                 context (how many segments are actionable?) should
                 override the statistical choice when they differ.
    """
    inertias = results_df['inertia'].values
    drops    = [(inertias[i-1] - inertias[i]) / inertias[i-1]
                for i in range(1, len(inertias))]
    elbow_k  = results_df['K'].values[1:][np.argmax(np.diff(drops) > 0) if any(d > 0.15 for d in drops) else 0]
    sil_k    = results_df.loc[results_df['silhouette'].idxmax(), 'K']

    print(f"\n  Elbow method suggests K = {elbow_k}")
    print(f"  Silhouette  suggests K = {sil_k}")

    chosen = int(sil_k)   # prefer silhouette
    print(f"  Chosen K = {chosen} (silhouette preferred — more interpretable)")
    print(f"  Tradeoff : Automated K selection may not align with")
    print(f"             business need. Validate with segment profiling.")
    return chosen


def train_final_kmeans(X: np.ndarray, K: int) -> KMeans:
    """
    Train the final K-Means with the chosen K.

    Parameters
    ----------
    init='k-means++'  : spread starting centroids intelligently
    n_init=20         : 20 independent runs, keep best
    max_iter=300      : allow thorough convergence

    Assumption : Euclidean distance is appropriate for scaled RFM data.
    Tradeoff   : Euclidean distance treats all three dimensions equally.
                 A domain expert might weight Recency more heavily.
                 This can be achieved by multiplying the Recency column
                 by a weight before clustering.
    """
    km = KMeans(
        n_clusters=K,
        init='k-means++',
        n_init=N_INIT,
        max_iter=MAX_ITER,
        random_state=RANDOM_STATE
    )
    km.fit(X)
    print(f"\n  Final K-Means (K={K}) converged in {km.n_iter_} iterations")
    print(f"  Final inertia : {km.inertia_:,.4f}")
    return km


def print_cluster_sizes(labels: np.ndarray, K: int) -> None:
    """Print how many customers fell into each cluster."""
    print(f"\n  Cluster size distribution:")
    print(f"  {'Cluster':<10} {'Count':>8} {'Pct':>8}  Bar")
    print(f"  {'-'*40}")
    for k in range(K):
        n   = (labels == k).sum()
        pct = n / len(labels) * 100
        bar = '█' * int(pct / 2)
        print(f"  {k:<10} {n:>8,} {pct:>7.1f}%  {bar}")


if __name__ == '__main__':
    print("=" * 65)
    print("  STAGE 3 — K-MEANS CLUSTERING")
    print("=" * 65)

    # Load data
    X, customer_ids, feature_cols = load_scaled_rfm()
    print(f"\n  Customers  : {len(X):,}")
    print(f"  Features   : {feature_cols}")

    # Evaluate K
    print(f"\n── Step 1: Evaluate K = 2 to 9 ──")
    results_df = evaluate_k(X)
    results_df.to_csv(f'{OUTPUT_DIR}kmeans_evaluation.csv', index=False)
    print(f"\n  Saved: kmeans_evaluation.csv")

    # Pick best K
    print(f"\n── Step 2: Choose best K ──")
    best_k = pick_best_k(results_df)

    # Train final model
    print(f"\n── Step 3: Train final K-Means (K={best_k}) ──")
    km_final = train_final_kmeans(X, best_k)
    labels   = km_final.labels_

    # Print cluster sizes
    print_cluster_sizes(labels, best_k)

    # Save model
    with open(f'{OUTPUT_DIR}kmeans_model.pkl', 'wb') as f:
        pickle.dump({'model': km_final, 'K': best_k, 'features': feature_cols}, f)
    print(f"\n  Saved: kmeans_model.pkl")

    # Save labels
    labels_df = pd.DataFrame({'CustomerID': customer_ids, 'kmeans_label': labels})
    labels_df.to_csv(f'{OUTPUT_DIR}kmeans_labels.csv', index=False)
    print(f"  Saved: kmeans_labels.csv")

    # Save K for downstream use
    with open(f'{OUTPUT_DIR}best_k.txt', 'w') as f:
        f.write(str(best_k))

    print(f"\n  Next: run 04_dbscan_clustering.py")
