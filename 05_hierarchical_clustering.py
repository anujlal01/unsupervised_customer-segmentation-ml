"""
05_hierarchical_clustering.py
==============================
Stage 5 — Hierarchical Clustering

Goal
----
Build a dendrogram that shows HOW segments relate to each other at
multiple levels of granularity. This provides richer insight than
K-Means (which only gives flat groups) by showing the merger history.

Key advantage over K-Means
--------------------------
We never need to specify K upfront. The dendrogram shows natural cut
points. We then cut at the level that matches the K-Means K (for
comparison) and also show what fewer or more segments look like.

Assumption: We sample 500 customers for hierarchical clustering.
Reason: Full hierarchical clustering is O(n^2) in memory. For 4000
customers this is manageable, but for production datasets with 100k+
customers, hierarchical clustering is not scalable. We use a sample
here for illustration; in production use mini-batch K-Means or BIRCH
for large-scale hierarchical-style clustering.

Tradeoff: Sampling introduces variance — different samples may produce
slightly different dendrograms. We fix the random seed for reproducibility.

Saves
-----
  hierarchical_labels.csv   — CustomerID + hierarchical cluster label
  dendrogram_data.csv       — linkage matrix for PDF visualisation
"""

import pandas as pd
import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster, dendrogram
from scipy.spatial.distance import pdist
from sklearn.metrics import silhouette_score

OUTPUT_DIR   = '/mnt/user-data/outputs/'
SAMPLE_SIZE  = 500      # sample for hierarchical (O(n^2) complexity)
RANDOM_STATE = 42
LINKAGE_METHOD = 'ward'


def load_scaled_rfm() -> tuple:
    """Load scaled RFM features and CustomerIDs."""
    df = pd.read_csv(f'{OUTPUT_DIR}rfm_scaled.csv')
    feature_cols = ['Recency_log', 'Frequency_log', 'Monetary_log']
    return df[feature_cols].values, df['CustomerID'].values


def build_linkage_matrix(X_sample: np.ndarray) -> np.ndarray:
    """
    Compute the hierarchical linkage matrix.

    Linkage method: Ward
    --------------------
    Ward minimises the increase in total within-cluster variance when
    merging two clusters. It tends to produce compact, similarly-sized
    clusters and is the most commonly used method in practice.

    Formula (Ward distance between clusters A and B):
    d(A,B) = sqrt(2*n_A*n_B/(n_A+n_B)) * ||mean_A - mean_B||

    Assumption : Ward linkage is appropriate for RFM data because:
      - Clusters are expected to be roughly spherical (K-Means confirmed)
      - We want similarly-sized segments for marketing strategy
    Tradeoff   : Ward assumes spherical clusters. Single/Complete linkage
                 would be better for irregular cluster shapes but produces
                 less balanced segment sizes.

    Alternative linkage methods and when to use them:
      Single   : finds elongated chain-like clusters (not useful here)
      Complete : finds tight compact clusters (good alternative to Ward)
      Average  : compromise between single and complete
      Ward     : minimises variance — best for marketing segmentation
    """
    Z = linkage(X_sample, method=LINKAGE_METHOD, metric='euclidean')
    return Z


def describe_dendrogram(Z: np.ndarray) -> None:
    """Print the top merge distances from the linkage matrix."""
    print(f"\n  Top 10 merge distances (Ward linkage):")
    print(f"  {'Merge #':<10} {'Distance':>12}  Interpretation")
    print(f"  {'-'*55}")

    n_merges = len(Z)
    for i in range(n_merges - 10, n_merges):
        dist = Z[i, 2]
        n    = int(Z[i, 3])
        bar  = '█' * int(dist * 2)
        print(f"  {i:<10} {dist:>12.4f}  merges {n} points  {bar}")

    print(f"\n  Long gaps between merge distances = natural cluster boundaries.")
    print(f"  Cut the tree at the longest gap for the optimal K.")


def cut_at_k(Z: np.ndarray, K: int, n_sample: int) -> np.ndarray:
    """
    Cut the dendrogram to produce K clusters.

    The cut produces flat cluster labels just like K-Means.
    Comparing these to K-Means labels validates consistency.

    Assumption : We cut at the same K as K-Means for comparison.
    Tradeoff   : Could cut at a different K if the dendrogram suggests
                 a more natural boundary. Business context should guide.
    """
    labels = fcluster(Z, K, criterion='maxclust')
    return labels - 1   # make zero-indexed to match K-Means


def compare_with_kmeans(hier_labels: np.ndarray, sample_ids: np.ndarray,
                        K: int) -> None:
    """
    Load K-Means labels for the sample customers and compare.

    Agreement metric: Adjusted Rand Index would be ideal but we check
    cluster size distribution as a proxy here.
    """
    km_df = pd.read_csv(f'{OUTPUT_DIR}kmeans_labels.csv')
    km_df['CustomerID'] = km_df['CustomerID'].astype(str)

    sample_df = pd.DataFrame({'CustomerID': sample_ids.astype(str),
                               'hier_label': hier_labels})
    merged = sample_df.merge(km_df, on='CustomerID', how='left')

    print(f"\n  K-Means vs Hierarchical cluster size comparison:")
    print(f"  {'Cluster':<10} {'K-Means':>10} {'Hierarchical':>14}")
    print(f"  {'-'*36}")
    for k in range(K):
        km_n   = (merged['kmeans_label']   == k).sum()
        hier_n = (merged['hier_label']      == k).sum()
        print(f"  {k:<10} {km_n:>10,} {hier_n:>14,}")


if __name__ == '__main__':
    print("=" * 65)
    print("  STAGE 5 — HIERARCHICAL CLUSTERING")
    print("=" * 65)

    X_full, customer_ids_full = load_scaled_rfm()

    # Load best K from Stage 3
    with open(f'{OUTPUT_DIR}best_k.txt') as f:
        best_k = int(f.read().strip())

    # Sample for hierarchical (O(n^2) memory)
    print(f"\n  Full dataset : {len(X_full):,} customers")
    print(f"  Sample size  : {SAMPLE_SIZE}")
    print(f"  Assumption   : Sample representative of full dataset")
    print(f"  Tradeoff     : Hierarchical on full data is O(n^2) in memory")
    print(f"                 Not scalable to 100k+ customers")

    np.random.seed(RANDOM_STATE)
    sample_idx  = np.random.choice(len(X_full), SAMPLE_SIZE, replace=False)
    X_sample    = X_full[sample_idx]
    sample_ids  = customer_ids_full[sample_idx]

    # Build linkage matrix
    print(f"\n── Step 1: Build Ward linkage matrix ──")
    print(f"  Method: {LINKAGE_METHOD}  (minimises within-cluster variance increase)")
    Z = build_linkage_matrix(X_sample)
    print(f"  Linkage matrix shape: {Z.shape}")

    # Describe dendrogram
    print(f"\n── Step 2: Dendrogram analysis ──")
    describe_dendrogram(Z)

    # Cut at different K values
    print(f"\n── Step 3: Cut at K=2, K={best_k}, K={best_k+2} ──\n")
    for k_cut in [2, best_k, best_k + 2]:
        labels_cut = cut_at_k(Z, k_cut, SAMPLE_SIZE)
        if len(set(labels_cut)) > 1:
            sil = silhouette_score(X_sample, labels_cut, random_state=42)
        else:
            sil = 0.0
        sizes = [f'C{i}:{(labels_cut==i).sum()}' for i in range(k_cut)]
        print(f"  K={k_cut}: silhouette={sil:.4f}  sizes=[{', '.join(sizes)}]")

    # Final cut at best_k
    print(f"\n── Step 4: Final cut at K={best_k} ──")
    final_labels = cut_at_k(Z, best_k, SAMPLE_SIZE)
    print(f"  Cluster sizes:")
    for k in range(best_k):
        n = (final_labels == k).sum()
        print(f"    Cluster {k}: {n}")

    # Compare with K-Means
    print(f"\n── Step 5: Compare with K-Means ──")
    compare_with_kmeans(final_labels, sample_ids, best_k)

    # Save linkage matrix for PDF
    Z_df = pd.DataFrame(Z, columns=['child1','child2','distance','count'])
    Z_df.to_csv(f'{OUTPUT_DIR}dendrogram_data.csv', index=False)

    # Save hierarchical labels for sample
    hier_df = pd.DataFrame({'CustomerID': sample_ids,
                             'hier_label': final_labels})
    hier_df.to_csv(f'{OUTPUT_DIR}hierarchical_labels.csv', index=False)

    print(f"\n  Saved: hierarchical_labels.csv  ({len(hier_df)} sampled customers)")
    print(f"  Saved: dendrogram_data.csv       (linkage matrix)")
    print(f"\n  Next: run 06_segment_profiling.py")
