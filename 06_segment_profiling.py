"""
06_segment_profiling.py
=======================
Stage 6 — Segment Profiling and Business Recommendations

Goal
----
Attach human-readable business names to each K-Means cluster by
examining the raw RFM centroid values. Produce actionable
recommendations for each segment.

Naming Logic
------------
Segments are named by comparing each cluster's mean RFM values
against the overall population median:

  Recency  LOW  + Frequency HIGH + Monetary HIGH  -> Champions
  Recency  LOW  + Frequency MED  + Monetary MED   -> Loyal
  Recency  MED  + Frequency LOW  + Monetary MED   -> Promising / New
  Recency  HIGH + Frequency MED  + Monetary MED   -> At-Risk
  Recency  HIGH + Frequency LOW  + Monetary LOW   -> Lost / Hibernating

Assumption : Naming is heuristic — based on relative position of
             centroids, not absolute thresholds.
Tradeoff   : Different datasets will have different threshold values.
             In production, thresholds should be calibrated against
             actual business KPIs and reviewed quarterly.

Saves
-----
  segment_profiles.csv    — per-segment RFM means + segment name
  customer_segments.csv   — every customer with segment name + RFM
"""

import pandas as pd
import numpy as np
import pickle

OUTPUT_DIR = '/mnt/user-data/outputs/'


def load_data() -> tuple:
    """Load raw RFM, scaled RFM, K-Means labels and model."""
    rfm_raw    = pd.read_csv(f'{OUTPUT_DIR}rfm_raw.csv')
    km_labels  = pd.read_csv(f'{OUTPUT_DIR}kmeans_labels.csv')
    rfm_raw['CustomerID'] = rfm_raw['CustomerID'].astype(str)
    km_labels['CustomerID'] = km_labels['CustomerID'].astype(str)
    merged = rfm_raw.merge(km_labels, on='CustomerID', how='inner')

    with open(f'{OUTPUT_DIR}kmeans_model.pkl', 'rb') as f:
        km_data = pickle.load(f)

    return merged, km_data


def compute_segment_profiles(merged: pd.DataFrame) -> pd.DataFrame:
    """
    Compute mean RFM per cluster in original (non-log) units.

    We use raw (non-log) RFM values for profiling because:
    - Business stakeholders understand dollars and days, not log-dollars
    - The exp(log_centroid) back-transformation is approximate
      due to Jensen's inequality
    - Direct mean of raw values is more interpretable

    Assumption : Mean is a reasonable summary statistic per cluster.
    Tradeoff   : Median would be more robust to within-cluster outliers
                 but less familiar to business audiences.
    """
    profiles = (merged.groupby('kmeans_label')
                .agg(
                    n_customers=('CustomerID', 'count'),
                    mean_recency=('Recency',   'mean'),
                    mean_frequency=('Frequency','mean'),
                    mean_monetary=('Monetary',  'mean'),
                    med_recency=('Recency',    'median'),
                    med_frequency=('Frequency','median'),
                    med_monetary=('Monetary',  'median'),
                )
                .reset_index())
    return profiles


def name_segment(row: pd.Series, overall_med: dict) -> str:
    """
    Assign a business name to a cluster based on its RFM vs overall median.

    Naming matrix
    -------------
    Recency direction  : low = purchased recently = GOOD
    Frequency direction: high = purchases often   = GOOD
    Monetary direction : high = spends more        = GOOD

    Labels relative to overall median:
      R < med_R → 'recent'       R > med_R → 'dormant'
      F > med_F → 'frequent'     F < med_F → 'infrequent'
      M > med_M → 'high value'   M < med_M → 'low value'
    """
    r_good = row['mean_recency']   < overall_med['Recency']
    f_good = row['mean_frequency'] > overall_med['Frequency']
    m_good = row['mean_monetary']  > overall_med['Monetary']

    if r_good and f_good and m_good:
        return 'Champions'
    elif r_good and f_good and not m_good:
        return 'Loyal'
    elif r_good and not f_good and m_good:
        return 'Big Spenders'
    elif r_good and not f_good and not m_good:
        return 'New / Promising'
    elif not r_good and f_good and m_good:
        return 'At-Risk Loyals'
    elif not r_good and f_good and not m_good:
        return 'At-Risk'
    elif not r_good and not f_good and m_good:
        return 'Cannot Lose Them'
    else:
        return 'Lost / Hibernating'


def print_profiles(profiles: pd.DataFrame) -> None:
    """Print formatted segment profiles."""
    print(f"\n  {'Segment':<22} {'N':>6} {'Recency':>10} "
          f"{'Frequency':>10} {'Monetary':>12}")
    print(f"  {'':22} {'':6} {'(days)':>10} "
          f"{'(orders)':>10} {'($)':>12}")
    print(f"  {'-'*64}")
    for _, row in profiles.iterrows():
        print(f"  {row['segment_name']:<22} {int(row['n_customers']):>6,} "
              f"{row['mean_recency']:>10.1f} "
              f"{row['mean_frequency']:>10.1f} "
              f"{row['mean_monetary']:>12.2f}")


def business_recommendations(profiles: pd.DataFrame) -> None:
    """Print one actionable strategy per segment."""
    strategies = {
        'Champions'       : 'Reward with loyalty programme. Ask for reviews. Early access to new products.',
        'Loyal'           : 'Upsell higher-value products. Offer membership tier upgrade.',
        'Big Spenders'    : 'Personalised product recommendations. Premium service outreach.',
        'New / Promising' : 'Onboarding email series. First repeat-purchase discount.',
        'At-Risk Loyals'  : 'Win-back campaign. Personalised "we miss you" offer.',
        'At-Risk'         : 'Discount voucher. Survey to understand dissatisfaction.',
        'Cannot Lose Them': 'High-priority personal outreach. Premium retention offer.',
        'Lost / Hibernating':'Low-cost reactivation email. Large discount one-time offer.',
    }
    print(f"\n  Business recommendations per segment:\n")
    for _, row in profiles.iterrows():
        seg = row['segment_name']
        rec = strategies.get(seg, 'Standard engagement')
        print(f"  {seg}")
        print(f"    -> {rec}\n")


if __name__ == '__main__':
    print("=" * 65)
    print("  STAGE 6 — SEGMENT PROFILING")
    print("=" * 65)

    merged, km_data = load_data()
    K = km_data['K']

    print(f"\n  Customers : {len(merged):,}")
    print(f"  K         : {K}")

    # Compute profiles
    print(f"\n── Step 1: Compute per-cluster RFM means ──")
    profiles = compute_segment_profiles(merged)

    # Name segments
    print(f"\n── Step 2: Name segments ──")
    overall_med = {
        'Recency'  : merged['Recency'].median(),
        'Frequency': merged['Frequency'].median(),
        'Monetary' : merged['Monetary'].median(),
    }
    print(f"  Overall medians: R={overall_med['Recency']:.1f}d  "
          f"F={overall_med['Frequency']:.1f}  M=${overall_med['Monetary']:.2f}")

    profiles['segment_name'] = profiles.apply(
        lambda row: name_segment(row, overall_med), axis=1
    )

    # Print profiles
    print_profiles(profiles)

    # Revenue share per segment
    print(f"\n── Step 3: Revenue contribution per segment ──")
    merged2 = merged.merge(
        profiles[['kmeans_label','segment_name']], on='kmeans_label'
    )
    rev_share = (merged2.groupby('segment_name')['Monetary']
                 .sum()
                 .sort_values(ascending=False))
    total_rev = rev_share.sum()
    print(f"\n  {'Segment':<22} {'Revenue':>14} {'Share':>8}  Bar")
    print(f"  {'-'*55}")
    for seg, rev in rev_share.items():
        bar = '█' * int(rev/total_rev*30)
        print(f"  {seg:<22} ${rev:>13,.2f} {rev/total_rev*100:>7.1f}%  {bar}")

    # Business recommendations
    print(f"\n── Step 4: Business recommendations ──")
    business_recommendations(profiles)

    # Save
    profiles.to_csv(f'{OUTPUT_DIR}segment_profiles.csv', index=False)
    customer_segs = merged2[['CustomerID','Recency','Frequency',
                              'Monetary','kmeans_label','segment_name']]
    customer_segs.to_csv(f'{OUTPUT_DIR}customer_segments.csv', index=False)

    print(f"  Saved: segment_profiles.csv")
    print(f"  Saved: customer_segments.csv  ({len(customer_segs):,} customers)")
    print(f"\n  Next: run 07_generate_report.py")
