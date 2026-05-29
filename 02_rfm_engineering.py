"""
02_rfm_engineering.py
=====================
Stage 2 — RFM Feature Engineering

Goal
----
Transform raw transaction records into one row per customer with
three behavioural metrics: Recency, Frequency, Monetary.
Then clean, log-transform, and StandardScale them so they are
suitable for distance-based clustering algorithms.

RFM Definitions
---------------
Recency  (R) : days since the customer's last purchase.
               Lower is better — recent buyers are more engaged.
Frequency(F) : number of distinct invoices (purchases) in the period.
               Higher is better — frequent buyers are more loyal.
Monetary (M) : total spend (Quantity x UnitPrice) across all purchases.
               Higher is better — high spenders are more valuable.

Formula
-------
R = snapshot_date - max(InvoiceDate) per customer
F = count(distinct InvoiceNo) per customer
M = sum(Quantity * UnitPrice) per customer

Saves
-----
  rfm_raw.csv     — raw R/F/M values per customer
  rfm_scaled.csv  — log-transformed and StandardScaled
  rfm_scaler.pkl  — fitted StandardScaler for inference reuse
"""

import pandas as pd
import numpy as np
import pickle
from sklearn.preprocessing import StandardScaler

DATA_PATH  = '/mnt/user-data/outputs/online_retail.csv'
OUTPUT_DIR = '/mnt/user-data/outputs/'


def load_and_clean(path: str) -> pd.DataFrame:
    """
    Load raw transactions and apply all cleaning decisions from Stage 1.

    Cleaning steps (all justified in 01_load_and_eda.py):
      1. Drop rows with null CustomerID  (guest checkouts)
      2. Drop cancellation rows          (InvoiceNo starts with 'C')
      3. Drop rows with Quantity <= 0    (data entry errors)
      4. Drop rows with UnitPrice <= 0   (free samples / internal)

    Returns clean transaction DataFrame.
    """
    df = pd.read_csv(path, parse_dates=['InvoiceDate'],
                     dtype={'InvoiceNo': str, 'StockCode': str,
                            'CustomerID': str, 'Country': str})

    before = len(df)
    df = df[df['CustomerID'].notna()]
    df = df[~df['InvoiceNo'].str.startswith('C', na=False)]
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    after = len(df)

    print(f"  Rows before cleaning : {before:>10,}")
    print(f"  Rows after  cleaning : {after:>10,}")
    print(f"  Rows removed         : {before-after:>10,} ({(before-after)/before*100:.1f}%)")
    return df


def compute_rfm(df: pd.DataFrame, snapshot_date: pd.Timestamp) -> pd.DataFrame:
    """
    Compute RFM values per customer.

    Formulas
    --------
    R = (snapshot_date - last_purchase_date).days
    F = count of distinct InvoiceNo
    M = sum of (Quantity * UnitPrice)

    Assumption : One row per CustomerID in output.
    Assumption : All transactions in the dataset are within the analysis window.
                 If using a rolling window (e.g. last 12 months) you would
                 filter here. We use the full dataset.
    Tradeoff   : Using full history vs rolling window:
                 full history captures long-term loyalty but may dilute
                 recent behaviour changes.
    """
    df = df.copy()
    df['Revenue'] = df['Quantity'] * df['UnitPrice']

    rfm = df.groupby('CustomerID').agg(
        last_purchase=('InvoiceDate', 'max'),
        Frequency    =('InvoiceNo',   'nunique'),
        Monetary     =('Revenue',     'sum'),
    ).reset_index()

    # Recency = days since last purchase
    rfm['Recency'] = (snapshot_date - rfm['last_purchase']).dt.days

    rfm = rfm[['CustomerID', 'Recency', 'Frequency', 'Monetary']]
    return rfm


def remove_rfm_outliers(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Remove extreme outliers using IQR method per RFM dimension.

    Assumption : Points beyond Q1 - 3*IQR or Q3 + 3*IQR are outliers.
    Reason     : Extreme outliers (e.g. wholesale buyers spending 100x
                 average) pull cluster centroids and distort K-Means.
                 DBSCAN will detect them as noise anyway, but removing
                 them produces cleaner K-Means clusters.
    Tradeoff   : We lose the top/bottom ~1% of customers. These outlier
                 customers may warrant their own VIP or problem segment
                 that is better handled by a rule-based system than
                 unsupervised clustering.
    Note       : We use 3*IQR (not 1.5*IQR) to be conservative —
                 retail data is naturally skewed and we want to remove
                 only the most extreme cases.
    """
    before = len(rfm)
    for col in ['Recency', 'Frequency', 'Monetary']:
        Q1  = rfm[col].quantile(0.25)
        Q3  = rfm[col].quantile(0.75)
        IQR = Q3 - Q1
        rfm = rfm[(rfm[col] >= Q1 - 3*IQR) & (rfm[col] <= Q3 + 3*IQR)]
    after = len(rfm)
    print(f"\n  Outlier removal (3x IQR):")
    print(f"    Before : {before:,}  After : {after:,}  "
          f"Removed : {before-after:,} ({(before-after)/before*100:.1f}%)")
    print(f"    Assumption: 3x IQR threshold (conservative — only extreme outliers)")
    print(f"    Tradeoff  : Lose VIP and problem customers from clustering")
    return rfm.reset_index(drop=True)


def log_transform(rfm: pd.DataFrame) -> pd.DataFrame:
    """
    Apply log1p() transform to all three RFM dimensions.

    Formula : x_log = log(x + 1)
    Why +1  : Handles zero values (log(0) is undefined).
              Some customers may have Frequency=1 which is fine,
              but if Recency or Monetary were ever 0 this protects us.

    Assumption : log1p is the appropriate transform for right-skewed
                 positive data. This is the industry standard for RFM.
    Tradeoff   : Reduces interpretability. A Monetary value of $1000
                 becomes log(1001) = 6.91. Cluster centroids must be
                 exponentiated (exp(x)-1) to recover original units
                 for business reporting.

    Alternative: Box-Cox transform is more flexible but requires all
                 positive values and a lambda parameter. log1p is
                 simpler and robust enough for this use case.
    """
    rfm_log = rfm.copy()
    for col in ['Recency', 'Frequency', 'Monetary']:
        rfm_log[f'{col}_log'] = np.log1p(rfm_log[col])
    return rfm_log


def scale_rfm(rfm_log: pd.DataFrame) -> tuple:
    """
    Apply StandardScaler to the three log-transformed dimensions.

    Formula : x_scaled = (x - mean) / std
    Result  : Each dimension has mean=0 and std=1.

    Assumption : StandardScaler is appropriate here because we already
                 reduced skew with log-transform. MinMaxScaler would
                 compress all values into [0,1] which is fine for
                 K-Means but more sensitive to remaining outliers.
    Tradeoff   : StandardScaler vs MinMaxScaler:
                 StandardScaler handles residual outliers better.
                 MinMaxScaler gives all features exactly the same range.
                 We choose StandardScaler as the safer default.

    CRITICAL : Scaler is fit on the full RFM dataset here because this
               is unsupervised learning (no train/test split).
               For production inference, this scaler must be saved and
               reused — never refit — on new customer data.

    Returns (scaled_array, fitted_scaler, feature_names).
    """
    feature_cols = ['Recency_log', 'Frequency_log', 'Monetary_log']
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(rfm_log[feature_cols])
    return X_scaled, scaler, feature_cols


def print_rfm_stats(rfm: pd.DataFrame) -> None:
    """Print descriptive statistics of raw RFM values."""
    print(f"\n── Raw RFM statistics ──\n")
    print(f"  {'Metric':<12} {'Min':>10} {'Median':>10} "
          f"{'Mean':>10} {'Max':>10} {'Skew':>8}")
    print(f"  {'-'*60}")
    for col in ['Recency', 'Frequency', 'Monetary']:
        s = rfm[col]
        print(f"  {col:<12} {s.min():>10.1f} {s.median():>10.1f} "
              f"{s.mean():>10.1f} {s.max():>10.1f} {s.skew():>8.2f}")

    print(f"\n  Total customers in RFM table : {len(rfm):,}")


if __name__ == '__main__':
    print("=" * 65)
    print("  STAGE 2 — RFM FEATURE ENGINEERING")
    print("=" * 65)

    # Load snapshot date from Stage 1
    with open(f'{OUTPUT_DIR}snapshot_date.txt') as f:
        snapshot_date = pd.Timestamp(f.read().strip())
    print(f"\n  Snapshot date : {snapshot_date.date()}")

    # Step 1 — Clean
    print(f"\n── Step 1: Clean transactions ──")
    df = load_and_clean(DATA_PATH)

    # Step 2 — Compute RFM
    print(f"\n── Step 2: Compute RFM ──")
    rfm = compute_rfm(df, snapshot_date)
    print(f"  Customers in RFM table : {len(rfm):,}")
    print_rfm_stats(rfm)

    # Step 3 — Remove outliers
    print(f"\n── Step 3: Remove extreme outliers ──")
    rfm = remove_rfm_outliers(rfm)

    # Step 4 — Log transform
    print(f"\n── Step 4: Log-transform (log1p) ──")
    rfm_log = log_transform(rfm)
    print(f"  Applied log1p() to Recency, Frequency, Monetary")
    print(f"  Assumption : log1p is standard for right-skewed RFM data")
    print(f"  Tradeoff   : Centroids in log-space; exp() needed for reporting")

    # Step 5 — Scale
    print(f"\n── Step 5: StandardScaler ──")
    X_scaled, scaler, feature_cols = scale_rfm(rfm_log)
    print(f"  Features scaled : {feature_cols}")
    print(f"  Scaled shape    : {X_scaled.shape}")

    # Verify scaling
    means = X_scaled.mean(axis=0)
    stds  = X_scaled.std(axis=0)
    print(f"\n  Post-scale verification:")
    for i, f in enumerate(feature_cols):
        print(f"    {f:<20}: mean={means[i]:>7.4f}  std={stds[i]:>7.4f}")

    # Step 6 — Save
    print(f"\n── Step 6: Save outputs ──")

    rfm.to_csv(f'{OUTPUT_DIR}rfm_raw.csv', index=False)
    print(f"  Saved: rfm_raw.csv         ({len(rfm):,} customers x 4 cols)")

    rfm_scaled_df = pd.DataFrame(X_scaled, columns=feature_cols)
    rfm_scaled_df.insert(0, 'CustomerID', rfm['CustomerID'].values)
    rfm_scaled_df.to_csv(f'{OUTPUT_DIR}rfm_scaled.csv', index=False)
    print(f"  Saved: rfm_scaled.csv      ({len(rfm_scaled_df):,} customers x 4 cols)")

    with open(f'{OUTPUT_DIR}rfm_scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    print(f"  Saved: rfm_scaler.pkl      (StandardScaler — reuse at inference)")

    print(f"\n  Next: run 03_kmeans_clustering.py")
