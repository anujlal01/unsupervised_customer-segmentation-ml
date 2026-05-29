"""
01_load_and_eda.py
==================
Stage 1 — Data Loading and Exploratory Data Analysis

Goal
----
Understand the raw transaction data deeply before any transformation.
Identify data quality issues, understand distributions, and make
informed decisions that cascade into all downstream stages.

Run this file first. It saves snapshot_date.txt to disk and prints
a full statistical report. All findings feed into 02_rfm_engineering.py.
"""

import pandas as pd
import numpy as np
import os

DATA_PATH  = '/mnt/user-data/outputs/online_retail.csv'
OUTPUT_DIR = '/mnt/user-data/outputs/'


def load_data(path: str) -> pd.DataFrame:
    """
    Load the Online Retail CSV.

    Assumptions
    -----------
    - InvoiceDate is parseable as datetime.
    - CustomerID may be missing for guest checkouts (expected ~2.5%).
    - File is comma-separated UTF-8.
    """
    return pd.read_csv(
        path,
        parse_dates=['InvoiceDate'],
        dtype={'InvoiceNo': str, 'StockCode': str,
               'Description': str, 'CustomerID': str, 'Country': str}
    )


def first_look(df: pd.DataFrame) -> None:
    """Print shape, dtypes, unique counts and null summary."""
    print("=" * 65)
    print("  ONLINE RETAIL — DATA LOADING AND EDA")
    print("=" * 65)
    print(f"\n── Shape ──")
    print(f"  Rows    : {len(df):>10,}")
    print(f"  Columns : {df.shape[1]:>10}")
    print(f"\n── Column summary ──\n")
    print(f"  {'Column':<16} {'Type':<12} {'Unique':>8} {'Null':>8} {'Null%':>8}")
    print(f"  {'-'*54}")
    for col in df.columns:
        print(f"  {col:<16} {str(df[col].dtype):<12} "
              f"{df[col].nunique():>8,} "
              f"{df[col].isnull().sum():>8,} "
              f"{df[col].isnull().mean()*100:>7.1f}%")


def analyse_missing(df: pd.DataFrame) -> None:
    """
    CustomerID is null for ~2.5% of rows (guest checkouts).

    Assumption : Drop rows with null CustomerID.
    Reason     : RFM requires a stable customer identity across sessions.
    Tradeoff   : Lose ~2.5% of revenue signal. Acceptable for segmentation.
    """
    print(f"\n── Missing values ──\n")
    missing = df.isnull().sum()
    missing = missing[missing > 0]
    for col, n in missing.items():
        print(f"  {col:<16}: {n:>8,} ({n/len(df)*100:.1f}%)")
    null_cust = df['CustomerID'].isnull().sum()
    print(f"\n  Action  : DROP rows where CustomerID is null.")
    print(f"  Tradeoff: Lose {null_cust/len(df)*100:.1f}% of rows (guest checkouts).")


def analyse_cancellations(df: pd.DataFrame) -> None:
    """
    InvoiceNo starting with 'C' indicates a cancellation (negative Quantity).

    Assumption : Remove all cancellation rows.
    Reason     : Negative Quantity values break log-transform; inflates invoice count.
    Tradeoff   : Lose dissatisfaction signal. Could add cancel_rate feature later.
    """
    cancelled = df[df['InvoiceNo'].str.startswith('C', na=False)]
    print(f"\n── Cancellations ──\n")
    print(f"  Cancelled rows : {len(cancelled):>8,} ({len(cancelled)/len(df)*100:.1f}%)")
    print(f"  Action  : DROP cancellation rows (InvoiceNo starts with C).")
    print(f"  Tradeoff: Lose cancellation/dissatisfaction signal.")


def analyse_numeric_issues(df: pd.DataFrame) -> None:
    """
    Negative Quantity outside cancellations = data entry errors.
    UnitPrice = 0 = free samples or internal stock transfers.

    Assumption : Drop both categories.
    Reason     : Prevent log(0) and division errors in RFM computation.
    Tradeoff   : Negligible row loss (< 0.5%).
    """
    neg_qty    = df[(~df['InvoiceNo'].str.startswith('C', na=False)) &
                    (df['Quantity'] <= 0)]
    zero_price = df[df['UnitPrice'] <= 0]
    print(f"\n── Numeric issues ──\n")
    print(f"  Negative/zero Quantity (non-cancel): {len(neg_qty):,}")
    print(f"  Zero/negative UnitPrice            : {len(zero_price):,}")
    print(f"  Action  : DROP both categories.")
    print(f"  Tradeoff: < 0.5% row loss, prevents math errors downstream.")


def analyse_dates(df: pd.DataFrame) -> pd.Timestamp:
    """
    Establish the date range and compute snapshot date for Recency.

    Snapshot date = max(InvoiceDate) + 1 day.
    Assumption : Simulate 'today' as the day after the last transaction.
    Reason     : Standard RFM practice — recency is days since last purchase.
    Tradeoff   : Slightly artificial end date. In production this would
                 be the actual current date when the pipeline runs.

    Returns the snapshot date (saved to disk for use in Stage 2).
    """
    clean    = df.dropna(subset=['CustomerID'])
    clean    = clean[~clean['InvoiceNo'].str.startswith('C', na=False)]
    clean    = clean[clean['Quantity'] > 0]
    clean    = clean[clean['UnitPrice'] > 0]
    min_date = clean['InvoiceDate'].min()
    max_date = clean['InvoiceDate'].max()
    snapshot = max_date + pd.Timedelta(days=1)

    print(f"\n── Date range ──\n")
    print(f"  Earliest  : {min_date.date()}")
    print(f"  Latest    : {max_date.date()}")
    print(f"  Snapshot  : {snapshot.date()}  (max + 1 day)")
    print(f"  Span      : {(max_date - min_date).days} days")
    print(f"  Assumption: snapshot = max_date + 1 simulates 'today'.")
    print(f"  Tradeoff  : In production use actual current timestamp.")

    with open(f'{OUTPUT_DIR}snapshot_date.txt', 'w') as f:
        f.write(str(snapshot.date()))
    print(f"\n  Saved: snapshot_date.txt")
    return snapshot


def analyse_revenue(df: pd.DataFrame) -> None:
    """
    Understand per-customer revenue distribution.

    Key insight: revenue is heavily right-skewed (Pareto distribution).
    Top 20% of customers typically generate ~80% of revenue.
    Raw Monetary values cannot feed K-Means directly — scale dominates.

    Assumption : Log-transform all RFM dimensions to reduce skew.
    Reason     : K-Means uses Euclidean distance — features must be
                 on comparable scales and roughly symmetric.
    Tradeoff   : Log-transform loses raw-unit interpretability.
                 Clusters are in log-space, not dollar-space.
    """
    df = df.copy()
    df['Revenue'] = df['Quantity'] * df['UnitPrice']
    cust_rev = (df[df['CustomerID'].notna()]
                .groupby('CustomerID')['Revenue'].sum())

    print(f"\n── Per-customer revenue distribution ──\n")
    for label, val in [
        ('Min',    cust_rev.min()),    ('P25', cust_rev.quantile(0.25)),
        ('Median', cust_rev.median()), ('Mean', cust_rev.mean()),
        ('P75',    cust_rev.quantile(0.75)), ('Max', cust_rev.max()),
    ]:
        print(f"  {label:<8}: ${val:>12,.2f}")
    print(f"\n  Skewness : {cust_rev.skew():.2f}  (> 1 = significant right skew)")
    top20 = cust_rev.nlargest(int(len(cust_rev)*0.2)).sum() / cust_rev.sum()
    print(f"  Pareto   : top 20% customers = {top20*100:.1f}% of revenue")
    print(f"\n  Action   : Apply log1p() transform to Monetary (and R, F) in Stage 2.")
    print(f"  Tradeoff : Clusters in log-space, not raw dollar-space.")


def analyse_countries(df: pd.DataFrame) -> None:
    """Print top 10 countries by unique customers."""
    df = df.copy()
    df['Revenue'] = df['Quantity'] * df['UnitPrice']
    top = (df[df['CustomerID'].notna()]
           .groupby('Country')
           .agg(customers=('CustomerID','nunique'), revenue=('Revenue','sum'))
           .sort_values('revenue', ascending=False).head(10))
    print(f"\n── Top 10 countries by revenue ──\n")
    print(f"  {'Country':<22} {'Customers':>10} {'Revenue':>14}")
    print(f"  {'-'*48}")
    for ctry, row in top.iterrows():
        bar = '█' * int(row['revenue'] / top['revenue'].max() * 18)
        print(f"  {ctry:<22} {int(row['customers']):>10,}  "
              f"${row['revenue']:>12,.0f}  {bar}")


def print_summary() -> None:
    print(f"""
── EDA SUMMARY — DECISIONS AND TRADEOFFS ──

  Issue                    Decision              Tradeoff
  ──────────────────────────────────────────────────────────────────────
  Null CustomerID          DROP rows             Lose 2.5% revenue signal
  Cancelled invoices       DROP rows             Lose dissatisfaction signal
  Negative Quantity        DROP rows             < 0.5% row loss
  Zero UnitPrice           DROP rows             Removes free/internal items
  Right-skewed revenue     Log-transform (Stg2)  Lose raw-unit interpretability
  Multiple countries       Include all           Some cross-cultural noise
  ──────────────────────────────────────────────────────────────────────

  Saved: snapshot_date.txt
  Next : run 02_rfm_engineering.py
""")


if __name__ == '__main__':
    df = load_data(DATA_PATH)
    first_look(df)
    analyse_missing(df)
    analyse_cancellations(df)
    analyse_numeric_issues(df)
    analyse_dates(df)
    analyse_revenue(df)
    analyse_countries(df)
    print_summary()
