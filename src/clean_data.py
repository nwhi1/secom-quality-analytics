from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.preprocessing import StandardScaler

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = PROJECT_ROOT / "data" / "uci-secom.csv"
OUT_PATH = PROJECT_ROOT / "data" / "processed" / "secom_clean.csv"

MISSING_THRESHOLD_PCT = 50  # drop columns with more than this % missing
EXPECTED_MONTHS = [7,8,9,10]

def load_data(path):
    df = pd.read_csv(path)
    return df
def fix_dates(df):
    df = df.copy()
    t = pd.to_datetime(df['Time'])
    swapped = pd.to_datetime(
        pd.DataFrame({
            'year' : t.dt.year,
            'month': t.dt.day,
            'day'  : t.dt.month,
            'hour' : t.dt.hour,
            'minute' : t.dt.minute,
            'second' : t.dt.second
        }),
        errors="coerce"
    )
    
    need_swap = t.dt.day <= 12
    df['Time'] = np.where(need_swap, swapped, t)
    return df
    
def check_dates(df):
    assert df['Time'].is_monotonic_increasing, "Time is not in chronological order"
    months = sorted(df['Time'].dt.month.unique())
    assert months == EXPECTED_MONTHS, f"Unexpected month: {months}"
    
def drop_constant_columns(df):
    constant_col = df.columns[df.nunique(dropna=True) <= 1]
    return df.drop(columns=constant_col)
    
def drop_mostly_empty_columns(df, threshold):
    mostly_empty_col = df.isna().mean() * 100
    is_more_50_per = mostly_empty_col[mostly_empty_col > threshold].index
    return df.drop(columns=is_more_50_per)
    
    
def fill_missing(df):
    """Fill blanks in the sensor columns with KNN imputation.

    Sensors are scaled first, because KNN works on distances and the sensors
    have very different scales. After filling, values are scaled back.

    NOTE: the imputer is fit on the whole dataset, so information from later
    runs can leak into earlier ones. In the modeling stage, fit the imputer
    on the training period only (inside a scikit-learn Pipeline).
    """
    
    df = df.copy()
    sensor_cols = df.columns.difference(['Time', 'Pass/Fail'])
    
    scaler = StandardScaler()
    scaled = scaler.fit_transform(df[sensor_cols])
    
    imputer = KNNImputer(n_neighbors=5)
    filled_scaled = imputer.fit_transform(scaled)
    
    df[sensor_cols] = scaler.inverse_transform(filled_scaled)
    return df
    
def main():
    df = load_data(RAW_PATH)
    print(f"Loaded: {df.shape}")
    
    df = fix_dates(df)
    check_dates(df)
    print(f"Dates fixed: {df['Time'].min()} to {df['Time'].max()}")
    
    before = df.shape[1]
    df = drop_constant_columns(df)
    print(f"Dropped constant columns: {before - df.shape[1]}  -> {df.shape}")

    before = df.shape[1]
    df = drop_mostly_empty_columns(df, MISSING_THRESHOLD_PCT)
    print(f"Dropped mostly empty: {before - df.shape[1]}  -> {df.shape}")
    
    df = fill_missing(df)
    print(f"Blanks left after fill: {int(df.isna().sum().sum())}")
    
    OUT_PATH.parent.mkdir(parents=True , exist_ok=True)
    df.to_csv(OUT_PATH, index=False)
    print(f"Saved to {OUT_PATH.relative_to(PROJECT_ROOT)}  {df.shape}")

if __name__ == "__main__":
    main()