"""Automated data preprocessing pipeline for Telco Customer Churn dataset."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


BINARY_COLS = [
    "Partner",
    "Dependents",
    "PhoneService",
    "PaperlessBilling",
    "Churn",
]

NUMERIC_COLS = ["tenure", "MonthlyCharges", "TotalCharges"]


def load_data(input_path: str | Path) -> pd.DataFrame:
    """Load raw CSV dataset from disk."""
    path = Path(input_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan di: {path}")
    return pd.read_csv(path)


def clean_and_handle_missing(df: pd.DataFrame) -> pd.DataFrame:
    """Drop ID column, coerce TotalCharges to numeric, impute missing values, and remove duplicates."""
    cleaned = df.copy()
    if "customerID" in cleaned.columns:
        cleaned = cleaned.drop(columns=["customerID"])

    cleaned["TotalCharges"] = pd.to_numeric(cleaned["TotalCharges"], errors="coerce")
    cleaned["TotalCharges"] = cleaned["TotalCharges"].fillna(cleaned["TotalCharges"].median())
    cleaned = cleaned.drop_duplicates().reset_index(drop=True)
    return cleaned


def handle_outliers_iqr(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Clip outliers using the IQR method (1.5 * IQR) on specified numeric columns."""
    result = df.copy()
    for col in columns:
        q1 = result[col].quantile(0.25)
        q3 = result[col].quantile(0.75)
        iqr = q3 - q1
        lower = q1 - 1.5 * iqr
        upper = q3 + 1.5 * iqr
        result[col] = np.clip(result[col], lower, upper)
    return result


def engineer_and_encode_features(df: pd.DataFrame) -> pd.DataFrame:
    """Perform tenure binning and categorical feature encoding."""
    encoded = df.copy()

    # Binning tenure into lifecycle segments
    bins = [-1, 12, 24, 48, 72]
    labels = ["0-12_Bulan", "13-24_Bulan", "25-48_Bulan", "49-72_Bulan"]
    encoded["tenure_group"] = pd.cut(encoded["tenure"], bins=bins, labels=labels).astype(str)

    # Binary Yes/No and gender encoding
    for col in BINARY_COLS:
        if col in encoded.columns:
            encoded[col] = encoded[col].map({"Yes": 1, "No": 0}).astype(int)

    if "gender" in encoded.columns:
        encoded["gender"] = encoded["gender"].map({"Male": 1, "Female": 0}).astype(int)

    # One-hot encoding for remaining categorical columns
    categorical_cols = encoded.select_dtypes(include=["object", "category"]).columns.tolist()
    encoded = pd.get_dummies(encoded, columns=categorical_cols, drop_first=True, dtype=int)
    return encoded


def preprocess_data(
    df: pd.DataFrame,
    target_col: str = "Churn",
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series, pd.DataFrame]:
    """Run full preprocessing pipeline and return train/test splits plus combined dataframe."""
    cleaned = clean_and_handle_missing(df)
    cleaned = handle_outliers_iqr(cleaned, NUMERIC_COLS)
    encoded = engineer_and_encode_features(cleaned)

    X = encoded.drop(columns=[target_col])
    y = encoded[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    scaler = StandardScaler()
    X_train_scaled = X_train.copy()
    X_test_scaled = X_test.copy()
    X_train_scaled[NUMERIC_COLS] = scaler.fit_transform(X_train[NUMERIC_COLS])
    X_test_scaled[NUMERIC_COLS] = scaler.transform(X_test[NUMERIC_COLS])

    train_df = X_train_scaled.copy()
    train_df[target_col] = y_train.values

    test_df = X_test_scaled.copy()
    test_df[target_col] = y_test.values

    combined_df = pd.concat([train_df, test_df], axis=0, ignore_index=True)
    return X_train_scaled, X_test_scaled, y_train, y_test, combined_df


def save_preprocessed_data(
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    combined_df: pd.DataFrame,
    output_dir: str | Path,
) -> None:
    """Save train, test, and full preprocessed CSV files to output directory."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    train_df = X_train.copy()
    train_df["Churn"] = y_train.values
    test_df = X_test.copy()
    test_df["Churn"] = y_test.values

    train_df.to_csv(out_path / "train_data.csv", index=False)
    test_df.to_csv(out_path / "test_data.csv", index=False)
    combined_df.to_csv(out_path / "telco_churn_preprocessed.csv", index=False)


def run_pipeline(input_path: str | Path, output_dir: str | Path) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """End-to-end automated preprocessing entrypoint."""
    raw_df = load_data(input_path)
    X_train, X_test, y_train, y_test, combined_df = preprocess_data(raw_df)
    save_preprocessed_data(X_train, X_test, y_train, y_test, combined_df, output_dir)
    print(
        f"Preprocessing selesai! Train shape: {X_train.shape}, "
        f"Test shape: {X_test.shape}, Total rows: {len(combined_df)}"
    )
    return X_train, X_test, y_train, y_test


if __name__ == "__main__":
    default_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description="Automated Telco Customer Churn Preprocessing")
    parser.add_argument(
        "--input",
        type=str,
        default=str(default_root / "telco_churn_raw" / "Telco-Customer-Churn.csv"),
        help="Path to raw CSV dataset",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=str(Path(__file__).resolve().parent / "telco_churn_preprocessing"),
        help="Directory to save preprocessed CSV outputs",
    )
    args = parser.parse_args()
    run_pipeline(args.input, args.output_dir)
