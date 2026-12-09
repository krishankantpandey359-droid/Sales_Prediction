"""Reusable, validated helpers for the advertising sales prediction notebook."""

from pathlib import Path
from urllib.request import urlopen
from io import BytesIO
import hashlib

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

REQUIRED_COLUMNS = ("TV", "radio", "newspaper", "sales")
FEATURE_COLUMNS = ("TV", "radio", "newspaper")

ADVERTISING_SOURCE_COMMIT = "54c796f4124ab4dfbf17906d6113a0428682fb7d"
ADVERTISING_SOURCE_URL = "https://raw.githubusercontent.com/selva86/datasets/54c796f4124ab4dfbf17906d6113a0428682fb7d/Advertising.csv"
ADVERTISING_SOURCE_SHA256 = "4efa749627f6e438dcd4cdde86010b7a6f450c4960991a69f4623ee21e621870"


def load_pinned_advertising_data(timeout: int = 30) -> pd.DataFrame:
    """Download the pinned Advertising.csv revision and verify its exact bytes."""
    if isinstance(timeout, bool) or not isinstance(timeout, int) or timeout <= 0:
        raise ValueError("timeout must be a positive integer")
    with urlopen(ADVERTISING_SOURCE_URL, timeout=timeout) as response:
        payload = response.read()
    actual_hash = hashlib.sha256(payload).hexdigest()
    if actual_hash != ADVERTISING_SOURCE_SHA256:
        raise ValueError(
            "Advertising dataset SHA-256 mismatch: "
            f"expected {ADVERTISING_SOURCE_SHA256}, got {actual_hash}"
        )
    return load_sales_data(BytesIO(payload))




def load_sales_data(source):
    """Load and validate the advertising dataset from a path or URL."""
    frame = pd.read_csv(source).drop(columns=["Unnamed: 0"], errors="ignore")
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    frame = frame.loc[:, REQUIRED_COLUMNS].copy()
    for column in REQUIRED_COLUMNS:
        frame[column] = pd.to_numeric(frame[column], errors="coerce")
    if frame.isna().any().any():
        counts = frame.isna().sum()
        raise ValueError(
            "Dataset contains missing or non-numeric values:\n"
            f"{counts[counts > 0]}"
        )
    if not np.isfinite(frame.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains infinite values.")
    if (frame["sales"] < 0).any():
        raise ValueError("Sales target contains negative values.")
    return frame


def clean_sales_data(frame):
    """Return a copy with exact duplicate rows removed and the removal count."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")
    cleaned = frame.loc[:, REQUIRED_COLUMNS].copy()
    duplicate_count = int(cleaned.duplicated().sum())
    return cleaned.drop_duplicates().reset_index(drop=True), duplicate_count


def split_features_target(frame, test_size=0.2, random_state=42):
    """Validate and split rows without fitting preprocessing on the holdout."""
    if not isinstance(frame, pd.DataFrame):
        raise TypeError("frame must be a pandas DataFrame")
    if frame.empty:
        raise ValueError("Dataset is empty.")
    missing = sorted(set(REQUIRED_COLUMNS).difference(frame.columns))
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    values = frame.loc[:, REQUIRED_COLUMNS].apply(pd.to_numeric, errors="coerce")
    if values.isna().any().any():
        raise ValueError("Dataset contains missing or non-numeric values.")
    if not np.isfinite(values.to_numpy(dtype=float)).all():
        raise ValueError("Dataset contains infinite values.")
    if (values["sales"] < 0).any():
        raise ValueError("Sales target contains negative values.")

    X = values.loc[:, FEATURE_COLUMNS]
    y = values["sales"]
    return train_test_split(
        X, y, test_size=test_size, random_state=random_state
    )


def mean_baseline_predictions(y_train, n_predictions):
    """Create a mean baseline using training targets only."""
    values = np.asarray(y_train, dtype=float)
    if values.size == 0 or not np.isfinite(values).all():
        raise ValueError("y_train must contain finite numeric values")
    valid_count = (
        isinstance(n_predictions, (int, np.integer))
        and not isinstance(n_predictions, (bool, np.bool_))
    )
    if not valid_count or n_predictions < 0:
        raise ValueError("n_predictions must be a non-negative integer")
    return np.full(n_predictions, values.mean(), dtype=float)


def regression_metrics(actual, predicted):
    """Return MAE, RMSE and R² for aligned finite regression values."""
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    if actual_values.ndim != 1 or predicted_values.ndim != 1:
        raise ValueError("actual and predicted must be one-dimensional")
    if actual_values.size == 0 or actual_values.shape != predicted_values.shape:
        raise ValueError("actual and predicted must be non-empty and aligned")
    if not np.isfinite(actual_values).all() or not np.isfinite(predicted_values).all():
        raise ValueError("actual and predicted must contain finite values")
    return {
        "MAE": float(mean_absolute_error(actual_values, predicted_values)),
        "RMSE": float(np.sqrt(mean_squared_error(actual_values, predicted_values))),
        "R2": float(r2_score(actual_values, predicted_values)),
    }


def save_predictions(actual, predicted, output_path):
    """Save holdout predictions and absolute errors to a CSV file."""
    metrics = regression_metrics(actual, predicted)
    del metrics
    actual_values = np.asarray(actual, dtype=float)
    predicted_values = np.asarray(predicted, dtype=float)
    output = Path(output_path)
    output.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({
        "Actual Sales": actual_values,
        "Predicted Sales": predicted_values,
        "Absolute Error": np.abs(actual_values - predicted_values),
    }).to_csv(output, index=False)
    return output
