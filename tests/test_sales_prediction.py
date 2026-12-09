import io
import numpy as np
import pandas as pd
import pytest

from src.sales_prediction import (
    clean_sales_data,
    load_sales_data,
    load_pinned_advertising_data,
    mean_baseline_predictions,
    regression_metrics,
    save_predictions,
    split_features_target,
)


def sample_frame():
    return pd.DataFrame({
        "TV": [10, 20, 30, 40, 50],
        "radio": [1, 2, 3, 4, 5],
        "newspaper": [2, 3, 4, 5, 6],
        "sales": [3, 5, 7, 9, 11],
    })


def test_load_sales_data_validates_and_drops_export_index(tmp_path):
    source = tmp_path / "advertising.csv"
    frame = sample_frame()
    frame.insert(0, "Unnamed: 0", range(len(frame)))
    frame.to_csv(source, index=False)
    result = load_sales_data(source)
    assert list(result.columns) == ["TV", "radio", "newspaper", "sales"]
    assert result.shape == (5, 4)


def test_load_sales_data_rejects_missing_columns(tmp_path):
    source = tmp_path / "bad.csv"
    pd.DataFrame({"TV": [1], "sales": [2]}).to_csv(source, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        load_sales_data(source)


@pytest.mark.parametrize("bad_value", ["invalid", np.inf, np.nan])
def test_load_sales_data_rejects_invalid_numeric_values(tmp_path, bad_value):
    source = tmp_path / "bad.csv"
    frame = sample_frame()
    frame["TV"] = frame["TV"].astype(object)
    frame.loc[0, "TV"] = bad_value
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError):
        load_sales_data(source)


def test_load_sales_data_rejects_negative_sales(tmp_path):
    source = tmp_path / "bad.csv"
    frame = sample_frame()
    frame.loc[0, "sales"] = -1
    frame.to_csv(source, index=False)
    with pytest.raises(ValueError, match="negative"):
        load_sales_data(source)


def test_clean_sales_data_removes_only_exact_duplicates():
    frame = pd.concat([sample_frame(), sample_frame().iloc[[0]]], ignore_index=True)
    cleaned, count = clean_sales_data(frame)
    assert count == 1
    assert len(cleaned) == 5
    assert not cleaned.duplicated().any()


def test_split_features_target_preserves_seeded_80_20_split():
    X_train, X_test, y_train, y_test = split_features_target(sample_frame())
    assert len(X_train) == 4
    assert len(X_test) == 1
    assert set(X_train.columns) == {"TV", "radio", "newspaper"}
    assert len(y_train) == 4
    assert len(y_test) == 1


def test_mean_baseline_uses_training_mean_only():
    predictions = mean_baseline_predictions([2, 4, 6], 2)
    np.testing.assert_allclose(predictions, [4, 4])


def test_regression_metrics_calculate_mae_rmse_and_r2():
    result = regression_metrics([1, 2, 3], [1, 2, 4])
    assert result["MAE"] == pytest.approx(1 / 3)
    assert result["RMSE"] == pytest.approx(np.sqrt(1 / 3))
    assert result["R2"] == pytest.approx(0.5)


def test_regression_metrics_reject_misaligned_values():
    with pytest.raises(ValueError, match="aligned"):
        regression_metrics([1, 2], [1])


def test_save_predictions_creates_parent_and_writes_diagnostics(tmp_path):
    target = tmp_path / "nested" / "predictions.csv"
    result = save_predictions([2, 4], [3, 3], target)
    assert result == target
    frame = pd.read_csv(target)
    assert list(frame.columns) == ["Actual Sales", "Predicted Sales", "Absolute Error"]
    assert frame["Absolute Error"].tolist() == [1, 1]


def test_split_features_target_rejects_empty_or_invalid_data():
    with pytest.raises(ValueError, match="empty"):
        split_features_target(sample_frame().iloc[:0])
    invalid = sample_frame()
    invalid["TV"] = invalid["TV"].astype(object)
    invalid.loc[0, "TV"] = np.inf
    with pytest.raises(ValueError, match="infinite"):
        split_features_target(invalid)


@pytest.mark.parametrize("count", [-1, 1.5, True, "2", None])
def test_mean_baseline_rejects_invalid_prediction_count(count):
    with pytest.raises(ValueError, match="non-negative integer"):
        mean_baseline_predictions([1, 2, 3], count)


def test_load_pinned_advertising_data_verifies_sha256(monkeypatch):
    from src import sales_prediction

    frame = sample_frame()
    payload = frame.to_csv(index=False).encode("utf-8")
    expected = __import__("hashlib").sha256(payload).hexdigest()
    monkeypatch.setattr(sales_prediction, "ADVERTISING_SOURCE_SHA256", expected)
    monkeypatch.setattr(
        sales_prediction,
        "urlopen",
        lambda url, timeout: io.BytesIO(payload),
    )

    result = load_pinned_advertising_data()
    pd.testing.assert_frame_equal(result, frame)


def test_load_pinned_advertising_data_rejects_checksum_mismatch(monkeypatch):
    from src import sales_prediction

    payload = sample_frame().to_csv(index=False).encode("utf-8")
    monkeypatch.setattr(sales_prediction, "urlopen", lambda url, timeout: io.BytesIO(payload))
    monkeypatch.setattr(sales_prediction, "ADVERTISING_SOURCE_SHA256", "0" * 64)

    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        load_pinned_advertising_data()
