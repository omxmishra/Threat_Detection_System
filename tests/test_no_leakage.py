import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import config, data


def make_labels(seed=0):
    rng = np.random.default_rng(seed)
    counts = {0: 600, 1: 200, 2: 80, 3: 25}
    y = np.concatenate([np.full(n, c) for c, n in counts.items()])
    rng.shuffle(y)
    return y


def test_splits_are_disjoint_and_cover_everything():
    y = make_labels()
    tr, va, te = data.split_indices(y)
    data.check_split(y, tr, va, te)
    assert len(set(tr) & set(va)) == 0
    assert len(set(tr) & set(te)) == 0
    assert len(set(va) & set(te)) == 0
    assert len(tr) + len(va) + len(te) == len(y)


def test_every_class_appears_in_every_split():
    y = make_labels()
    tr, va, te = data.split_indices(y)
    for part in (tr, va, te):
        assert set(np.unique(y[part])) == set(np.unique(y))


def test_split_is_reproducible():
    y = make_labels()
    a = data.split_indices(y)
    b = data.split_indices(y)
    for p, q in zip(a, b):
        assert np.array_equal(p, q)


def test_check_split_detects_overlap():
    y = make_labels()
    tr, va, te = data.split_indices(y)
    with pytest.raises(ValueError):
        data.check_split(y, tr, np.concatenate([va, tr[:3]]), te)


def test_scaler_uses_only_training_windows():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(300, config.SEQ_LEN, 6)).astype(np.float32)
    tr = np.arange(0, 200)
    scaler_a = data.fit_scaler(x, tr)
    x_changed = x.copy()
    x_changed[200:] = x_changed[200:] * 1000 + 50
    scaler_b = data.fit_scaler(x_changed, tr)
    assert np.allclose(scaler_a.mean_, scaler_b.mean_)
    assert np.allclose(scaler_a.scale_, scaler_b.scale_)
    expected = x[tr].reshape(-1, 6).mean(axis=0)
    assert np.allclose(scaler_a.mean_, expected, atol=1e-5)


def test_scaled_training_data_is_standardised():
    rng = np.random.default_rng(2)
    x = (rng.normal(size=(400, config.SEQ_LEN, 5)) * 7 + 3).astype(np.float32)
    tr = np.arange(0, 300)
    scaler = data.fit_scaler(x, tr)
    scaled = data.apply_scaler(x.copy(), scaler)
    flat = scaled[tr].reshape(-1, 5)
    assert np.allclose(flat.mean(axis=0), 0, atol=0.05)
    assert np.allclose(flat.std(axis=0), 1, atol=0.05)
    assert np.abs(scaled).max() <= config.CLIP_VALUE


def test_windows_are_contiguous_non_overlapping_and_labelled_by_last_row():
    n_rows = config.SEQ_LEN * 7 + 4
    frame = pd.DataFrame({"row": np.arange(n_rows, dtype=float), "other": np.zeros(n_rows)})
    frame[config.LABEL_COLUMN] = ["BENIGN" if i % 3 else "DoS" for i in range(n_rows)]
    x, y, day, features = data.build_windows([("day_one", frame)])
    assert x.shape == (7, config.SEQ_LEN, 2)
    assert features == ["row", "other"]
    rows = x[:, :, 0]
    assert np.all(np.diff(rows, axis=1) == 1)
    assert np.all(rows[1:, 0] == rows[:-1, -1] + 1)
    expected = frame[config.LABEL_COLUMN].to_numpy()[config.SEQ_LEN - 1 : 7 * config.SEQ_LEN : config.SEQ_LEN]
    assert np.array_equal(y, expected)
    assert set(day) == {"day_one"}


def test_windows_never_cross_files():
    def make(start):
        n = config.SEQ_LEN * 3 + 5
        f = pd.DataFrame({"row": np.arange(start, start + n, dtype=float)})
        f[config.LABEL_COLUMN] = "BENIGN"
        return f

    x, y, day, _ = data.build_windows([("a", make(0)), ("b", make(1000))])
    assert x.shape[0] == 6
    for window in x[:, :, 0]:
        assert window.max() - window.min() == config.SEQ_LEN - 1


def test_rare_classes_are_filtered_with_a_report():
    labels = np.array(["BENIGN"] * 100 + ["DoS"] * 50 + ["Heartbleed"] * 2)
    keep, dropped = data.filter_rare(labels)
    assert dropped == {"Heartbleed": 2}
    assert keep.sum() == 150


def test_label_cleaning_handles_non_ascii_dash():
    series = pd.Series(["Web Attack \x96 Brute Force", " BENIGN "])
    cleaned = data.clean_labels(series).tolist()
    assert cleaned == ["Web Attack - Brute Force", "BENIGN"]


@pytest.mark.skipif(not config.PROCESSED_PATH.exists(), reason="run python run.py prepare first")
def test_processed_dataset_on_disk():
    d = joblib.load(config.PROCESSED_PATH)
    data.check_split(d["y"], d["tr"], d["va"], d["te"])
    assert d["x"].dtype == np.float32
    assert np.isfinite(d["x"]).all()
    assert d["x"].shape[1] == config.SEQ_LEN
    assert d["x"].shape[2] == len(d["features"])
    assert len(d["classes"]) == len(np.unique(d["y"]))
    assert config.BENIGN_LABEL in d["classes"]