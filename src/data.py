import json

import joblib
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

from src import config


def clean_labels(series):
    return series.astype(str).str.replace(r"[^\x20-\x7e]", "-", regex=True).str.strip()


def load_day(path):
    df = pd.read_csv(path, encoding="latin-1", low_memory=False, skipinitialspace=True)
    df.columns = [c.strip() for c in df.columns]
    raw_rows = len(df)
    if config.TIME_COLUMN in df.columns:
        stamp = pd.to_datetime(df[config.TIME_COLUMN], dayfirst=True, errors="coerce", format="mixed")
        missing = int(stamp.isna().sum())
        if missing:
            print("  warning: %d unparsed timestamps in %s" % (missing, path.name))
        df = df.assign(_t=stamp).sort_values("_t", kind="stable", na_position="last").drop(columns=["_t"])
    df = df.drop(columns=[c for c in config.ID_COLUMNS if c in df.columns])
    labels = clean_labels(df[config.LABEL_COLUMN])
    feats = df.drop(columns=[config.LABEL_COLUMN]).apply(pd.to_numeric, errors="coerce")
    feats = feats.replace([np.inf, -np.inf], np.nan)
    feats[config.LABEL_COLUMN] = labels.values
    feats = feats.dropna().drop_duplicates().reset_index(drop=True)
    stats = {"file": path.name, "raw_rows": raw_rows, "clean_rows": int(len(feats))}
    return feats, stats


def load_frames():
    files = sorted(config.DATA_DIR.glob("*.csv"))
    if not files:
        raise SystemExit("no csv files found in %s" % config.DATA_DIR)
    frames, stats = [], []
    for f in files:
        frame, st = load_day(f)
        print("%-60s %9d -> %9d rows" % (f.name, st["raw_rows"], st["clean_rows"]))
        frames.append((f.stem, frame))
        stats.append(st)
    return frames, stats


def build_windows(frames):
    features = [c for c in frames[0][1].columns if c != config.LABEL_COLUMN]
    xs, ys, days = [], [], []
    for name, frame in frames:
        missing = [c for c in features if c not in frame.columns]
        if missing:
            raise ValueError("%s is missing columns: %s" % (name, missing[:5]))
        n = len(frame) // config.SEQ_LEN
        if n == 0:
            continue
        used = n * config.SEQ_LEN
        x = frame[features].to_numpy(dtype=np.float32)[:used].reshape(n, config.SEQ_LEN, len(features))
        y = frame[config.LABEL_COLUMN].to_numpy()[:used].reshape(n, config.SEQ_LEN)[:, -1]
        xs.append(x)
        ys.append(y)
        days.append(np.full(n, name, dtype=object))
    return np.concatenate(xs), np.concatenate(ys), np.concatenate(days), features


def filter_rare(labels):
    counts = pd.Series(labels).value_counts()
    rare = counts[counts < config.MIN_WINDOWS_PER_CLASS]
    keep = ~np.isin(labels, rare.index)
    return keep, {str(k): int(v) for k, v in rare.items()}


def split_indices(y):
    idx = np.arange(len(y))
    holdout = config.VAL_SIZE + config.TEST_SIZE
    tr, rest = train_test_split(idx, test_size=holdout, stratify=y, random_state=config.SEED)
    va, te = train_test_split(
        rest, test_size=config.TEST_SIZE / holdout, stratify=y[rest], random_state=config.SEED
    )
    return np.sort(tr), np.sort(va), np.sort(te)


def check_split(y, tr, va, te):
    sets = [set(tr.tolist()), set(va.tolist()), set(te.tolist())]
    if sets[0] & sets[1] or sets[0] & sets[2] or sets[1] & sets[2]:
        raise ValueError("splits overlap")
    if len(sets[0]) + len(sets[1]) + len(sets[2]) != len(y):
        raise ValueError("splits do not cover all windows")
    for name, part in (("train", tr), ("val", va), ("test", te)):
        if len(np.unique(y[part])) != len(np.unique(y)):
            raise ValueError("%s split is missing a class" % name)


def fit_scaler(x, train_idx):
    scaler = StandardScaler()
    n_features = x.shape[-1]
    for i in range(0, len(train_idx), config.SCALER_CHUNK):
        chunk = x[train_idx[i : i + config.SCALER_CHUNK]]
        scaler.partial_fit(chunk.reshape(-1, n_features))
    return scaler


def apply_scaler(x, scaler):
    shape = x.shape
    flat = x.reshape(-1, shape[-1])
    flat -= scaler.mean_.astype(np.float32)
    flat /= scaler.scale_.astype(np.float32)
    np.clip(flat, -config.CLIP_VALUE, config.CLIP_VALUE, out=flat)
    return flat.reshape(shape)


def write_summary(data, file_stats, dropped):
    classes = data["classes"]
    days, day_counts = np.unique(data["day"], return_counts=True)
    summary = {
        "seq_len": config.SEQ_LEN,
        "seed": config.SEED,
        "n_windows": int(len(data["y"])),
        "n_features": len(data["features"]),
        "features": data["features"],
        "classes": classes,
        "dropped_classes": dropped,
        "files": file_stats,
        "windows_per_day": {str(d): int(c) for d, c in zip(days, day_counts)},
    }
    for key, name in (("tr", "train"), ("va", "val"), ("te", "test")):
        counts = np.bincount(data["y"][data[key]], minlength=len(classes))
        summary[name] = {c: int(n) for c, n in zip(classes, counts)}
    config.SUMMARY_PATH.write_text(json.dumps(summary, indent=2))


def prepare(force=False):
    if config.PROCESSED_PATH.exists() and not force:
        return joblib.load(config.PROCESSED_PATH)
    config.RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    frames, file_stats = load_frames()
    x, labels, day, features = build_windows(frames)
    keep, dropped = filter_rare(labels)
    x, labels, day = x[keep], labels[keep], day[keep]
    encoder = LabelEncoder().fit(labels)
    y = encoder.transform(labels)
    tr, va, te = split_indices(y)
    check_split(y, tr, va, te)
    scaler = fit_scaler(x, tr)
    x = apply_scaler(x, scaler)
    data = {
        "x": x,
        "y": y,
        "day": day,
        "tr": tr,
        "va": va,
        "te": te,
        "classes": [str(c) for c in encoder.classes_],
        "features": features,
    }
    joblib.dump(scaler, config.SCALER_PATH)
    joblib.dump(data, config.PROCESSED_PATH)
    write_summary(data, file_stats, dropped)
    print("windows: %d  features: %d  classes: %d" % (len(y), len(features), len(data["classes"])))
    print("dropped classes (too few windows):", dropped if dropped else "none")
    print("train/val/test: %d / %d / %d" % (len(tr), len(va), len(te)))
    return data