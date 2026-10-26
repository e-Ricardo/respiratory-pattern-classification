"""Dataset loading, preprocessing and leakage audit (proposal O1 / O3)."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import LabelEncoder

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "raw" / "breath_detection_dataset.xlsx"


def load_dataset(path=DATA_PATH):
    """Return X (N, 600) float32, y (N,) int labels and the class names.

    Labels are encoded alphabetically: biot=0, bradypnea=1, eupnea=2, kussmaul=3.
    """
    df = pd.read_excel(path)
    X = df.drop(columns="label").to_numpy(dtype=np.float32)
    encoder = LabelEncoder()
    y = encoder.fit_transform(df["label"])
    return X, y, list(encoder.classes_)


def per_sample_zscore(X):
    """Scale every signal to zero mean / unit variance using only that row (no leakage)."""
    return (X - X.mean(axis=1, keepdims=True)) / X.std(axis=1, keepdims=True)


def augment(X, y, n_copies, rng):
    """Training set plus n_copies label-preserving variants of every signal:
    random circular shift, random time reversal, +/-20% amplitude scaling and small noise.
    X must have shape (N, length, channels)."""
    Xs, ys = [X], [y]
    for _ in range(n_copies):
        shifts = rng.integers(0, X.shape[1], len(X))
        A = np.stack([np.roll(x, s, axis=0) for x, s in zip(X, shifts)])
        flip = rng.random(len(A)) < 0.5
        A[flip] = A[flip, ::-1]
        A = A * rng.uniform(0.8, 1.2, (len(A), 1, 1)) + rng.normal(0, 0.05, A.shape)
        Xs.append(A.astype(np.float32))
        ys.append(y)
    return np.concatenate(Xs), np.concatenate(ys)


def audit(X, y, corr_threshold=0.99):
    """Data-quality checks before any modelling.

    Reports missing values, exact duplicate rows, duplicates with conflicting labels and
    near-duplicate pairs (Pearson correlation of z-scored signals above corr_threshold),
    which would leak information if they fell on both sides of a split.
    """
    Z = per_sample_zscore(np.nan_to_num(X))
    corr = (Z @ Z.T) / X.shape[1]
    i, j = np.triu_indices(len(X), k=1)
    near = corr[i, j] > corr_threshold
    _, inverse, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    dup_rows = np.where(counts[inverse.ravel()] > 1)[0]
    conflicting = [r for r in dup_rows
                   if len(set(y[inverse.ravel() == inverse.ravel()[r]])) > 1]
    return {
        "n_samples": int(len(X)),
        "n_features": int(X.shape[1]),
        "class_counts": np.bincount(y).tolist(),
        "missing_values": int(np.isnan(X).sum()),
        "exact_duplicate_rows": dup_rows.tolist(),
        "conflicting_label_duplicates": conflicting,
        "near_duplicate_pairs": [(int(a), int(b), round(float(c), 4))
                                 for a, b, c in zip(i[near], j[near], corr[i, j][near])],
    }
