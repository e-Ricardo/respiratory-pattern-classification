"""Metrics and the repeated stratified cross-validation pipeline (proposal O1 / O3)."""
import time

import keras
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import StratifiedKFold, train_test_split

from .data import augment
from .models import DEFAULT, N_CLASSES, build_model


def classification_metrics(y_true, y_pred):
    """Accuracy, macro precision / recall / F1 and the confusion matrix."""
    p, r, f1, _ = precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)
    return {
        "accuracy": accuracy_score(y_true, y_pred),
        "precision_macro": p,
        "recall_macro": r,
        "f1_macro": f1,
        "confusion_matrix": confusion_matrix(y_true, y_pred, labels=range(N_CLASSES)),
    }


def fit_model(cfg, X_train, y_train, seed):
    """Train one model. With early stopping, a stratified 15% of the training fold is held out
    as validation data, so the test fold is never seen during training or model selection."""
    keras.backend.clear_session()
    keras.utils.set_random_seed(seed)
    callbacks, val = [], None
    if cfg["early_stopping"]:
        X_train, X_val, y_train, y_val = train_test_split(
            X_train, y_train, test_size=0.15, stratify=y_train, random_state=seed)
        val = (X_val, y_val)
        callbacks.append(keras.callbacks.EarlyStopping(
            monitor="val_loss", patience=cfg["patience"], restore_best_weights=True))
    if cfg["aug_copies"]:
        X_train, y_train = augment(X_train, y_train, cfg["aug_copies"], np.random.default_rng(seed))
    model = build_model(cfg)
    model.fit(X_train, y_train, epochs=cfg["epochs"], batch_size=cfg["batch"],
              validation_data=val, callbacks=callbacks, verbose=0)
    return model


def cross_validate(X, y, n_splits=5, repeats=(0, 1, 2), **overrides):
    """Repeated stratified k-fold CV. Each repeat uses a different fold shuffle and model seed.

    X must already have shape (N, 600, 1). Returns per-fold metrics, their mean / std and the
    confusion matrix summed over every test prediction.
    """
    cfg = {**DEFAULT, **overrides}
    folds, t0 = [], time.time()
    for rep in repeats:
        skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=rep)
        for k, (tr, te) in enumerate(skf.split(X, y)):
            model = fit_model(cfg, X[tr], y[tr], seed=rep * 100 + k)
            y_pred = model.predict(X[te], verbose=0).argmax(axis=1)
            folds.append({"repeat": rep, "fold": k, "test_idx": te.tolist(),
                          "y_pred": y_pred.tolist(), **classification_metrics(y[te], y_pred)})
    scalar = ["accuracy", "precision_macro", "recall_macro", "f1_macro"]
    return {
        "config": cfg,
        "params": build_model(cfg).count_params(),
        "mean": {m: float(np.mean([f[m] for f in folds])) for m in scalar},
        "std": {m: float(np.std([f[m] for f in folds])) for m in scalar},
        "confusion_matrix": sum(f["confusion_matrix"] for f in folds).tolist(),
        "folds": [{**f, "confusion_matrix": f["confusion_matrix"].tolist()} for f in folds],
        "seconds": time.time() - t0,
    }
