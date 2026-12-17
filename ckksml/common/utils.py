"""Small numerical / validation helpers."""

from typing import Any

import numpy as np


def to_numpy_2d(X: Any, allow_nan: bool = False, allow_1d: bool = False) -> np.ndarray:
    """Accept numpy arrays, lists, pandas DataFrames or torch tensors; return float64 2D array.
    ``allow_nan``: missing values are accepted (a client-side imputer fills them before encryption).
    ``allow_1d``: a 1D array is read as one feature (IsotonicRegression); otherwise it is refused, as in
    scikit-learn."""
    if hasattr(X, "detach"):  # torch
        X = X.detach().cpu().numpy()
    if hasattr(X, "to_numpy"):  # pandas
        X = X.to_numpy()
    if hasattr(X, "tocsr") or hasattr(X, "todense"):  # scipy.sparse
        raise TypeError("Sparse input is not supported by ckksml; convert it with X.toarray().")
    X = np.asarray(X)
    if np.iscomplexobj(X):
        raise ValueError("Complex data not supported.")
    X = X.astype(np.float64, copy=False)
    if X.ndim == 1:
        if not allow_1d:
            raise ValueError("Expected 2D array, got 1D array instead. Reshape your data either using "
                             "X.reshape(-1, 1) if your data has a single feature or X.reshape(1, -1) if it "
                             "contains a single sample.")
        X = X.reshape(-1, 1)
    if X.ndim != 2:
        raise ValueError(f"Expected a 2D input, got shape {X.shape}")
    if np.isinf(X).any() or (not allow_nan and np.isnan(X).any()):
        raise ValueError("Input contains NaN or infinite values")
    return X


def next_pow2(n: int) -> int:
    """Smallest power of two >= n (n >= 1)."""
    n = max(int(n), 1)
    return 1 << (n - 1).bit_length()


def is_pow2(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def chunks(n: int, size: int):
    """Yield (start, stop) index pairs covering range(n) in blocks of at most `size`."""
    for start in range(0, n, size):
        yield start, min(start + size, n)


class ClearModelTags:
    """Estimator tags for the clear models that are not scikit-learn estimators (trained PyTorch modules held as
    ``sklearn_model_``), which scikit-learn reads in ``check_is_fitted`` and ``get_tags``."""

    def __sklearn_tags__(self):
        from sklearn.base import BaseEstimator

        tags = BaseEstimator().__sklearn_tags__()
        tags.estimator_type = "classifier" if getattr(self, "classes_", None) is not None else "regressor"
        return tags

