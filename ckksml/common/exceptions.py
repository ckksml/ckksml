"""Exceptions raised by ckksml."""

from sklearn.exceptions import NotFittedError


class NotCompiledError(NotFittedError):
    """An encrypted prediction was asked for before ``compile(X)``.

    Like scikit-learn's ``NotFittedError``, which it extends, it is both a ``ValueError`` and an
    ``AttributeError``, so ``hasattr`` and scikit-learn's checks treat a model that is not compiled
    as one without the attribute."""
