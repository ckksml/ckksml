"""ckksml: encrypted inference with the CKKS scheme (OpenFHE).

One module per library: ``ckksml.sklearn`` (scikit-learn estimators), ``ckksml.xgboost`` (XGBoost) and
``ckksml.torch`` (PyTorch networks).
"""

# must run before OpenFHE is loaded (see ckksml/_threads.py for the measurements)
from ._threads import ensure_default_threads

ensure_default_threads()

from .ckks.params import CKKSParams  # noqa: E402
from .common.fhe_mode import FheMode  # noqa: E402
from .programs.core import CKKSInputRangeWarning  # noqa: E402
from .version import __version__  # noqa: E402

__all__ = ["CKKSInputRangeWarning", "CKKSParams", "FheMode", "__version__"]
