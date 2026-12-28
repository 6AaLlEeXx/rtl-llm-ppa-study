"""Regression on kernels: kernel ridge regression (``krr.py``) and the reported metrics (``metrics.py``)."""
from .krr import KRR, landmarks, op_norm  # noqa: F401
from .metrics import METRICS, all_metrics, mae, mape, pcc, r2, spearman  # noqa: F401
