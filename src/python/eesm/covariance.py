"""Covariance anisotropy kappa(Sigma) for geometry collapse detection."""

from __future__ import annotations

import numpy as np


def empirical_covariance(embeddings: np.ndarray, window: int = 20) -> np.ndarray:
    if len(embeddings) < 2:
        return np.eye(3)
    w = embeddings[-window:] if len(embeddings) >= window else embeddings
    return np.cov(w.T)


def condition_number(embeddings: np.ndarray, window: int = 20, eps: float = 1e-8) -> float:
    """kappa(Sigma) = lambda_max / lambda_min."""
    sigma = empirical_covariance(embeddings, window)
    evals = np.linalg.eigvalsh(sigma)
    lam_min = max(float(evals.min()), eps)
    lam_max = float(evals.max())
    return lam_max / lam_min


def support_label(kappa: float, kappa_max: float) -> str:
    return "M_id" if kappa <= kappa_max else "M_deg"
