"""S_markov: Bregman-guided Viterbi regime decoding."""

from __future__ import annotations

import numpy as np

REGIME_INDEX = {"compute": 0, "memory": 1, "serial": 2, "mixed": 0, "saturated": 1}
REGIME_NAMES = ["compute", "memory", "serial"]


def bregman_divergence(c: np.ndarray, p: np.ndarray, eps: float = 1e-8) -> float:
    """KL-type Bregman with phi(x) = x log x - x."""
    c = np.clip(c, eps, 1.0)
    p = np.clip(p, eps, 1.0)
    return float(np.sum(c * np.log(c / p) - c + p))


def emission_log_prob(p: np.ndarray, regime: int, eps: float = 1e-8) -> float:
    """Map 3D embedding to 2-simplex confidence and score regime."""
    # Regime prototypes on simplex
    prototypes = np.array([
        [0.75, 0.15, 0.10],  # compute
        [0.15, 0.75, 0.10],  # memory
        [0.20, 0.20, 0.60],  # serial
    ])
    proto = prototypes[regime]
    p3 = p / (p.sum() + eps)
    p3 = np.clip(p3, eps, 1.0)
    p3 = p3 / p3.sum()
    return -bregman_divergence(proto, p3, eps)


def markov_viterbi_decode(
    embeddings: np.ndarray,
    eps: float = 1e-8,
    transition_stay: float = 0.85,
) -> list[str]:
    """Viterbi pass over regime labels."""
    n = len(embeddings)
    n_states = 3
    trans = np.full((n_states, n_states), (1 - transition_stay) / (n_states - 1))
    np.fill_diagonal(trans, transition_stay)

    log_trans = np.log(trans + eps)
    T = np.full((n, n_states), -np.inf)
    back = np.zeros((n, n_states), dtype=int)

    for s in range(n_states):
        T[0, s] = emission_log_prob(embeddings[0], s, eps)

    for t in range(1, n):
        for s in range(n_states):
            scores = T[t - 1] + log_trans[:, s] + emission_log_prob(embeddings[t], s, eps)
            back[t, s] = int(np.argmax(scores))
            T[t, s] = scores[back[t, s]]

    path = np.zeros(n, dtype=int)
    path[-1] = int(np.argmax(T[-1]))
    for t in range(n - 2, -1, -1):
        path[t] = back[t + 1, path[t + 1]]

    return [REGIME_NAMES[i] for i in path]


def raw_heuristic_decode(embeddings: np.ndarray) -> list[str]:
    """h_raw: argmax per-step without temporal smoothing."""
    labels = []
    for p in embeddings:
        if p[0] >= p[1] and p[0] >= p[2]:
            labels.append("compute")
        elif p[1] >= p[2]:
            labels.append("memory")
        else:
            labels.append("serial")
    return labels
