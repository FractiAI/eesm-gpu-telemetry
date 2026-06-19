"""Full epigenetic pipeline f = h o S_markov o T_stream o B_bounded o O_theta."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from eesm.covariance import condition_number, support_label
from eesm.embedding import bounded_embedding, embed_sequence
from eesm.markov import markov_viterbi_decode, raw_heuristic_decode
from eesm.stream import global_timestamp_order, stream_order_segments
from eesm.trace import KernelSegment


@dataclass
class PipelineResult:
    regimes: list[str]
    embeddings: np.ndarray
    kappa: float
    support: str
    pcs: float  # phase-consistency score vs ground truth


class EpigeneticPipeline:
    """EEIH pipeline with optional ablation flags."""

    def __init__(
        self,
        kappa_max: float = 120.0,
        use_stream_order: bool = True,
        use_bounded: bool = True,
        use_markov: bool = True,
        use_kappa_gate: bool = True,
    ):
        self.kappa_max = kappa_max
        self.use_stream_order = use_stream_order
        self.use_bounded = use_bounded
        self.use_markov = use_markov
        self.use_kappa_gate = use_kappa_gate

    def run(self, segments: list[KernelSegment]) -> PipelineResult:
        if self.use_stream_order:
            ordered = stream_order_segments(segments)
        else:
            ordered = global_timestamp_order(segments)

        if self.use_bounded:
            emb = embed_sequence(ordered, bound=True)
        else:
            emb = embed_sequence(ordered, bound=False)

        kappa = condition_number(emb)
        support = support_label(kappa, self.kappa_max)

        if not self.use_markov:
            regimes = raw_heuristic_decode(emb)
        else:
            regimes = markov_viterbi_decode(emb)

        if self.use_kappa_gate and support == "M_deg":
            regimes = ["saturated"] * len(regimes)

        truth = [s.ground_truth_regime for s in ordered]
        matches = sum(1 for a, b in zip(regimes, truth) if a == b or (a == "saturated" and b == "saturated"))
        pcs = matches / max(len(truth), 1)

        return PipelineResult(regimes=regimes, embeddings=emb, kappa=kappa, support=support, pcs=pcs)


def phase_consistency_score(pred: list[str], truth: list[str]) -> float:
    if not truth:
        return 0.0
    return sum(1 for a, b in zip(pred, truth) if a == b) / len(truth)
