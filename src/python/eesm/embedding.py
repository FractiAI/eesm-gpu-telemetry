"""O_theta and B_bounded: bounded 3D resource-contention embedding."""

from __future__ import annotations

import numpy as np

from eesm.trace import KernelSegment


def raw_embedding(seg: KernelSegment) -> np.ndarray:
    """Compute unbounded [CPI*, MPI*, DPI*] ratios."""
    slots = max(seg.total_instruction_issue_slots, 1)
    cache_req = max(seg.total_cache_requests_serviced, 1)
    eligible = max(seg.total_eligible_warp_issue_cycles, 1)
    cpi = seg.hmma_instruction_count / slots
    mpi = seg.dram_bytes_transacted / (cache_req * 64.0)
    dpi = seg.warp_stall_long_scoreboard_cycles / eligible
    return np.array([cpi, mpi, dpi], dtype=np.float64)


def bounded_embedding(seg: KernelSegment, bound: bool = True) -> np.ndarray:
    """B_bounded: project to [0, 1]^3."""
    p = raw_embedding(seg)
    if bound:
        p = np.clip(p, 0.0, 1.0)
    return p


def embed_sequence(segments: list[KernelSegment], bound: bool = True) -> np.ndarray:
    return np.stack([bounded_embedding(s, bound=bound) for s in segments])
