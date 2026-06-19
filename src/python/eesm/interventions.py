"""SCM intervention operators: do(delta_jit), do(delta_reord), do(delta_fuse)."""

from __future__ import annotations

import copy

import numpy as np

from eesm.stream import stream_order_segments
from eesm.trace import KernelSegment


def intervene_jit(segments: list[KernelSegment], noise: float, seed: int = 42) -> list[KernelSegment]:
    """do(delta_jit): stochastic counter noise on observation layer."""
    rng = np.random.default_rng(seed)
    out = []
    for s in segments:
        c = copy.copy(s)
        factor = 1.0 + rng.uniform(-noise, noise)
        c.hmma_instruction_count = max(1, int(c.hmma_instruction_count * factor))
        c.dram_bytes_transacted = max(1, int(c.dram_bytes_transacted * factor))
        c.warp_stall_long_scoreboard_cycles = max(1, int(c.warp_stall_long_scoreboard_cycles * factor))
        out.append(c)
    return out


def intervene_reord(segments: list[KernelSegment], seed: int = 42) -> list[KernelSegment]:
    """do(delta_reord): permute segments across streams (combinatorial shift)."""
    rng = np.random.default_rng(seed)
    out = copy.deepcopy(segments)
    # Shuffle start times within streams to simulate concurrency permutation
    by_stream: dict[int, list[KernelSegment]] = {}
    for s in out:
        by_stream.setdefault(s.stream_id, []).append(s)
    for stream_segs in by_stream.values():
        offsets = rng.permutation(len(stream_segs))
        base = min(s.start_ns for s in stream_segs)
        for i, s in enumerate(stream_segs):
            s.start_ns = base + int(offsets[i] * 1000)
            s.end_ns = s.start_ns + (s.end_ns - s.start_ns)
    return stream_order_segments(out)


def intervene_fuse(segments: list[KernelSegment]) -> list[KernelSegment]:
    """do(delta_fuse): merge adjacent segments (representational compression)."""
    if len(segments) < 2:
        return segments
    ordered = stream_order_segments(segments)
    fused = [ordered[0]]
    for s in ordered[1:]:
        prev = fused[-1]
        if s.stream_id == prev.stream_id:
            prev.end_ns = s.end_ns
            prev.hmma_instruction_count += s.hmma_instruction_count
            prev.total_instruction_issue_slots += s.total_instruction_issue_slots
            prev.dram_bytes_transacted += s.dram_bytes_transacted
            prev.total_cache_requests_serviced += s.total_cache_requests_serviced
            prev.warp_stall_long_scoreboard_cycles += s.warp_stall_long_scoreboard_cycles
            prev.total_eligible_warp_issue_cycles += s.total_eligible_warp_issue_cycles
        else:
            fused.append(s)
    return fused


def embedding_drift(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    if len(emb_a) == 0:
        return 0.0
    n = min(len(emb_a), len(emb_b))
    return float(np.linalg.norm(emb_a[:n] - emb_b[:n]) / (np.linalg.norm(emb_a[:n]) + 1e-8))
