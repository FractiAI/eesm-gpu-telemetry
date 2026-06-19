"""T_stream: stream-aware partial-order reconstruction."""

from __future__ import annotations

from eesm.trace import KernelSegment


def stream_order_segments(segments: list[KernelSegment]) -> list[KernelSegment]:
    """Sort by (streamId, start_ns) — preserves intra-stream causality, no global total order."""
    return sorted(segments, key=lambda s: (s.stream_id, s.start_ns))


def global_timestamp_order(segments: list[KernelSegment]) -> list[KernelSegment]:
    """Ablation: naive global sort (violates stream causality)."""
    return sorted(segments, key=lambda s: s.start_ns)
