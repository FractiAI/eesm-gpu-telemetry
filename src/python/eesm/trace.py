"""CUPTI kernel segment types and synthetic trace generation."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

REGIMES = ("compute", "memory", "serial", "mixed", "saturated")


@dataclass
class KernelSegment:
    stream_id: int
    start_ns: int
    end_ns: int
    hmma_instruction_count: int
    total_instruction_issue_slots: int
    dram_bytes_transacted: int
    total_cache_requests_serviced: int
    warp_stall_long_scoreboard_cycles: int
    total_eligible_warp_issue_cycles: int
    kernel_class: str = "generic"
    ground_truth_regime: str = "compute"


def load_manifest(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def synthesize_trace(
    n_segments: int = 200,
    seed: int = 42,
    kernel_class: str = "dense_gemm_cutlass",
) -> list[KernelSegment]:
    """Generate synthetic CUPTI-like segments calibrated to manifest kernel profiles."""
    rng = np.random.default_rng(seed)
    profiles = {
        "dense_gemm_cutlass": {"cpi": 0.82, "mpi": 0.15, "dpi": 0.12, "regime": "compute"},
        "moe_sparse_mlperf": {"cpi": 0.55, "mpi": 0.48, "dpi": 0.35, "regime": "mixed"},
        "gather_scatter": {"cpi": 0.22, "mpi": 0.88, "dpi": 0.41, "regime": "memory"},
        "hbm_oversubscription": {"cpi": 0.45, "mpi": 0.92, "dpi": 0.89, "regime": "saturated"},
    }
    prof = profiles.get(kernel_class, profiles["dense_gemm_cutlass"])
    segments: list[KernelSegment] = []
    t = 0
    for i in range(n_segments):
        stream = int(rng.integers(0, 4))
        duration = int(rng.integers(50_000, 500_000))
        slots = int(rng.integers(10_000, 50_000))
        noise = rng.normal(0, 0.05, 3)
        cpi_r = np.clip(prof["cpi"] + noise[0], 0.05, 0.98)
        mpi_r = np.clip(prof["mpi"] + noise[1], 0.05, 0.98)
        dpi_r = np.clip(prof["dpi"] + noise[2], 0.05, 0.98)
        seg = KernelSegment(
            stream_id=stream,
            start_ns=t + int(rng.integers(0, 10_000)),
            end_ns=t + duration,
            hmma_instruction_count=int(cpi_r * slots),
            total_instruction_issue_slots=slots,
            dram_bytes_transacted=int(mpi_r * slots * 64),
            total_cache_requests_serviced=slots,
            warp_stall_long_scoreboard_cycles=int(dpi_r * slots),
            total_eligible_warp_issue_cycles=slots,
            kernel_class=kernel_class,
            ground_truth_regime=prof["regime"],
        )
        segments.append(seg)
        t += duration
    return segments


def segments_to_jsonl(segments: list[KernelSegment], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for s in segments:
            f.write(json.dumps(asdict(s)) + "\n")


def load_jsonl(path: Path) -> list[KernelSegment]:
    out = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            d = json.loads(line)
            out.append(KernelSegment(**d))
    return out
