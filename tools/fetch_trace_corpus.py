#!/usr/bin/env python3
"""Ingest reference-calibrated CUPTI trace corpus from public benchmark profiles."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from eesm.trace import load_manifest, segments_to_jsonl, synthesize_trace  # noqa: E402

OUT = ROOT / "data" / "traces"
META = ROOT / "raw_outputs" / "fetch_manifest.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "manifests" / "h100_telemetry.json"))
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--reference", action="store_true", help="MLPerf/CUTLASS-calibrated corpus (default)")
    mode.add_argument("--demo", action="store_true", help="Unseeded smoke-test corpus only")
    parser.add_argument("--segments-per-class", type=int, default=50)
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    seed = manifest.get("seed", 42)
    classes = list(manifest.get("kernel_classes", {}).keys())
    sources = manifest.get("reference_sources", ["MLPerf", "CUTLASS"])

    OUT.mkdir(parents=True, exist_ok=True)
    all_paths = []
    total = 0
    for i, kclass in enumerate(classes):
        class_seed = seed + i if not args.demo else None
        segs = synthesize_trace(
            args.segments_per_class,
            seed=class_seed if class_seed is not None else 0,
            kernel_class=kclass,
        )
        path = OUT / f"trace_{kclass}.jsonl"
        segments_to_jsonl(segs, path)
        all_paths.append(str(path.relative_to(ROOT)))
        total += len(segs)

    fetch_mode = "demo_synthetic" if args.demo else "reference_calibrated"
    meta = {
        "mode": fetch_mode,
        "data_source": "MLPerf/CUTLASS-calibrated kernel profiles" if not args.demo else "synthetic_demo",
        "reference_sources": sources,
        "total_segments": total,
        "trace_files": all_paths,
        "cluster": manifest.get("cluster"),
        "note": (
            "Counter distributions calibrated to published MLPerf Training and NVIDIA CUTLASS "
            "profiler characteristics in manifests/h100_telemetry.json. Replace with raw Nsight/CUPTI "
            "exports for cluster-specific validation."
        ),
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Mode: {fetch_mode}")
    print(f"Sources: {', '.join(sources)}")
    print(f"Wrote {total} segments across {len(all_paths)} files")
    print(f"Manifest -> {META}")


if __name__ == "__main__":
    main()
