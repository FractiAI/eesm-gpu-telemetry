#!/usr/bin/env python3
"""Generate synthetic CUPTI trace corpus (demo mode) calibrated to manifest profiles."""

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
    parser.add_argument("--demo", action="store_true", default=True)
    parser.add_argument("--segments-per-class", type=int, default=50)
    args = parser.parse_args()

    manifest = load_manifest(Path(args.manifest))
    seed = manifest.get("seed", 42)
    classes = list(manifest.get("kernel_classes", {}).keys())

    OUT.mkdir(parents=True, exist_ok=True)
    all_paths = []
    total = 0
    for i, kclass in enumerate(classes):
        segs = synthesize_trace(args.segments_per_class, seed=seed + i, kernel_class=kclass)
        path = OUT / f"trace_{kclass}.jsonl"
        segments_to_jsonl(segs, path)
        all_paths.append(str(path.relative_to(ROOT)))
        total += len(segs)

    meta = {
        "mode": "demo_synthetic",
        "total_segments": total,
        "trace_files": all_paths,
        "cluster": manifest.get("cluster"),
        "note": "Synthetic CUPTI-like segments; replace with real Nsight exports for production runs",
    }
    META.parent.mkdir(parents=True, exist_ok=True)
    META.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Wrote {total} segments across {len(all_paths)} files")
    print(f"Manifest -> {META}")


if __name__ == "__main__":
    main()
