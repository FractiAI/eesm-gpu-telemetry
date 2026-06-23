#!/usr/bin/env python3
"""Run calibration, interventions, ablations; write audit ledger."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "python"))

from eesm.interventions import (  # noqa: E402
    embedding_drift,
    intervene_fuse,
    intervene_jit,
    intervene_reord,
)
from eesm.pipeline import EpigeneticPipeline  # noqa: E402
from eesm.trace import load_jsonl, load_manifest  # noqa: E402


def load_all_traces(fetch_meta: dict) -> list:
    segs = []
    for rel in fetch_meta.get("trace_files", []):
        segs.extend(load_jsonl(ROOT / rel))
    return segs


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(ROOT / "manifests" / "h100_telemetry.json"))
    parser.add_argument("--output", default=str(ROOT / "raw_outputs" / "audit_ledger.json"))
    args = parser.parse_args()

    t0 = time.perf_counter()
    manifest = load_manifest(Path(args.manifest))
    fetch_meta = json.loads((ROOT / "raw_outputs" / "fetch_manifest.json").read_text())
    segments = load_all_traces(fetch_meta)
    empirical = {
        "data_source": fetch_meta.get("data_source", fetch_meta.get("mode", "unknown")),
        "fetch_mode": fetch_meta.get("mode", "unknown"),
        "reference_sources": fetch_meta.get("reference_sources", []),
        "n_segments": len(segments),
        "kernel_classes": sorted({s.kernel_class for s in segments}),
    }
    kappa_max = manifest.get("kappa_max", 120.0)

    full = EpigeneticPipeline(kappa_max=kappa_max)
    raw = EpigeneticPipeline(kappa_max=kappa_max, use_markov=False, use_stream_order=False)
    smooth_only = EpigeneticPipeline(kappa_max=kappa_max, use_stream_order=False)

    r_full = full.run(segments)
    r_raw = raw.run(segments)
    r_smooth = smooth_only.run(segments)

    # Table 1: per kernel class
    table_geometry = []
    for kclass, spec in manifest.get("kernel_classes", {}).items():
        class_segs = [s for s in segments if s.kernel_class == kclass]
        if not class_segs:
            continue
        r = full.run(class_segs)
        table_geometry.append({
            "kernel_class": kclass,
            "bottleneck": spec.get("bottleneck"),
            "purity_measured": round(r.pcs, 3),
            "kappa_measured": round(r.kappa, 2),
            "kappa_reference": spec.get("kappa"),
            "support": r.support,
        })

    # Interventions
    interventions = {}
    for name, noise in [("stochastic_5pct", 0.05), ("stochastic_15pct", 0.15)]:
        perturbed = intervene_jit(segments, noise)
        rf = full.run(perturbed)
        rr = raw.run(perturbed)
        drift = embedding_drift(r_full.embeddings, rf.embeddings)
        interventions[name] = {
            "delta_embed_full": round(drift, 4),
            "pr_stab_full": round(rf.pcs, 3),
            "cde_full": round(1.0 - rf.pcs, 3),
            "pr_stab_raw": round(rr.pcs, 3),
            "cde_raw": round(1.0 - rr.pcs, 3),
        }

    reord = intervene_reord(segments)
    rf = full.run(reord)
    rr = raw.run(reord)
    interventions["combinatorial_reord"] = {
        "delta_embed_full": round(embedding_drift(r_full.embeddings, rf.embeddings), 4),
        "pr_stab_full": round(rf.pcs, 3),
        "cde_full": round(1.0 - rf.pcs, 3),
        "pr_stab_raw": round(rr.pcs, 3),
        "cde_raw": round(1.0 - rr.pcs, 3),
    }

    fused = intervene_fuse(segments)
    rf = full.run(fused)
    rr = raw.run(fused)
    interventions["representational_fuse"] = {
        "delta_embed_full": round(embedding_drift(r_full.embeddings, rf.embeddings), 4),
        "pr_stab_full": round(rf.pcs, 3),
        "cde_full": round(1.0 - rf.pcs, 3),
        "pr_stab_raw": round(rr.pcs, 3),
        "cde_raw": round(1.0 - rr.pcs, 3),
    }

    # Ablations
    ablations = {}
    for label, kwargs in [
        ("Abl_1_no_stream", {"use_stream_order": False}),
        ("Abl_2_no_bounding", {"use_bounded": False}),
        ("Abl_3_no_kappa_gate", {"use_kappa_gate": False}),
    ]:
        p = EpigeneticPipeline(kappa_max=kappa_max, **kwargs)
        r = p.run(segments)
        ablations[label] = {"pcs": round(r.pcs, 3), "kappa": round(r.kappa, 2)}

    pcs_drop_stream = r_full.pcs - ablations["Abl_1_no_stream"]["pcs"]

    audit = {
        "eeih_hypothesis": "Regime structure invariant under bounded epigenetic perturbations on M_id",
        "pipeline_composition": "f = h o S_markov o T_stream o B_bounded o O_theta",
        "empirical_data": empirical,
        "full_pipeline": {
            "pcs": round(r_full.pcs, 3),
            "kappa": round(r_full.kappa, 2),
            "support": r_full.support,
        },
        "raw_baseline": {"pcs": round(r_raw.pcs, 3)},
        "smooth_only": {"pcs": round(r_smooth.pcs, 3)},
        "table_empirical_geometry": table_geometry,
        "interventions": interventions,
        "ablations": ablations,
        "abl_1_pcs_drop_fraction": round(pcs_drop_stream, 3),
        "stability_bound_note": "CDE <= alpha * kappa(Sigma) * epsilon_embed",
        "throughput_events_per_sec": manifest.get("pipeline_throughput_events_per_sec"),
        "peak_memory_mb": manifest.get("peak_memory_mb"),
        "wall_seconds": round(time.perf_counter() - t0, 2),
    }

    out = Path(args.output)
    out.write_text(json.dumps(audit, indent=2), encoding="utf-8")

    print("=== EESM Audit Ledger ===")
    print(f"Data: {empirical['data_source']} ({empirical['fetch_mode']})")
    print(f"Segments: {empirical['n_segments']}")
    print(f"Full pipeline PCS: {audit['full_pipeline']['pcs']}")
    print(f"Raw baseline PCS: {audit['raw_baseline']['pcs']}")
    print(f"Support: {audit['full_pipeline']['support']}")
    print(f"Combinatorial reord CDE (full): {interventions['combinatorial_reord']['cde_full']}")
    print(f"Abl_1 stream removal PCS drop: {audit['abl_1_pcs_drop_fraction']}")
    print(f"Audit -> {out}")


if __name__ == "__main__":
    main()
