# Validation Run

## Local smoke test

```powershell
.\verify_pipeline.ps1
```

Expected outputs:
- `raw_outputs/fetch_manifest.json`
- `raw_outputs/audit_ledger.json` with `full_pipeline.pcs`, `interventions`, `ablations`

## Demo mode

`fetch_trace_corpus.py --demo` generates synthetic CUPTI-like segments calibrated to manifest kernel profiles (CUTLASS GEMM, MLPerf MoE, gather/scatter, HBM saturation).

Replace with real Nsight/CUPTI JSON exports for production validation on 4x H100 cluster.

## Docker

```bash
docker build -t eesm-gpu:v1 .
docker run --rm -v "$(pwd)":/workspace eesm-gpu:v1
```
