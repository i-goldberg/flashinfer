#!/usr/bin/env bash
# Run from a disposable FlashInfer checkout. See README.md for the source revisions.
set -euo pipefail
phase=${1:?base, follow, or pilot}
out=${2:?fresh output directory}
shard=${3:?shard from 0 through 3}
test -f flashinfer/cake_gdp_backend/_packed_scan.py
test -d flashinfer/data/cutlass/include
test -n "${CUDA_VISIBLE_DEVICES:?one 152-SM SM100a device per process}"
D="$PWD/benchmarks/gdp_packed_results"
R="$D/review"
export PYTHONPATH="$PWD:$D${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_GDP_PACKED_SCAN=1
case "$phase" in
    base) args=(--suites full stress edges boundary adjacent) ;;
    follow) args=(--suites grid stress edges boundary --second) ;;
    pilot) args=(--pilot) ;;
    *) exit 2 ;;
esac
sha256sum --check "$R/$phase.sha256"
mkdir -p "$out"
python "$R/study.py" --shard "$shard" --out "$out/$phase$shard.jsonl" "${args[@]}"
