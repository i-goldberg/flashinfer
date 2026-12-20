#!/usr/bin/env bash
# Run from the root of a prepared FlashInfer checkout on one idle 152-SM GB200.
set -euo pipefail
if [[ $# != 2 || ( $1 != integrated && $1 != standalone ) ]]; then
  echo "usage: bash $0 integrated|standalone NEW_OUTPUT_DIR" >&2
  exit 2
fi
suite=$1
here=$(cd "$(dirname "$0")" && pwd)
mkdir "$2"
out=$(cd "$2" && pwd)
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" FLASHINFER_SRC="$PWD"
export FLASHINFER_GDP_PACKED_SCAN=1
python - <<'PY'
import torch
assert torch.cuda.device_count() == 1
d = torch.cuda.get_device_properties(0)
print(d, torch.__version__, torch.version.cuda)
assert (d.major, d.minor, d.multi_processor_count) == (10, 0, 152)
PY
git rev-parse HEAD
for file in flashinfer/cake_gdp_backend/{__init__.py,_packed_scan.py,cake_gdp_packed.cu,cake_jit.py,cake_gdp_zx_probe.cu,_zx_probe.py,cake_checkpoint_split.py} csrc/cake_gdp_v6_plan.cpp flashinfer/gdp_prefill.py; do
  printf '%s  %s\n' "$(git hash-object "$file")" "$file"
done
if [[ $suite == integrated ]]; then
  src=90cd2e66fea84484bb96eb63d1c09c40d915c26e
else
  src=57818e73e68d832ec8c9e21be8fb69e5d314cf73
fi
git diff --exit-code "$src" -- csrc/cake_gdp_v6_plan.cpp flashinfer/gdp_prefill.py \
  flashinfer/cake_gdp_backend/{cake_jit.py,cake_gdp_zx_probe.cu,_zx_probe.py,cake_checkpoint_split.py}
nvcc -std=c++17 -O3 -lineinfo -arch=sm_100a -Xcompiler=-fPIC --shared --cudart=shared \
  "$here/reference.cu" -o "$here/reference.so"
grid() {
  local name=$1
  shift
  python "$here/compare.py" "$@" --out "$out/$name.jsonl"
}
if [[ $suite == integrated ]]; then
  shapes=()
  for h in 10 40; do
    for t in 8192 16384 32768 65536; do
      for d in 0 1 4 8 15; do
        shapes+=("A_H${h}_L${t}_d${d}")
      done
    done
    shapes+=("B_H$h" "C_H$h")
  done
  grid grid --shapes "${shapes[@]}"
  grid grid_check --shapes "${shapes[@]}" --check
  grid grid113 --shapes "${shapes[@]}" --check --seed 113
  for h in 10 40; do
    for kind in stress edges; do
      label="$kind$h"
      if [[ $kind == edges ]]; then
        label="edge$h"
      fi
      args=("$here/compare_11092.py" --heads "$h" --suite "$kind")
      python "${args[@]}" --out "$out/$label.jsonl"
      python "${args[@]}" --check --out "$out/${label}_check.jsonl"
    done
  done
  for tool in memcheck racecheck synccheck; do
    compute-sanitizer --tool "$tool" --target-processes application-only --kernel-name kns=classify \
      --error-exitcode 71 python "$here/probe_check.py"
  done
else
  grid grid
  grid check --check
  grid more --extended --gates gfi --modes pre
  grid morecheck --extended --gates gfi --modes pre --check
fi
python -m pytest -q tests/cpu/gdp/test_cake_gdp_packed_plan.py tests/cpu/gdp/test_cake_gdp_package_data.py \
  tests/gdp/test_cake_gdp_packed_scan.py tests/gdp/test_cake_gdp_checkpoints.py
FLASHINFER_GDP_PACKED_SCAN=0 python -m pytest -q tests/cpu/gdp/ \
  tests/gdp/test_cake_gdp_prefill_api.py tests/gdp/test_cake_gdp_prefill_zx_route.py
