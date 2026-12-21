# GB200 evidence for FlashInfer #11132

[PR](https://github.com/flashinfer-ai/flashinfer/pull/11132) · [Revised source](https://github.com/i-goldberg/flashinfer/commit/e6acdec1144b3b4fdb12a34c4a4d44f13d3b718c) · [Eager workspace fix](https://github.com/i-goldberg/flashinfer/commit/97d6b4128338cbd8d7889a6464e2503eb50587d0) · [Previous measurements](../COMBINED.md)

**Use case.** The 152-SM SM100a path is opt-in with `FLASHINFER_GDP_PACKED_SCAN=1`. Against [merged Cake #11021](https://github.com/flashinfer-ai/flashinfer/commit/57818e73e68d832ec8c9e21be8fb69e5d314cf73), H10 and H40 averaged **1.0759×** across 704 grid cells, with 91 slower, including 76 with an upper 95% bound below one. The worst was 0.9388×. The 430 reconstructed H40 decay patterns in two cache states averaged **1.5344×**, with 10 slower and a minimum of 0.9813×. These suites get separate numbers because their gate distributions differ. Of the 336 H40 grid cells on the new route, 335 were faster and one tied. All six slower H40 grid cells used the unchanged two-sequence fallback. The two worst H10 grid ratios tied at 8K with eight and fifteen one-token rows.

|Control|Grid|Other cases|Every loss|Output and state|
|---|---|---|---|---|
|#11021|[1,408 cells](base/grid-timing.csv)|[1,670 cells](base/other-timing.csv)|[Slower](base/losses.csv)|[Grid](base/grid-accuracy.csv) · [Other](base/other-accuracy.csv)|
|#11092|[704 cells](follow/grid-timing.csv)|[1,472 cells](follow/other-timing.csv)|[Slower](follow/losses.csv)|[Grid](follow/grid-accuracy.csv) · [Other](follow/other-accuracy.csv)|

## Why the change helps

Packing scan intervals from neighboring heads balances work across thread blocks. Independent one-token sequences run alongside the long scan. When a head retains history across several cuts, repeatedly reconstructing that history is expensive. The GPU can switch to Cake's parallel state correction on each replay. The split now uses Cake's programmatic dependent launch so its startup can overlap the probe. It waits before reading the chosen table.

On long H10 calls and eligible H40 calls the new probe spreads 512 gate reads per head across four short strips in each of 16 windows. H10 varies the position across windows, so a brief periodic reset is less likely to hide persistence. Three consecutive windows qualify for correction when they imply at least twice the threshold retention length. A borderline run needs a fourth vote. H40 retains coverage of the eight native sample positions. Through 32K it keeps Cake’s native probe and joint launch when a matching correction layout is registered or the batch includes one-token rows. For a 64K H40 batch with a slow prefix, a three-piece split moves the first boundary later. This can avoid both recovery through that prefix and a full correction of all heads. For interrupted decay the second boundary can instead fall just after the sampled region at five sevenths of the tail. Both cuts then lie within the 256-chunk recovery range of the two sampled regions. The classifier is a workload heuristic. It can still pick the slower path.

## Performance

The primary comparison uses #11021 at `57818e73`. The secondary comparison places [#11092 at 90cd2e66](https://github.com/flashinfer-ai/flashinfer/pull/11092/commits/90cd2e66fea84484bb96eb63d1c09c40d915c26e) on both sides. That change extends native long H40 correction to SM100a. Both controls use the ordinary Cake planner and its full registry with packed dispatch off. The candidate uses the same tree with the option on. Tests cover 152-SM GB200 only. A speedup under 1× is slower. Time and speedup columns are separate geometric means, so dividing the displayed times need not give the paired speedup.

### #11021

|Workload|Cells|#11021 µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H10|352|237.57|226.25|1.0499×|85|74|4|0.9388×|
|H40|352|776.84|704.58|1.1025×|6|2|0|0.9974×|
|H10 + H40|704|429.60|399.26|1.0759×|91|76|4|0.9388×|
|H20|352|420.71|391.61|1.0741×|18|11|0|0.9810×|
|H80|352|1,594.15|1,304.88|1.2213×|3|0|0|0.9987×|
|All heads|1,408|593.14|534.24|1.1101×|112|87|4|0.9388×|

The slowest relative result for H10/H40 was `A_H10_L8192_d15` with `gfi`, pre, warm L2, 62.88 → 66.94 µs, 0.9388× [0.9388, 0.9393]. The largest ratio was `A_H10_L8192_d8` with `gslow`, pre, warm L2, 339.87 → 132.77 µs, 2.5594× [2.5293, 2.5734].

|Workload|Cells|#11021 µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H10 gfi|88|191.60|189.03|1.0127×|19|17|3|0.9388×|
|H10 gsat|88|187.36|183.37|1.0214×|16|14|0|0.9669×|
|H10 gmid|88|231.70|228.38|1.0148×|17|13|1|0.9396×|
|H10 gslow|88|382.98|331.00|1.1574×|33|30|0|0.9755×|
|H40 gfi|88|679.72|640.03|1.0615×|2|0|0|0.9992×|
|H40 gsat|88|667.47|635.78|1.0499×|0|0|0|1.0000×|
|H40 gmid|88|792.29|682.11|1.1616×|2|1|0|0.9987×|
|H40 gslow|88|1,013.16|887.90|1.1411×|2|1|0|0.9974×|

|Workload|Cells|#11021 µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Original H40 patterns|860|745.37|485.80|1.5344×|10|9|0|0.9813×|
|Stress H10|184|376.71|258.76|1.4555×|31|22|0|0.9715×|
|Stress H40|952|745.36|489.11|1.5240×|10|9|0|0.9813×|
|Edges H10|68|1,149.02|486.55|2.3620×|3|2|2|0.9323×|
|Edges H40|108|1,585.31|1,105.43|1.4340×|2|2|0|0.9945×|
|Boundary H10|48|1,043.38|489.94|2.1303×|1|0|0|1.0000×|
|Boundary H40|112|1,482.54|1,195.82|1.2399×|4|4|2|0.9366×|
|Other layouts|198|87.08|87.04|1.0010×|55|22|0|0.9595×|

The lowest ratio outside the grid was `H10_L65536` with `split-heads`, pre, warm L2, 560.51 → 601.47 µs, 0.9323× [0.9309, 0.9334].

### The short H10 tradeoff

Here d8 and d15 mean eight and fifteen one-token sequences before the long sequence. These calls compete for resources with the short scan. The probe and the inactive launch also cost time. Skipping all four layouts would remove some visible losses and give up the expensive slow-decay recoveries. As a counterfactual, replacing these 64 cells by 1× would move the H10 grid mean from 1.0499× to 1.0203× and the loss count from 85 to 45.

|H10 layout|Other three profiles|Slow profile|Other cost, µs|Slow saving, µs|Slow fraction to break even|
|---|---:|---:|---:|---:|---:|
|`A_H10_L8192_d8`|0.9693×|2.3832×|+2.79|200.27|1.4%|
|`A_H10_L8192_d15`|0.9632×|2.3090×|+3.14|189.72|1.6%|
|`A_H10_L16384_d8`|0.9831×|1.6927×|+2.15|158.72|1.3%|
|`A_H10_L16384_d15`|1.0024×|1.6986×|+0.29|160.42|0.2%|

The speedup columns use geometric means. The last three columns use arithmetic differences of cell medians, weighting both Q/K and cache modes equally. For the first three profiles combined, cost is packed minus stock. For the slow profile, saving is stock minus packed. If a fraction p of requests is slow, estimated extra time is (1 − p) × cost − p × saving. The break-even percentages assume the other profiles occur equally often. They illustrate sensitivity to the workload mix. They do not predict production percentiles.

### #11092

|Workload|Cells|#11092 µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H10|352|237.66|226.62|1.0487×|89|77|5|0.9235×|
|H40|352|780.83|705.65|1.1064×|14|5|0|0.9963×|
|H10 + H40|704|430.78|399.90|1.0772×|103|82|5|0.9235×|

The slowest relative result for H10/H40 was `A_H10_L8192_d15` with `gmid`, pre, warm L2, 96.16 → 104.32 µs, 0.9235× [0.9215, 0.9288]. The largest ratio was `A_H40_L32768_d0` with `gslow`, pre, warm L2, 2,300.37 → 889.22 µs, 2.5895× [2.5839, 2.5944].

|Workload|Cells|#11092 µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|H10 gfi|88|191.18|188.64|1.0135×|18|16|4|0.9322×|
|H10 gsat|88|187.85|184.23|1.0198×|19|16|0|0.9605×|
|H10 gmid|88|231.50|228.11|1.0143×|16|15|1|0.9235×|
|H10 gslow|88|383.76|332.74|1.1540×|36|30|0|0.9739×|
|H40 gfi|88|678.84|640.44|1.0598×|1|0|0|0.9992×|
|H40 gsat|88|668.86|637.07|1.0495×|3|0|0|0.9993×|
|H40 gmid|88|791.88|682.17|1.1609×|4|3|0|0.9963×|
|H40 gslow|88|1,033.88|890.82|1.1603×|6|2|0|0.9986×|

|Workload|Cells|#11092 µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|Original H40 patterns|860|536.82|486.26|1.1040×|293|103|0|0.9947×|
|Stress H10|184|377.33|258.53|1.4602×|17|16|0|0.9766×|
|Stress H40|952|542.44|489.75|1.1076×|297|103|0|0.9947×|
|Edges H10|68|1,147.80|487.48|2.3548×|3|2|2|0.9310×|
|Edges H40|108|1,505.82|1,105.98|1.3615×|14|4|0|0.9807×|
|Boundary H10|48|1,042.48|490.89|2.1239×|3|0|0|0.9999×|
|Boundary H40|112|1,383.02|1,196.02|1.1563×|1|0|0|0.9992×|

The lowest ratio outside the grid was `H10_L65536` with `split-heads`, pre, warm L2, 562.59 → 605.60 µs, 0.9310× [0.9290, 0.9322].

## What changed since 8e45341c

|Workload|Cells|Control µs|Packed µs|Speedup|Slower|Upper CI < 1|Below 0.95×|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|#11021 H10 old|352|238.06|228.78|1.0403×|113|91|15|0.8933×|
|#11021 H10 new|352|237.57|226.25|1.0499×|85|74|4|0.9388×|
|#11021 H40 old|352|778.40|705.44|1.1035×|0|0|0|1.0000×|
|#11021 H40 new|352|776.84|704.58|1.1025×|6|2|0|0.9974×|
|#11092 H10 old|352|238.59|229.13|1.0416×|103|90|16|0.9138×|
|#11092 H10 new|352|237.66|226.62|1.0487×|89|77|5|0.9235×|
|#11092 H40 old|352|783.63|706.99|1.1083×|14|3|0|0.9950×|
|#11092 H40 new|352|780.83|705.65|1.1064×|14|5|0|0.9963×|

Earlier [standalone](../combined-standalone.csv) and [integrated](../combined-grid.csv) measurements used [8e45341c](https://github.com/i-goldberg/flashinfer/commit/8e45341cfaed66652b8ac3b2b3b607b2dbe9681e). Each speedup compares against its own paired control. The old and revised versions ran in separate allocations. Small differences between their ratios can be noise.

|Warm L2, normalized Q/K|Earlier speedup|Revised speedup|Revised control → packed, µs|
|---|---:|---:|---:|
|`H40_L16384` `burst:56:433`|0.6265×|1.3121×|749.44 → 571.25|
|`H40_L65536` `early-30`|0.6114×|1.0194×|1,503.63 → 1,474.94|
|`H40_L65536` `early-32`|0.6115×|1.0198×|1,502.11 → 1,473.41|
|`H10_L32768` `centers`|0.8254×|1.0058×|357.79 → 355.74|
|`H10_L65536` `centers`|0.7574×|3.6634×|2,464.61 → 673.42|
|`H40_L16384` `between`|1.3468×|1.3602×|505.79 → 371.36|
|`H40_L65536` `between`|0.8676×|0.9945×|1,885.10 → 1,895.38|
|`H40_L65536` `begin-33`|0.6977× (pilot)|1.0187×|1,503.65 → 1,475.33|
|`H10_L32768` `reset-62`|0.8532× (pilot)|1.0041×|357.82 → 357.42|
|`H10_L65536` `reset-62`|0.8332× (pilot)|3.3496×|2,252.99 → 672.19|

[Earlier #11021 stress and edge timings](prior/other-timing.csv) · [Earlier losses](prior/losses.csv) · [Pilot grid](pilot/grid-timing.csv) · [Pilot stress and boundary timings](pilot/other-timing.csv) · [Pilot losses](pilot/losses.csv)

The pilot used 12 paired blocks of three replays per side. The first revision missed a 33% slow prefix and periodic resets near 62% of each window. These were used for tuning. Treat the boundary suite as a regression test. The full results include both cache states for every case.

### Why retain native probes and adjust the second boundary?

The [intermediate revision](https://github.com/i-goldberg/flashinfer/commit/397c1fd753b83638167a13b1e90904b60bf85590) improved the initial cases but introduced new losses. The regular 64K split could leave a block too far from the previous reset. Also, a separate launch underperformed the native route on some mixed batches and on a registered periodic pattern. All timings for that revision are included in [the #11021 run](intermediate/base) and [the #11092 run](intermediate/follow). Use `python benchmarks/gdp_packed_results/review/results.py --intermediate` to verify them.

|Control and normalized warm case|Intermediate|Final|
|---|---:|---:|
|#11021 H40 64K `between`|0.5891×|0.9945×|
|#11021 H40 16K d15 `gslow`|0.9225×|1.1387×|
|#11092 H40 16K `period:384:0`|0.7913×|0.9986×|

## Eager workspace

The old packed path could retain the largest correction buffers on each idle stream. With the revised code the buffers go back to the PyTorch allocator after each packed eager call. The ordinary Cake eager cache is unchanged. [The two-stream experiment](eager.csv) exercises fast and slow gates, smaller subsequent batches and an exception after allocation. The last two columns below show total allocator values after dropping the final call's inputs and outputs. These totals include unrelated allocator state.

|After two idle streams|Cake correction cache, bytes|PyTorch allocated, bytes|PyTorch reserved, bytes|
|---|---:|---:|---:|
|Previous|7,682,396,160|7,682,738,688|28,582,084,608|
|Revised|0|260,608|28,582,084,608|
|Revised with #11092|0|260,608|28,582,084,608|

PyTorch can reuse reserved memory. The change does not lower peak workspace or the amount needed for a live CUDA graph. Correction storage per captured H40 call is about 472 MiB at 8K, 938 MiB at 16K, up to 1.83 GiB at 32K and 3.58 GiB at 64K. H10 at 64K needs about 933 MiB. The eager wall times in the memory experiment include Python and synchronization and are separate from the paired graph results.

## Correctness

|Control|Inputs|Max O error ratio|Max S error ratio|Max O vs cuDNN|Max S vs cuDNN|
|---|---:|---:|---:|---:|---:|
|#11021|1,540|1.05188|1.03914|0.0064176|0.0053908|
|#11092|1,440|1.05188|1.03914|0.0064176|0.0053908|
|Prior stress|656|1.03598|1.03914|0.0064176|0.0053908|
|Pilot|1,088|1.05188|1.03914|0.0064176|0.0053908|

All checks passed. Each replay must be finite, overwrite prior outputs and repeat exactly. Against an independent FP32 recurrence the candidate relative Frobenius error must stay within 1.5× the control error separately for output O and final state S. The two rightmost columns show direct relative Frobenius differences from cuDNN. Per-case tables also include maximum absolute errors. The primary run includes the 1,048,576-token H10 fallback. The secondary run includes a second grid seed for accuracy.

|Local pytest coverage|Result|
|---|---|
|#11021, packed on|68 passed, 2 skipped|
|#11021, packed off|779 passed, 23 skipped|
|#11092, packed on|70 passed|
|#11092, packed off|792 passed, 18 skipped|

The suites overlap. SM90-only API tests skip on GB200. The #11021 control also skips two parallel checkpoint tests for SM103 and SM107. Memcheck, racecheck and synccheck each reported zero errors or hazards on the packed classification kernels with both source trees. The scope is the probe, including switching between both split tables and correction. Graph tests also cover changed gates, stale lengths, live state and eager buffer lifetime.

## Measurement protocol

* Four 152-SM GB200 GPUs, one process per shard, CUDA 13.3, PyTorch 2.13.0a0. Each pair uses the same GPU and tensors. BF16 Q/K/V/output, FP32 state and accumulation, K128, V64, three updates per token, final state requested. No checkpoints or state pools.
* Standard grid from FlashInfer's GDP benchmark, 22 A/B/C layouts per local head count, four gate profiles, pre-normalized and raw Q/K, warm and cold L2. Each cell has 28 paired blocks of three timed replays per side. The 99 additional layouts use pre-normalized Q/K and `gfi`. The grid seed is 42. The accuracy-only second seed is 113.
* The 430 H40 patterns reconstruct published labels and lengths using [patterns.csv](../patterns.csv) and the benchmark input generator. They are a **subset** of the 476 H40 stress patterns. H10 has 92 stress patterns. The edge suites add 54 H40 and 34 H10 inputs. The boundary suite adds 56 H40 and 24 H10 inputs with shifted prefixes, bursts, moved slow regions or displaced resets. Stress and edges use seed 65, boundary uses 173. All use pre-normalized inputs and 30 paired blocks of four timed replays per side.
* The benchmark captures a CUDA graph for each path, warms it up and alternates ABAB and BABA. Each cold sample uses a 384 MiB flush outside the timed region. Planning, compilation and capture are excluded. Each latency is the median of timed replays. Speedup is the median of per-block control/candidate ratios. The per-cell bounds use the upstream order-statistic interval without multiple-testing adjustment. Files named `blocks-*.csv` include every block median and clock series. All reported aggregates give each cell equal weight.

## How to reproduce

Use a fresh clone of this benchmark commit including submodules, a clean JIT cache, and FlashInfer's test and build dependencies with cuDNN GDP support. The benchmark branch includes the candidate source. Verify the recorded timing ratios and confidence intervals on CPU with `python benchmarks/gdp_packed_results/review/results.py`. To collect new data, use the commands below from the checkout root. Keep the output directory outside the checkout.

```bash
set -e
export B="$PWD/benchmarks/gdp_packed_results"
export R="$B/review"
export OUT="$(mktemp -d)"
export PYTHONPATH="$PWD:$B${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_GDP_PACKED_SCAN=1
nvcc -std=c++17 -O3 -lineinfo -arch=sm_100a -Xcompiler=-fPIC \
    --shared --cudart=shared "$B/reference.cu" -o "$B/reference.so"

measure_grid() {
    local p="$1"
    local pids=()
    for i in 0 1 2 3; do
        CUDA_VISIBLE_DEVICES="$i" bash "$R/reproduce.sh" "$p" "$OUT" "$i" &
        pids+=("$!")
    done
    for pid in "${pids[@]}"; do wait "$pid"; done
    python "$R/results.py" --source "$OUT" --label "$p"
}

test_candidate() {
    export CUDA_VISIBLE_DEVICES=0
    python -m pytest -q tests/cpu/gdp/test_cake_gdp_packed_plan.py \
        tests/cpu/gdp/test_cake_gdp_package_data.py tests/gdp/test_cake_gdp_packed_scan.py \
        tests/gdp/test_cake_gdp_checkpoints.py
    FLASHINFER_GDP_PACKED_SCAN=0 python -m pytest -q tests/cpu/gdp/ \
        tests/gdp/test_cake_gdp_prefill_api.py tests/gdp/test_cake_gdp_prefill_zx_route.py \
        tests/gdp/test_cake_gdp_checkpoints.py
    python "$R/memory.py"
    for tool in memcheck racecheck synccheck; do
        compute-sanitizer --tool "$tool" --target-processes application-only \
            --kernel-name kns=classify --error-exitcode 71 python "$R/check_probe.py"
    done
    unset CUDA_VISIBLE_DEVICES
}

test_candidate
measure_grid base

# Use a disposable checkout for this local comparison merge.
git fetch https://github.com/flashinfer-ai/flashinfer.git refs/pull/11092/head
git merge --no-edit --no-ff 90cd2e66fea84484bb96eb63d1c09c40d915c26e
test_candidate
measure_grid follow
```

Each process sees one 152-SM SM100a GPU. A single GPU can run all four shards sequentially by replacing the background commands in `measure_grid` with four foreground invocations on device 0. Run every shard once. The checksums in [base.sha256](base.sha256) and [follow.sha256](follow.sha256) pin all relevant files, including the unmodified FlashInfer benchmark. Retain the pinned #11092 commit if the branch moves.

For the old memory control, use a separate checkout of `8e45341cfaed66652b8ac3b2b3b607b2dbe9681e` with submodules initialized. Keep `B` and `R` pointing to the benchmark sources above. From that old checkout, run `CUDA_VISIBLE_DEVICES=0 FLASHINFER_GDP_PACKED_SCAN=1 PYTHONPATH="$PWD:$B" python "$R/memory.py" --retain`. For the old synthetic stress comparison, use the same checkout with `study.py --suites stress edges` and the four shard numbers. Name the outputs `prior0.jsonl` through `prior3.jsonl` and use `--label prior` when exporting. Sharding can change which card runs a given case.

To reproduce the exploratory pilot, start from a separate copy of this benchmark revision before the #11092 merge. Apply [pilot.diff](pilot.diff) with `git apply --unidiff-zero "$R/pilot.diff"` and run `measure_grid pilot`. This intermediate probe used fixed sub-window centers with no cut-aligned sample. The pilot is archived separately and is excluded from the reported final speedups.
