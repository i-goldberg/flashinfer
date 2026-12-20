# Packed GDP scans with slow-decay correction on GB200

[Implementation 8e45341c](https://github.com/i-goldberg/flashinfer/commit/8e45341cfaed66652b8ac3b2b3b607b2dbe9681e) · [FlashInfer #11132](https://github.com/flashinfer-ai/flashinfer/pull/11132) · [Comparison revision of #11092](https://github.com/flashinfer-ai/flashinfer/pull/11092/commits/90cd2e66fea84484bb96eb63d1c09c40d915c26e)

## What changed

Packing intervals from neighboring heads into one grid shortens the longest block's work. Short sequences can run alongside the long scan. A split saves time when the previous state fades quickly. When a head retains state across many splits, blocks have to recover much of the same history. Switching to Cake's parallel state correction avoids repeating that work. Conversely, correcting an entire batch for an isolated slow sample can cost more than the packed split.

The GPU samples the current gates on every CUDA graph replay. For H40 over 8,192–32,768 tokens it uses Cake's native probe and reuses the registered multi-item correction layout when available. For H10 at 32K or 64K and H40 at 64K it samples 16 windows of 32 tokens per head, counting runs of three or six, respectively, on the same head. Short H10 batches have a separate boundary check. The 64K layouts include batches with a singleton prefix and 65,536 total tokens. The changes retain BF16 Q/K/V/output and FP32 state and accumulation. The cut points can change rounding.

**Costs and scope.** The option defaults off. The packed route requires 152-SM SM100a, ordinary dense disjoint FP32 state buffers, explicit gates and eligible layouts. Other cases keep the normal planner, including checkpoint and pool calls. Even a fast replay reserves space for both branches. Correction storage per captured call for H40 is approximately 472 MiB at 8K, 938 MiB at 16K, up to 1.83 GiB at 32K and 3.58 GiB at 64K. H10 needs about 933 MiB at 64K. Count live graph calls when sizing a deployment.

## Direct comparison with #11092

Both sides use all six implementation files from `90cd2e66` over the common base `57818e73`. The only dispatch difference is the packed option, off for the baseline and on for the candidate. The baseline keeps its full native registry. #11092 adds native H40 slow-decay handling on SM100a, including the device tested here. Its 148-SM-specific three-way split is hardware guarded. H10 and H40 at 64K use whatever #11092 selects on this GB200. This comparison excludes checkpoint writes and does not measure 148-SM GPUs.

|Workload|Cells|#11092 µs|Packed + correction µs|Speedup|Slower|Upper CI < 1|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|
|H10|352|238.59|229.13|1.0416×|103|90|0.9138×|
|H40|352|783.63|706.99|1.1083×|14|3|0.9950×|
|All|704|432.39|402.48|1.0745×|117|93|0.9138×|

[All paired times](combined-grid.csv) · [Errors, seed 42](combined-grid-errors.csv) · [Errors, seed 113](combined-grid-errors-113.csv)

The 44 layouts include H10 and H40, long tails at 8K, 16K, 32K and 64K, 0/1/4/8/15 singletons, initial state, and the two-sequence batch. Each runs four gate distributions, normalized Q/K and raw Q/K with in-kernel normalization, warm and cold L2. We include all fallbacks. The lowest ratio was `A_H10_L8192_d15` with `gfi`, pre and cold L2, 68.35 → 76.56 µs, 0.914× [0.893, 0.914]. The highest was `A_H40_L32768_d0` with `gslow`, pre and warm L2, 2,319.76 → 890.10 µs, 2.608× [2.602, 2.611].

|Workload|Cells|#11092 µs|Packed + correction µs|Speedup|Slower|Upper CI < 1|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|
|H10 gfi|88|192.04|191.05|1.0061×|17|16|0.9138×|
|H10 gsat|88|188.29|186.23|1.0110×|20|14|0.9317×|
|H10 gmid|88|232.50|230.91|1.0072×|19|16|0.9404×|
|H10 gslow|88|385.42|335.51|1.1490×|47|44|0.9704×|
|H40 gfi|88|681.65|642.80|1.0603×|2|0|0.9988×|
|H40 gsat|88|671.97|638.90|1.0517×|2|0|0.9992×|
|H40 gmid|88|796.07|684.74|1.1623×|3|1|0.9976×|
|H40 gslow|88|1,034.13|888.39|1.1642×|7|2|0.9950×|

|Workload|Cells|#11092 µs|Packed + correction µs|Speedup|Slower|Upper CI < 1|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|
|H10 warm|176|235.02|225.67|1.0416×|53|46|0.9144×|
|H10 cold|176|242.21|232.64|1.0417×|50|44|0.9138×|
|H40 warm|176|779.86|703.19|1.1091×|7|1|0.9952×|
|H40 cold|176|787.41|710.80|1.1076×|7|2|0.9950×|

## Slow heads and boundary cases

|Workload|Cells|#11092 µs|Packed + correction µs|Speedup|Slower|Upper CI < 1|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|
|Stress H10|184|377.18|261.30|1.4431×|87|74|0.9629×|
|Stress H40|952|542.21|489.86|1.1070×|214|70|0.9946×|
|Edges H10|68|1,149.64|514.22|2.2360×|12|11|0.7597×|
|Edges H40|108|1,502.42|1,132.85|1.3261×|12|7|0.6098×|

The two stress sets use normalized Q/K, zero initial state and seed 65. H10 covers 23 decay patterns at four lengths. H40 covers the [430 patterns](patterns.csv) from the #11021 reconstruction plus those 23 patterns at 13,312 and 21,504. Each input has two cache conditions. The stress and edge sets are kept separate from the standard grid. Some cases exercise the same work on both sides.

|Workload|Cells|#11092 µs|Packed + correction µs|Speedup|Slower|Upper CI < 1|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|
|H10 one forced slow head|16|461.96|286.42|1.6151×|9|8|0.9843×|
|H10 mixed|8|274.68|276.41|0.9919×|6|5|0.9801×|
|H10 first 75% slow|8|1,310.47|286.58|4.5719×|0|0|3.6779×|
|H10 last 75% slow|8|1,284.07|286.36|4.4856×|0|0|3.5441×|
|H10 alternating heads|8|341.11|318.53|1.0707×|0|0|1.0184×|
|H40 one forced slow head|136|548.85|548.44|1.0009×|33|16|0.9946×|
|H40 mixed|30|576.81|507.02|1.1372×|12|3|0.9973×|
|H40 first 75% slow|30|521.32|520.76|1.0008×|12|5|0.9959×|
|H40 last 75% slow|30|521.07|520.70|1.0008×|13|6|0.9959×|
|H40 alternating heads|30|461.38|355.89|1.2966×|0|0|1.1513×|

* H10 at 64K with one slow head (`one:0`, warm) measured 4,681.63 → 677.66 µs, 6.917× [6.903, 6.929]. The lowest H10 stress ratio was `H10_L65536` with `slow`, pre and warm L2, 571.26 → 593.76 µs, 0.963× [0.961, 0.964].
* H40 at 32K with `mixed` gates (warm) measured 2,378.06 → 890.30 µs, 2.670× [2.667, 2.672]. At 16K with `one:0` it measured 568.74 → 568.70 µs, 1.001× [1.000, 1.003]. The lowest H40 stress ratio was `H40_L10240` with `one:0`, pre and warm L2, 372.13 → 374.18 µs, 0.995× [0.995, 0.997].
* The lowest H10 edge ratio was `H10_L65536` with `centers`, pre and warm L2, 2,462.37 → 3,240.86 µs, 0.760× [0.759, 0.760]. The lowest H40 edge ratio was `H40_L65536` with `early-30`, pre and cold L2, 1,496.58 → 2,454.02 µs, 0.610× [0.609, 0.610].

[H10 stress](combined-stress10.csv) · [Errors](combined-stress10-errors.csv) · [H40 stress](combined-stress40.csv) · [Errors](combined-stress40-errors.csv) · [H10 edges](combined-edge10.csv) · [Errors](combined-edge10-errors.csv) · [H40 edges](combined-edge40.csv) · [Errors](combined-edge40-errors.csv)

### How sensitive is sampling?

The [first pass](https://github.com/i-goldberg/flashinfer/commit/38bcff904c4731397a8c83b302cde6b9ef62981a) used eight 64-token windows for the long probe. It measured 1.0740× across 704 standard timings. On H40 at 64K, setting only the sampled windows to fast decay (`between`, warm) gave 1,870.69 → 3,141.49 µs, 0.595× [0.595, 0.596]. The revised probe spends the same sample budget across 16 shorter windows. On the same input it measured 1,870.78 → 2,144.96 µs, 0.873× [0.872, 0.873]. Moving the resets directly onto the new windows (`centers`) gave 2,969.54 → 2,419.62 µs, 1.227× [1.227, 1.228]. Moving them by half a stratum (`shifted`) gave 4,404.90 → 2,145.22 µs, 2.052× [2.051, 2.054]. Sparse samples cannot guarantee the fastest route on every gate sequence.

The edge sets also test prefix and suffix lengths around the thresholds, one run spanning the middle, votes split across heads and H40 at 64K. The first pass omitted seven added adversarial patterns at each of the three revised head-count and length combinations. It has 1,974 paired timings and 1,339 checks. Its raw results use the `eight-` prefix. The revised run has 2,016 paired timings and 1,360 checks. Its files use `combined-`.

## Standalone on the #11021 merge

This run uses the same candidate against Cake in `57818e73`, without the follow-up. It covers all 88 upstream layouts including H20 and H80. The option uses Cake's existing SM100a generator to construct a correction layout if no native entry matches.

|Workload|Cells|Stock µs|Packed + correction µs|Speedup|Slower|Upper CI < 1|Worst|
|---|---:|---:|---:|---:|---:|---:|---:|
|H10|352|238.06|228.78|1.0403×|113|91|0.8933×|
|H20|352|421.49|392.12|1.0749×|19|9|0.9810×|
|H40|352|778.40|705.44|1.1035×|0|0|1.0000×|
|H80|352|1,594.55|1,300.05|1.2263×|0|0|1.0010×|
|All|1,408|594.06|535.57|1.1091×|132|100|0.8933×|

[Timings](combined-standalone.csv) · [Errors](combined-standalone-errors.csv) · [Adjacent layouts](combined-adjacent.csv) · [Adjacent errors](combined-adjacent-errors.csv)

The lowest ratio was `A_H10_L8192_d8` with `gfi`, raw and warm L2, 86.66 → 96.19 µs, 0.893× [0.884, 0.901]. The highest was `A_H10_L8192_d8` with `gslow`, pre and cold L2, 340.45 → 135.97 µs, 2.489× [2.467, 2.504]. On the 99 additional batches the measured ratio across both caches was 1.0008×, including 37 point losses. The packed H40 planner now includes intermediate tail lengths.

## Measurement and accuracy

One idle NVIDIA GB200 per comparison, 152 SMs, CUDA 13.3, PyTorch 2.13.0a0, cuDNN frontend 1.34.0, backend 92801. Three updates per token, K=128 and V=64. Independent suites ran concurrently on separate devices. Each pair shares inputs, outputs of the same shape, cache treatment and GPU. The timed CUDA graphs compute output and final state. Compilation, host planning, capture, validation and cache eviction are outside the events. The standard grid and adjacent cases use five warm-up replays and 28 paired blocks of three timed replays per side. Stress and edge cases use ten warm-ups and 30 paired blocks of four. Within a pair the order reverses every two blocks. Cold L2 uses a 384 MiB flush.

For each cell, time is the median over timed replays for that side. Speedup is the median of paired ratios of block medians. The 95% interval uses the upstream order statistics. Summary times and speedups are separate geometric means with one vote per cell. "Slower" counts point estimates below one. "Upper CI < 1" counts cells with an upper confidence limit below one. Sampled SM clocks across the direct tests were 2,062 MHz median, 1,680–2,062 MHz. The standalone sweeps recorded 2,062 MHz median, 1,785–2,062 MHz.

The independent FP32 recurrence checks both output and final state. Each candidate relative Frobenius error must be at most 1.5 times the corresponding baseline error on that input. Every captured result is checked for finiteness and bitwise stability on replay. Error tables also contain maximum absolute errors and direct comparisons against cuDNN. Both grid seeds cover the same layouts. The standalone sweep includes a 1M-token H10 fallback.

* Against #11092, 1,360/1,360 passed. Worst output and state error ratios were 1.0519 and 1.0391. Maximum direct relative L2 differences from cuDNN were 0.0064176 and 0.0053908.
* Against the merge, including adjacent layouts, 804/804 passed. Worst output and state error ratios were 1.0519 and 1.0071. Maximum direct relative L2 differences from cuDNN were 0.0060982 and 0.0049127.

|Test invocation|Result|
|---|---|
|Integrated with packed enabled, planner, package, graph and checkpoint tests|69 passed|
|Integrated with packed disabled, CPU GDP, prefill API, routing and checkpoint tests|792 passed, 18 skipped|
|Integrated, packed graph tests repeated|35 passed|
|Standalone with packed enabled, planner, package, graph and checkpoint tests|67 passed, 2 skipped|
|Standalone with packed disabled, CPU GDP, prefill API and routing|758 passed, 21 skipped|

The invocations overlap. Compute Sanitizer memcheck, racecheck and synccheck were run separately on the custom probe kernels with [probe_check.py](probe_check.py). All three reported zero errors or hazards. The sanitizer run covers the probes only.

## Reproduce

Use a fresh clone of this benchmark branch with submodules initialized and FlashInfer's build and test dependencies available, including cuDNN GDP support. Ensure no prebuilt JIT cache masks local changes. The benchmark branch includes the PR source and this results directory. Use one visible 152-SM GB200. Each command creates a new output directory. The runner checks the six comparison files against the indicated Git object and builds the independent reference beside `oracle.py`.

```bash
D=benchmarks/gdp_packed_results
export CUDA_VISIBLE_DEVICES=0
python "$D/verify.py"
bash "$D/reproduce_combined.sh" standalone results-standalone
git fetch https://github.com/flashinfer-ai/flashinfer.git refs/pull/11092/head
git merge --no-edit --no-ff 90cd2e66fea84484bb96eb63d1c09c40d915c26e
bash "$D/reproduce_combined.sh" integrated results-combined
```

Use a disposable clone for the local merge. The pinned comparison commit must be available even if the pull request has advanced. For a quick direct check in the integrated checkout, use the same reference build and environment as in the runner, then run `python "$D/compare_11092.py" --heads 10 --suite pilot --out sample.jsonl`. Use `--check` with a different output file to check the reference. The small pilot suite is a convenience subset.

[verify.py](verify.py) needs only the Python standard library. It recomputes paired ratios and confidence intervals from the exported block medians, checks case counts and verifies the relative error criterion. The `*-blocks-H*-*.csv` files contain paired block medians and sampled clocks. [compare.py](compare.py) captures the public API with the option off and on. [compare_11092.py](compare_11092.py) applies the patterns and delegates measurement to the same code. [oracle.py](oracle.py) and [reference.cu](reference.cu) implement the independent reference. The eight-window pilot can be reconstructed using the code at `38bcff90`, the same six comparison files and the subset of edge cases listed in its CSV files.
