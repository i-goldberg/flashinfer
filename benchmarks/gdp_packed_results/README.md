# GDP prefill on NVIDIA GB200

**[Current results and reproduction instructions](COMBINED.md)** cover packed scans with slow-decay correction against #11092 and against the #11021 merge. The sections below retain earlier results for comparison.

## Earlier versions

The benchmark code and tables live on a separate branch of the fork. The guarded kernel change is [64e94377](https://github.com/i-goldberg/flashinfer/commit/64e9437786619235eb46f26221c242abacbb6dbf). It is based on [57818e73](https://github.com/flashinfer-ai/flashinfer/commit/57818e73e68d832ec8c9e21be8fb69e5d314cf73), the merge of [FlashInfer #11021](https://github.com/flashinfer-ai/flashinfer/pull/11021).

All inputs are synthetic. Each comparison runs on one GB200 with 152 SMs. The runs use the PyTorch 26.06 image, torch 2.13.0a0, CUDA 13.3, cuDNN frontend 1.34.0 and backend 92801. Independent sweeps ran on separate GPUs. Each pair or group of graphs shared its GPU, tensors, cache protocol and timing loop. The operation produces the full BF16 output and a separate FP32 final state. No checkpoint writes or model throughput measurements are included.

## Results against the #11021 merge

The first run used [92cfd21e](https://github.com/i-goldberg/flashinfer/commit/92cfd21e61dcd6e0a666a6daeec9b75a3c3c7e66). The next commit adds a host-side check to preserve any matching native H40 correction route. There are no matching classes on the 152-SM SM100a at this base revision. Neither the device programs nor the selected schedules changed on this baseline.

|Standard grid|Cases|Stock µs|Packed µs|Stock / packed|Losses|Clear losses|
|---|---:|---:|---:|---:|---:|---:|
|H10|352|239.03|228.53|1.0461×|80|67|
|H20|352|421.85|392.94|1.0740×|17|8|
|H40|352|779.83|704.23|1.1073×|9|0|
|H80|352|1,600.22|1,308.70|1.2224×|11|1|
|All|1,408|595.59|536.36|1.1105×|117|76|

The columns summarize geometric means across cells. The largest improvement was H10 at 8,192 tokens with eight singleton rows, pre-normalized `gslow` and warm L2. It took 331.17 → 136.61 µs, 2.436× [2.423, 2.461]. The largest regression was H10 at 8,192 with 15 singletons, pre-normalized `gfi` and cold L2. It took 68.34 → 76.83 µs, 0.894× [0.890, 0.916]. These results include 32 cells that use the regular planner on both sides.

[All 1,408 timings](merged-grid.csv) · [Seed 42 accuracy](merged-accuracy-42.csv) · [Seed 113 accuracy](merged-accuracy-113.csv). Each seed passed 705/705. Across the two seeds the worst ratios of relative error to the stock error against FP32 were 1.052 for output and 1.008 for final state.

### H40 on the gate patterns in #11021

|Length|Cases|Stock µs|Packed µs|Transferred µs|cuDNN µs|Stock / packed|Stock / transferred|Faster policy by count, packed / transferred|
|---|---:|---:|---:|---:|---:|---:|---:|---:|
|8,192|23|424.78|293.86|300.47|398.36|1.446×|1.414×|4 / 19|
|16,384|154|942.01|906.46|551.63|744.94|1.039×|1.708×|18 / 136|
|32,768|23|1,321.65|1,136.56|899.11|1,430.89|1.163×|1.470×|13 / 10|
|All three lengths|200|893.70|817.31|544.13|747.24|1.093×|1.643×|35 / 165|
|Other lengths, packed falls back|230|629.29|630.91|442.29|632.80|0.997×|1.423×|11 / 219|
|All lengths|430|740.81|711.63|487.04|683.67|1.041×|1.521×|46 / 384|

Results depend on the gate distribution. The 16,384-token group contributes 154 of the 430 cases. With one persistent head at this length the regular split repeats substantial work. For `one:0`, stock took 1,150.62 µs, packed 1,170.87 µs and the transferred policy 564.67 µs. For `fi` the same order was 354.56, 320.42 and 329.13 µs. Across all 64 `one:*` cases the transferred policy won every pair against packed. At 8,192 tokens the packed route beat stock on all 23 patterns and won four comparisons with the transferred policy. A few large gains outweighed the small losses there.

Packed lost to stock in 91 of 200 selected cases. The worst was 0.636× at 16,384 with `burst:56:433`, 748.47 → 1,177.61 µs. The other 230 cases ran the same stock code on both sides and produced identical outputs and states. Including these repeat timings gives 266 / 430 point estimates below one. The transferred policy lost to stock in 14 / 430. Its declared correction workspace is 489.25, 937.75 and 1,869.25 MiB at 8K, 16K and 32K, respectively. Packed uses 472.00 MiB at 8K and no correction workspace at 16K or 32K.

[All 430 timings](h40.csv) · [All 430 errors](h40-accuracy.csv) · [Control implementation](compare_11021.py). The largest packed error ratios versus stock against FP32 were 1.0175 for output and 1.0160 for state, rounded up.

### Repeat on the guarded head

[Guarded grid](guarded-grid.csv) · [Accuracy seed 42](guarded-accuracy-42.csv) · [Accuracy seed 113](guarded-accuracy-113.csv) · [Adjacent batches](guarded-extended.csv) · [Adjacent errors](guarded-extended-accuracy.csv)

The repeat on [64e94377](https://github.com/i-goldberg/flashinfer/commit/64e9437786619235eb46f26221c242abacbb6dbf) used the same 1,408 cells and timing procedure. Both 705-case accuracy tables were identical to their corresponding first runs. On the adjacent layouts, the option fell back in every case, giving 1.0003× over 198 timings and 99/99 reference passes. Median sampled SM clocks were 2,062 MHz for every sweep. The observed range was 1,665–2,062 MHz for the repeat, 2,047–2,062 MHz for the native follow-up and 2,062 MHz for H10 stress.

|Heads|Stock µs|Packed µs|Stock / packed|Slower|Clear losses|Clear losses in both runs|
|---|---:|---:|---:|---:|---:|---:|
|10|237.64|227.74|1.0438×|86 / 352|73|65|
|20|421.43|391.93|1.0751×|18 / 352|10|8|
|40|780.69|703.78|1.1092×|7 / 352|0|0|
|80|1,610.91|1,313.78|1.2254×|4 / 352|0|0|
|All|595.73|535.99|1.1113×|115 / 1,408|83|73|

All seven H40 point losses were two-sequence fallback cases. The slowest relative result came at H10 and 8K with eight singletons, raw Q/K, cold L2 and `gfi`, 92.67 → 101.41 µs or 0.899× [0.897, 0.914]. The largest gain was the same batch under pre-normalized `gslow` and warm L2, 331.31 → 132.70 µs or 2.497× [2.482, 2.510].

### Native SM100a follow-up

[FlashInfer #11092 at 90cd2e66](https://github.com/flashinfer-ai/flashinfer/pull/11092) adds a native SM100a route. Its public measurements use a 148-SM B200. Its host and native planners also emit correction schedules at 152 SMs. We tested the unmodified implementation files from that commit overlaid on the guarded PR branch. No checkpoint writes. Its SM100a three-way split in the probe is guarded by a 148-block grid. The 152-SM experiment measures the route selected on this device.

The [476 cases](h40-native.csv) use the original 430 patterns plus the 23 basic patterns at each of 13,312 and 21,504 tokens. Seed, cache, graph ordering, block sampling and per-case references follow the H40 experiment above. To separate policies on identical data the first two captures omit the new SM100 H40 long-sequence classes from the route registry. This gives the regular split and the packed schedule, including stock fallback on the other lengths. The third capture enables the unmodified native registry with packed off. A separate untimed call enables both options and checks that it preserves the native output and state bit for bit. The fourth capture runs cuDNN. [All numerical errors](h40-native-accuracy.csv) and the block files accompany the results. The supplemental tables are provided as measurements with an offline verifier. The executable runners in this archive cover the standard grid and #11021.

|Cases on this GB200|Count|Stock µs|Packed µs|Native µs|Stock / packed|Stock / native|Native wins vs packed|
|---|---:|---:|---:|---:|---:|---:|---:|
|Original #11021 set|430|740.83|711.82|536.86|1.041×|1.380×|314|
|Lengths where packed applies|200|895.68|822.15|583.75|1.089×|1.534×|164|
|One forced slow head|68|1,102.97|1,087.98|548.23|1.014×|2.012×|68|
|Full follow-up set|476|740.83|714.54|542.35|1.037×|1.366×|344|

The native route won all 68 one-head pairs, but it lost to stock in 122/476 and to cuDNN in 28/476. At 32K with mixed gates it took 2,367.89 µs versus 1,021.33 µs stock and 882.08 µs packed. At 16K with head 0 slow it took 570.78 µs versus 1,153.92 µs stock and 1,156.68 µs packed. With both changes present, native dispatch took precedence and all 476 output and final-state pairs agreed bit for bit with native alone. Both policies passed the relative-error criterion against the independent FP32 recurrence in all 476 cases.

### H10 gate stress test

The [92 H10 cases](h10-stress.csv) apply the 23 basic no-checkpoint H40 patterns to 10 heads at 8K, 16K, 32K and 64K. The last-head case moves from head 39 to head 9. The same zero initial state, seed 65, normalized Q/K and warm-cache timing protocol apply. There are three graphs per input. [All 92 checks](h10-stress-accuracy.csv) passed against the FP32 recurrence.

|Length|Stock / packed|Slower than stock|
|---|---:|---:|
|8,192|1.2010×|16 / 23|
|16,384|1.2675×|14 / 23|
|32,768|1.0092×|3 / 23|
|65,536|0.9999×|7 / 23|
|All|1.1133×|40 / 92|

A few large gains lift the mean. The 16K case with head 0 slow for the first three quarters took 933.98 → 204.69 µs, 4.563×. The worst regression, mixed gates at 64K, took 577.82 → 694.14 µs, 0.833×. The eight cases with one forced slow head averaged 0.997× over stock. At 64K with head 0 forced slow, stock and packed took 4,687.73 and 4,628.04 µs versus 652.18 µs for cuDNN. The 92-case stress result should be kept separate from the broad H10 grid.

## How to reproduce the earlier version

For this section use benchmark commit `720196efa30f568511f756ee1d8dc8b4c0c7db55`.

Use this benchmark branch with the FlashInfer development environment and submodules installed. Run from the checkout root, with no prebuilt JIT cache taking precedence over the checkout. Avoid concurrent work on the selected GPU. Compiling the independent reference requires nvcc.

```bash
D=benchmarks/gdp_packed_results
export CUDA_VISIBLE_DEVICES=0
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLASHINFER_GDP_PACKED_SCAN=1
nvcc -std=c++17 -O3 -lineinfo -arch=sm_100a -Xcompiler=-fPIC --shared --cudart=shared "$D/reference.cu" -o "$D/reference.so"
python "$D/compare.py" --out grid.jsonl
python "$D/compare.py" --check --out check42.jsonl
python "$D/compare.py" --check --seed 113 --out check113.jsonl
python "$D/compare_11021.py" --out match.jsonl
python "$D/compare.py" --extended --gates gfi --modes pre --out extended.jsonl
python "$D/compare.py" --extended --gates gfi --modes pre --check --out extra-check.jsonl
```

Run `python benchmarks/gdp_packed_results/verify.py` with Python 3.11+ to recompute the reported ratios, per-cell confidence intervals and error checks from the published CSVs without a GPU. The timing scripts produce JSON Lines on a fresh run. Reference source formatting and include order follow the repository's clang-format hook.

## What was timed

All tests use K=128, V=64, three Householder updates per token, BF16 Q/K/V and output, linear FP32 gates, beta and FP32 state. The benchmark reuses the upstream workload generator and CUDA graph helpers. For each input it captures separate graphs with the packed flag off and on, and checks which planner ran. Compilation, graph capture, host planning, input generation, the reference and cache eviction are outside the timing window. Every timed sample is a full GPU graph replay measured with CUDA events.

* **Standard grid.** Use the 88 A/B/C batches in `benchmarks/bench_gdp_prefill.py`. A has 0, 1, 4, 8 or 15 initial-state singletons, then a zero-state sequence targeting 8,192, 16,384, 32,768 or 65,536 tokens, capped at 65,536 total. B is a single 65,536-token sequence with initial state. C has lengths 36,864 and 28,672. H is 10, 20, 40 or 80. Combine four upstream decay distributions (`gfi`, `gsat`, `gmid`, `gslow`), pre-normalized or raw Q/K, and warm or cold L2. Raw includes the same in-kernel normalization option on each side. Cold zeroes a separate 384 MiB buffer before each sample. Five warmup replays, 28 pairs of three timed replays per side, reversing the order every two pairs. Seed 42. Times are medians over samples.
* **H40 pattern sweep.** [patterns.csv](patterns.csv) lists all 430 length and gate combinations from the no-checkpoint table in [#11021](https://github.com/flashinfer-ai/flashinfer/pull/11021). One zero-state sequence, normalized Q/K, seed 65, warm L2. The gate recipes are reconstructed from the public description. Random tensors need not be bitwise identical to the authors' run. The four methods use identical inputs here. Each graph has ten warmup replays. We rotate the order for 30 blocks of four timed replays per method. Times are medians of block medians.
* **Ratios.** Within each case the reported speedup is the median of paired block-median ratios, so it can differ slightly from the quotient of the two displayed times. Larger than one favors the denominator. Aggregate speedups are equal-weight geometric means. Per-case 95% intervals follow the upstream order-statistic calculation without multiplicity adjustment. A loss has point estimate below one, a clear loss has upper interval endpoint below one. Block files include the block medians in microseconds and sampled SM clocks in MHz. `None` means no clock reading was available.
* **Precision.** [reference.cu](reference.cu) advances each state row sequentially in FP32, independent of the Cake and cuDNN implementations. The standard checks compare relative Frobenius and maximum absolute errors on output and final state against this recurrence and directly against cuDNN. Each candidate relative error must stay within 1.5 times stock's error against FP32 for that tensor. The 705th case on each seed is an H10 1,048,576-token slow-decay fallback. The H40 sweep records all four methods against FP32.

## Interpreting the H40 controls

**Stock** runs the merged SM100a planner. **Packed** runs the proposed SM100a planner when the shape qualifies and otherwise uses stock. **Transferred** is a benchmark-only port of the 152-SM SM103a policy to the same GB200. It takes the merged planner's descriptor tables, bounds and flags, verifies launch metadata, uses the SM100a counterpart of the split kernel, and runs the shared correction kernel. The benchmark retargets the probe's architecture check for the three-way split to SM100a in a separate JIT module with its own launcher cache. All changes are local to capture of the transferred graph. **cuDNN** is the fused reference backend.

The transfer answers what the other scheduling policy does on this hardware. It cannot predict absolute GB300 or SM107a speed. The comparison omits checkpoint mode, where #11021 can specialize an isolated slow head. The packed option delegates checkpointed calls to the existing code. Workspace columns count declared correction state and tile storage only. They exclude the split workspace, inputs, allocator overhead and graph pools.

## Earlier results

The tables below predate the rebase. These runs used [78157a9d](https://github.com/flashinfer-ai/flashinfer/commit/78157a9d6116d75ba0a55915d4dcaffabbcf6ddf) as the pinned baseline except for the direct ablations. They are kept for repeatability and to expose regressions. See the [combined comparison](COMBINED.md) for the latest results.

|Files|Coverage|
|---|---|
|[main](main.csv), [repeat](repeat.csv)|Two runs of the in-tree version before rebasing, 1,408 cells each. Geomeans 1.10946× and 1.11201× with 129 and 113 losses.|
|[accuracy-42](accuracy-42.csv), [accuracy-113](accuracy-113.csv)|705 checks per seed on that version.|
|[extended](extended.csv), [extended-accuracy](extended-accuracy.csv)|99 additional, unselected batches from the upstream union plus extras. Warm and cold timing, pre-normalized `gfi` only.|
|[pilot](pilot.csv), [pilot-errors](pilot-errors.csv)|Earlier serial-prefix pilot, 224 timings with 14 pairs and 112 accuracy checks.|
|[main-profile](main-profile.csv), [pilot-profile](pilot-profile.csv)|Four additional graph pairs for each version from FlashInfer's timing helper. CUPTI Python was unavailable to the helper, which fell back to CUDA events.|
|[prototype](prototype.csv), [prototype-repeat](prototype-repeat.csv)|Standalone prototype with its own prefix launcher. 1,408 cells per run.|
|[prototype-errors-42](prototype-errors-42.csv), [prototype-errors-113](prototype-errors-113.csv)|Independent prototype checks, 705 per seed.|
|[prototype-ablation-42](prototype-ablation-42.csv), [prototype-ablation-113](prototype-ablation-113.csv)|Direct earlier versus revised prototype, 240 affected comparisons per seed, with the earlier prototype in `base_us` and the revised one in `candidate_us`.|
