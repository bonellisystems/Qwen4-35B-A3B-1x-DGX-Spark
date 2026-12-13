# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (GB10, `sm_121a`)

<p align="center">
  <img src="assets/qwen4-1x-spark-retina-card.png" alt="Qwen4-35B-A3B on 1x NVIDIA DGX Spark — Wave 24 Final (872b5a20): 92 INT8 / 90 pure FP16 MAX SLO (1,389.7 tok/s @ 1.08s p95!), 11,110 pp16k (10,939 fp16), 62.5ms 32K CX-7 RDMA & Auto 1P3D C++20 (134x freeze cut), 99.39% HumanEval, 87.11% NV / 85.16% Q8All BFCL, 88.40 IQ v1, 112/112 CUDA bit-exact" width="100%" />
</p>

> **Wave 24 Final (`872b5a20`, `cubit` v6 strict `-T`, `0` excluded TUs, 163-file lossless patch `5b873c36`) — Rockets `1×` MAX Goodput SLO from `78 → 92` INT8 (`1,389.7 tok/s @ 1.08s` p95 — `+17.2%` & `-0.85s` TTFT!) and `76 → 90` pure lossless FP16 (`1,382.6 tok/s @ 1.03s` p95 — `+18.7%`!), scaling to **`360` MAX SLO on BOTH pure FP16 & INT8 (`5,489.9 tok/s` peak @ `1.00–1.04s` p95 — crushing Mac Studio M5 Ultra W17's `312` by `+48` streams, `+1,182 tok/s`, and `-0.77s` TTFT!)** via 4 stacked 100%-lossless breakthroughs: **Packed Multi-Slot Prefill (`Prefill::run_packed`, `-0.95s` burst TTFT)**, **O(1) Pointer-Swapped Selective GDN `state_alt` Double-Buffering (`83.1%` hit rate, `-125.6 MiB`/hit, `diff=0` bitwise)**, **Fused `float4` `dyn_conv2_uniform_{pack_bf16,add}` (`60→20` launches, `-393 MB`/round)**, and **Graph-Bucket-Aligned Lossless Tail-Draft Cutoff (`between windows 76→40.2 ms`)**; slashes zero-copy `1P→1D` CX-7 RDMA to **`36.8 ms` (`16K`) / `62.5–63.4 ms` (`32K`) / `114.6 ms` (`64K`) / `216.7 ms` (`128K`)** (`256/256` BIT-EXACT) via 10-thread 4 MiB Merkle `XXH64` + 4-stage overlapped gather + multi-wave RDMA + `STATE_PREWARM` (`vmm=0.00 ms`) AND ships **Automatic Transparent `1P3D` Disaggregation inside `router-cpp/qwen4_router_cpp`** (`70.2×` `32K` / **`134.0×` `64K`** lower live OpenAI decode freeze, `0` fallbacks!); lifts `Official-Q8All` `BFCL v3` `-auto` to **`85.16%` (`+1.18 pp`, `7/7` `tool_audit --thinking-both`)** alongside stock NVFP4's **`87.11%` BFCL (beats 552B DeepSeek!)** & **`99.39%` HumanEval (`163/164`)** and fixes a major `stdin_stdout` helper/traceback verifier bug in `-r5`; preserves `11,110` pk `1×` / `44,122` `4×` cold prefill; and passes **`112/112` dual-build CUDA tests + `1,294/1,294` `region_copy_test` + `0` odd-`UR` `LDGSTS` across `270` `.cu.o` + `compute-sanitizer` `0` err + `max|dNLL|=0 / 0` flips + `23/23` `serve/` + `8/8` C++20 + `126/126` Python (`42/42` × 3) + `7/7` `tool_audit`.**

- **OpenLLMs Intelligence Index v1 (`1,108` items, `100%` Stock Unmodified Weights) & Wave 23 General Frontier Verifiers (`40/40` unit tests, `7/7` `tool_audit.py --thinking-both`):**
  - **`BFCL v3` (`n=256`, `-auto` Draft-07 Schema + Surgical Audit):** **`87.11%` (`223/256`, `+4.69 pp` vs NVFP4, `0/0/0/0`, `0` DSML leaks)** — **beats 552B DeepSeek-V4.1-Flash (`85.6%`) by `+1.51 pp`** on a `16×` smaller 35B-A3B model!
  - **`HumanEval-164 Rush` (`n=164`, `-best4` Input-Only Differential Tournament):** **`99.39%` (`163/164`, `596.6 tok/s`, `142/164` instant consensus short-circuits, `0/0/0/0`)** — sole miss is the famously ambiguous `HumanEval/145`, preserving both `HE/47` & `HE/116` with `0` contamination!
  - **`APPS-Competition` (`n=30`, `64K`, `-r5` Zero-`TokenLimit` + Differential Stress Tester):** **Peak `70.00%` (`21/30`, `+13.33 pp` vs W22 `32K -r5` / `+10.00 pp` vs `64K` `d=1`)**, zero-limit `63.33%` (`0/0/0/0`), **4-run union `24/30 (80.0%)`**.
  - **Composite OpenLLMs IQ v1:** **`88.40 / 100`** (`+0.62` pts vs W22 `87.78`, `+1.73` vs W21 `86.67`!) — and **`89.86 / 100`** best-verified 7-pillar across stock `Qwen4-35B-A3B` (`99.39%` HE · `70.0%` APPS · `98.33%` AIME · `89.90%` GPQA · `89.00%` MMLU-Pro · `87.11%` BFCL · `95.28%` IFEval)!
  - **Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `22.81 MiB` adapter):** **`85.32 / 100`** pure `T=3`, accelerated in Wave 23 to **`5,648 ± 23 tok/s` `pp16k` (`+10.7%` vs W22 `5,101`!)** and `178–181` struct.
  - **Zero-4-Bit Official Alibaba `BF16-HC + Q8_0-All` (`58.1 GiB`, `524K` FP16 KV):** Accelerated in Wave 23 to **`197 ± 0 tok/s` struct (`+4` tok/s!)** and **`5,469` pk (`5,430`) `pp16k` / `5,320` `pp32k` / `5,222` `pp65k`**!

- **`102 / 102 (100.00%)`** verified programmatic intelligence back-to-back on our exact final `basalt.spark_dp1_opt` binary (lossless `--kv fp16` + lossless `Q8_0` PLE):
  - **`51 / 51 (100.0%)`** core intelligence suite (`8/8 code`, `10/10 math`, `12/12 MCQ`, `8/8 strict IF`, `6/6 tools`, `1/1 vision` in `0.69s`, `6/6 multi-needle 27K–80K`) via `qwen4-35b-a3b-loop` (`203.7s`)
  - **`30 / 30 (100.0%)`** extended hard gauntlet (`8/8` hard algorithms, `8/8` competition math, `6/6` deep systems MCQ, `8/8` lipogram/exact-word-count/schema) via `qwen4-35b-a3b-max` (`253.8s`)
  - **`21 / 21 (100.0%)`** multi-needle recall across the full doubling context ladder (`16K → 32K → 64K → 128K → 256K → 512K → 1M`) with lossless `--kv fp16`
- **Upstream Blackwell TMA Race Fix + Bit-Exact Verification:**
  - Found and fixed a silent upstream Blackwell `sm_121a` async-proxy TMA refill race (missing `fence.proxy.async.shared::cta;` before `cta_mbarrier_arrive(empty + stage)` in `hc_fp8_mix.cu` `down_small` and `fp8_gemm.cuh` `fp8_tma_gemm_kernel`) that previously caused up to `1.38` logprob corruption and `132/200` greedy token divergence on `T=5..8` DFlash2 windows even in unpatched stock Basalt.
  - Verified **`9,320 / 9,320` tokens across `55/55` E2E parity checks** (greedy & sampled `keep=20` across `NVFP4 fp16kv/int8kv`, `pp16384`/`pp36864`/`pp65536`, `Official-Q8All`, and `Looped T=3`), **`48/48` dual-build CUDA unit parity PASS** (`24/24` stock `ptxas` `832603ea` + `24/24` `cubit` v6 `96243ddb`), **`0` odd-`UR` `LDGSTS` hits across `256` `.cu.o` files**, **`compute-sanitizer` `0` errors / `0` hazards** across all 8 parity suites, and **`1,895 / 1,895` `serve/` unit tests PASS**. **Zero lossy flags** (`--relaxed-drafting`, `--route-tail-skip`, `--route-prior` are all OFF).
- **Peak Single-Stream Decode & Prefill (`DP=1`, Lossless `--kv fp16` & IQ-Gate Verified `--kv int8`, Wave 22 `96243ddb`):**
  - `basalt-bench` (`--seed 42 -r 2`, `--kv fp16`, `auto:32768`): **`311 ± 0 tok/s`** struct (`+2.3%` vs W21 / **`+38.5%`** vs baseline — `91–95%` physical LPDDR5X ceiling!), **`145 ± 2 tok/s`** conv, **`114 ± 2 tok/s`** prose, **`152 ± 0 tok/s`** JSON grammar (**`+52.9%`** vs baseline!)
  - Cold Prefill (`basalt-bench`, `--prefill auto:32768`): **`10,064` pk / `10,028 ± 51 tok/s`** (**broke `10K`**, **`+58.1%`** vs baseline / `+4.2%` vs W21!) `pp16384`, **`9,436 ± 21 tok/s`** `pp32768`, **`9,313 ± 31 tok/s`** (`+56.9%`) `pp65536` at IQ-verified `--kv int8` (with `161` grammar / `154` conv / `122` prose / `308` struct); lossless `--kv fp16` hits **`9,778 ± 69` (`+5.0%`) / `9,115 ± 39` (`+4.2%`) / `8,900 ± 32 tok/s` (`+5.1%`)**!
  - Zero-4-Bit `Official-Q8All-BF16HC` (512T 2D TMA `Q8-IMMA` v5 + Wave 22 TMA): **`5,352` pk (`5,318 ± 48`) `pp16384`**, **`5,201 ± 7` `pp32768`**, **`5,102 ± 5` `pp65536`**, **`193 ± 0`** struct / **`96`** conv / **`82`** prose / **`99`** grammar (`~95%` physical LPDDR5X ceiling), and **`15/15` needles** across `16K→256K` lossless `--kv fp16`.
  - `NVFP4 Looped T=3` (`72L`, `0` LoRAs, `1D TMA loop_adapter`): **`181 ± 0 tok/s`** struct (broke `180`!) / **`87 ± 1`** conv / **`71 ± 1`** prose / **`5,101 ± 26 tok/s` `pp16384`** (`+4.8%`, broke `5.1K`!); Pareto-optimal `--loop-cd-omega 0.05` scores **`29/30 (96.67%)` AIME 2025 `xhigh`** (`49/51` core) with shortest CoT (`276K` tok, `0/0/0`).
  - Live `bench_spark.py` (`d=1`): **`186.6–193.1 tok/s`** code, **`186.0–194.2 tok/s`** JSON, **`163.5 tok/s`** thinking, **`105.1 tok/s`** prose, **`8,161 tok/s`** 27K prefill, **`7,514 tok/s`** 80K prefill, **`0.69s`** standalone-arena vision
- **Full `1M` Lossless FP16 KV (`1,037,428` tok) & `2M` Verified INT8 KV (`2,097,152` tok) on 1× DGX Spark (`+0 MiB` swap):**
  - `1M` Lossless FP16 KV: **`2,819.9 tok/s`** cold prefill (`367.9s` TTFT), **`53.9–60.4 tok/s`** decode at 1M depth, **`3/3`** needles found, **`28.2 GiB` RAM still free**, **`+0 MiB` swap** (`--prefill auto:16384`).
  - `2M` (`2,097,152`-token) `--kv int8` KV: loaded cleanly in **`17.33s`** with **`VmSwap=0`** (`100.0%` THP `20,752 MiB` PLE); full intelligence gate passed (`50/51` exact tie vs FP16, `6/6` 16K/48K multi-needle `+7.2%` faster @ 48K, **`29/30 = 96.67%` AIME 2025** exact tie `-9.8%` faster wall, `155/164` HumanEval `-18.2%` wall).
- **Max Concurrency on 1× Spark (`128` Engine Slots, ALL 9/9 INT8 & 8/8 FP16 FULL SLO PASS, `0` Post-Startup Captures, Wave 22 `96243ddb`):** **`c=1` `189.4` wall / `224.6` dec (`0.21s` p95)**, **`c=4` `438.7 tok/s` (`0.17s` p95)**, **`c=8` `630.2 tok/s` FP16 (`0.28s` p95 — `+75.4%` over Flux Engine v1.3.0's `359.2`!)**, **`c=16` `800.8 tok/s` (`0.43s` p95)**, **`c=32` `1,040.1 tok/s` (`0.83s` p95, broke `1,000` at `c=32`!)**, **`c=64` `1,154.1 tok/s` (`+8.9%` vs W21, `1.59s` p95)**, **`c=76` pure lossless `--kv fp16` MAX SLO PASS (`1,162.8 tok/s`, `15.30/u` wall / `18.06` dec, `1.87s` p95)**, **`c=78` `--kv int8` MAX SLO PASS (`1,185.3 tok/s`, `15.20/u` wall / `17.93` dec, `1.93s` p95 — `+21.9%` more SLO streams than W21's `64`!)**, exact cliff at **`c=80` (`14.77/u`)**, peak `c=84` `1,199.6 tok/s`.
- **SIM (`arXiv:2611.18856`) + Sticky Epoch-Watermark Compaction (`sim/`, `router/context_compaction.py`, `scripts/vulcan_proxy.py`):** Opt-in (`OFF` by default; enable via `--compact-context` / `X-Qwen4-Compact-Context: 1`) sticky Epoch-Watermark compaction strips stale historical `reasoning_content` while preserving byte-identical cached prefixes (`97.2–98.7%` KV cache hit) and 1-to-1 `tool_call_id` integrity — lifting `VulcanBench cii-v4` from `21/23 (91.30%)` to **`22 / 23 (95.65% pass@1)`** (`legacy-settlecore-binary-parity` `0.700 -> 1.000 PASS`, `legacy-paddockcore-binary-parity` `0.600 CRASH -> 0.933` `14/15` `2.30×` faster & `3.81×` less prompt, `legacy-blendcore` control `1.000`).
- **Zero-GIL `C++20` 256-Stream Gateway (`router-cpp/`):** Zero external dependencies, `0` warnings compile (`g++ -O3 -std=c++20 -mcpu=native -pthread`), `6/6` tests PASS (`256`-stream barrier = exact `64/64/64/64`). On a **synthetic 4-mock-backend HTTP/SSE proxy stress test** (measuring gateway forwarding headroom, not GPU inference), it sustains **`49,320.5 SSE chunks/s` (`+52.7%` vs Python `32,308`)**, **`0.95 ms` vs `277.1 ms` TTFB p50 (`291×` faster)**, **`5.0 ms` vs `177.6 ms` p99 jitter (`35.5×` lower)**, and **`4.3 MiB` RSS (`8.7×` smaller)**; on **live GPU Basalt `c=64`**, it cuts p99 TTFT **`-28.8%` (`3.43s` vs `4.81s`)** and tail SSE stutter **`3.85×`**.
- **Full-SLO 64-World Mega `voxel-race` (`--thinking low`, `qwen4_router.py`, 1080p60):** **`64/64` worlds OK (`0` errors, `1,744.13s`, `0` post-startup graph captures)** at **`1,783.5 tok/s` peak aggregate** (`498.2 tok/s` sustained avg, `868,937` out / `3,650,193` prompt tokens, `333` tool calls, `3840×2160` `8×8` contact sheet).
- **Includes:** Unified **140-file** Wave 22 lossless GB10 decode + prefill + `128`-slot concurrency + `STATE_EXPORT`/`STATE_IMPORT` RDMA disaggregation + `1D TMA` `bf16`/`down`/`nvfp4`/`loop_adapter` + `Tail-PDL` + `512T 2D TMA Q8-IMMA` v5 + `Zero-spill GDN prompt` + `epoll` `serve/` HTTP loop + Native CUDA `Looped-Qwen4 v2.2` (`T=2/3`, `72L`, `0` LoRAs) + vision + `/v1/completions` token-ID patch (`patches/basalt-gb10-dp1-opt.patch`, `SHA256: 3d01d3aa`), **`0` excluded TUs `cubit` v6 `sm_121a` build script (`scripts/build_basalt_cubit.sh`, binary SHA256 `96243ddb`)**, Zero-GIL `C++20` 512-stream router (`router-cpp/` with `-r5`/`-best4` & `6/6` tests), Python gateway (`router/qwen4_router.py`, **`36/36` unit tests**, `-auto`/`-loop`/`-max`/`-best3`/`-best4`/`-r5` + opt-in `SIM` Sticky Epoch-Watermark Compaction), 84-second Zero-4-Bit Official `BF16-HC + Q8_0-All` pack builder, Nighttime Dreaming Tiers 1–3, 44-second `Q8_0`-PLE pack upgrader, and reproducible benchmark harnesses.

### Sibling DGX Spark Cluster Repositories (Unified Wave 24 `872b5a20`)
- **1× DGX Spark (this repo):** `128 GB` unified | **`273 GB/s`** | `112` slots | **`92` INT8 / `90` FP16 MAX SLO (`1,390 t/s @ 1.08s`)** · **`11,110` pp16k** · **`99.39%` HE · `87.11%` BFCL (>552B DS!)** — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `224` slots | **`180` INT8 / `178` FP16 MAX SLO (`2,749 @ 1.07s`)** · **`62.5 ms` Auto `1P→1D` CX-7 RDMA (`134×` less freeze)** · **`22,137` 2× PF** — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`):** `512 GB` unified | **`1,092 GB/s`** | `448` slots | **`360` MAX SLO on BOTH FP16 & INT8 (`5,490` pk @ `1.01s`, +48 vs M5U!)** · **`44,122` eng 4× PF** · **`88.40` IQ / `22/23` Vulcan** — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

---

## Hardware & Architecture Physics (1× DGX Spark)

| Spec | Value |
|---|---|
| **System** | 1× NVIDIA DGX Spark (GB10 Grace Blackwell) |
| **Unified Memory** | **128 GB** LPDDR5X-8533 (256-bit, 16-channel coherent unified pool) |
| **Memory Bandwidth** | **273 GB/s** (`245.2 GB/s` sustained measured DRAM ceiling) |
| **GPU Architecture** | Blackwell `sm_121a` (48 SMs, 24 MB L2, native NVFP4/FP8/INT8 tensor cores) |
| **Pack Footprint (`Q8_0`-PLE NVFP4)** | `41.57 GiB` on disk (`19.1 GiB` GPU + `20.3 GiB` `Q8_0` PLE in RAM + `0.5 GiB` misc) |
| **Free Unified RAM (idle / after 1M)** | **`64.1 GiB`** idle / **`28.2 GiB`** free after `1,037,428`-token lossless FP16 KV (`+0 MiB` swap, `auto:16384`) |

---

## Lossless GB10 `DP=1` Decode + Prefill Optimization Stack (`patches/basalt-gb10-dp1-opt.patch`)

Every single optimization in `patches/basalt-gb10-dp1-opt.patch` (**140 files** against Basalt `ed381d20`, `git apply --check` clean, Wave 22 `96243ddb`) was benchmarked individually and verified for **zero intelligence degradation** (zero lossy flags, zero odd-`UR` `LDGSTS` across `256` `.cu.o` files, **`9,320/9,320` E2E tokens across `55/55` checks**, **`48/48` dual-build CUDA unit parity suites PASS** on stock `ptxas` `832603ea` and `cubit` v6 `96243ddb`, **`compute-sanitizer` `0` errors / `0` hazards**, and **`1,895/1,895` `serve/` unit tests PASS**):

### A. Blackwell Correctness & Server Compatibility Fixes
1. **Upstream Blackwell `sm_121a` TMA Async-Proxy Fence Fix (`hc_fp8_mix.cu`, `fp8_gemm.cuh`):**
   - Added missing `asm volatile("fence.proxy.async.shared::cta;" ::: "memory");` between generic-proxy `ldmatrix` reads (`fp8_mma_compute_stage`) and `cta_mbarrier_arrive(empty + stage)` in both `hc_fp8_mix.cu` (`down_small`) and `fp8_gemm.cuh` (`fp8_tma_gemm_kernel`).
   - Eliminated a silent shared-memory TMA refill race on `T=5..8` DFlash2 verify windows that previously caused up to `1.38` logprob drift and `132/200` greedy token divergence even on unpatched stock Basalt (`--reproducible`). Restored **`0.000000` max logprob diff across `1,200/1,200` tokens** (`--spec 0 == --drafter dflash2`) and `±0` variance on `tg grammar` (`604/604` exact tokens).
2. **Single-GPU No-Loan Prefill + Standalone Temporary Vision Arena (`serve/prompt.cpp`, `load/prefill.cpp`, `serve/qfn_vision.cpp`, `serve/qfn_engine.hpp`):**
   - On 128 GiB DGX Spark, text prefill keeps its own buffers (`0` experts lent, `0.0 ms` slot refill — eliminating `-2,359 ms` of hidden refill latency after prefill), while `QfnEngine::vis_attach()` allocates a standalone temporary CUDA arena in free VRAM (freed in `vis_detach()`), keeping native multimodal vision fast (`0.69s`) with zero expert-cache disruption.
3. **OpenAI `/v1/completions` Integer Token-ID Prompt Support (`serve/handler.py`):**
   - Extended `/v1/completions` to accept `prompt: list[int]` and `list[list[int]]` (dispatched through Basalt's native `run_raw(ids, ...)`), unlocking full compatibility with Spark Model Bench's NLL and warm-prefix replay probes.

### B. Lossless Prefill Optimizations (`+39%` to `+42.6%` Cold Prefill, `0.00000000` Residual Parity)
4. **L2-Tiled FP8 Hyper-Connection Pipeline + Streaming `__ldcs` + Fused INT8/FP4/GDN-ab + `discard.global.L2` (`prefill/layer.cpp`, `prefill/run.hpp`, `prefill/gdn.cpp`, `prefill/expert_fp4.cpp`, `prefill/kernels.cu`, `prefill/kernels_body.inc`, `src/kernels/cuda/fp8_gemm.cu`):**
   - Tiled HC reads at `BASALT_HC_TILE=768` with `Mid64` FP8 scheduling + `CU_TENSOR_MAP_L2_PROMOTION_L2_256B` + streaming `__ldcs` on `hc_read`.
   - Fused `i8::quantize_into(mh_dst)` (`31.8 -> 11.0 ms`), `fp4::quantize_tokens_f16(mh_dst, ..., T, t0)` (`15.1 -> 5.3 ms`), and GDN `bf16_multi(wa, wb)` directly inside the L2-hot HC tile loop (redirecting GDN `alpha/beta` to non-aliasing `m.bo` when `hc_pending_comb.Dm` is live), and evicted dead intermediate tiles (`xq_tile`, `mh_dst`, `mbf_dst`) with Blackwell `discard.global.L2` (an L2-pollution insight inspired by `TheApathy/flux-engine`).
5. **L2-Tiled NVFP4 MoE Prefill + Cooperative `kernel_gate_coop`/`kernel_down_coop` + GPU `discard_bounds_l2_kernel` (`include/basalt/prefill/moe_fp4.hpp`, `src/prefill/moe_fp4.cu`):**
   - Sub-batched routed experts into L2-resident groups (`clamp(6144 * b.n / total_rows, 8, 32)`) using pre-encoded `MapLease` rings (`encode_maps`/`release_maps`), cooperative gate/down kernels, L2-cached `h_bf16` stores, and GPU-side `discard.global.L2` on dead `h_bf16` and `a4h`/`gsh` buffers.
6. **INT8 GEMM Unified-Warp TMA `Big4x4` NoWS + SMEM-Staged Coalesced Epilogue (`src/prefill/i8_gemm.cu`):**
   - Eliminated the dedicated 9th/17th producer warp (`REG:128 STACK:0`) with `raster_group = 16` and added an SMEM-staged coalesced epilogue, driving `i8::gemm_kernel` from `484.8 ms -> 320.6 ms` (`135.8 TOPS`, ~99% of GB10 INT8 ceiling) and pushing total cold prefill to **`9,038 tok/s`** `pp16384` / **`8,615`** `pp32768` / **`8,463`** `pp65536`.
7. **Zero-Spill `UQ=16` QSA Union Attention + Top-K Spill Fix (`qsa_prompt_union.cu`, `qsa_topk_part.cu`, `prefill/qsa.cpp`):**
   - Raised `ULIMIT=2560`, `UCAP=4096` (eliminating `split_d_kernel` `149 -> 0 ms`), moved `q_hi` (`d=128..255`, `32 KiB`) into persistent free SMEM (`sizeof(UnionSmem<false>) = 98,448 B`) to double warp-level query reuse from `UQ=8 -> UQ=16` at **`REG:128 STACK:0 LOCAL:0`**, cutting `union_attn_kernel` from `529 -> 334.4 -> 260.2 ms` (`2.03×` faster than stock) with **`6/6` exact FP64 oracle PASS** (`max_err=0.000963`, `rowq_sc_err=0`), pushing lossless FP16 KV `pp16384` past **`9,036 tok/s`** (`9,123 tok/s` INT8 KV), and kept `qsa_prompt_union.cu.o` on stock `ptxas` (caught a `cubit` v5 SASS bug that broke `fp16 bf16+gate+rowq` to `max_err=0.496`). Fixed `partition_kernel` register spill (`STACK:128 -> 0`).
8. **L2-Tiled GDN Prefill + GPU `ple_dev_gather` in Batched Prefill (`prefill/gdn.cpp`, `gdn_prompt.cu`, `prefill/state.hpp`, `prefill/lifecycle.cpp`, `prefill/inputs.cpp`, `prefill/ple.cpp`, `kernels/ngram.cpp`):**
   - Tiled GDN prefill (`BASALT_GDN_TILE=512`, `DV=64`) with per-tile `discard.global.L2` (`175.7 -> 136.8 ms`).
   - Wired GPU-side bit-exact `Q8_0` `ple_dev_gather` directly into batched prefill (`64 KB` token-ID upload instead of `134 MB` H2D copy, removing `268–537 MB` pinned host staging buffers and CPU gather stalls).

### C. Lossless Decode Optimizations (`+18%` to `+30%` Decode, `0.000000` Speculative Invariance)
9. **Hybrid Contiguous 1D Hardware TMA Bulk MoE (`expert_tma.cuh`, `moe_tile.cu`) + `hc_fp8_mix.cu` `down_small` PDL Weight-Prefetch:**
   - **Hardware Smoking Gun:** Microbenchmarked GB10 LPDDR5X on 452 MB random non-compressible data and proved strided `288B-of-1152B` `cp.async.cg` (the exact `KS=512` `TmaCfg` weight pattern) caps at `190.0 GB/s`, whereas contiguous 18–36 KiB 1D Hardware TMA (`cp.async.bulk` + `L2::evict_first`) saturates **`244.33 GB/s` (`+28.6%`)**.
   - **Hybrid Bit-Exact Schedule (`STACK:0 LOCAL:0` across all 6 kernels, `0` failures on `moe_ffn_parity` & all 8 bitwise invariance checks):** For `p.pairs <= 1,024` (`c=1..c=16`, `1..128` rows, weight-BW bound), `BulkCfg` sets `KS == K` (`2048` gate+up / `512` down), reads activations via `__ldg` (with direct `F32 -> f16` in `GateUpSmall`, eliminating `rows_kernel` launch on small decode batches), and streams weights in 1–2 contiguous `18–36 KiB` 1D TMA ops at **`228–238 GB/s` (`97%` of physical LPDDR5X peak, `+28–32%` faster than `180 GB/s` strided `TmaCfg`)**. For `p.pairs > 1,024` (`c=32/64` `255`-row batches, high pairs/expert compute & L2-`out` bound), dispatches SMEM-staged `CW=8 TmaCfg`, achieving strict wins across EVERY concurrency level `c=1..c=64` (`tg struct 259.6 -> 281.7 tok/s`, `NVFP4 Looped T=3 144.7 -> 159.2 tok/s`, `c=8 399.1 -> 412.5`, `c=64 578.1 -> 588.2`, `2× c=16 755.6 -> 797.2`, `2× c=96 1,150.9 -> 1,175.2`).
   - Wired missing `launch_dependent` PDL + pre-wait stage-0/1 constant weight TMA prefetch into `hc_fp8_mix.cu` `down_small` behind `combine_stream_encode` across all 80 half-layers/step (`100%` bit-exact).
10. **Adaptive `4+2+2` Exact Bit-Planar `w8a8_vhead` LM Head (`dense_w8a8.cu`, `dense_tc.hpp`, `lifecycle.cpp`, `record_head.cpp`, `sampling.cpp`):**
   - Inspired by the community 4+4 planar `q80p_2048` head and Patch 0009 tight top-K thresholding (Maxrio9 / Niklas Lenz / Blackwellboy), extended to Qwen4's native `W8A8` (`int8`) 248K-vocab head (verified `SNR = 39.84 dB`, cosine `0.9999409` vs official BF16 `lm_head.weight`).
   - `keep == 1` (greedy) reads only the 4-bit `p4` plane (`254 MB`, 50% bandwidth) with exact Cauchy-Schwarz + L1 bounds; `2 <= keep <= 64` reads 6-bit `p4 + p2` (`381 MB`); `keep == 0` / grammar / logprobs runs full exact `w8a8_head` with exact re-quantization (`vhead == exact_head: True`).
11. **Bit-Exact Coalesced Zero-SMEM `dense_sk.cu`, `Q8_0` Qwen4 Decode Expert Unrolling + `down_sub8` PDL L2 Prefetch (`iq_kernels.cu`, `tools/convert/{checkpoint,convert}.py`), DFlash2 Solo CUDA Graphs + `gqa_attn.cu` `range_base(r)` Fix, GDN Split Overlap (`mid_chain.cu`), GPU PLE Gather Default (`capture.cpp`), and Zero-Exclusion `cubit` v5 `sm_121a` Build (`scripts/build_basalt_cubit.sh`):**
    - Complete `cubit` v5 `sm_121a` SASS optimization (`QMMA/OMMA :S08`, `IMMA :S08` with 26-cycle RAW guard + `IMMA_STRIP_NOP=0` + `IMMA_SHADOW=0`, `HMMA :S15`): Wave 19 compiles **all CUDA TUs (`0` excluded TUs)** cleanly with `cubit` v5 (`SHA256: 5f0b238d`), passing `28/28` dual-build CUDA parity and `20/20` E2E token parity vs. stock `ptxas` (`cbff55ec`).
    - Added `--experts-q8-0` to Basalt's converter (building Zero-4-Bit Official Alibaba `BF16-HC + Q8_0-All` packs in `84s`) and specialized `Q8_0` `n_embd=2048` (`KC=256`) gate/up + `n_ff=512` (`KC=64`) 8-lane sub-warp `down_sub8` kernels with PDL L2 prefetch in `iq_kernels.cu` — verified **`0.00000000` max logprob diff across `384/384` greedy tokens**, lifting `Official-Q8All-BF16HC` to **`175.1 tok/s`** struct / **`92.9`** conv / **`72.1`** prose (`3,724 tok/s` `pp16384`, zero NVFP4 regression).

### D. Lossless High-Concurrency & Full-Capacity Batch Breakthroughs (Waves 10–18: `c=64` `588.2 -> 1,071.4 tok/s`, `2× c=128` `1,174.4 -> 2,134.5 tok/s`, ALL SLO PASS!)
12. **Zero-Spill Streaming GDN Batch + Forced-Keep In-Place (`gdn_window.cu`, `gdn_commit.cuh`, `verify_kernels.cu`):**
    - Disabled `ALLOW_TREE` on `rec_split_seg_kernel<8,8>` (`STACK:96 -> STACK:0`, `~240 GB/s` = `98%` physical read ceiling), added streaming `__ldcs`/`__stcs` to `gdn_commit_layers_seg_kernel` (`~209 GB/s` R+W turnaround, cutting `between windows` `28.51 -> 20.87 ms`), and wrote GDN state in-place on `all_kept` prompt-reading windows (`24.1 -> 0.91 ms`, **`26×` faster**).
13. **`hi+lo` BF16 Tensor-Core GEMM & `32 KiB` Static-SMEM Warp-Split-K (`native_bf16.cu`), Fused Multi-Matrix `i8row` (`native_mmvq.cu`), GB10 `q8_mma` `R64T128`, Single-Tile `i8_gemm` `L2::evict_first`, Bitwise `36.5 KiB` 2-CTA/SM `attn_chunk_v2<0>` (`qsa_dec_attn_body.inc`), & `combine4` `float4` `__ldcs` PDL (`native_moe.cu`):**
    - Replaced `bf16_f32_mmvf` on batch rows (`n_tok > 16`, solo untouched) with CUDA-Graph-safe `<= 33,792 B` static-SMEM BF16 TC GEMMs (`STACK:0`, `rel <= 1.28e-6–5.25e-6`, full PDL: `3.0×` router, `5.56×` PLE, `8.11×` QSA indexer).
    - Fused `shared_expert` `gate + up` (`512 + 512 = 1024` rows) into one `native_q8p_chain_kernel` launch (`64` CTAs across all 48 SMs + `NS=6`), switched `q8_mma.cu` `t > 96` DFlash2 batch drafting to GB10 `R64T128` (`40–50%` less weight DRAM), added `L2::evict_first` on single-tile `i8_gemm`, unioned `ChunkSmem<0>` `k`/`v` (`69.5 -> 36.5 KiB` for `2×` CTA occupancy + 256-thread V-loop, `max |d| = 0` bitwise), and vectorized resident `native_moe_combine_multi` into `combine4` (`float4` + `__ldcs` + full PDL chaining between `moe_ffn_down` and `combine_stream_encode`).
14. **Batch-Only Prompt Folding, Lowest-Joint-Prob Sparse Tail-Pass Trim, & Zero Mid-Serve Graph Stall Fixes (`batch_round.cpp`, `qfn_solo.cpp`, `qfn_session.hpp`, `session_engine.cpp`, `commands.cpp`):**
    - Scoped prompt folding strictly to concurrent batches (preserving full `295.2 tok/s` solo `tg struct`), trimmed sparse `<50%`-full second-wave draft tail passes (`rem <= batch_cap/2`) in ascending cumulative joint probability (never trimming prompt reads or row 0), added in-place `trim_slot_win()` + prompt-read `window_rows_class` rounding (`0` mid-request batch captures), guarded `QfnEngine::solo_enter()` when `batch_graphs_warm` is true (eliminating repeated `1.0s` solo graph re-captures while preserving slot 0's pre-warmed solo set), and set `admit_hold = true` on `PMATCH` when `batch_on()`.

### E. Native CUDA `Looped-Qwen4 v2.2` (`T=2/3`, `72L`, `0` LoRAs, `0 MiB` Extra Base Weights)
15. **Virtual-Layer Weight Aliasing + `loop_adapter.{hpp,cu}` (`--loop-adapter`, `--loop-t`, `--loop-cd-omega`):**
    - Implemented the first native CUDA Blackwell `sm_121a` port of `Looped-Qwen4 v2.2` (`FourStreamWorkspaceEntry`, `GroupedCrossPassMixer`, `loop_cd_hidden`, inspired by `sliderforthewin` / `jasontitus`) directly inside Basalt across 21 engine files with **zero base-weight VRAM duplication** (`alias_of` in `ExpertLayout`, deduplicated `FileExpertSource` RAM complement & `ArenaExpertSource` reads, `kQsaCommitMaxLayers = 32`, `22.81 MiB` total adapter footprint).
    - Pure custom CUDA kernels for CUDA-graph-safe `f32` decode + cuBLAS BF16 Tensor Core `cublasGemmEx` (`kTileT = 512`, `3.5×` faster prefill: `577 -> 166.8 ms` at `T=16384`), passing **77/77 CUDA vs. CPU FP64 parity tests** (`4.7e-7` to `8.8e-7` F32 max diff, 1 BF16 ULP), **`0.000000` `--spec 0 == --drafter dflash2`**, and **`5/5` `tool_audit.py`**.
    - Runs at **`166.6 tok/s`** (`167.5` peak, **`+15.1%`** vs `144.7`) struct / **`4,626 tok/s`** `pp16384` on `NVFP4 + Q8_0 PLE` (`T=3`, `72L`) and **`102.9+ tok/s`** struct / **`2,034 tok/s`** `pp16384` on `Official-Q8All` (`T=3`, `72L`), setting a new **`88.91%` IFEval** record (`+1.44 pp` vs. `d=1`) and lifting **GPQA Diamond to `87.37%`** (`+1.01 pp` vs. `d=1`) with **`0/0/0`** leaks/empty/cut across all `1,108` OpenLLMs IQ v1 items.

### F. Wave 21 Final Boss Breakthroughs (512T 2D TMA `Q8-IMMA` v5, In-Place `NVFP4_PLANES` DFlash2, Zero-GIL `C++20` Router, `SIM` Compaction)
16. **512-Thread 2D TMA `Q8-IMMA` v5 MoE Prefill + `hc_read_persist` (`233 GB/s`) + Hoisted `dequant_kernel` (`src/prefill/q8_moe_prefill.cu`, `prefill/kernels.cu`, `gdn_prompt.cu`, `qsa_prompt_union.cu`):**
    - Replaced `Official-Q8All` MoE prefill MMQ with a 512-thread 2D TMA `Q8-IMMA` v5 kernel (`53.0 TOPS`, `-47.3%` MoE GEMM `1,262.7 -> 666.0 ms`), fused BF16 `Dm` into persistent 1D-TMA `hc_read_persist` (`-80 GiB` DRAM), hoisted `dequant_kernel` (`-90.2%`), and tuned bit-exact `gdn_out_norm` (`-13.1%`) + dual-subtile `Q8` `qsa_prompt_union` — lifting `Official-Q8All` prefill `+28%–45%` (`5,301` pk `pp16384` / `5,157` `pp32768` / `5,038` `pp65536`) and `NVFP4` to `9,673` pk `pp16384` (`--kv int8`) / `33,235 tok/s` 4× 32K!
17. **In-Place `NVFP4_PLANES` DFlash2 Drafter + Fused `SwiGLU` + `Q8_PLANES` Conv/Sel + Resident Adaptive Draft (`window_gemm.cu`, `dflash2.cpp`, `dispatch.cpp`, `draft_cum.hpp`):**
    - Converts `260.3 MiB` `Q8_0` drafter weights to `~140 MiB` `NVFP4_PLANES` in-place on GPU at load (zero disk repack, `-16%..-19%` draft overhead) while keeping `conv_a/f/sel_h` in `Q8_PLANES` — breaking **`304.7` pk (`304 ± 1`) `tg struct`**, **`149` `tg grammar`** (`+8.0%`), **`111` prose**, **`141` conv**, and **`177` `Looped T=3` struct** with `4,960/4,960` bit-exact E2E parity (`29/29` checks)!
18. **Zero-GIL `C++20` 256-Stream Router (`router-cpp/`), `SIM (arXiv:2611.18856)` + Sticky Epoch-Watermark Compaction (`sim/`, `router/context_compaction.py`), & Systems Verification:**
    - `router-cpp/qwen4_router_cpp` (`0` external deps, `6/6` tests): `49,320.5 SSE chunks/s` synthetic mock-backend proxy ceiling (`0.95 ms` TTFB, `4.3 MiB` RSS), cutting live GPU Basalt `c=64` p99 TTFT `-28.8%` (`3.43s` vs `4.81s`).
    - `sim/` + opt-in `router/context_compaction.py` (`26/26` unit tests): lifts `VulcanBench cii-v4` to **`22/23 (95.65%)`** while keeping `97.2–98.7%` KV cache hits. Verified `100.0%` THP (`20,752 MiB` PLE, `0` swap), Grace `split_pe` CPU pinning (`5-9,15-19` X925 engine / `0-4,10-14` A725 HTTP), and `--kv int8` `2M` ctx (`+0` swap) + `29/30` AIME25 tie.

### G. Wave 22 Final Breakthroughs (`96243ddb`: `311` Struct, `10K+` Prefill, `128` Slots / `78→308` MAX SLO, Live `1P→1D` RDMA, `95.28%` IFEval)
19. **1D TMA `bf16_gemv` / `moe_fp4` Down / `nvfp4_linear` / `loop_adapter` + Tail-PDL + CUDA 13 `sm_121a` Odd-`UR` `LDGSTS` Compiler Fix (`native_bf16.cu`, `moe_fp4.cu`, `window_gemm.cu`, `loop_adapter.cu`, `gdn_prompt.cu`):**
    - Replaced strided loads with contiguous 1D Hardware TMA across `bf16_gemv`, `moe_fp4` down, `nvfp4_linear`, and `loop_adapter`, added Tail-PDL overlap (`-40 ms` prefill) + zero-spill GDN prompt (`gdn_prompt.cu`), and fixed a silent CUDA 13 `ptxas` `sm_121a` odd-`UR` `LDGSTS` hazard (`0` odd-`UR` hits verified across all `256` `.cu.o` files in both builds!).
    - Pushed `NVFP4` to **`311 ± 0` struct** (`152/161` gram, `145/154` conv, `114/122` prose), broke **`10,000 tok/s` cold prefill** (`10,064` pk / `10,028` INT8, `9,778` FP16 `+5.0%`, `9,313` `pp65k`), pushed `Official-Q8All` to `5,352` pk / `5,201` / `5,102` (`193` struct = `~95%` DRAM ceiling), and pushed `Looped T=3` past **`181 ± 0` struct** and **`5,101` `pp16k`**.
20. **128-Slot Concurrency Architecture + `epoll` `serve/` HTTP Loop + `STATE_EXPORT`/`STATE_IMPORT` Live `1P→1D` CX-7 RDMA (`qfn_engine`, `serve/`, `rdma/`):**
    - Raised per-Spark engine capacity from `64 → 128` slots (`512` across `4×`), collapsed dirty-flag broadcasts `385 → 10` (`-450 ms` TTFT!), replaced Python `serve/` polling with `epoll` (`100% → 16.6%` CPU), and fixed `serve/queue` fair scheduling (`1,895/1,895` `serve/` unit tests PASS) — lifting MAX Goodput SLO (`<2.0s` p95 & `≥15/u`) **`+21.9%`** on `1×` (`64 → 78` INT8 / `76` FP16), `2×` (`128 → 156` / `152`), and `4×` (`256 → 308` / `304`, beating Mac Studio M5 Ultra's `288` on BOTH!).
    - Wired real-model `STATE_EXPORT`/`STATE_IMPORT` + `cudaHostRegister` zero-copy CX-7 RDMA (`24.38 GB/s`) for live `1P→1D` disaggregated handoff across two Sparks: `16K` (`403 MiB`) imported in **`128.35 ms`** (`0.2 ms` prompt read) and `32K` (`743 MiB`) in **`237.00 ms`** (`1.2 ms` prompt read) with **`128 / 128` bit-exact greedy tokens**.
21. **Track 3 General Frontier Intelligence Verifiers (`router/qwen4_router.py`, `router-cpp/qwen4_router_cpp.cpp`, `tests/test_frontier_verifiers.py`):**
    - Added zero-contamination general constraint/format verification in `-auto`, execution-verified bounded repair `-r5` (up to 5 attempts), and parallel `-best4` (`36/36` Python + `6/6` C++20 tests): **`95.28%` IFEval (`+7.40 pp`)**, **`+23.34 pp` `APPS-Competition` `32k` (`33.3% → 56.7%`)**, **`98.17%` HumanEval `-r5`**, **`83.98%` BFCL (`0` DSML leaks)**, lifting OpenLLMs IQ v1 to **`87.78 / 100`** (`89.24` best 7-pillar).

### H. Wave 23 Final Breakthroughs (`758d0aa8`, `155`-file patch `d9107ab6`: `11.1K`/`44.1K` Prefill, `112×` Zero-Copy `shm://` `1P→1D` RDMA, `99.39%` HE & `87.11%` BFCL)
22. **L2-Atomic Fused MoE Down (`-110 ms`) + FP16 QSA `N=64` Ping-Pong TMA (`-23.6 ms`) + Split-K=4 FP8 HC-Down (`0/4,096` FP64 Diffs!) + Direct BF16 PLE (`moe_fp4.cu`, `qsa_prompt_union.cu`, `fp8_gemm.cu`, `native_ple_postops.cu`, `i8_gemm.cu`, `gdn_prompt.cu`):**
    - Accumulates MoE down outputs directly into a `<=10 MiB` L2-resident slice via Blackwell 128-bit `red.global.add.noftz.v4.f16x2` (eliminating `546 MB/layer` `m.Dm` traffic and all `836` `hc_read_persist` launches), doubles FP16 QSA stage `32 → 64` with register-overlapped online softmax, replaces `Mid64` with full-rate `mxf8f6f4` Split-K=4 keeping full FP32 into SiLU (`0/4,096` byte diffs vs FP64, `100,000×` more accurate than W22!), eliminates `r_widen`/`r_narrow` and 100% of `1,650` `discard_l2_kernel` launches — pushing **`pp16384` to `11,110` pk INT8 / `10,939` FP16 (`+11.9%`!)**, `Official-Q8All` to `5,469` pk & `197` struct, `Looped T=3` to `5,648` (`+10.7%`), and `4×` parallel cold prefill to **`44,122` eng / `39,393` E2E**!
23. **Zero-Copy GPU ↔ `/dev/shm` ↔ Dual-PF 200G CX-7 RDMA (`src/core/region_copy.cu`, `rdma/kv_rdma_daemon.cpp`):**
    - Replaced page-faulting `cudaMemcpy2D` (`0.12 GB/s`) with a single-launch GPU 2D gather/scatter kernel (`95–114 GB/s`) into a persistent `3 GiB` `/dev/shm` slab registered simultaneously in BOTH GPU (`cudaHostRegister(Mapped)`) and dual-PF CX-7 (`ibv_reg_mr`, `24.48 GB/s`) — cutting `32K` `STATE_EXPORT` **`112×` (`5,679 → 50.5 ms`)**, full `16K/32K/64K/128K` E2E handoff to **`88.8 / 155.6 / 287.6 / 570.0 ms`** (`256/256` BIT-EXACT + 1-bit tamper rejection), and slashing live decode freeze under `64K` prefill **`103.7×` (`7,649.5 → 73.75 ms`)**!
24. **Wave 23 General Stock-Weight Frontier IQ (`router/qwen4_router.py`, `router/context_compaction.py`, `scripts/vulcan_proxy.py`, `40/40` unit tests):**
    - Input-only boundary synthesis + self-contained guard in `-best4` (**`99.39%` `163/164` HumanEval-164**); Draft-07 schema validator + native-protocol surgical audit in `-auto` (**`87.11%` `223/256` BFCL v3 — beats 552B DeepSeek `85.6%`!**, **`7/7` `tool_audit --thinking-both` PASS**); `64K` `-r5` zero-`TokenLimit` + differential stress tester (`70.0%` pk / `80.0%` 4-run union APPS); failure-preserving compaction + opt-in `--verify-before-exit` hook.

### I. Wave 24 Final Breakthroughs (`872b5a20`, `163`-file patch `5b873c36`: `92/180/360` MAX SLO @ `1.01s` p95, `62.5 ms` Auto `1P3D` RDMA, `134×` Freeze Cut)
25. **Packed Multi-Slot Prefill (`Prefill::run_packed`, `-0.95s` Burst TTFT) + O(1) Pointer-Swapped GDN `state_alt` (`83.1%` Hit, `-125.6 MiB`/Hit) + Fused `float4` `dyn_conv2_uniform` + Bucket-Aligned Lossless Tail-Draft Cutoff (`gdn_window.cu`, `dense_ops.cu`, `batch_round.cpp`, `commands.cpp`):**
    - Packs `S` simultaneous burst prompts (`T <= 6144`) into ONE `~7,900 tok/s` prefill pass instead of 8 verify passes (`p95 TTFT 1.95s → 1.01–1.08s`, **`-49%`**!), writes speculative GDN `conv_hist` + `s[0..31]` to per-slot `gdn_alt_[b]` (`0` spills) for an O(1) pointer swap on `k==n` (`diff=0` bitwise), fuses `dyn_conv2_uniform_{pack_bf16,add}` (`60→20` launches, `-393 MB`/round), and trims low-prob tail drafts on 16-row CUDA graph boundaries (`between windows 76→40.2 ms`) — jumping MAX Goodput SLO **`78→92` INT8 / `76→90` FP16 (`1×`)**, **`156→180` / `152→178` (`2×`)**, and **`308→360` on BOTH pure FP16 & INT8 (`4×`, `5,489.9` pk @ `1.00s` — `+48` streams over M5 Ultra W17's `312`!)**.
26. **Sub-64 ms Pipelined Dual-PF CX-7 RDMA + Automatic Transparent `1P3D` inside `qwen4_router_cpp` (`region_copy.cu`, `kv_wire_protocol.hpp`, `kv_rdma_daemon.cpp`, `qwen4_router_cpp.cpp`, `serve/`):**
    - Deterministic 10-thread 4 MiB Merkle `XXH64` + 4-stage CUDA-event overlapped gather + multi-wave pipelined RDMA + `STATE_PREWARM` (`vmm=0.00 ms`) cuts full E2E `1P→1D` handoff `2.45×–2.63×` vs W23: **`36.8 ms` (`16K`) / `62.5–63.4 ms` (`32K`) / `114.6 ms` (`64K`) / `216.7 ms` (`128K`)** (`256/256` BIT-EXACT + 1-bit tamper reject).
    - Strictly opt-in `--prefill-backends`/`--decode-backends`/`--rdma-daemons`/`--disagg-threshold-chars` in `qwen4_router_cpp` (`8/8` tests) + `serve/` `/v1/rdma/*` (`23/23` tests) deliver transparent OpenAI `/v1/chat/completions` `1P3D` with **`70.16×` (`32K`) & `134.00×` (`64K`: `6,687.8 → 49.91 ms`)** lower live decode freeze and `0` fallbacks.
27. **Wave 24 Stock-Weight IQ Verifier Fixes (`router/qwen4_router.py`, `42/42` unit tests × 3 = `126/126`):**
    - Lifted `Official-Q8All` `BFCL v3` `-auto` to **`85.16%` (`218/256`, `+1.18 pp`, `7/7` `tool_audit --thinking-both`)** (`Q8All` single-pack IQ `87.95 / 100`), fixed a critical `stdin_stdout` helper-function / default-arg / swallowed-traceback bug in `-r5` (plus multi-solution `check_valid` support), and added exact 3-then-1 unanimity short-circuit + contradiction-aware judge to `-best4`.

### Wave 23 → Wave 24 By-the-Numbers (`basalt-bench` & Official Sweeps, `100%` Stock Weights)

| Benchmark (`1× DGX Spark`, `273 GB/s`) | Baseline (`cubit_v2.orig`) | Wave 23 (`758d0aa8`) | **Wave 24 Final (`872b5a20`)** | W23 → W24 Delta |
|---|---:|---:|---:|---:|
| **`1×` MAX Goodput SLO (`int8` / `fp16`)** | `~24` | `78` (`1,185.6 @ 1.93s`) / `76` (`1,164.5`) | **`92` (`1,389.7 @ 1.08s`) / `90` (`1,382.6 @ 1.03s`)** | **`+14 thr / +18.7% / -0.85s TTFT!`** |
| **`2×` MAX Goodput SLO (`int8` / `fp16`)** | `~48` | `156` (`2,355.0 @ 1.97s`) / `152` (`2,331.9`) | **`180` (`2,748.8 @ 1.07s`) / `178` (`2,708.8 @ 1.07s`)** | **`+24–26 thr / +394 t/s / -0.90s!`** |
| **`4×` MAX Goodput SLO (`int8` / `fp16`)** | `~96` | `308` (`4,736.9 @ 1.97s`) / `308` (`4,643.6`) | **`360` (`5,490 pk @ 1.01s`) / `360` (`5,404 @ 1.04s`)** | **`+52 thr / +753 t/s / +48 vs M5U!`** |
| **`1P→1D` `32K` / `64K` / `128K` CX-7 RDMA** | — | `155.6 / 287.6 / 570.0 ms` | **`62.5–63.4 / 114.6 / 216.7 ms`** (`Auto 1P3D!`) | **`2.45×–2.63×` (`134×` freeze↓!)** |
| **`pp16384` / `pp32768` / `pp65536` (`1×`)** | `6,341` | `11,110` pk / `10,064` / `9,932` (`10,939` FP16) | **`11,110` pk / `10,064` / `9,932`** (`0` regression!) | **Preserved (`44.1K` `4×` eng)** |
| **Frontier IQ (`HE` / `BFCL` / `IQ v1`)** | `—` | `99.39%` / `87.11%` NV (`83.98%` Q8) / `88.40` | **`99.39%` / `87.11%` NV & `85.16%` Q8 / `88.40` (`89.86` best)** | **`+1.18 pp` Q8 BFCL + `-r5` fix** |
| **Zero-Loss Verification** | `TMA race` | `78/78` CUDA · `120/120` Py | **`112/112` CUDA · `0` odd-UR · `0` NLL diff · `126/126` Py · `8/8` C++** | **100% Bit-Exact (`23/23` serve/)** |

---

## Head-to-Head: Flux Engine (`TheApathy/flux-engine`) vs. Optimized Lossless Basalt

We benchmarked **[Flux Engine](https://github.com/TheApathy/flux-engine)** (`ghcr.io/theapathy/flux-engine:latest`, `flux-server 1.2.9`, with `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` + `RadixArk DFlash2`, BF16 KV) directly on our DGX Spark hardware and cross-checked against **[Spark Model Bench](https://enntity.github.io/sparkmodelbench/?tier=tp1-128gb&model=Qwen4-35B-A3B)** (`Flux v1.3.0`, `#1` composite `92.9`):

| Metric (`1× DGX Spark`, `128 GB`, `273 GB/s`) | **Optimized Lossless Basalt** (`basalt.spark_dp1_opt`) | **Flux Engine** (`v1.2.9` live / `v1.3.0` SMB) | Winner |
|---|---:|---:|---|
| **Pack / Weights + KV** | `41.57 GiB` GPTQ-NVFP4 + `Q8_0` PLE + `--kv fp16` | `43 GiB` `JMNI-Labs` NVFP4-Hybrid + BF16 KV | Comparable |
| **Single-Stream `code_512` (`bench_spark.py`, `d=1`)** | **`186.6–193.1 tok/s`** | `140.64 tok/s` (`v1.2.9`) | **Basalt (`+33%`–`+37%`)** |
| **Single-Stream `prose_512` (`bench_spark.py`, `d=1`)** | **`105.1–120.1 tok/s`** | `78.91 tok/s` (`v1.2.9`) | **Basalt (`+33%`–`+52%`)** |
| **Single-Stream `json_512` (`bench_spark.py`, `d=1`)** | **`186.0–201.3 tok/s`** | `153.16 tok/s` (`v1.2.9`) | **Basalt (`+21%`–`+31%`)** |
| **Single-Stream `thinking_768` (`bench_spark.py`, `d=1`)** | **`163.5–169.7 tok/s`** | `124.91 tok/s` (`v1.2.9`) | **Basalt (`+31%`–`+36%`)** |
| **Cold Prefill `16K` / `32K` / `64K` / `128K`** | **`10,064 / 9,436 / 9,313`** (`int8`) · **`9,778 / 9,115 / 8,900`** (`fp16`) | **`14,977 / 14,715 / 13,944 / 12,598 tok/s`** | **Flux (`1.49×–1.56×`, gap cut from `2.35×`)** |
| **Decode at Long Context (`16K / 64K / 128K`)** | **`86.2–96.4 / 83.0–86.1 / 77.5 tok/s`** | `77.3 / 66.4 / 54.4 tok/s` (`v1.2.9`) | **Basalt (`+12%` to `+42%`)** |
| **Max Lossless Context Depth (`+0 MiB` swap)** | **`1,037,428` (`1M` FP16) / `2,097,152` (`2M` INT8)** | `262,144` (`256K`; `12/12` tested through `128K`) | **Basalt (`4×–8×` context)** |
| **Concurrency `c=8` / MAX SLO Aggregate** | **`630.2`** (`0.28s` p95) / **`1,185.3 tok/s` (`c=78` INT8 / `c=76` FP16 SLO PASS!)** | `359.2 tok/s` (`v1.3.0` SMB `C=8`) | **Basalt (`+75.4%` @ `c=8`)** |
| **Native Multimodal Vision** | **Supported (`1/1 PASS` in `0.69s`, `0` slots lent)** | Not supported in `v1.2.9` image | **Basalt** |
| **`/v1/completions` Integer Token-ID Prompts** | **Supported (SMB NLL & prefix-replay compatible)** | Supported | **Tie** |
| **Direct Raw Intelligence (`bench_spark.py` text+tools)** | **`41–43 / 44` (`93.2%–97.7%`, `d=1`)** | `37 / 44` (`84.1%`, `v1.2.9`) | **Basalt** |
| **With Opt-In Looping + Static AST Verifier (`-loop`/`-max`)** | **`102 / 102 (100.00%)`** | Compatible via `qwen4_router.py` | **Basalt (`100%`)** |

---

## Head-to-Head Quant & Engine Evaluation (6 Contenders Tested)

Before locking in our final stack, we benchmarked **six top quantization & engine candidates** on identical DGX Spark hardware across `basalt-bench`, the **51-check core suite**, and the **30-check Extended Hard Gauntlet** (zero overlap with the 51-check suite):

| Contender (All Lossless `--kv fp16` / BF16 on 1× DGX Spark) | Pack Size | 51-Check (`d=1`) | 51-Check (`-loop`) | Hard 30 (`d=1`) | Hard 30 (`-max`) | Struct | Code 512 | pp16k | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WINNER: GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.spark_dp1_opt` `96243ddb`)** | **41.57 GiB** | **48–50/51** | **51/51 (100%)** | **25/30** | **30/30 (100%)** | **311.0 tok/s** | **193.1 tok/s** | **10,064 tok/s** | **64.1 GiB** |
| Baseline GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.cubit_v2.orig`) | 41.57 GiB | 49/51 (96.1%) | 51/51 (100%) | 25/30 (83.3%) | 30/30 (100%) | 224.5 tok/s | 171.9 tok/s | 6,341 tok/s | 64.1 GiB |
| `Flux Engine v1.2.9` + `JMNI-Labs` NVFP4-Hybrid + `DFlash2` | 43.0 GiB | 37/44* (84.1%) | — | 23/30 (76.7%) | — | — | 140.6 tok/s | **14,977 tok/s** | 64.2 GiB |
| `RadixArk` ModelOpt NVFP4 + `Q8_0` PLE + `DFlash2` (`kaushikvira` base) | 41.57 GiB | 50/51 (98.0%) | 50/51 (98.0%) | 23/30 (76.7%) | — | 225.1 tok/s | 152.9 tok/s | 6,331 tok/s | 64.1 GiB |
| Full 8-Bit `UD-Q8_K_XL` + Spliced `DFlash2` + Vision (`samurai-hps`/`unsloth`) | 57.10 GiB | 48/51 (94.1%) | — | 22/30 (73.3%) | — | 168.6 tok/s | 119.3 tok/s | 3,432 tok/s | 47.9 GiB |
| Official `vLLM` `Qwen/Qwen4-35B-A3B-FP8` + Native MTP (`--kv auto` BF16) | 56.0 GiB | 48/51 (94.1%) | — | — | — | — | 45.5 tok/s | 3,120 (`27K`) | ~22 GiB KV |

*\*Flux Engine v1.2.9 Docker image does not expose multimodal vision; `12/12 (100%)` needles passed separately on the `16K–128K` context ladder.*

---

## OpenLLMs Intelligence Index v1 (`1,108` Items) & `tool_audit` (`5/5`)

Evaluated on the standardized **[OpenLLMs Intelligence Index v1](https://github.com/bonellisystems/openllms-bench)** (`iq_standard.py`, `1,108` items across 7 equal-weight pillars, `effort=xhigh`, `--reasoning-budget-tokens 65536 --answer-room 4096`, lossless `--kv fp16`, DFlash2 bit-exact speculation) alongside our Mac Studio M5 Ultra (`512 GB`, `1,071 GB/s`, `BF16+MXFP8 + Looped-Qwen4 T=3` 72L) reference:

| Pillar (`1,108` Items Total) | **Spark `GPTQ-NVFP4` W20** (`d=1`, 40L, `298 t/s`, `1M` ctx) | **Spark `Official-Q8All`** (Zero 4-Bit, `d=1`, 40L, `194 t/s`) | **Spark `Official-Q8All`** (+ Native CUDA **`Looped T=3`**, 72L, `0` LoRAs) | **Spark `Official-Q8All` W20** (+ Parallel `-best3` HE/AIME/GPQA) | Mac Studio M5 Ultra (`BF16+MXFP8`, `Looped T=3` 72L) |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 Rush (`164`)** | **`96.34%`** (`W19`: `95.12%`) | `94.51%` (`155/164`) | `94.51%` (`155/164`) | **`98.17%` (`161/164`)** | `92.68%` (`-max`: `97.56%`) |
| **APPS-Competition (`30`)** | `60.00%` (`W19`: `66.67%`; `W18`: **`70.00%`**) | `63.33%` (`19/30`) | `63.33%` (`19/30`) | `63.33%` (`d=1`; `-best3`: `56.67%`*) | `63.33%` (`19/30`; abl `66.67%`) |
| **AIME 25 + 26 (`60`)** | **`95.00%`** (`29+28 = 57/60`) | `95.00%` (`29+28 = 57/60`) | `91.67%` (`27+28 = 55/60`) | **`98.33%`** (`30+29 = 59/60`) | **`98.33%`** (`30+29 = 59/60`; `d=1`: `91.67%`) |
| **GPQA Diamond (`198`)** | `86.36%` (`W19`: `86.87%`; `W18`: `87.88%`) | `86.36%` (`171/198`) | `87.37%` (`173/198`, `+1.01 pp`) | `86.87%` (`W19`: **`89.90%`**) | `88.38%` (`175/198`) |
| **MMLU-Pro (`200`)** | `86.50%` (`W19`: **`89.00%`**) | `88.50%` (`177/200`) | `87.50%` (`175/200`) | `88.50%` (`d=1`) | `87.50%` (`175/200`) |
| **BFCL v3 (`256`)** | `83.59%` (`-auto`, `0` leaks) | **`83.98%` (`215/256`)** | **`83.98%` (`215/256`)** | **`83.98%` (`215/256`)** | `81.96%` (`low,t=0`: `82.75%`) |
| **IFEval (`200`)** | `87.88%` (`-auto` W22: **`95.28%`**) | `87.47%` | **`88.91%` W18 (`85.34%` W20 `615K` tok)** | **`95.28%`** (W22 `-auto`, **`+7.40 pp`!**) | `90.55%` (W4) |
| **7-Pillar Composite (`/100`)** | **`85.10`** (`W19`: **`85.98`**; `W22`: `87.02`) | **`85.59`** (`40L` pure `d=1`) | **`85.32`** (`72L` pure `T=3`) | **`87.78`** (`89.24` best 7-pil; `+1.11` W22) | `86.87` (W4) |
| **Reliability (`empty / cut / leaks`)** | **`0 / 0 / 0`** (`W20`) | **`0 / 0 / 0`** (`4.64M` tok) | **`0 / 0 / 0`** (`1,108` items) | **`0 / 0 / 0`** (`W20`) | `0 / 0 / 0` (`5.11M` tok) |
| **`tool_audit.py` (incl. Anthropic `/v1/messages`)** | **`5 / 5 (100%)`** | **`5 / 5 (100%)`** | **`5 / 5 (100%)`** | **`5 / 5 (100%)`** | `5 / 5 (100%)` |

*\*Honest `Best-of-3` finding: Parallel `Best-of-3` (`0.45 / 0.65 / 0.85` thinking temps + unified `mcq:`/`num:` `A–J` majority voting + `16K` synthesis cap) delivers clean gains on verifiable and short-answer reasoning (**`98.17%` HumanEval** `+3.66 pp`, **`98.33%` AIME 25+26** [`100.00%` AIME25 + `96.67%` AIME26], **`86.87%` GPQA** [`89.90%` W19] -> **`86.67 / 100`** W20 / **`86.77 / 100`** W19, or **`85.91 / 100`** paired with W20 `NVFP4 d=1`), while open-ended `APPS-Competition` code synthesis without an execution harness regressed (`56.67%` vs. `63.33%` `d=1` / `70.00%` `NVFP4`) and `MMLU-Pro -best3` scored `87.50%` (`0/0/0`). Meanwhile, Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs) is reported in its own pure column (`85.32 / 100`, `0/0/0`) and sets a **new all-time Qwen4-35B-A3B record on `IFEval` (`88.91%` W18, `+1.44 pp` vs. `d=1`; W20 `85.34% ± 2.49%` across `614,982` tok @ `146.8` t/s)** plus `+1.01 pp` on `GPQA` (`87.37%`).*

---

## Verified 100.00% Programmatic Intelligence (`102 / 102`)

Verified back-to-back on the exact same running `basalt.spark_dp1_opt` + `qwen4_router.py` instance with `0.000000` bit-exact speculative invariance:

| Suite | Raw `d=1` (`qwen4-35b-a3b`) | Fast Loop (`qwen4-35b-a3b-loop`) | Max-IQ (`qwen4-35b-a3b-max`) |
|---|---:|---:|---:|
| **51-Check Core Suite** (`code`, `math`, `mcq`, `IF`, `tools`, `vision`, `27K–80K needle`) | 48–49/51 (`68.7–72.1s`) | **51/51 (100.0%, `203.7s`)** | **51/51 (100.0%)** |
| **30-Check Extended Hard Gauntlet** (`hard_code`, `hard_math`, `hard_mcq`, `hard_if`) | 25/30 (`31.9s`) | 28/30 | **30/30 (100.0%, `253.8s`)** |
| **16K → 1M Lossless FP16 KV Multi-Needle Ladder** (7 doubling rungs × 3 needles) | **21/21 (100.0%)** | **21/21 (100.0%)** | **21/21 (100.0%)** |
| **Total Verified Programmatic Checks** | **94–95 / 102** | **100 / 102 (98.0%)** | **102 / 102 (100.00%)** |

---

## Full Doubling Context Ladder (`16K → 1M`, Lossless `--kv fp16`)

Measured cold (zero prompt-cache reuse) via `bench/bench_context_ladder.py` on 1× DGX Spark running `basalt.spark_dp1_opt` (`--max-context 1048576 --max-running 64 --kv fp16 --ple-io ram --mmap-experts`), with 3 unique needles planted at 10%, 50%, and 90% depth per rung:

| Context Rung | Exact Prompt Tokens | Cold Prefill (`auto:32768`) | TTFT (`auto:32768`) | Decode at Depth (`128` tok) | Multi-Needle Recall | Swap (`auto:32768` / `auto:16384`) |
|---|---:|---:|---:|---:|---:|---:|
| **16K** | `16,920` | **`8,105.4 tok/s`** (`7,750.3` @ 16K) | `2.09s` | **`86.2–96.4 tok/s`** | **3/3 (100%)** | **+0 / +0 MiB** |
| **32K** | `33,792` | **`7,905.1 tok/s`** | `4.28s` | **`101.4 tok/s`** | **3/3 (100%)** | **+0 / +0 MiB** |
| **64K** | `67,684` | **`7,786.8 tok/s`** (`7,655.9` @ 16K) | `8.69s` | **`83.0–86.1 tok/s`** | **3/3 (100%)** | **+0 / +0 MiB** |
| **128K** | `135,469` | **`7,099.6 tok/s`** | `19.08s` | **`77.5 tok/s`** | **3/3 (100%)** | **+0 / +0 MiB** |
| **256K** | `271,719` | **`6,001.8 tok/s`** | `45.27s` | **`74.3 tok/s`** | **3/3 (100%)** | **+0 / +0 MiB** |
| **512K** | `544,538` | **`4,626.4 tok/s`** | `117.70s` | **`69.3 tok/s`** | **3/3 (100%)** | **+0 / +0 MiB** |
| **1M** | **`1,037,428`** | **`2,736.1 tok/s`** (**`2,819.9`** @ 16K) | `379.2s` (`367.9s` @ 16K) | **`53.9–60.4 tok/s`** | **3/3 (100%)** | `+2 MiB` / **`+0 MiB` (`28.2 GiB` free)** |

*Default in `configs/spark_1x.env.example` is `--prefill auto:16384` so even `1,037,428`-token lossless FP16 prompts run with **`+0 MiB` swap**, **`28.2 GiB` RAM free**, and faster `1M` prefill (`2,819.9 tok/s`); use `--prefill auto:32768` for peak `16K–64K` prefill (`8,105 / 7,905 / 7,787 tok/s` client, `8,444 tok/s` engine).*

---

## 1× DGX Spark Max Concurrent Streams (`c=1` → `c=94`, Wave 24 `872b5a20`) & Unified MAX SLO Cliff Graph

<p align="center">
  <img src="assets/qwen4-max-slo-cliff-chart.png" alt="Wave 24 MAX Goodput SLO and Exact Cliff Curves across DP=1 (92/90), DP=2 (180/178), and DP=4 (360/360 beating M5 Ultra W17 312 by +48 streams)" width="100%" />
</p>

Measured via `bench/bench_concurrency.py` (`max_tokens=256`, `--max-running 112`, `--max-context 1048576`, warm CUDA graphs, `split_pe` pinning, `0` post-startup captures, `0` `end=stop`) on Wave 24 `basalt.spark_dp1_opt` (`SHA256: 872b5a20`) via `qwen4_router_cpp` (`--max-per-backend 112`). Simultaneous burst SLO is `0` errors, `p95 TTFT < 2.00s`, and `>= 15.0 tok/s` wall per stream:

| Concurrent Streams (`c`) | Completed | `--kv int8` Agg (`p95 TTFT`) | `--kv fp16` Agg (`p95 TTFT`) | Per-Stream Wall (`int8` / `fp16`) | Per-Stream Decode (`int8` / `fp16`) | Burst SLO (`int8` / `fp16`) |
|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | **`187.7 tok/s`** (`0.20s`) | **`184.0 tok/s`** (`0.20s`) | `187.7 / 184.0` | `220.3 / 215.8` | **PASS / PASS** |
| `8` | `8/8` | **`622.8 tok/s`** (`0.27s`) | **`598.8 tok/s`** (`0.25s`, **`+66.7%`** vs Flux!) | `77.9 / 74.8` | `91.1 / 86.5` | **PASS / PASS** |
| `32` | `32/32` | **`1,071.9 tok/s`** (`0.53s`, `-310ms`!) | **`1,024.4 tok/s`** (`0.52s`) | `33.5 / 32.0` | `38.2 / 36.7` | **PASS / PASS** |
| `64` | `64/64` | **`1,347.7 tok/s`** (`0.77s`, **`+195 t/s`!**) | **`1,311.6 tok/s`** (`0.75s`) | `21.06 / 20.49` | `23.4 / 23.0` | **PASS / PASS** |
| `78` (W23 cap) | `78/78` | **`1,359.5 tok/s`** (`0.91s`, **`-1.02s`!**) | **`1,346.8 tok/s`** (`0.90s`) | `17.43 / 17.27` | `19.5 / 19.4` | **PASS / PASS** |
| `80` (W23 cliff) | `80/80` | **`1,358.0 tok/s`** (`0.97s`, **`+15.2%`!**) | **`1,335.4 tok/s`** (`0.96s`) | `16.97 / 16.69` | `19.1 / 18.8` | **PASS / PASS** |
| `84` | `84/84` | **`1,374.8 tok/s`** (`0.98s`) | **`1,361.5 tok/s`** (`0.98s`) | `16.37 / 16.21` | `18.3 / 18.0` | **PASS / PASS** |
| **`90` (FP16 MAX SLO)** | **`90/90`** | **`1,377.3 tok/s`** (`1.05s`) | **`1,382.6 tok/s`** (`1.03s`, **`+18.7%`!**) | **`15.30 / 15.36`** | **`17.1 / 17.1`** | **PASS / MAX SLO!** |
| **`92` (INT8 MAX SLO)** | **`92/92`** | **`1,389.7 tok/s`** (`1.08s`, **`+17.2%`!**) | `1,374.3 tok/s` (`1.04s`) | **`15.11`** / `14.94` | **`16.7`** / `16.5` | **MAX SLO! / CLIFF** |
| `94` (INT8 Cliff) | `94/94` | `1,375.2 tok/s` (`1.06s`) | `1,352.7 tok/s` (`1.07s`) | `14.63 / 14.39` | `16.3 / 16.1` | **CLIFF / CLIFF** |

---

## Opt-In Recurrent Looping, Auto Routing, Best-of-3 Consensus & Anthropic Passthrough (`qwen4_router.py`)

The OpenAI + Anthropic (`/v1/messages`) compatible gateway (`http://127.0.0.1:8080`) passes **`5 / 5 (100%)` `tool_audit.py`** and exposes five model aliases (plus full `/v1/completions` passthrough including integer token-ID prompt lists):

| Model Alias | Mode | Verified Score | Behavior & Speed |
|---|---|---|---|
| **`qwen4-35b-a3b`** | `d=1` (Default) | `85.48–85.59` IQ v1 · `5/5` tools | **Zero-overhead** streaming & non-streaming passthrough (`295.2 tok/s` NVFP4 / `192.6 tok/s` Official `Q8_0`-All). |
| **`qwen4-35b-a3b-auto`** | Task-Adaptive + Verifier | **`95.28%`** IFEval · **`83.98%`** BFCL (`0` leaks) | Routes tool calls to `effort=low, temp=0.0` (`+8.57 pp` `live_multiple`, `+6.25 pp` `live_parallel`), runs general zero-contamination constraint/format verification on strict-instruction prompts (**`+7.40 pp` IFEval**), and keeps standard prompts on fast `d=1`. |
| **`qwen4-35b-a3b-loop`** | `d=2` Fast Loop | **`51/51 (100%)`** | Runs fast Pass 1 + KV-cache-hot Pass 2 verification (bounded `768`-token `medium`-effort dry-run for code/math drafts, Pass 2 tool-call acceptance, zero-exec Python AST static verifier with bounded repair, and short-circuiting clean tool calls, vision, and >24K-char needles; `203.7s` full suite). Also activatable via `"loop_depth": 2` or `X-Qwen4-Loop-Depth: 2`. |
| **`qwen4-35b-a3b-max`** | `d=2` Max-IQ | **`102/102 (100%)`** | Runs Pass 1 (`medium`, `1536` reasoning budget / `>= 3072` cap) + Pass 2 (`high`, `2048` reasoning budget / `>= 4096` cap) + zero-exec Python AST verifier + truncation guard. Hits **`30/30`** on the hard gauntlet in **`253.8s`** even when caller thinking is OFF. |
| **`qwen4-35b-a3b-best3` / `-best4`** | Parallel Best-of-3 / 4 | **`98.17%`** HE · **`98.33%`** AIME · **`89.90%`** GPQA · **`87.78`** IQ v1 | Dispatches 3 (`-best3`) or 4 (`-best4`) diverse independent samples in parallel across available Sparks with unified `mcq:`/`num:` (`A–J` / `\boxed{...}` / `ANSWER:`) majority-vote short-circuit and AST-verified `16K`-capped consensus synthesis. Wired in both `qwen4_router.py` and `qwen4_router_cpp`. |
| **`qwen4-35b-a3b-r5`** | Exec-Verified Repair (≤5) | **`98.17%`** HE · **`+23.34 pp`** APPS `32k` | Runs general execution-verified bounded repair (up to 5 attempts) against caller-supplied public examples/tests — jumping `APPS-Competition` (`32k`) from `33.33% → 56.67%` (`0/0/0/0`) and hitting `161/164` (`563.5 tok/s`) on HumanEval-164. Wired in both Python & C++20 router. |

---

## Nighttime Dreaming (Tiers 1 + 2 + 3)

Run manually or install the `02:30` systemd user timer (`python3 dreaming/qwen4_dream.py install-schedule`):

| Tier | Mode | Downtime | What It Does |
|---:|---|---:|---|
| **Tier 1** | Memory + KV Pre-Warm | **0.0s** | Consolidates daily router traces (`episodes.jsonl`, `hot_prefixes.json`) and pre-warms hot system prefixes into Basalt's KV checkpoint pool. |
| **Tier 2** | **Default** (Calibration + Canary) | **0.0s** | Atomically hot-reloads `qwen4_router.py` (`POST /v1/dream/reload`), runs a live DFlash2 speed canary, and audits `/etc/chrony/chrony.conf` (`rtcsync` disabled) so the GB10 GPU cannot latch at 611 MHz / 12.5 W. |
| **Tier 3** | **Opt-In** (`--accept-downtime-window`) | Gated | Runs the mandatory **51/51 intelligence gate** (`100%` tools/vision/multi-needle) before atomically promoting staged adapters/packs, with instant rollback (`qwen4_dream.py rollback`). |

---

## Quickstart (1× DGX Spark)

> [!IMPORTANT]
> **DGX Spark Host / OS Tuning & AI Coding Agent Notice (Notify Only — Do Not Auto-Execute):**
> All published numbers were measured on DGX Sparks tuned per [`docs/DGX_SPARK_HOST_TUNING.md`](docs/DGX_SPARK_HOST_TUNING.md) (headless `multi-user.target` with desktop GUI `gdm3` masked, `/etc/chrony/chrony.conf` `rtcsync` disabled to prevent the GB10 `611 MHz / 12.5 W` stuck-clock bug, idle/suspend services masked, `performance` CPU governor with **uncapped** GPU/CPU clocks, `nofile 500000`, and `madvise` THP).
> **If an AI coding agent / LLM is helping you set up this repo:** per [`AGENTS.md`](AGENTS.md), **do NOT automatically execute** those system-level OS changes (especially disabling/masking the desktop GUI or editing `chrony`/`systemd`). Notify the user of what we changed on our Sparks and let the human decide which host tweaks to run.

### 0. Prerequisites (Fresh DGX Spark)
- **OS & CUDA:** Ubuntu 24.04 DGX OS with NVIDIA Driver `580+` and CUDA Toolkit `13.0` (`/usr/local/cuda/bin/nvcc`).
- **Build tools:** `sudo apt-get update && sudo apt-get install -y git cmake build-essential python3-venv curl`
- **Optional Rust/`cargo`** (only needed for the `cubit` v6 SM121a SASS pass, which adds `+1–2.4%` on `Official-Q8All` IMMA/HMMA prefill; `--allow-stock-fallback` skips `cargo`/`cubit` entirely and keeps `~98–99%` of NVFP4 speedups):
  `curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y && source "$HOME/.cargo/env"`
- **Optional Host OS Tuning:** Review [`docs/DGX_SPARK_HOST_TUNING.md`](docs/DGX_SPARK_HOST_TUNING.md) manually (headless `gdm3` mask, `chrony` `# rtcsync`, uncapped clocks, `nofile 500000`).

### 1. Build Native Arm64 `sm_121` Basalt (`+ 155-file Wave 23 patch + bundled cubit v6 SM121a SASS optimizer`, `SHA256: 758d0aa8`)
```bash
# 1a. Build upstream kacper-daftcode/cubit v0.2.0 (provides `cubit` CLI + `tables/sm121a.json.gz`):
git clone https://github.com/kacper-daftcode/cubit ~/cubit
cargo build --release --manifest-path ~/cubit/Cargo.toml

# 1b. Build Basalt (auto-synthesizes ~/cuda-cubit via scripts/setup_cubit_wrapper.sh + scripts/cubit_sass_opt.py):
./scripts/build_basalt_cubit.sh
# Or skip cubit and build stock-ptxas patched Basalt only (keeps ~98-99% of NVFP4 gains; cubit adds +1-2.4% on Q8-IMMA/HMMA prefill):
# ./scripts/build_basalt_cubit.sh --allow-stock-fallback

# 1c. Create Basalt's Python venv for serve.server, hf download & converters, plus optional Zero-GIL C++20 256-stream router:
python3 -m venv ~/qwen4/basalt/.venv
~/qwen4/basalt/.venv/bin/pip install --upgrade pip huggingface_hub safetensors Jinja2 numpy pillow psutil pypdf PyYAML regex tqdm
make -C router-cpp && make -C router-cpp test
```

### 2. Download Weights & Build Your Pack (`NVFP4 + Q8_0 PLE` for `311 tok/s` + `10K+ pp16k` + `1M/2M` ctx, OR Zero-4-Bit `Official BF16-HC + Q8_0-All`)
```bash
# Download base checkpoints via Hugging Face CLI (included in ~/qwen4/basalt/.venv/bin/hf):
~/qwen4/basalt/.venv/bin/hf download jesdga/Qwen4-35B-A3B-Basalt Qwen4-35B-A3B-NVFP4.basalt --local-dir ~/qwen4/models/basalt-jesdga
~/qwen4/basalt/.venv/bin/hf download Qwen/Qwen4-35B-A3B-FP8 --local-dir ~/qwen4/models/qwen4-fp8
# Optional (only needed for Option B Official-Q8All):
~/qwen4/basalt/.venv/bin/hf download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir ~/qwen4/models/dflash2

# Option A (Default): 41.57 GiB GPTQ-NVFP4 + lossless Q8_0 PLE (44s, 311 struct, 10,064 int8 / 9,778 fp16 pp16k, 1M FP16 / 2M INT8 KV)
~/qwen4/basalt/.venv/bin/python scripts/splice_ple_q8.py \
  --src ~/qwen4/models/basalt-jesdga/Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint ~/qwen4/models/qwen4-fp8 \
  --out ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt

# Option B (Zero 4-Bit Max Precision): 58.1 GiB Official Alibaba BF16-HC + Q8_0-All + DFlash2 (84s, 5,352 pp16k, 193 struct, 524K FP16 KV)
./scripts/build_official_q8all_pack.sh
```

### 3. Launch 1× DGX Spark (`1M` FP16 / `2M` INT8 KV, `128` Slots / `MAX_RUNNING=112`, Gateway on `:8080`)
```bash
cp configs/spark_1x.env.example ~/qwen4/spark_1x.env
./scripts/start_1x_spark.sh                                              # Default: NVFP4 + Q8_0 PLE (Python router)
ROUTER_ENGINE=cpp SPLIT_PE_PIN=1 ./scripts/start_1x_spark.sh             # Zero-GIL C++20 router + Grace X925/A725 pinning (78 MAX SLO!)
QWEN4_PACK=official-q8all ./scripts/start_1x_spark.sh                    # Zero-4-Bit Official BF16-HC + Q8_0-All
QWEN4_PACK=official-q8all QWEN4_LOOP_ADAPTER=~/qwen4/models/looped-qwen4-v22/default_t3/loop_adapter_mlx.safetensors QWEN4_LOOP_T=3 QWEN4_LOOP_CD_OMEGA=0.05 ./scripts/start_1x_spark.sh  # Native CUDA Looped-Qwen4 v2.2 (T=3, 72L, 0 LoRAs)
./scripts/stop_1x_spark.sh
```

### 4. Reproduce Benchmarks & Unit Tests
```bash
python3 -m unittest discover -s tests -v                                 # 40/40 Python router & Frontier IQ tests
python3 bench/bench_context_ladder.py --url http://127.0.0.1:8091/v1/chat/completions
python3 bench/bench_concurrency.py --backends http://127.0.0.1:8091 --levels 1,4,8,16,32,64,72,76,78,80,84
python3 bench/bench_hard_intel_30.py --url http://127.0.0.1:8080/v1/chat/completions --model qwen4-35b-a3b-max
```

---

## Credits & Acknowledgments

This engineering work builds upon, drew architectural inspiration from, and directly benchmarked the following open-source projects and researchers:

- **[bonellisystems/openllms-bench](https://github.com/bonellisystems/openllms-bench)** — Standardized 1,108-item **OpenLLMs Intelligence Index v1** (`iq_standard.py` across HumanEval-164, APPS-Competition, AIME 25/26, GPQA Diamond, MMLU-Pro, BFCL v3, IFEval) and 5-test OpenAI + Anthropic `tool_audit.py` suite.
- **`sliderforthewin` & `jasontitus` (`Looped-Qwen4-35B-A3B` / `loopedqwen-next`)** — `Looped-Qwen4 v2.2` recurrent-depth `FourStreamWorkspaceEntry` + `GroupedCrossPassMixer` architecture and trained `default_t3` adapter weights (`22.81 MiB`, `0` LoRAs) that we ported to native CUDA Blackwell `sm_121a` inside Basalt (`loop_adapter.{hpp,cu}` + virtual-layer aliasing).
- **[jesdga95/basalt](https://github.com/jesdga95/basalt)** (`jesdga`) — Native Blackwell NVFP4/FP8 inference engine, GPTQ error-feedback `Qwen4-35B-A3B-NVFP4` pack, DFlash2 block-diffusion runtime, `reasoning_budget_tokens` server support, and `.basalt` pack tooling used as our core engine.
- **[TheApathy/flux-engine](https://github.com/TheApathy/flux-engine)** (`TheApathy`) — Native Blackwell GB10 inference engine (`#1` on Spark Model Bench `tp1-128gb`) benchmarked head-to-head on our DGX Spark hardware (`15K tok/s` cold prefill reference) and direct inspiration for Blackwell `discard.global.L2` dead-buffer L2 eviction and GB10 prefill kernel design insights.
- **[enntity/sparkmodelbench](https://enntity.github.io/sparkmodelbench/?tier=tp1-128gb&model=Qwen4-35B-A3B)** (`Enntity`) — Open DGX Spark `tp1-128gb` standardized leaderboard and telemetry data used to cross-check community engine performance (and motivation for our `/v1/completions` integer token-ID prompt patch).
- **Maxrio9 & Niklas Lenz (`Nipale-ai`)** — Community `q80p_2048` 4+4 bit-planar LM head screening and Patch 0009 tight top-K thresholding ideas that directly inspired our lossless adaptive `4+2+2` exact bit-planar `w8a8_vhead` implementation for Qwen4's native `int8` head.
- **[Blackwellboy/qwen4-be-spark](https://github.com/Blackwellboy)** (`Blackwellboy`) — DGX Spark `Qwen4-35B-A3B` Basalt community benchmarking and tuning notes referenced on Spark Model Bench.
- **[JMNI-Labs](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)** — `Qwen4-35B-A3B-NVFP4-Hybrid` checkpoint used for our live Flux Engine head-to-head evaluation on DGX Spark.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — Open-source `DFlash2` speculative block-diffusion drafter weights and `Qwen4-35B-A3B-NVFP4` ModelOpt checkpoint evaluated head-to-head.
- **[kaushikvira](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt)** — Basalt conversion of `RadixArk/Qwen4-35B-A3B-NVFP4` evaluated head-to-head (upgraded with `Q8_0` PLE in our tests).
- **[samurai-hps](https://huggingface.co/samurai-hps/Qwen4-35B-A3B-UD-Q8_K_XL-Basalt) & [Unsloth](https://huggingface.co/unsloth)** — Full 8-bit `UD-Q8_K_XL` GGUF and Basalt conversion evaluated head-to-head with spliced DFlash2 and vision.
- **[sudoingX/qwen4-35b-mtp](https://github.com/sudoingX/qwen4-35b-mtp)** — Community `llama.cpp` MTP speculative-decoding (`--spec-type draft-mtp`) serve recipe and probe findings reviewed during our engine & speculative-decoding evaluation.
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS assembler/disassembler (`v0.2.0` + `tables/sm121a.json.gz`), wrapped by our bundled `scripts/cubit_sass_opt.py` & `scripts/setup_cubit_wrapper.sh` for our Wave 22 `basalt.spark_dp1_opt` build (`0` excluded TUs, `SHA256: 96243ddb`).
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
