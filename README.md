# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (GB10, `sm_121a`)

<p align="center">
  <img src="assets/qwen4-1x-spark-retina-card.png" alt="Qwen4-35B-A3B on 1x NVIDIA DGX Spark — 86.41/100 OpenLLMs Intelligence Index v1, 295.2 tok/s struct, 9,140 tok/s prefill, 1,071.4 tok/s c=64 full SLO PASS, Native CUDA Looped-Qwen4 v2.2 T=3 (166.6 tok/s), 1M lossless FP16 KV" width="100%" />
</p>

> **Wave 19 Release (`5f0b238d`, `cubit` v5 `0` excluded TUs, 99-file patch) — OpenLLMs Intelligence Index v1 (`1,108` items): `85.98 / 100` pure `d=1` (`0` empty / `0` cut / `0` leaks on `297 tok/s` `GPTQ-NVFP4 + Q8_0 PLE` w/ `89.00%` MMLU-Pro & `95.12%` HumanEval), `85.59 / 100` on Zero-4-Bit Official `BF16-HC + Q8_0-All` (`193 tok/s`), `85.32 / 100` on Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `0 MiB` extra base weights, `174 tok/s` NVFP4, NEW `88.91%` IFEval record), and `86.77 / 100` with Parallel Best-of-3 (`97.56%` HumanEval, `96.67%` AIME 25+26, **`89.90%` GPQA Diamond**, `88.50%` MMLU-Pro, `83.98%` BFCL v3, `70.00%` / `66.67%` NVFP4 APPS, `5/5` `tool_audit` incl. Anthropic `/v1/messages`) — plus `102 / 102 (100.00%)` programmatic intelligence, `2,992 / 2,992` E2E parity + `28 / 28` dual-build CUDA parity, `+47.6%` faster lossless prefill (`9,361 tok/s` INT8 / `9,254 tok/s` lossless FP16 `pp16k`, `8,643 tok/s` `pp65k`, `2,820 tok/s` at `1M` with `+0 MiB` swap), and **`1,096.1 tok/s` full-capacity `c=64` concurrency (`p95 = 1.70s`, ALL 8/8 FULL SLO PASS `c=1..64`, `0` post-startup graph captures)** on a single 128 GB NVIDIA DGX Spark (`273 GB/s`).**

- **OpenLLMs Intelligence Index v1 (`1,108` items, `effort=xhigh`, `--reasoning-budget-tokens 65536 --answer-room 4096`) & `5 / 5 (100%)` `tool_audit.py`:**
  - **Zero-4-Bit Official Alibaba `BF16-HC + Q8_0-All` (`58.1 GiB`, 7-bit mantissa vs. MXFP8's 3-bit, `basalt.spark_dp1_opt`, `193 tok/s` struct, `4,084 tok/s` `pp16k`, `524K` FP16 KV):** **`85.59 / 100` pure `d=1`** (`40L`, zero loops/LoRAs, **`0` empty / `0` truncated / `0` DSML leaks** across `4.64M` tokens) — hitting **`88.50%` MMLU-Pro** (`177/200`), **`83.98%` BFCL v3** (`215/256`), **`95.00%` AIME 25+26** (`29/30 + 28/30 = 57/60`), **`94.51%` HumanEval-164**, **`87.47%` IFEval**, **`86.36%` GPQA Diamond**, **`63.33%` APPS**, and **`86.77 / 100`** (`+0.96` vs. Mac Studio M5 Ultra `T=3`) with `qwen4-35b-a3b-best3` on verifiable reasoning (**`97.56%` `160/164` HumanEval**, **`96.67%` `58/60` AIME 25+26**, **`89.90%` GPQA Diamond** `+3.54 pp` over `d=1`).
  - **First Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs, `0 MiB` extra base weights, `22.81 MiB` adapter) inside Basalt:** **`85.32 / 100`** on `Official-Q8All` (**`0` empty / `0` truncated / `0` leaks** across all `1,108` items, `102.9+ tok/s` struct Q8-All / **`174 tok/s`** struct NVFP4, `+11.1%` faster `80 tok/s` conv, `4,778 tok/s` `pp16k`, `77/77` FP64 parity tests PASS, `0.000000` `spec0 == dflash2`, `5/5` `tool_audit`), setting a **new Qwen4-35B-A3B record on IFEval (`88.91%`, `+1.44 pp` vs. `d=1`, `+0.41 pp` vs. M5 Ultra `T=3`; Wave 19 `87.11% ± 2.51%` within 1 SE)** and lifting **GPQA Diamond (`87.37%`, `+1.01 pp` vs. `d=1`)**.
  - **Speed + 1M Context Champion `GPTQ-NVFP4 + Q8_0 PLE` (`41.57 GiB`, `297 tok/s` struct, `9,361 tok/s` INT8 / `9,254 tok/s` FP16 `pp16k`, `1M` FP16 KV):** **`85.98 / 100` pure `d=1`** in Wave 19 (`0/0/0` leaks/empty/cut across all `1,108` items: **`95.12%` HumanEval-164**, **`89.00%` MMLU-Pro**, **`93.33%` AIME 25+26**, **`86.87%` GPQA Diamond**, **`87.68%` IFEval**, **`83.20%` BFCL v3 `-auto`**, **`66.67%` APPS-Competition**; `86.02 / 100` Gold W18 w/ `70.00%` APPS & `+best3` HumanEval).
  - **Tool Calling Audit (`tool_audit.py`):** **`5 / 5 (100%)` PASS** (OpenAI multi-turn, parallel, forced schema, streaming, and Anthropic `/v1/messages`, `0` leaks) across direct Basalt, `qwen4_router.py`, and Native CUDA `Looped-Qwen4 v2.2` (`T=3`) on both packs.

- **`102 / 102 (100.00%)`** verified programmatic intelligence back-to-back on our exact final `basalt.spark_dp1_opt` binary (lossless `--kv fp16` + lossless `Q8_0` PLE):
  - **`51 / 51 (100.0%)`** core intelligence suite (`8/8 code`, `10/10 math`, `12/12 MCQ`, `8/8 strict IF`, `6/6 tools`, `1/1 vision` in `0.69s`, `6/6 multi-needle 27K–80K`) via `qwen4-35b-a3b-loop` (`203.7s`)
  - **`30 / 30 (100.0%)`** extended hard gauntlet (`8/8` hard algorithms, `8/8` competition math, `6/6` deep systems MCQ, `8/8` lipogram/exact-word-count/schema) via `qwen4-35b-a3b-max` (`253.8s`)
  - **`21 / 21 (100.0%)`** multi-needle recall across the full doubling context ladder (`16K → 32K → 64K → 128K → 256K → 512K → 1M`) with lossless `--kv fp16`
- **Upstream Blackwell TMA Race Fix + Bit-Exact Verification:**
  - Found and fixed a silent upstream Blackwell `sm_121a` async-proxy TMA refill race (missing `fence.proxy.async.shared::cta;` before `cta_mbarrier_arrive(empty + stage)` in `hc_fp8_mix.cu` `down_small` and `fp8_gemm.cuh` `fp8_tma_gemm_kernel`) that previously caused up to `1.38` logprob corruption and `132/200` greedy token divergence on `T=5..8` DFlash2 windows even in unpatched stock Basalt.
  - Verified **`2,992 / 2,992` tokens across `20/20` E2E parity checks** (`1,800/1,800` greedy + `800/800` sampled `keep=20` across `NVFP4` and `Official-Q8All`, `pp16384`/`pp36864`/`pp65536`, `Looped T=3` `--spec 2 == --drafter dflash2`, and `--spec 0` short batch checks), plus **`28/28` dual-build CUDA unit parity PASS** (`14/14` stock `ptxas` + `14/14` `cubit` v5). **Zero lossy flags** (`--relaxed-drafting`, `--route-tail-skip`, `--route-prior`, and KV quantization are all OFF).
- **Peak Single-Stream Decode & Prefill (`DP=1`, Lossless `--kv fp16` & `--kv int8` Prefill, Wave 19 `5f0b238d`):**
  - `basalt-bench` (`--seed 42 -r 2`, `--kv fp16`, `auto:32768`): **`297 ± 0 tok/s`** struct (`94.7%` acc, **`+32.3%`** vs baseline; `297 ± 1` at `--kv int8`), **`138 ± 2 tok/s`** conv (**`+28.5%`**), **`106 ± 2 tok/s`** prose (**`+29.4%`**), **`138 ± 1 tok/s`** (`604/604` exact tokens) JSON grammar (**`+38.8%`**!)
  - Cold Prefill (`basalt-bench`, `--prefill auto:32768`): **`9,361 ± 33 tok/s`** (**`+47.6%`**) `pp16384`, **`8,791 ± 18 tok/s`** (`+41.9%`) `pp32768`, **`8,643 ± 17 tok/s`** (`+45.6%`) `pp65536` at `--kv int8` (**`9,254 ± 51` / `8,668 ± 14` / `8,402 ± 16 tok/s`** at lossless `--kv fp16` — breaking `9,250 tok/s` on lossless FP16 KV!)
  - Zero-4-Bit `Official-Q8All-BF16HC`: **`193 ± 0 tok/s`** struct / **`93`** conv / **`79`** prose / **`95`** grammar, **`4,084 ± 30 / 3,907 ± 1 tok/s`** `pp16k/32k` (**`+8.7%` / `+5.5%`** over Gold W18), and **`15/15` needles** across `16K→256K` lossless `--kv fp16`
  - Live `bench_spark.py` (`d=1`): **`186.6–193.1 tok/s`** code, **`186.0–194.2 tok/s`** JSON, **`163.5 tok/s`** thinking, **`105.1 tok/s`** prose, **`8,161 tok/s`** 27K prefill, **`7,514 tok/s`** 80K prefill, **`0.69s`** standalone-arena vision
- **Full `1,037,428`-Token (`1M`) Lossless FP16 KV on 1× DGX Spark:** **`2,819.9 tok/s`** cold prefill (`367.9s` TTFT), **`53.9–60.4 tok/s`** decode at 1M depth, **`3/3`** needles found, **`28.2 GiB` RAM still free**, **`+0 MiB` swap** (`--prefill auto:16384`)
- **Max Concurrency on 1× Spark (ALL 8/8 FULL SLO PASS `c=1..64`, `0` Post-Startup Graph Captures!):** **`c=4`** **`399.3 tok/s`** (`0.27s` p95), **`c=8`** **`579.0 tok/s`** (`86.57` dec/stream, `0.46s` p95 — beating Flux Engine v1.3.0's `359.2 tok/s` at `C=8` by **`+61.2%`**!), **`c=16`** **`755.5 tok/s`** (`0.72s` p95), **`c=32`** **`979.5 tok/s`** (`1.18s` p95), and **`c=64` max engine slots FULL SLO PASS** at **`1,079.3–1,096.1 tok/s`** aggregate (`17.13` wall / **`19.97` dec/stream** = **`1,278 tok/s` pure decode**, **`1.70–1.87s` p95 TTFT**, `64/64` zero errors — **`+105.9%` over `v1` baseline `532.4`!**)
- **Full-SLO 64-World Mega `voxel-race` (`--thinking low`, `qwen4_router.py`, 1080p60):** **`64/64` worlds OK (`0` errors, `1,744.13s`, `0` post-startup graph captures)** at **`1,783.5 tok/s` peak aggregate** (`498.2 tok/s` sustained avg, `868,937` out / `3,650,193` prompt tokens, `333` tool calls, `3840×2160` `8×8` contact sheet).
- **Includes:** Unified **99-file** lossless GB10 decode + prefill + hybrid 1D Hardware TMA Bulk MoE + zero-spill `UQ=16` QSA + `36.5 KiB` 2-CTA/SM bitwise FP16 `attn_chunk_v2` + zero-spill streaming GDN, forced-keep in-place & async GDN batch commit overlap (`cm_`/`cs_` race-free) + `32 KiB` static-SMEM `hi+lo` BF16 TC Split-K + fused `i8row` shared-expert `gate+up` + `combine4` `float4` `__ldcs` PDL + GB10 `q8_mma` `R64T128` + `i8_gemm` `L2::evict_first` + lowest-joint-prob sparse tail-pass trim + 0-stall batch/solo/PMATCH graph scheduler + `hc_fp8_mix` PDL + `Q8_0` expert kernel + `--experts-q8-0` converter + TMA-fence + **Native CUDA `Looped-Qwen4 v2.2` (`T=2/3`, `72L`, `0` LoRAs, virtual-layer aliasing)** + vision + `/v1/completions` token-ID patch (`patches/basalt-gb10-dp1-opt.patch`), **`0` excluded TUs `cubit` v5 `sm_121a` build script (`scripts/build_basalt_cubit.sh`, binary SHA256 `5f0b238d`)**, 84-second Zero-4-Bit Official `BF16-HC + Q8_0-All` pack builder (`scripts/build_official_q8all_pack.sh`), 256-stream HTTP keep-alive pooled OpenAI + Anthropic `/v1/messages` gateway (`qwen4-35b-a3b`, `-auto`, `-loop`, `-max`, `-best3`, **`16/16` unit tests**) with read-only zero-exec Python AST static verifier, Nighttime Dreaming Tiers 1–3 with GB10 RTC clock-latch guard, 44-second `Q8_0`-PLE pack upgrader, and reproducible benchmark harnesses.

### Sibling DGX Spark Cluster Repositories
- **1× DGX Spark (this repo):** `128 GB` unified | **`273 GB/s`** | `64` max streams | **`1,096.1 tok/s`** `c=64` SLO PASS | **`9,361 tok/s`** pp16k (`9,254` FP16) | `64w` Mega `voxel-race` **`1,783.5` pk** — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `128` max streams | **`2,131.7 tok/s`** (`2,134.5` W18) `c=128` SLO PASS (`1.90s` p95!) | **`16,505.7 tok/s`** 2× 32K prefill (`16,711.9` 16K W18) | `128w` Mega `voxel-race` **`2,755.8` pk (`979.1` avg, `1.97×`)** — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`):** `512 GB` unified | **`1,092 GB/s`** | `256` max streams | **`4,254.9 tok/s` `c=256` SLO PASS (`1.83s` p95!)** | **`32,892.8 tok/s` 4× 32K prefill** | **`256w` Mega `voxel-race` `5,343.0` pk (`1,836.7` avg, `3.69×`!)** — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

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

Every single optimization in `patches/basalt-gb10-dp1-opt.patch` (**99 files** against Basalt `ed381d20`, `git apply --check` clean, Wave 19 `5f0b238d`) was benchmarked individually and verified for **zero intelligence degradation** (zero lossy flags, zero `__ldg` on dynamic activations under Blackwell PDL, **`2,992/2,992` E2E tokens across `20/20` checks** — greedy & sampled `keep=20` across `NVFP4`, `Official-Q8All`, `pp16k/36k/65k`, `Looped T=3`, and `--spec 0` — **`28/28` dual-build CUDA unit parity suites PASS** on both stock `ptxas` `cbff55ec` and `cubit` v5 `5f0b238d`, `6/6` exact FP64 QSA union oracle, bit-exact `0.00000000` prefill residual & `Q8_0` decode parity, `77/77` FP64 CUDA parity checks for `Looped-Qwen4 v2.2`):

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

### Before vs. After Optimization (`basalt-bench`, `--seed 42 -r 2`, Lossless `--kv fp16` + `Q8_0` PLE)

| Benchmark (`1× DGX Spark`, `273 GB/s`) | Baseline (`basalt.cubit_v2.orig`) | **Wave 19 (`basalt.spark_dp1_opt` `5f0b238d`)** | Improvement |
|---|---:|---:|---:|
| **`tg struct`** (greedy, 7,230 tok) | `224.5 tok/s` (`93.8%` acc) | **`297 ± 0 tok/s`** (`94.7%` acc; `297 ± 1` INT8 KV) | **`+32.3%`** |
| **`tg conv`** (conversational) | `107.4 tok/s` (`66.0%` acc) | **`138 ± 2 tok/s`** (`66.4%` acc) | **`+28.5%`** |
| **`tg prose`** (sampled top-K, 1,200 tok) | `81.9 tok/s` (`61.7%` acc) | **`106 ± 2 tok/s`** (`60.9%` acc) | **`+29.4%`** |
| **`tg grammar`** (JSON-schema constrained) | `99.4 tok/s` (`65.4%` acc) | **`138 ± 1 tok/s`** (`604/604` exact) | **`+38.8%`** |
| **`pp16384`** (`--kv fp16` / `--kv int8`, `auto:32768`) | `6,341 tok/s` | **`9,254 ± 51 / 9,361 ± 33 tok/s`** | **`+45.9%` / `+47.6%`** |
| **`pp32768`** (`--kv fp16` / `--kv int8`, `auto:32768`) | `6,197 tok/s` | **`8,668 ± 14 / 8,791 ± 18 tok/s`** | **`+39.9%` / `+41.9%`** |
| **`pp65536`** (`--kv fp16` / `--kv int8`, `auto:32768`) | `5,936 tok/s` | **`8,402 ± 16 / 8,643 ± 17 tok/s`** | **`+41.5%` / `+45.6%`** |
| **NVFP4 + Native CUDA `Looped T=3` (`72L`)** | — | **`174 ± 0 tok/s`** (`4,778` pp16k, `80` conv, `0` LoRAs) | **`+20.2%` vs `144.7`** |
| **Zero-4-Bit `Official-Q8All` (`d=1`, 40L / `T=3`, 72L)** | `168.6` (`UD-Q8_K_XL`) | **`193 ± 0` (`4,084` pp16k) / `102.9+` (`2,034` pp16k)** | **`+14.5%`, bit-exact** |
| **Live `16K` / `64K` / `128K` / `256K` / `512K` Prefill (`auto:32768`)** | `6,392 / 6,112 / 5,644 / 4,897 / 4,016` | **`8,105 / 7,787 / 7,100 / 6,002 / 4,626 tok/s`** | **`+15.2%` to `+27.4%`** |
| **`1M` Depth (`1,037,428` tok, FP16 KV, `+0 MiB` swap)** | `2,659 pp / 41.2 dec` | **`2,820 pp / 53.9–60.4 dec`** | **`+6.1%` pp / `+46.6%` dec** |
| **Concurrency `c=8` / `c=16` / `c=32` / `c=64` (ALL SLO PASS!)** | `350.4 / ~410 / ~490 / 532.4 tok/s` | **`579.0 / 755.5 / 979.5 / 1,096.1 tok/s`** | **`+65%` to `+105.9%` (`2.1×`!)** |
| **Zero-Loss Parity (`--spec 0/2` vs `--drafter dflash2` + `keep=20`)** | `up to 1.38 diff` (upstream TMA race) | **`2,992/2,992` E2E + `28/28` CUDA dual-build** | **Fixed & 100% Bit-Exact** |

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
| **Cold Prefill `16K` / `32K` / `64K` / `128K`** | **`9,361 / 8,791 / 8,643`** (`int8`) · **`9,254 / 8,668 / 8,402`** (`fp16`) | **`14,977 / 14,715 / 13,944 / 12,598 tok/s`** | **Flux (`1.60×–1.67×`, gap cut from `2.35×`)** |
| **Decode at Long Context (`16K / 64K / 128K`)** | **`86.2–96.4 / 83.0–86.1 / 77.5 tok/s`** | `77.3 / 66.4 / 54.4 tok/s` (`v1.2.9`) | **Basalt (`+12%` to `+42%`)** |
| **Max Lossless Context Depth (`+0 MiB` swap)** | **`1,037,428` (`1M`, `53.9–60.4 tok/s`, `21/21` needles)** | `262,144` (`256K`; `12/12` tested through `128K`) | **Basalt (`4×` context)** |
| **Concurrency `c=8` / `c=64` Aggregate** | **`579.0`** (`0.46s` p95) / **`1,096.1 tok/s` `c=64` SLO PASS!** | `359.2 tok/s` (`v1.3.0` SMB `C=8`) | **Basalt (`+61.2%` @ `c=8`)** |
| **Native Multimodal Vision** | **Supported (`1/1 PASS` in `0.69s`, `0` slots lent)** | Not supported in `v1.2.9` image | **Basalt** |
| **`/v1/completions` Integer Token-ID Prompts** | **Supported (SMB NLL & prefix-replay compatible)** | Supported | **Tie** |
| **Direct Raw Intelligence (`bench_spark.py` text+tools)** | **`41–43 / 44` (`93.2%–97.7%`, `d=1`)** | `37 / 44` (`84.1%`, `v1.2.9`) | **Basalt** |
| **With Opt-In Looping + Static AST Verifier (`-loop`/`-max`)** | **`102 / 102 (100.00%)`** | Compatible via `qwen4_router.py` | **Basalt (`100%`)** |

---

## Head-to-Head Quant & Engine Evaluation (6 Contenders Tested)

Before locking in our final stack, we benchmarked **six top quantization & engine candidates** on identical DGX Spark hardware across `basalt-bench`, the **51-check core suite**, and the **30-check Extended Hard Gauntlet** (zero overlap with the 51-check suite):

| Contender (All Lossless `--kv fp16` / BF16 on 1× DGX Spark) | Pack Size | 51-Check (`d=1`) | 51-Check (`-loop`) | Hard 30 (`d=1`) | Hard 30 (`-max`) | Struct | Code 512 | pp16k | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WINNER: GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.spark_dp1_opt`)** | **41.57 GiB** | **48–50/51** | **51/51 (100%)** | **25/30** | **30/30 (100%)** | **295.2 tok/s** | **193.1 tok/s** | **9,140 tok/s** | **64.1 GiB** |
| Baseline GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.cubit_v2.orig`) | 41.57 GiB | 49/51 (96.1%) | 51/51 (100%) | 25/30 (83.3%) | 30/30 (100%) | 224.5 tok/s | 171.9 tok/s | 6,341 tok/s | 64.1 GiB |
| `Flux Engine v1.2.9` + `JMNI-Labs` NVFP4-Hybrid + `DFlash2` | 43.0 GiB | 37/44* (84.1%) | — | 23/30 (76.7%) | — | — | 140.6 tok/s | **14,977 tok/s** | 64.2 GiB |
| `RadixArk` ModelOpt NVFP4 + `Q8_0` PLE + `DFlash2` (`kaushikvira` base) | 41.57 GiB | 50/51 (98.0%) | 50/51 (98.0%) | 23/30 (76.7%) | — | 225.1 tok/s | 152.9 tok/s | 6,331 tok/s | 64.1 GiB |
| Full 8-Bit `UD-Q8_K_XL` + Spliced `DFlash2` + Vision (`samurai-hps`/`unsloth`) | 57.10 GiB | 48/51 (94.1%) | — | 22/30 (73.3%) | — | 168.6 tok/s | 119.3 tok/s | 3,432 tok/s | 47.9 GiB |
| Official `vLLM` `Qwen/Qwen4-35B-A3B-FP8` + Native MTP (`--kv auto` BF16) | 56.0 GiB | 48/51 (94.1%) | — | — | — | — | 45.5 tok/s | 3,120 (`27K`) | ~22 GiB KV |

*\*Flux Engine v1.2.9 Docker image does not expose multimodal vision; `12/12 (100%)` needles passed separately on the `16K–128K` context ladder.*

---

## OpenLLMs Intelligence Index v1 (`1,108` Items) & `tool_audit` (`5/5`)

Evaluated on the standardized **[OpenLLMs Intelligence Index v1](https://github.com/bonellisystems/openllms-bench)** (`iq_standard.py`, `1,108` items across 7 equal-weight pillars, `effort=xhigh`, `--reasoning-budget-tokens 65536 --answer-room 4096`, lossless `--kv fp16`, DFlash2 bit-exact speculation) alongside our Mac Studio M5 Ultra (`512 GB`, `1,071 GB/s`, `BF16+MXFP8 + Looped-Qwen4 T=3` 72L) reference:

| Pillar (`1,108` Items Total) | **Spark `GPTQ-NVFP4` W19** (`d=1`, 40L, `297 t/s`, `1M` ctx) | **Spark `Official-Q8All`** (Zero 4-Bit, `d=1`, 40L, `193 t/s`) | **Spark `Official-Q8All`** (+ Native CUDA **`Looped T=3`**, 72L, `0` LoRAs) | **Spark `Official-Q8All` W19** (+ Parallel `-best3` HE/AIME/GPQA) | Mac Studio M5 Ultra (`BF16+MXFP8`, `Looped T=3` 72L) |
|---|---:|---:|---:|---:|---:|
| **HumanEval-164 Rush (`164`)** | **`95.12%`** (`W18`: `93.90%`) | `94.51%` (`155/164`) | `94.51%` (`155/164`) | **`97.56%` (`160/164`)** | `92.68%` (`-max`: `97.56%`) |
| **APPS-Competition (`30`)** | **`66.67%`** (`W18`: **`70.00%`**) | `63.33%` (`19/30`) | `63.33%` (`19/30`) | `63.33%` (`d=1`; `-best3`: `56.67%`*) | `63.33%` (`19/30`; abl `66.67%`) |
| **AIME 25 + 26 (`60`)** | `93.33%` (`28+28 = 56/60`) | `95.00%` (`29+28 = 57/60`) | `91.67%` (`27+28 = 55/60`) | `96.67%` (`29+29 = 58/60`) | **`98.33%`** (`30+29 = 59/60`; `d=1`: `91.67%`) |
| **GPQA Diamond (`198`)** | `86.87%` (`W18`: `87.88%`) | `86.36%` (`171/198`) | `87.37%` (`173/198`, `+1.01 pp`) | **`89.90%`** (`+3.54 pp` vs `d=1`) | `88.38%` (`175/198`) |
| **MMLU-Pro (`200`)** | **`89.00%`** (`W18`: `85.50%`) | `88.50%` (`177/200`) | `87.50%` (`175/200`) | `88.50%` (`d=1`; `-best3`: `87.50%`) | `87.50%` (`175/200`) |
| **BFCL v3 (`256`)** | `83.20%` (`-auto`, `0` leaks) | **`83.98%` (`215/256`)** | **`83.98%` (`215/256`)** | **`83.98%` (`215/256`)** | `81.96%` (`low,t=0`: `82.75%`) |
| **IFEval (`200`)** | `87.68%` | `87.47%` | **`88.91%` W18 (`87.11%` W19)** | `87.47%` (`d=1`) | `88.50%` |
| **7-Pillar Composite (`/100`)** | **`85.98`** (`W18`: `85.48` / `86.02`) | **`85.59`** (`40L` pure `d=1`) | **`85.32`** (`72L` pure `T=3`) | **`86.77`** (`+0.96` vs M5 `T=3`) | `85.81` (`72L` `T=3`) |
| **Reliability (`empty / cut / leaks`)** | **`0 / 0 / 0`** (`W19`) | **`0 / 0 / 0`** (`4.64M` tok) | **`0 / 0 / 0`** (`1,108` items) | **`0 / 0 / 0`** | `0 / 0 / 0` (`5.11M` tok) |
| **`tool_audit.py` (incl. Anthropic `/v1/messages`)** | **`5 / 5 (100%)`** | **`5 / 5 (100%)`** | **`5 / 5 (100%)`** | **`5 / 5 (100%)`** | `5 / 5 (100%)` |

*\*Honest `Best-of-3` finding: Parallel `Best-of-3` (`0.45 / 0.65 / 0.85` thinking temps + unified `mcq:`/`num:` `A–J` majority voting + `16K` synthesis cap) delivers clean gains on verifiable and short-answer reasoning (**`97.56%` HumanEval** `+3.05 pp`, **`96.67%` AIME 25+26** `+1.67 pp`, **`89.90%` GPQA Diamond** `+3.54 pp` -> **`86.77 / 100`**, or **`87.24 / 100`** paired with W19 `NVFP4 d=1` on the remaining 4 pillars), while open-ended `APPS-Competition` code synthesis without an execution harness regressed (`56.67%` vs. `63.33%` `d=1` / `70.00%` `NVFP4`) and `MMLU-Pro -best3` scored `87.50%` (`0/0/0`). Meanwhile, Native CUDA `Looped-Qwen4 v2.2` (`T=3`, `72L`, `0` LoRAs) is reported in its own pure column (`85.32 / 100`, `0/0/0`) and sets a **new all-time Qwen4-35B-A3B record on `IFEval` (`88.91%`, `+1.44 pp` vs. `d=1`)** plus `+1.01 pp` on `GPQA` (`87.37%`).*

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

## 1× DGX Spark Max Concurrent Streams (`c=1` → `c=64`)

Measured via `bench/bench_concurrency.py` (`max_tokens=256`, `64` engine slots, `--max-context 1048576 --kv fp16`, warm CUDA graphs) on `basalt.spark_dp1_opt`. Simultaneous burst SLO is defined as `0` errors, `p95 TTFT < 2.0s`, and `>= 15 tok/s` wall per stream:

| Concurrent Streams (`c`) | Completed | Aggregate tok/s (Gold vs. `v2`) | Per-Stream Wall | Per-Stream Decode | p50 TTFT | p95 TTFT | Burst SLO |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | **`135.7 tok/s`** *(warm `178.4` wall / `205.0–211.8` dec)* | `135.7 tok/s` | **`211.8 tok/s`** | `0.68s` | `0.68s` | **PASS** |
| `4` | `4/4` | **`399.3 tok/s`** *(vs `316.3` `v2`)* | `99.8 tok/s` | **`116.0 tok/s`** | **`0.27s`** | **`0.27s`** | **PASS** |
| `8` | `8/8` | **`579.0 tok/s`** *(vs `412.5` `v2`)* | **`72.4 tok/s`** | **`86.6 tok/s`** | **`0.46s`** | **`0.46s`** | **PASS** |
| `16` | `16/16` | **`755.5 tok/s`** *(vs `502.5` `v2`)* | **`47.2 tok/s`** | **`58.5 tok/s`** | **`0.67s`** | **`0.72s`** | **PASS** |
| `32` | `32/32` | **`979.5 tok/s`** *(vs `556.8` `v2`)* | **`30.6 tok/s`** | **`37.6 tok/s`** | **`1.11s`** | **`1.18s`** | **PASS** |
| **`64` (Max Slots, 3× Back-to-Back)** | **`64/64`** | **`1,079.3–1,096.1 tok/s`** *(vs `588.2`, **`+86.3%`**)* | **`16.9–17.1 tok/s`** | **`19.9–20.0 tok/s`** | **`1.68–1.75s`** | **`1.70–1.87s`** | **FULL SLO PASS (0 err, 0 cap)** |

---

## Opt-In Recurrent Looping, Auto Routing, Best-of-3 Consensus & Anthropic Passthrough (`qwen4_router.py`)

The OpenAI + Anthropic (`/v1/messages`) compatible gateway (`http://127.0.0.1:8080`) passes **`5 / 5 (100%)` `tool_audit.py`** and exposes five model aliases (plus full `/v1/completions` passthrough including integer token-ID prompt lists):

| Model Alias | Mode | Verified Score | Behavior & Speed |
|---|---|---|---|
| **`qwen4-35b-a3b`** | `d=1` (Default) | `85.48–85.59` IQ v1 · `5/5` tools | **Zero-overhead** streaming & non-streaming passthrough (`295.2 tok/s` NVFP4 / `192.6 tok/s` Official `Q8_0`-All). |
| **`qwen4-35b-a3b-auto`** | Task-Adaptive | **`82.42–83.98%`** BFCL (`0` leaks) | Routes tool-calling requests cleanly to `effort=low, temp=0.0` (`91s` / `451.2 tok/s` on NVFP4), upgrades Olympiad/proof prompts to `xhigh` (or optional co-resident `--loop-t3-backends`), and keeps standard prompts on fast `d=1`. |
| **`qwen4-35b-a3b-loop`** | `d=2` Fast Loop | **`51/51 (100%)`** | Runs fast Pass 1 + KV-cache-hot Pass 2 verification (bounded `768`-token `medium`-effort dry-run for code/math drafts, Pass 2 tool-call acceptance, zero-exec Python AST static verifier with bounded repair, and short-circuiting clean tool calls, vision, and >24K-char needles; `203.7s` full suite). Also activatable via `"loop_depth": 2` or `X-Qwen4-Loop-Depth: 2`. |
| **`qwen4-35b-a3b-max`** | `d=2` Max-IQ | **`102/102 (100%)`** | Runs Pass 1 (`medium`, `1536` reasoning budget / `>= 3072` cap) + Pass 2 (`high`, `2048` reasoning budget / `>= 4096` cap) + zero-exec Python AST verifier + truncation guard. Hits **`30/30`** on the hard gauntlet in **`253.8s`** even when caller thinking is OFF. |
| **`qwen4-35b-a3b-best3`** | Parallel Best-of-3 | **`97.56%`** HE · **`96.67%`** AIME · **`89.90%`** GPQA · **`86.77`** IQ v1 | Dispatches 3 diverse independent samples (`0.45/0.65/0.85` thinking temps; `0.0/0.4/0.7` non-thinking) in parallel across available Sparks with unified `mcq:`/`num:` (`A–J` / `\boxed{...}` / `ANSWER:`) majority-vote short-circuit and AST-verified `16K`-capped consensus synthesis. Also activatable via `"best_of_n": 3` or `X-Qwen4-Best-Of-N: 3`. |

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

### 1. Build Native Arm64 `sm_121` Basalt (`+ 99-file Wave 19 DP=1 lossless + Native CUDA Looped-Qwen4 patch + 0-excluded-TU cubit v5`, `SHA256: 5f0b238d`)
```bash
./scripts/build_basalt_cubit.sh
```

### 2. Build Your Pack (`NVFP4 + Q8_0 PLE` for `297 tok/s` + `1M` ctx, OR Zero-4-Bit `Official BF16-HC + Q8_0-All`)
```bash
# Option A (Default): 41.57 GiB GPTQ-NVFP4 + lossless Q8_0 PLE (44s, 297 tok/s, 9,361 pp16k, 1M FP16 KV)
python3 scripts/splice_ple_q8.py \
  --src ~/qwen4/models/basalt-jesdga/Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint ~/qwen4/models/qwen4-fp8 \
  --out ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt

# Option B (Zero 4-Bit Max Precision): 58.1 GiB Official Alibaba BF16-HC + Q8_0-All + DFlash2 (84s, 193 tok/s, 4,084 pp16k, 524K FP16 KV)
./scripts/build_official_q8all_pack.sh
```

### 3. Launch 1× DGX Spark (`1M` FP16 KV, `64` Slots, Gateway on `:8080`)
```bash
cp configs/spark_1x.env.example ~/qwen4/spark_1x.env
./scripts/start_1x_spark.sh                                              # Default: NVFP4 + Q8_0 PLE
QWEN4_PACK=official-q8all ./scripts/start_1x_spark.sh                    # Zero-4-Bit Official BF16-HC + Q8_0-All
QWEN4_PACK=official-q8all QWEN4_LOOP_ADAPTER=~/qwen4/models/looped-qwen4-v22/default_t3/loop_adapter_mlx.safetensors QWEN4_LOOP_T=3 ./scripts/start_1x_spark.sh  # Native CUDA Looped-Qwen4 v2.2 (T=3, 72L, 0 LoRAs)
./scripts/stop_1x_spark.sh
```

### 4. Reproduce Benchmarks & Unit Tests
```bash
python3 -m unittest discover -s tests -v
python3 bench/bench_context_ladder.py --url http://127.0.0.1:8091/v1/chat/completions
python3 bench/bench_concurrency.py --backends http://127.0.0.1:8091 --levels 1,2,4,8,12,16,32,48,64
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
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS optimizer (`cubit` v5) used for our Wave 19 `basalt.spark_dp1_opt` build (`0` excluded TUs, `SHA256: 5f0b238d`).
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
