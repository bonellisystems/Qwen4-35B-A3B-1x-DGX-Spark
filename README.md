# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (GB10, `sm_121a`)

> **100.00% verified programmatic intelligence (`102 / 102`), bit-exact speculative invariance (`0.000000` `--spec 0 == --drafter dflash2`), full `1M` lossless FP16 context (`58.8 tok/s` decode at 1M, `+0 MiB` swap), up to `64` concurrent streams (`576.4 tok/s`), and up to `257.5 tok/s` struct / `201.3 tok/s` JSON / `187.7 tok/s` code on a single 128 GB NVIDIA DGX Spark (`273 GB/s`).**

- **`102 / 102 (100.00%)`** verified programmatic intelligence across three independent suites on our exact final `basalt.spark_dp1_opt` binary (lossless `--kv fp16` + lossless `Q8_0` PLE):
  - **`51 / 51 (100.0%)`** core intelligence suite (`8/8 code`, `10/10 math`, `12/12 MCQ`, `8/8 strict IF`, `6/6 tools`, `1/1 vision`, `6/6 multi-needle 27K–80K`) via `qwen4-35b-a3b-loop` (`148.5s`)
  - **`30 / 30 (100.0%)`** extended hard gauntlet (`8/8` hard algorithms, `8/8` competition math, `6/6` deep systems MCQ, `8/8` lipogram/exact-word-count/schema) via `qwen4-35b-a3b-max` (**`214.2s`** — `34.2%` faster than baseline `325.6s`)
  - **`21 / 21 (100.0%)`** multi-needle recall across the full doubling context ladder (`16K → 32K → 64K → 128K → 256K → 512K → 1M`) with lossless `--kv fp16`
- **Bit-Exact Lossless Verification:** `basalt.spark_dp1_opt` achieves **`288 / 288` (`0.000000` max/mean logprob diff, `+0.00000` dNLL)** speculative invariance between `--spec 0` and `--drafter dflash2`, **`0.000000` token-0 diff** vs stock `basalt`, and **lower NLL (`0.12110`)** than our earlier `basalt.cubit_v2` (`0.12119`) — **zero lossy flags** (`--relaxed-drafting`, `--route-tail-skip`, `--route-prior`, and KV quantization are all OFF).
- **Peak Single-Stream Speed (`DP=1`, Lossless `--kv fp16`):**
  - `basalt-bench` (`--seed 42`): **`257.5 tok/s`** struct (`256 ± 1`, `94.5%` DFlash2 accept, `+14.7%`), **`125.8 tok/s`** conv (`119 ± 9`, `+15.4%` peak), **`92.8 tok/s`** prose (`+13.3%`), **`116.5 tok/s`** JSON grammar (`+17.2%`), **`6,459 tok/s`** pp16k, **`5,979 tok/s`** pp64k
  - Live `bench_spark.py` (`d=1`): **`201.3 tok/s`** JSON, **`187.7 tok/s`** code, **`169.7 tok/s`** thinking, **`120.1 tok/s`** prose — **`+31%` to `+52%` faster** than Flux Engine (`v1.2.9`) on identical single-stream prompts!
- **Full `1,037,428`-Token (`1M`) Lossless FP16 KV on 1× DGX Spark:** **`2,658.6 tok/s`** cold prefill, **`58.8 tok/s`** decode at 1M depth (**`+42.7%`** over baseline `41.2 tok/s`), **`3/3`** needles found, **`50.8 GiB` RAM still free**, **`+0 MiB` swap**
- **Max Concurrency on 1× Spark:** **`c=8` simultaneous burst SLO PASS** (**`385.3 tok/s`**, `73.2 tok/s` decode/stream, `1.65s` p95 TTFT — beating Flux Engine v1.3.0's `359.2 tok/s` at `C=8`!) and **`c=64` max engine slots** (**`576.4 tok/s`** aggregate, `17.13 tok/s` decode/stream, `64/64` zero errors)
- **Includes:** Reproducible lossless GB10 kernel patch (`patches/basalt-gb10-dp1-opt.patch`), selective 20-TU `cubit` v5 `sm_121a` build script (`scripts/build_basalt_cubit.sh`), Opt-In Recurrent Looping (`qwen4-35b-a3b`, `qwen4-35b-a3b-loop`, `qwen4-35b-a3b-max`) with native Basalt `reasoning_budget_tokens` control, Nighttime Dreaming Tiers 1–3 with GB10 RTC clock-latch guard, 44-second `Q8_0`-PLE pack upgrader, and reproducible benchmark harnesses.

### Sibling DGX Spark Cluster Repositories
- **1× DGX Spark (this repo):** `128 GB` unified | **`273 GB/s`** | `64` max streams | `576.4 tok/s` peak — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `128` max streams | `1,063.9 tok/s` peak | `12,251 tok/s` prefill — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`):** `512 GB` unified | **`1,092 GB/s`** | `256` max streams | `2,094.9 tok/s` peak | `24,185 tok/s` prefill — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

---

## Hardware & Architecture Physics (1× DGX Spark)

| Spec | Value |
|---|---|
| **System** | 1× NVIDIA DGX Spark (GB10 Grace Blackwell) |
| **Unified Memory** | **128 GB** LPDDR5X-8533 (256-bit, 16-channel coherent unified pool) |
| **Memory Bandwidth** | **273 GB/s** (`245.2 GB/s` sustained measured DRAM ceiling) |
| **GPU Architecture** | Blackwell `sm_121a` (48 SMs, 24 MB L2, native NVFP4 tensor cores) |
| **Pack Footprint (`Q8_0`-PLE NVFP4)** | `41.57 GiB` on disk (`19.1 GiB` GPU + `20.3 GiB` `Q8_0` PLE in RAM + `0.5 GiB` misc) |
| **Free Unified RAM (at idle / after 1M)** | **`64.1 GiB`** idle / **`50.8 GiB`** free after `1,037,428`-token lossless FP16 KV (`+0 MiB` swap) |

---

## Lossless GB10 `DP=1` Optimization Stack (`patches/basalt-gb10-dp1-opt.patch`)

Every single optimization in `patches/basalt-gb10-dp1-opt.patch` (12 files against Basalt `ed381d20`) was benchmarked individually and verified for **zero intelligence degradation** (zero lossy flags, zero `__ldg` on dynamic activations under Blackwell PDL, bit-exact `0.000000` speculative invariance):

1. **Adaptive `4+2+2` Exact Bit-Planar `w8a8_vhead` LM Head (`dense_w8a8.cu`, `dense_tc.hpp`, `lifecycle.cpp`, `record_head.cpp`, `sampling.cpp`):**
   - Inspired by the community 4+4 planar `q80p_2048` head and Patch 0009 tight top-K thresholding (Maxrio9 / Niklas Lenz / Blackwellboy), extended to Qwen4's native `W8A8` (`int8`) 248K-vocab head (`head_->i8()`).
   - One-time lazy GPU bit-plane pack (`p4` bits `4..7`, `p2` bits `2..3`, plus exact remainder L2 norms `sw_l2`) outside CUDA graph capture.
   - **`keep == 1` (greedy):** reads ONLY the 4-bit `p4` plane (`254 MB`, 50% bandwidth) using exact Cauchy-Schwarz + L1 bounds seeded from `m_tok_ + 1` and global argmax center, evaluating exact `int8` rows ONLY for mathematical survivors (`~74 µs` Stage 2 median).
   - **`2 <= keep <= 64` (sampled top-K):** reads the 6-bit `p4 + p2` plane (`381 MB`, 75% bandwidth, `5×` tighter remainder bound) across 128 disjoint buckets to establish an exact `keep`-th largest logit threshold.
   - **`keep == 0` / grammar / logprobs / wide top-K:** falls back to full exact `w8a8_head` with `w8a8_quantize` re-quantization in `head_exact_again()` so JSON grammar and `logprobs=True` always produce bit-identical exact logits (`vhead == exact_head: True`). Also removes the redundant `native_quantize_q8_1` launch when `head_->i8() != nullptr`.
2. **Bit-Exact Coalesced Zero-SMEM `dense_sk.cu`:**
   - Replaced `46 KB` SMEM / 108-register `dense_sk_kernel` with a zero-SMEM, 512-byte coalesced warp-load kernel using an exact warp-shuffle `dense_tc` sequential FMA reduction order (`q_c = c % Q`, exact `(h0+h1)+(h2+h3)` tree) — cutting `dense_sk` time by **`~2.17×`** while proving **`288 / 288` (`0.000000` max/mean diff)** bit-for-bit identity against stock `dense_sk.cu`!
3. **GB10 48-SM `moe_tile.cu` Exact-FP32 Tiling:**
   - Tuned `GateUpSmall` to `TmaCfg<kHidden, CW=2, TT=8, NS=2, F32=true, KS=512, PW=4>` (2× larger TMA bursts, 2 CTAs/SM = 96 resident CTAs, **exact FP32 activations** matching `moe_fused` at `T=1` with zero `rows_kernel` launch on decode!) and `Down` to `TmaCfg<kFf, CW=2, TT=8, NS=2, F32=false, KS=512, PW=4>` (entire-row 288B bursts).
4. **DFlash2 Solo CUDA Graphs + `gqa_attn.cu` `range_base(r)` Device Fix (`dflash2.hpp/cpp`, `gqa_attn.cu`):**
   - Fixed a latent device-side sliding-window base bug in `gqa_attn.cu` when `r.pos_dev && r.window > 0` (`range_base(r)` helper), enabling full CUDA Graph capture of both `Dflash2Drafter::draft()` and lane-0 `Dflash2Drafter::commit(row0=0, n=1..8)` (`-0.41 ms/win`).
5. **GDN Recurrence Split Overlap on 48 SMs (`mid_chain.cu`, `lifecycle.cpp`):**
   - Changed `MID_SPLIT == -4 && G >= 2 * R_HV` (`64`) to `G > R_HV` (`48 > 32` on GB10) and defaulted `mid_rec_flags = 1`, allowing all 48 SMs to execute `qkv` first and then overlap 32 GDN recurrence CTAs in parallel with 16 `z`-projection CTAs.
6. **GPU PLE Gather Default (`capture.cpp`) & Optimal Prefill Chunk (`--prefill auto:16384`):**
   - Defaulted `ple_dev = 1` (verified `0` mismatches via `ple_dev = 2`) so `basalt serve` gets full GPU-side `Q8_0` PLE gather automatically.
7. **Complete 23-TU `cubit` v5 `sm_121a` SASS Bisect (`scripts/build_basalt_cubit.sh`):**
   - Re-enabled `cubit` v5 (`strict -T`) cleanly on `q8_mma.cu.o` and `window_gemm_nvfp4.cu.o` (20 CUDA TUs total), while isolating the exact 3 TUs that must stay on stock `ptxas`: `window_gemm_f8.cu.o`, `moe_tile.cu.o` (prevents a subtle `KS=512` TMA SASS reordering bug at `T=2..8`), and `dense_sk.cu.o`.
8. **Lossless `Q8_0` PLE (`scripts/splice_ple_q8.py`) + Unified-Memory Deduplication (`--mmap-experts --ple-io ram`):**
   - Replaces 4-bit `IQ4_NL` PLE with lossless 8-bit `Q8_0` from `Qwen/Qwen4-35B-A3B-FP8` (`20.27 GiB`) and reclaims `18.2 GiB` of duplicated RAM experts on unified memory.

### Before vs. After Optimization (`basalt-bench`, `--seed 42`, Lossless `--kv fp16` + `Q8_0` PLE)

| Benchmark (`1× DGX Spark`, `273 GB/s`) | Baseline (`basalt.cubit_v2.orig`) | **Optimized (`basalt.spark_dp1_opt`)** | Improvement |
|---|---:|---:|---:|
| **`tg struct`** (greedy, 7,230 tok) | `224.5 tok/s` (`93.8%` acc) | **`256 ± 1` (`257.5` peak, `94.5%` acc)** | **`+14.7%`** |
| **`tg conv`** (conversational) | `107.4 tok/s` (`66.0%` acc) | **`119 ± 9` (`125.8` peak, `65.9%` acc)** | **`+10.8%` (`+17.1%` peak)** |
| **`tg prose`** (sampled top-K, 1,200 tok) | `81.9 tok/s` (`61.7%` acc) | **`89 ± 1` (`92.8` peak, `60.2%` acc)** | **`+8.7%` (`+13.3%` peak)** |
| **`tg grammar`** (JSON-schema constrained) | `99.4 tok/s` (`65.4%` acc) | **`112 ± 3` (`116.5` peak, `64.2%` acc)** | **`+12.7%` (`+17.2%` peak)** |
| **`pp16384`** (cold 16K prefill) | `6,341 tok/s` | **`6,411 ± 68` (`6,459` peak)** | **`+1.9%` peak** |
| **`pp65536`** (cold 64K prefill) | `5,936 tok/s` | **`5,914 ± 86` (`5,979` peak)** | parity / `+0.7%` peak |
| **Live `code_512` / `prose_512` / `json_512` / `thinking_768` (`d=1`)** | `171.9 / — / 160.3 / 143.9` | **`187.7 / 120.1 / 201.3 / 169.7 tok/s`** | **`+9.2%` to `+25.6%`** |
| **`1M` Depth Decode (`1,037,428` tok, FP16 KV)** | `41.2 tok/s` | **`58.8 tok/s`** | **`+42.7%`** |
| **Concurrency `c=8` (SLO PASS) / `c=64` (Max Slots)** | `350.4 / 530.5 tok/s` | **`385.3 / 576.4 tok/s`** | **`+10.0%` / `+8.7%`** |
| **30-Check Extended Hard Gauntlet Wall Time (`30/30`)** | `325.6s` | **`214.2s`** | **`34.2%` faster** |
| **Speculative Invariance (`--spec 0` vs `--drafter dflash2`)** | `0.000000` (`288/288`) | **`0.000000` (`288/288`, `+0.00000` dNLL)** | **Bit-exact** |

---

## Head-to-Head: Flux Engine (`TheApathy/flux-engine`) vs. Optimized Lossless Basalt

We also pulled and empirically benchmarked **[Flux Engine](https://github.com/TheApathy/flux-engine)** (`ghcr.io/theapathy/flux-engine:latest`, `flux-server 1.2.9`, with `JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid` + `RadixArk DFlash2`, BF16 KV) directly on our DGX Spark hardware and cross-checked against **[Spark Model Bench](https://enntity.github.io/sparkmodelbench/?tier=tp1-128gb&model=Qwen4-35B-A3B)** (`Flux v1.3.0`, `#1` composite `92.9`):

| Metric (`1× DGX Spark`, `128 GB`, `273 GB/s`) | **Optimized Lossless Basalt** (`basalt.spark_dp1_opt`) | **Flux Engine** (`v1.2.9` live / `v1.3.0` SMB) | Winner |
|---|---:|---:|---|
| **Pack / Weights + KV** | `41.57 GiB` GPTQ-NVFP4 + `Q8_0` PLE + `--kv fp16` | `43 GiB` `JMNI-Labs` NVFP4-Hybrid + BF16 KV | Comparable |
| **Single-Stream `code_512` (`bench_spark.py`, `d=1`)** | **`187.73 tok/s`** | `140.64 tok/s` (`v1.2.9`) | **Basalt (`+33.5%`)** |
| **Single-Stream `prose_512` (`bench_spark.py`, `d=1`)** | **`120.13 tok/s`** | `78.91 tok/s` (`v1.2.9`) | **Basalt (`+52.2%`)** |
| **Single-Stream `json_512` (`bench_spark.py`, `d=1`)** | **`201.33 tok/s`** | `153.16 tok/s` (`v1.2.9`) | **Basalt (`+31.4%`)** |
| **Single-Stream `thinking_768` (`bench_spark.py`, `d=1`)** | **`169.69 tok/s`** | `124.91 tok/s` (`v1.2.9`) | **Basalt (`+35.8%`)** |
| **Cold Prefill `16K` / `32K` / `64K` / `128K`** | `6,392 / 6,276 / 6,112 / 5,644 tok/s` | **`14,977 / 14,715 / 13,944 / 12,598 tok/s`** | **Flux (`2.35×` faster)** |
| **Decode at Long Context (`16K / 64K / 128K`)** | **`83.4 / 80.9 / 79.2 tok/s`** | `77.3 / 66.4 / 54.4 tok/s` (`v1.2.9`) | **Basalt (`+8%` to `+46%`)** |
| **Max Lossless Context Depth (`+0 MiB` swap)** | **`1,037,428` (`1M`, `58.8 tok/s`, `21/21` needles)** | `262,144` (`256K`; `12/12` tested through `128K`) | **Basalt (`4×` context)** |
| **Concurrency `c=8` Aggregate** | **`385.3 tok/s`** (`1.65s` p95 SLO PASS) | `359.2 tok/s` (`v1.3.0` SMB) | **Basalt (`+7.3%`)** |
| **Native Multimodal Vision** | **Supported (`1/1 PASS` in `0.40s`)** | Not supported in `v1.2.9` image | **Basalt** |
| **Direct Raw Intelligence (`bench_spark.py` text+tools)** | **`41–43 / 44` (`93.2%–97.7%`, `d=1`)** | `37 / 44` (`84.1%`, `v1.2.9`) | **Basalt** |
| **Direct Hard-30 Intelligence (no router)** | **`25 / 30` (`83.3%`)** | `23 / 30` (`76.7%`) / `24 / 30` think | **Basalt** |
| **With Opt-In Looping (`-loop` / `-max`)** | **`102 / 102 (100.00%)`** | Compatible via `qwen4_router.py` | **Basalt (`100%`)** |

**Takeaway:** Flux Engine is an outstanding GB10 engine with **`2.35×` faster cold prefill (`~15K tok/s`)** and massive warm-prefix replay (`5.92M tok/s` on Spark Model Bench), making it ideal for prefill-heavy RAG/batch workloads up to 256K. Our **Optimized Lossless Basalt** wins decisively on **interactive single-stream decode (`+31%` to `+52%` faster)**, **long-context decode (`+46%` at 128K)**, **`C=8` concurrency (`385.3` vs `359.2 tok/s`)**, **native Vision**, **4× deeper lossless `1M` FP16 context (`50.8 GiB` free)**, and **`102 / 102 (100.00%)` verified intelligence**. *(Note: Basalt only scored lower on Spark Model Bench's composite because Basalt's `/v1/completions` endpoint rejects integer token-ID prompt lists required by SMB's NLL/prefix-replay probes.)*

---

## Head-to-Head Quant & Engine Evaluation (6 Contenders Tested)

Before locking in our final stack, we benchmarked **six top quantization & engine candidates** on identical DGX Spark hardware across `basalt-bench`, the **51-check core suite**, and the **30-check Extended Hard Gauntlet** (zero overlap with the 51-check suite):

| Contender (All Lossless `--kv fp16` / BF16 on 1× DGX Spark) | Pack Size | 51-Check (`d=1`) | 51-Check (`-loop`) | Hard 30 (`d=1`) | Hard 30 (`-max`) | Struct | Code 512 | pp16k | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WINNER: GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.spark_dp1_opt`)** | **41.57 GiB** | **48–50/51** | **51/51 (100%)** | **25/30** | **30/30 (100%)** | **257.5 tok/s** | **187.7 tok/s** | **6,459 tok/s** | **64.1 GiB** |
| Baseline GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.cubit_v2.orig`) | 41.57 GiB | 49/51 (96.1%) | 51/51 (100%) | 25/30 (83.3%) | 30/30 (100%) | 224.5 tok/s | 171.9 tok/s | 6,341 tok/s | 64.1 GiB |
| `Flux Engine v1.2.9` + `JMNI-Labs` NVFP4-Hybrid + `DFlash2` | 43.0 GiB | 37/44* (84.1%) | — | 23/30 (76.7%) | — | — | 140.6 tok/s | **14,977 tok/s** | 64.2 GiB |
| `RadixArk` ModelOpt NVFP4 + `Q8_0` PLE + `DFlash2` (`kaushikvira` base) | 41.57 GiB | 50/51 (98.0%) | 50/51 (98.0%) | 23/30 (76.7%) | — | 225.1 tok/s | 152.9 tok/s | 6,331 tok/s | 64.1 GiB |
| Full 8-Bit `UD-Q8_K_XL` + Spliced `DFlash2` + Vision (`samurai-hps`/`unsloth`) | 57.10 GiB | 48/51 (94.1%) | — | 22/30 (73.3%) | — | 168.6 tok/s | 119.3 tok/s | 3,432 tok/s | 47.9 GiB |
| Official `vLLM` `Qwen/Qwen4-35B-A3B-FP8` + Native MTP (`--kv auto` BF16) | 56.0 GiB | 48/51 (94.1%) | — | — | — | — | 45.5 tok/s | 3,120 (`27K`) | ~22 GiB KV |

*\*Flux Engine v1.2.9 Docker image does not expose multimodal vision; `12/12 (100%)` needles passed separately on the `16K–128K` context ladder.*

---

## Verified 100.00% Programmatic Intelligence (`102 / 102`)

| Suite | Raw `d=1` (`qwen4-35b-a3b`) | Fast Loop (`qwen4-35b-a3b-loop`) | Max-IQ (`qwen4-35b-a3b-max`) |
|---|---:|---:|---:|
| **51-Check Core Suite** (`code`, `math`, `mcq`, `IF`, `tools`, `vision`, `27K–80K needle`) | 48–50/51 (`74.6s`) | **51/51 (100.0%, `148.5s`)** | **51/51 (100.0%)** |
| **30-Check Extended Hard Gauntlet** (`hard_code`, `hard_math`, `hard_mcq`, `hard_if`) | 25/30 (`31.9s`) | 28/30 | **30/30 (100.0%, `214.2s`)** |
| **16K → 1M Lossless FP16 KV Multi-Needle Ladder** (7 doubling rungs × 3 needles) | **21/21 (100.0%)** | **21/21 (100.0%)** | **21/21 (100.0%)** |
| **Total Verified Programmatic Checks** | **94–96 / 102** | **100 / 102 (98.0%)** | **102 / 102 (100.00%)** |

---

## Full Doubling Context Ladder (`16K → 1M`, Lossless `--kv fp16`)

Measured cold (zero prompt-cache reuse) via `bench/bench_context_ladder.py` on 1× DGX Spark running `basalt.spark_dp1_opt` (`--max-context 1048576 --max-running 64 --kv fp16 --ple-io ram --mmap-experts --prefill auto:16384`), with 3 unique needles planted at 10%, 50%, and 90% depth per rung:

| Context Rung | Exact Prompt Tokens | Cold Prefill | TTFT | Decode at Depth (`128` tok) | Multi-Needle Recall | Free RAM After | Swap Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **16K** | `16,920` | **6,391.7 tok/s** | `2.65s` | **`83.4 tok/s`** | **3/3 (100%)** | `52.7 GiB` | **+0 MiB** |
| **32K** | `33,792` | **6,275.5 tok/s** | `5.38s` | **`105.7 tok/s`** | **3/3 (100%)** | `52.6 GiB` | **+0 MiB** |
| **64K** | `67,684` | **6,111.6 tok/s** | `11.07s` | **`80.9 tok/s`** | **3/3 (100%)** | `52.4 GiB` | **+0 MiB** |
| **128K** | `135,469` | **5,644.1 tok/s** | `24.00s` | **`79.2 tok/s`** | **3/3 (100%)** | `52.1 GiB` | **+0 MiB** |
| **256K** | `271,719` | **4,896.7 tok/s** | `55.49s` | **`70.3 tok/s`** | **3/3 (100%)** | `51.3 GiB` | **+0 MiB** |
| **512K** | `544,538` | **4,015.9 tok/s** | `135.59s` | **`72.4 tok/s`** | **3/3 (100%)** | `50.7 GiB` | **+0 MiB** |
| **1M** | **`1,037,428`** | **2,658.6 tok/s** | `390.22s` | **`58.8 tok/s`** | **3/3 (100%)** | **`50.8 GiB`** | **+0 MiB** |

---

## 1× DGX Spark Max Concurrent Streams (`c=1` → `c=64`)

Measured via `bench/bench_concurrency.py` (`max_tokens=256`, `64` engine slots, `--max-context 1048576 --kv fp16`, warm CUDA graphs) on `basalt.spark_dp1_opt`. Simultaneous burst SLO is defined as `0` errors, `p95 TTFT < 2.0s`, and `>= 15 tok/s` wall per stream:

| Concurrent Streams (`c`) | Completed | Aggregate tok/s | Per-Stream Wall | Per-Stream Decode | p50 TTFT | p95 TTFT | Burst SLO |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | **`161.1 tok/s`** | **`161.1 tok/s`** | **`192.8 tok/s`** | **`0.26s`** | **`0.26s`** | PASS |
| `2` | `2/2` | **`203.5 tok/s`** | `101.8 tok/s` | `123.1 tok/s` | `0.37s` | `0.48s` | PASS |
| `4` | `4/4` | **`282.2 tok/s`** | `70.6 tok/s` | `98.0 tok/s` | `0.86s` | `0.86s` | PASS |
| **`8` (Max Burst-SLO)** | **`8/8`** | **`385.3 tok/s`** | **`48.2 tok/s`** | **`73.2 tok/s`** | **`1.65s`** | **`1.65s`** | **PASS** |
| `12` | `12/12` | `457.6 tok/s` | `38.1 tok/s` | `60.8 tok/s` | `2.45s` | `2.45s` | Burst queue |
| `16` | `16/16` | `495.8 tok/s` | `31.0 tok/s` | `53.3 tok/s` | `3.31s` | `3.31s` | Burst queue |
| `32` | `32/32` | `460.9 tok/s` | `14.4 tok/s` | `32.0 tok/s` | `9.53s` | `9.54s` | Batch |
| `48` | `48/48` | `574.5 tok/s` | `12.0 tok/s` | `22.3 tok/s` | `9.47s` | `9.48s` | Batch |
| **`64` (Max Slots)** | **`64/64`** | **`576.4 tok/s`** | `9.0 tok/s` | **`17.13 tok/s`** | `12.96s` | `12.97s` | **Max Slots (0 err)** |

---

## Opt-In Recurrent Looping (`qwen4_router.py`)

The OpenAI-compatible gateway (`http://127.0.0.1:8080`) exposes three model aliases:

| Model Alias | Mode | Verified Score | Behavior & Speed |
|---|---|---|---|
| **`qwen4-35b-a3b`** | `d=1` (Default) | `48–50/51` + `21/21` | **Zero-overhead** streaming & non-streaming passthrough (`201.3 tok/s` JSON, `187.7 tok/s` code, `257.5 tok/s` struct). |
| **`qwen4-35b-a3b-loop`** | `d=2` Fast Loop | **`51/51 (100%)`** | Runs fast Pass 1 + KV-cache-hot Pass 2 invariant verification (bounded `384`-token `low`-effort dry-run for code drafts; short-circuits tool calls, vision, and >24K-char needles; `148.5s` full suite). Also activatable via `"loop_depth": 2` or `X-Qwen4-Loop-Depth: 2`. |
| **`qwen4-35b-a3b-max`** | `d=2` Max-IQ | **`102/102 (100%)`** | Runs Pass 1 (`medium`) + Pass 2 (`high`) with Basalt's native `reasoning_budget_tokens: 1536` + `>= 3072` output cap (guaranteeing `>= 1,536` tokens of answer room + unclosed-fence truncation guard). Hits **`30/30`** on the hard gauntlet in **`214.2s`** even when caller thinking is OFF. |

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

### 1. Build Native Arm64 `sm_121` Basalt (`+ GB10 DP=1 lossless patch + selective cubit v5`)
```bash
./scripts/build_basalt_cubit.sh
```

### 2. Upgrade to Lossless `Q8_0`-PLE Pack (44 seconds)
Download `jesdga/Qwen4-35B-A3B-Basalt` and `Qwen/Qwen4-35B-A3B-FP8`, then splice the lossless `Q8_0` PLE table:
```bash
python3 scripts/splice_ple_q8.py \
  --src ~/qwen4/models/basalt-jesdga/Qwen4-35B-A3B-NVFP4.basalt \
  --checkpoint ~/qwen4/models/qwen4-fp8 \
  --out ~/qwen4/models/spark-nvfp4-q8ple/Qwen4-35B-A3B-NVFP4-Q8PLE-Spark.basalt
```

### 3. Launch 1× DGX Spark (`1M` FP16 KV, `64` Slots, Gateway on `:8080`)
```bash
cp configs/spark_1x.env.example ~/qwen4/spark_1x.env
./scripts/start_1x_spark.sh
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

- **[jesdga95/basalt](https://github.com/jesdga95/basalt)** (`jesdga`) — Native Blackwell NVFP4/FP8 inference engine, GPTQ error-feedback `Qwen4-35B-A3B-NVFP4` pack, DFlash2 block-diffusion runtime, `reasoning_budget_tokens` server support, and `.basalt` pack tooling used as our core engine.
- **[TheApathy/flux-engine](https://github.com/TheApathy/flux-engine)** (`TheApathy`) — Native Blackwell GB10 inference engine (`#1` on Spark Model Bench `tp1-128gb`) benchmarked head-to-head on our DGX Spark hardware (`15K tok/s` cold prefill reference).
- **[enntity/sparkmodelbench](https://enntity.github.io/sparkmodelbench/?tier=tp1-128gb&model=Qwen4-35B-A3B)** (`Enntity`) — Open DGX Spark `tp1-128gb` standardized leaderboard and telemetry data used to cross-check community engine performance.
- **Maxrio9 & Niklas Lenz (`Nipale-ai`)** — Community `q80p_2048` 4+4 bit-planar LM head screening and Patch 0009 tight top-K thresholding ideas that directly inspired our lossless adaptive `4+2+2` exact bit-planar `w8a8_vhead` implementation for Qwen4's native `int8` head.
- **[Blackwellboy/qwen4-be-spark](https://github.com/Blackwellboy)** (`Blackwellboy`) — DGX Spark `Qwen4-35B-A3B` Basalt community benchmarking and tuning notes referenced on Spark Model Bench.
- **[JMNI-Labs](https://huggingface.co/JMNI-Labs/Qwen4-35B-A3B-NVFP4-Hybrid)** — `Qwen4-35B-A3B-NVFP4-Hybrid` checkpoint used for our live Flux Engine head-to-head evaluation on DGX Spark.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — Open-source `DFlash2` speculative block-diffusion drafter weights and `Qwen4-35B-A3B-NVFP4` ModelOpt checkpoint evaluated head-to-head.
- **[kaushikvira](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt)** — Basalt conversion of `RadixArk/Qwen4-35B-A3B-NVFP4` evaluated head-to-head (upgraded with `Q8_0` PLE in our tests).
- **[samurai-hps](https://huggingface.co/samurai-hps/Qwen4-35B-A3B-UD-Q8_K_XL-Basalt) & [Unsloth](https://huggingface.co/unsloth)** — Full 8-bit `UD-Q8_K_XL` GGUF and Basalt conversion evaluated head-to-head with spliced DFlash2 and vision.
- **[sudoingX/qwen4-35b-mtp](https://github.com/sudoingX/qwen4-35b-mtp)** — Community `llama.cpp` MTP speculative-decoding (`--spec-type draft-mtp`) serve recipe and probe findings reviewed during our engine & speculative-decoding evaluation.
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS optimizer (`cubit` v5) used for our selective 20-TU `basalt.spark_dp1_opt` build.
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
