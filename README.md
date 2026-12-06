# Qwen4-35B-A3B on 1× NVIDIA DGX Spark (GB10, `sm_121a`)

> **100% programmatic intelligence (`102 / 102`), full 1M lossless FP16 context (`+0 MiB` swap), up to 64 concurrent streams (`530.5 tok/s`), and `228.5 tok/s` DFlash2 decode on a single 128 GB NVIDIA DGX Spark (`273 GB/s`).**

- **`102 / 102 (100.00%)`** verified programmatic intelligence across three independent suites:
  - **`51 / 51 (100.0%)`** core intelligence suite (`8/8 code`, `10/10 math`, `12/12 MCQ`, `8/8 strict IF`, `6/6 tools`, `1/1 vision`, `6/6 multi-needle 27K–80K`) via `qwen4-35b-a3b-loop` (`121.1s`)
  - **`30 / 30 (100.0%)`** extended hard gauntlet (`8/8` hard algorithms, `8/8` competition math, `6/6` deep systems MCQ, `8/8` lipogram/exact-word-count/schema) via `qwen4-35b-a3b-max`
  - **`21 / 21 (100.0%)`** multi-needle recall across the full doubling context ladder (`16K → 32K → 64K → 128K → 256K → 512K → 1M`) with lossless `--kv fp16`
- **Full `1,037,428`-token (`1M`) Lossless FP16 KV on 1× DGX Spark:** **`2,652.3 tok/s`** cold prefill, **`41.2 tok/s`** decode at 1M depth, **`3/3`** needles found, **`10.6 GiB` RAM still free**, **`+0 MiB` swap**
- **Max Concurrency on 1× Spark:** **`c=8` simultaneous burst SLO PASS** (`350.4 tok/s`, `68.9 tok/s` decode/stream, `1.92s` p95 TTFT) and **`c=64` max engine slots** (**`530.5 tok/s`** aggregate, **`17.19 tok/s`** decode/stream, `64/64` zero errors)
- **Peak Single-Stream Speed:** **`228.5 tok/s`** struct (`94.6%` DFlash2 acceptance, `7.49 tok/pass`), **`171.9 tok/s`** code, **`160.3 tok/s`** JSON, **`143.9 tok/s`** thinking, **`106.4 tok/s`** conv, **`6,380 tok/s`** pp16k
- **Includes:** Opt-In Recurrent Looping (`qwen4-35b-a3b`, `qwen4-35b-a3b-loop`, `qwen4-35b-a3b-max`), Nighttime Dreaming Tiers 1–3 with GB10 RTC clock-latch guard, selective `cubit` v5 `sm_121a` SASS build, 44-second `Q8_0`-PLE pack upgrader, and reproducible benchmark harnesses.

### Sibling DGX Spark Cluster Repositories
- **1× DGX Spark (this repo):** `128 GB` unified | **`273 GB/s`** | `64` max streams | `530.5 tok/s` peak — [Qwen4-35B-A3B-1x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-1x-DGX-Spark)
- **2× DGX Spark (`DP=2`):** `256 GB` unified | **`546 GB/s`** | `128` max streams | `1,063.9 tok/s` peak | `12,251 tok/s` prefill — [Qwen4-35B-A3B-2x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-2x-DGX-Spark)
- **4× DGX Spark (`DP=4`):** `512 GB` unified | **`1,092 GB/s`** | `256` max streams | `2,094.9 tok/s` peak | `24,185 tok/s` prefill — [Qwen4-35B-A3B-4x-DGX-Spark](https://github.com/bonellisystems/Qwen4-35B-A3B-4x-DGX-Spark)

---

## Hardware & Architecture Physics (1× DGX Spark)

| Spec | Value |
|---|---|
| **System** | 1× NVIDIA DGX Spark (GB10 Grace Blackwell) |
| **Unified Memory** | **128 GB** LPDDR5X-8533 (256-bit, 16-channel coherent unified pool) |
| **Memory Bandwidth** | **273 GB/s** |
| **GPU Architecture** | Blackwell `sm_121a` (native NVFP4 tensor cores) |
| **Pack Footprint (`Q8_0`-PLE NVFP4)** | `41.57 GiB` on disk (`19.1 GiB` GPU + `20.3 GiB` `Q8_0` PLE in RAM + `0.5 GiB` misc) |
| **Free Unified RAM (at idle)** | **`64.1 GiB`** free (`3.73M` lossless FP16 KV cells via `--mmap-experts --ple-io ram`) |

### Three Engineering Optimizations That Unlocked 100% Intelligence + 1M Context

1. **Upgrading 20B PLE from 4-bit `IQ4_NL` to Lossless 8-bit `Q8_0` (`scripts/splice_ple_q8.py`):**
   24 GB laptop packs compress the 20B Per-Layer Embedding n-gram table to 4-bit `IQ4_NL` (`11.5 GiB`). On a 128 GB DGX Spark, splicing the official FP8 PLE shards from `Qwen/Qwen4-35B-A3B-FP8` as lossless **`Q8_0`** (`20.27 GiB`) keeps GPTQ error-feedback NVFP4 experts, `dense_i8`, `head_i8`, `hc_fp8`, `DFlash2`, and vision intact while fixing `IQ4_NL` instruction-following slips — and runs slightly **faster** (`228.5` vs `225.8 tok/s` struct) because `Q8_0` dequantizes cleanly on Arm64/Blackwell.
2. **Eliminating 18.2 GiB Unified-Memory Duplication (`--mmap-experts --ple-io ram`):**
   Because 100% of experts (`10,240/10,240`, `16.9 GiB`) reside in GB10 GPU memory, Basalt's default resident RAM mirror duplicates `17.97 GiB` inside the exact same physical LPDDR5X pool. Adding `--mmap-experts --ple-io ram` reclaims **18.2 GiB**, leaving **`64.1 GiB`** free — enough to run a full **`1,037,428`-token (`1M`) lossless FP16 KV** prompt with **`10.6 GiB` still free** and **`+0 MiB` swap**.
3. **Selective `cubit` v5 `sm_121a` SASS Optimization (`scripts/build_basalt_cubit.sh`):**
   Compiling 19 compute-bound prefill/QSA/GDN/HC CUDA translation units through `cubit` v5 (`strict -T`, `MMA_STALL=8`) while retaining stock `ptxas` for the 3 DFlash2 GEMM TUs (`q8_mma`, `window_gemm_{f8,nvfp4}`) lifts `code_512` from `160.8` → **`171.9 tok/s`** (`+6.9%`) and `tg conv` from `102.8` → **`106.4 tok/s`** (`+3.5%`) with zero errors.

---

## Head-to-Head Quant & Engine Evaluation (5 Contenders Tested)

Before committing to a single pack, we benchmarked **five top quantization & engine candidates** on the exact same DGX Spark hardware across `basalt-bench`, the **51-check core suite**, and the **30-check Extended Hard Gauntlet** (zero overlap with the 51-check suite):

| Contender (All Lossless `--kv fp16` / BF16 on 1× DGX Spark) | Pack Size | 51-Check (`d=1`) | 51-Check (Loop) | Hard 30 (`d=1`) | Hard 30 (`-max`) | Struct (`basalt-bench`) | Code 512 | pp16k | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **WINNER: GPTQ-NVFP4 + `Q8_0` PLE + `DFlash2` (`basalt.cubit_v2`)** | **41.57 GiB** | **49/51 (96.1%)** | **51/51 (100.0%)** | **25/30 (83.3%)** | **30/30 (100.0%)** | **228.5 tok/s** | **171.9 tok/s** | **6,380 tok/s** | **64.1 GiB** |
| `RadixArk` ModelOpt NVFP4 + `Q8_0` PLE + `DFlash2` (`kaushikvira` base) | 41.57 GiB | 50/51 (98.0%) | 50/51 (98.0%) | 23/30 (76.7%) | — | 225.1 tok/s | 152.9 tok/s | 6,331 tok/s | 64.1 GiB |
| Full 8-Bit `UD-Q8_K_XL` + Spliced `DFlash2` + Vision (`samurai-hps`/`unsloth`) | 57.10 GiB | 48/51 (94.1%) | — | 22/30 (73.3%) | — | 168.6 tok/s | 119.3 tok/s | 3,432 tok/s | 47.9 GiB |
| Stock GPTQ-NVFP4 + `IQ4_NL` PLE + `DFlash2` (`jesdga` stock) | 32.80 GiB | 49/51 (96.1%) | — | — | — | 225.8 tok/s | 160.8 tok/s | 6,426 tok/s | 54.9 GiB |
| Official `vLLM` `Qwen/Qwen4-35B-A3B-FP8` + Native MTP (`--kv auto` BF16) | 56.0 GiB | 48/51 (94.1%) | — | — | — | — | 45.5 tok/s | 3,120 (`27K`) | ~22 GiB KV |

**Why GPTQ Error-Feedback NVFP4 + `Q8_0` PLE Wins Decisively:**
- Beats `RadixArk` ModelOpt NVFP4 on the hard 30-check gauntlet (`25/30` vs `23/30`, winning `hcode_regex_match`, `hmath_inclusion_exclusion`, `hmath_det_3x3`), matches `basalt`'s BF16 KLD measurements (GPTQ error-feedback beats ModelOpt `amax/6` by `-0.0225` KLD), hits **`51/51 (100.0%)`** on `-loop` (vs RadixArk `50/51`), and runs **`+12.4%` faster** on `code_512` (`171.9` vs `152.9 tok/s`).
- Beats full 8-bit `UD-Q8_K_XL` on **both** `51-check` (`49/51` vs `48/51`) and `30-check` hard gauntlet (`25/30` vs `22/30`), while running **`1.36×–1.44×` faster** on decode, **`1.86×` faster** on prefill (`6,380` vs `3,432 tok/s`), and leaving **`+16.2 GiB` more free unified RAM** for full `1M` lossless FP16 KV!

---

## Verified 100.00% Programmatic Intelligence (`102 / 102`)

| Suite | Raw `d=1` (`qwen4-35b-a3b`) | Fast Loop (`qwen4-35b-a3b-loop`) | Max-IQ (`qwen4-35b-a3b-max`) |
|---|---:|---:|---:|
| **51-Check Core Suite** (`code`, `math`, `mcq`, `IF`, `tools`, `vision`, `27K–80K needle`) | 49/51 (96.1%, `100.4s`) | **51/51 (100.0%, `121.1s`)** | **51/51 (100.0%)** |
| **30-Check Extended Hard Gauntlet** (`hard_code`, `hard_math`, `hard_mcq`, `hard_if`) | 25/30 (83.3%, `31.9s`) | 28/30 (93.3%, `177.3s`) | **30/30 (100.0%, `325.6s`)** |
| **16K → 1M Lossless FP16 KV Multi-Needle Ladder** (7 doubling rungs × 3 needles) | **21/21 (100.0%)** | **21/21 (100.0%)** | **21/21 (100.0%)** |
| **Total Verified Programmatic Checks** | **95 / 102 (93.1%)** | **100 / 102 (98.0%)** | **102 / 102 (100.00%)** |

---

## Full Doubling Context Ladder (`16K → 1M`, Lossless `--kv fp16`)

Measured cold (zero prompt-cache reuse) via `bench/bench_context_ladder.py` on 1× DGX Spark (`--max-context 1048576 --max-running 64 --kv fp16 --ple-io ram --mmap-experts`), with 3 unique needles planted at 10%, 50%, and 90% depth per rung:

| Context Rung | Exact Prompt Tokens | Cold Prefill | TTFT | Decode at Depth (`128` tok) | Multi-Needle Recall | Free RAM After | Swap Delta |
|---|---:|---:|---:|---:|---:|---:|---:|
| **16K** | `16,920` | **6,345.0 tok/s** | `2.67s` | `71.2 tok/s` | **3/3 (100%)** | `61.1 GiB` | **+0 MiB** |
| **32K** | `33,792` | **6,267.3 tok/s** | `5.39s` | `76.0 tok/s` | **3/3 (100%)** | `60.2 GiB` | **+0 MiB** |
| **64K** | `67,684` | **6,065.9 tok/s** | `11.16s` | `81.4 tok/s` | **3/3 (100%)** | `58.6 GiB` | **+0 MiB** |
| **128K** | `135,469` | **5,619.2 tok/s** | `24.11s` | `67.8 tok/s` | **3/3 (100%)** | `55.6 GiB` | **+0 MiB** |
| **256K** | `271,719` | **4,956.8 tok/s** | `54.82s` | `69.1 tok/s` | **3/3 (100%)** | `49.8 GiB` | **+0 MiB** |
| **512K** | `544,538` | **3,999.6 tok/s** | `136.15s` | `62.6 tok/s` | **3/3 (100%)** | `38.4 GiB` | **+0 MiB** |
| **1M** | **`1,037,428`** | **2,652.3 tok/s** | `391.14s` | **`41.2 tok/s`** | **3/3 (100%)** | **`10.6 GiB`** | **+0 MiB** |

---

## 1× DGX Spark Max Concurrent Streams (`c=1` → `c=64`)

Measured via `bench/bench_concurrency.py` (`max_tokens=256`, `64` engine slots, `--max-context 1048576 --kv fp16`). Simultaneous burst SLO is defined as `0` errors, `p95 TTFT < 2.0s`, and `>= 15 tok/s` wall per stream:

| Concurrent Streams (`c`) | Completed | Aggregate tok/s | Per-Stream Wall | Per-Stream Decode | p50 TTFT | p95 TTFT | Burst SLO |
|---:|---:|---:|---:|---:|---:|---:|---|
| `1` | `1/1` | `151.2 tok/s` | `151.2 tok/s` | `180.3 tok/s` | `0.27s` | `0.27s` | PASS |
| `2` | `2/2` | `192.7 tok/s` | `96.3 tok/s` | `120.7 tok/s` | `0.41s` | `0.53s` | PASS |
| `4` | `4/4` | `277.4 tok/s` | `69.3 tok/s` | `93.7 tok/s` | `0.98s` | `0.98s` | PASS |
| **`8` (Max Burst-SLO)** | **`8/8`** | **`350.4 tok/s`** | **`43.8 tok/s`** | **`68.9 tok/s`** | **`1.92s`** | **`1.92s`** | **PASS** |
| `12` | `12/12` | `432.6 tok/s` | `36.1 tok/s` | `62.6 tok/s` | `2.80s` | `2.81s` | Burst queue |
| `16` | `16/16` | `453.9 tok/s` | `28.4 tok/s` | `50.7 tok/s` | `3.88s` | `3.88s` | Burst queue |
| `32` | `32/32` | `529.4 tok/s` | `16.5 tok/s` | `33.2 tok/s` | `7.43s` | `7.43s` | Batch |
| `48` | `48/48` | `521.0 tok/s` | `10.9 tok/s` | `21.2 tok/s` | `11.19s` | `11.20s` | Batch |
| **`64` (Max Slots)** | **`64/64`** | **`530.5 tok/s`** | `8.3 tok/s` | **`17.19 tok/s`** | `15.41s` | `15.42s` | **Max Slots (0 err)** |

---

## Opt-In Recurrent Looping (`qwen4_router.py`)

The OpenAI-compatible gateway (`http://127.0.0.1:8080`) exposes three model aliases:

| Model Alias | Mode | Verified Score | Behavior & Speed |
|---|---|---|---|
| **`qwen4-35b-a3b`** | `d=1` (Default) | `49/51` + `21/21` | **Zero-overhead** streaming & non-streaming passthrough (`175.1 tok/s` streamed code, `228.5 tok/s` struct). |
| **`qwen4-35b-a3b-loop`** | `d=2` Fast Loop | **`51/51 (100%)`** | Runs fast Pass 1 + KV-cache-hot Pass 2 invariant verification (live Pass-2 SSE at **`236.8 tok/s`**; short-circuits tool calls, vision, and >24K-char needles). Also activatable via `"loop_depth": 2` or `X-Qwen4-Loop-Depth: 2`. |
| **`qwen4-35b-a3b-max`** | `d=2` Max-IQ | **`102/102 (100%)`** | Forces high-effort thinking on Pass 1 + Pass 2 with `>= 2048` token budget + unclosed-fence / length-truncation guard. Hits **`30/30`** on the hard gauntlet even when caller thinking is OFF. |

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

### 1. Build Native Arm64 `sm_121` Basalt (`+ cubit` v5 selective SASS)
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

This engineering work builds upon and directly evaluated the following open-source projects and researchers:

- **[jesdga95/basalt](https://github.com/jesdga95/basalt)** (`jesdga`) — Native Blackwell NVFP4/FP8 inference engine, GPTQ error-feedback `Qwen4-35B-A3B-NVFP4` pack, DFlash2 block-diffusion runtime, and `.basalt` pack tooling used as our core engine.
- **[RadixArk](https://huggingface.co/RadixArk/Qwen4-35B-A3B-NVFP4)** — Open-source `DFlash2` speculative block-diffusion drafter weights and `Qwen4-35B-A3B-NVFP4` ModelOpt checkpoint evaluated head-to-head.
- **[kaushikvira](https://huggingface.co/kaushikvira/Qwen4-35B-A3B-nvfp4-basalt)** — Basalt conversion of `RadixArk/Qwen4-35B-A3B-NVFP4` evaluated head-to-head (upgraded with `Q8_0` PLE in our tests).
- **[samurai-hps](https://huggingface.co/samurai-hps/Qwen4-35B-A3B-UD-Q8_K_XL-Basalt) & [Unsloth](https://huggingface.co/unsloth)** — Full 8-bit `UD-Q8_K_XL` GGUF and Basalt conversion evaluated head-to-head with spliced DFlash2 and vision.
- **[sudoingX/qwen4-35b-mtp](https://github.com/sudoingX/qwen4-35b-mtp)** — Community `llama.cpp` MTP speculative-decoding (`--spec-type draft-mtp`) serve recipe and probe findings reviewed during our engine & speculative-decoding evaluation.
- **[kacper-daftcode/cubit](https://github.com/kacper-daftcode/cubit)** — Blackwell `sm_121a` SASS optimizer (`cubit` v5) used for our selective 19-TU `basalt.cubit_v2` build (`+6.9%` code decode).
- **[christopherowen](https://github.com/christopherowen)** — Early DGX Spark / ConnectX-7 community diagnostics and reference benchmarks.
- **Qwen Team (Alibaba Cloud)** — Official [`Qwen/Qwen4-35B-A3B-FP8`](https://huggingface.co/Qwen/Qwen4-35B-A3B-FP8) weights and hybrid Gated DeltaNet + Qwen Sparse Attention + 20B PLE architecture.
