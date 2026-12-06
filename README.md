# Qwen4-35B-A3B on 1× and 4× NVIDIA DGX Spark (GB10, `sm_121a`)

> **Zero-intelligence-loss, maximum-speed `Qwen4-35B-A3B` inference engineered specifically for NVIDIA DGX Spark (128 GB unified LPDDR5X @ 273 GB/s per node; 512 GB & 1,092 GB/s across 4× Sparks over 200G ConnectX-7 RoCE).**

- **51/51 (100.0%)** on the programmatic intelligence suite (`8/8 code`, `10/10 math`, `12/12 MCQ`, `8/8 strict IF`, `6/6 tools`, `1/1 vision`, `6/6 multi-needle 27K–80K`) via custom **`Q8_0`-PLE GPTQ-NVFP4** + opt-in **Recurrent Verification Looping (`d=2`)**
- **`171.9 tok/s`** code / **`228.5 tok/s`** struct / **`143.9 tok/s`** thinking / **`6,296 tok/s`** prefill on **1× DGX Spark** (lossless `--kv fp16`, `64.1 GiB` free, `3.73M` FP16 KV cells)
- **`1,235.3 tok/s`** aggregate decode (`c=32`, `38.6 tok/s`/stream) and **`23,737 tok/s`** aggregate prefill on **4× DGX Sparks (`DP=4`)** (`256 GiB` free, `14.9M` lossless FP16 KV cells)
- Includes **Opt-In Recurrent Looping (`qwen4-35b-a3b-loop`)**, **Nighttime Dreaming Tiers 1 + 2 + 3** (zero-downtime default Tier 2 with GB10 clock-latch guard), **`cubit` v5 SM121a selective SASS build**, **44-second `Q8_0`-PLE pack upgrader**, and our proven **4× Spark Switchless 400G ConnectX-7 RoCEv2 Ring `vllm` `TP=4`** recipe.

---

## Hardware & Architecture Physics

| Hardware | Memory | Peak Bandwidth | Interconnect | GPU Arch |
|---|---:|---:|---|---|
| **1× NVIDIA DGX Spark (GB10)** | 128 GB LPDDR5X-8533 (unified) | **273 GB/s** | — | Blackwell `sm_121a` |
| **4× NVIDIA DGX Spark Cluster** | **512 GB** unified | **1,092 GB/s** aggregate | Dual 200G ConnectX-7 RoCEv2 ring | 4× Blackwell `sm_121a` |

`Qwen4-35B-A3B` combines a 35B MoE (**3B active**, 256 routed experts top-8 + 1 shared) with a **20B Layer-2 Per-Layer Embedding (PLE) n-gram table** (10M entries), 40 hybrid layers (`10 × (3 × Gated DeltaNet → MoE, 1 × Qwen Sparse Attention → MoE)`), 4-stream hyper-connections, native 1M context, vision encoder, and a 2B MTP layer.

### Why Custom `Q8_0`-PLE NVFP4 + DFlash2 (`Basalt`) Beats Both Stock Packs and 4× `vLLM` `TP=4`

1. **Upgrading 20B PLE from 4-bit `IQ4_NL` to Lossless 8-bit `Q8_0` (`scripts/splice_ple_q8.py`):**
   Laptop-oriented Basalt packs compress the 20B PLE table to 4-bit `IQ4_NL` (`11.5 GiB`) to fit 24 GB laptops. On a 128 GB DGX Spark, splicing the official FP8 PLE shards from `Qwen/Qwen4-35B-A3B-FP8` as lossless **`Q8_0`** (`20.27 GiB`) keeps all GPTQ NVFP4 experts, `dense_i8`, `head_i8`, `hc_fp8`, `DFlash2`, and vision intact while fixing `IQ4_NL` instruction-following slips (`if_acrostic`, `if_two_sentences`) — and actually runs slightly **faster** (`228.5` vs `225.8 tok/s` struct) because `Q8_0` dequantizes cleanly on Arm64/Blackwell.
2. **Eliminating 18 GiB Duplicate Unified-Memory Waste (`--mmap-experts`):**
   Because 100% of experts (`10,240/10,240`, `16.9 GiB`) fit in GB10 GPU memory, Basalt's default resident RAM mirror duplicates `17.97 GiB` inside the same physical LPDDR5X pool. Passing `--mmap-experts --ple-io ram` reclaims **18.2 GiB** per Spark (`64.1 GiB` free with lossless `--kv fp16` + `Q8_0` PLE = **`3.73M`** lossless FP16 KV cells per node, **`14.9M`** across 4 Sparks).
3. **Selective `cubit` v5 `sm_121a` SASS Optimization (`scripts/build_basalt_cubit.sh`):**
   Rewriting 19 compute-bound prefill/QSA/GDN/HC CUDA translation units under `cubit` v5 (`strict -T`, `MMA_STALL=8`) while keeping stock `ptxas` for DFlash2 GEMM TUs (`q8_mma`, `window_gemm_{f8,nvfp4}`) boosts `code_512` from `160.8` → **`171.9 tok/s`** (`+6.9%`) and `tg conv` from `102.8` → **`106.4 tok/s`** (`+3.5%`) with zero errors.
4. **Why `4× DP=4 Basalt` Beats `4× TP=4 vLLM FP8` on This Model:**
   Even over our **30.8 µs** 4-Spark switchless ConnectX-7 RoCEv2 ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`), 40 layers × 2 AllReduces/layer = 80 AllReduces/step plus `2×` wider FP8 active weights and 3-token MTP cap `4× vLLM TP=4` at `93.9 tok/s` (`c=1`) and `464.3 tok/s` (`c=16`). `4× Basalt DP=4` eliminates all cross-node decode hops, unlocks 8-token DFlash2 block diffusion (`6.85–7.45 tok/pass`), delivers **1.83× faster `c=1`**, **1.77×–1.92× faster `c=4..16`**, **1,235.3 tok/s at `c=32`**, and **4.6×–6.3× faster parallel prefill (`23,737 tok/s`)**.

---

## Measured Benchmark Results (1× and 4× DGX Spark)

All intelligence scores use the exact 51-check programmatic suite from [Qwen4-35B-A3B-RTX5090-24GB](https://github.com/bonellisystems/Qwen4-35B-A3B-RTX5090-24GB) (`code`, `math`, `mcq`, `instruction_following`, `tools`, `vision`, `multi_needle` at 27K and 80K).

### 1× DGX Spark (`273 GB/s`, 128 GB Unified Memory)

| Configuration | 51-Check IQ | Code 512 | JSON 512 | Thinking 768 | Prose 512 | Struct (`basalt-bench`) | 27K Prefill | 80K Prefill | Suite Wall | Free RAM |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **vLLM Official `FP8` + Native MTP** (`--kv auto` BF16) | 48/51 (94.1%) | 45.5 tok/s | 45.8 tok/s | 37.6 tok/s | 37.7 tok/s | — | 3,120 tok/s | 3,086 tok/s | 228.8s | ~22 GiB KV |
| **Basalt stock + `IQ4_NL`-PLE NVFP4 + DFlash2** (`--kv fp16`) | 49/51 (96.1%) | 160.8 tok/s | 160.0 tok/s | 141.7 tok/s | 84.8 tok/s | 225.8 tok/s | 6,083 tok/s | 5,881 tok/s | 122.7s | 54.9 GiB |
| **Basalt stock + `IQ4_NL`-PLE NVFP4 + DFlash2** (`--kv int8`, 1M) | *(+0.0016 KLD)* | — | — | — | 89.0 tok/s | **234.7 tok/s** | 6,782 tok/s (`pp16k`) | 6,787 tok/s (`pp64k`) | — | 55.7 GiB |
| **Basalt `cubit_v2` + Custom `Q8_0`-PLE NVFP4 + DFlash2** (`--kv fp16`, `--mmap-experts`, `d=1`) | **49/51 (96.1%)** | **171.9 tok/s** | **160.3 tok/s** | **143.9 tok/s** | **86.0 tok/s** | **228.5 tok/s** | **6,296 tok/s** | 5,441 tok/s | **100.4s** | **64.1 GiB** |
| **Basalt `cubit_v2` + Custom `Q8_0`-PLE NVFP4 + DFlash2 + Opt-In Loop (`d=2`)** | **51/51 (100.0%)** | *2-pass verified* | *2-pass verified* | *2-pass verified* | *2-pass verified* | — | 5,659 tok/s | 5,743 tok/s | **121.1s** | **64.1 GiB** |

### 4× DGX Spark Cluster (`1,092 GB/s`, 512 GB Unified Memory, 200G ConnectX-7)

| Workload | **4× vLLM `TP=4` Official FP8 + MTP** (Switchless 400G RoCEv2 Ring) | **4× Basalt `DP=4` `cubit_v2` + `Q8_0`-PLE + DFlash2** (Lossless `--kv fp16`) | Speedup |
|---|---:|---:|---:|
| **51-Check Intelligence** | 48/51 (94.1%) | **49/51 (`d=1`) / 51/51 (`100.0%`, `d=2` loop)** | **+1 to +3 checks** |
| **`c=1` Code Decode** (`384-tok` RB-tree / `code_512`) | 86.2 / 93.9 tok/s | **119.5 / 171.9 tok/s** (`228.5` struct) | **1.39×–1.83×** |
| **`c=4` Aggregate Decode** | 204.2 tok/s (`51.0`/stream) | **392.4 tok/s** (**`98.1`/stream**, `260ms` TTFT) | **1.92×** |
| **`c=16` Aggregate Decode** | 464.3 tok/s (`29.0`/stream) | **823.2 tok/s** (**`51.5`/stream**) | **1.77×** |
| **`c=32` Aggregate Decode** | — | **1,235.3 tok/s** (**`38.6`/stream**) | — |
| **4× Parallel 27K Prefill** | 3,741–5,123 tok/s (`TP=4`) | **23,737 tok/s** (`108,156` prompt tok in `4.56s`) | **4.63×–6.35×** |
| **Cluster Warmup Time** | 162s | **22.8s** | **7.1× faster** |
| **Lossless FP16 KV Capacity** | ~262K shared | **14.9M cells** (`256 GiB` free unified RAM) | **57×** |

### Verified Switchless ConnectX-7 RoCEv2 Ring Microbenchmarks (`NCCL 2.31.2`)
- **2-Node Direct Dual-200G (`400 Gb/s`):** `4KB`: **`16.8 µs`**, `64KB`: **`60.0 µs`**, `16MB`: **`858.1 µs`** (`19.55 GB/s` algbw / `39.1 GB/s` busbw)
- **4-Node Switchless Ring (`NCCL_GRAPH_FILE` + `NCCL_IB_SUBNET_AWARE_ROUTING=1`):** `4KB`: **`30.8 µs`**, `64KB`: **`54.4 µs`**, `16MB`: **`1,749.5 µs`** (`9.59 GB/s` algbw)

---

## Opt-In Recurrent Verification Looping (`d=2`)

The OpenAI-compatible gateway (`router/qwen4_router.py`) exposes two aliases on `http://127.0.0.1:8080`:

- **`qwen4-35b-a3b` (`d=1`, default):** **Zero-overhead** streaming & non-streaming passthrough with consistent-hash KV-prefix affinity across 1× or 4× Sparks.
- **`qwen4-35b-a3b-loop` (`d=2`, opt-in, or pass `"loop_depth": 2` / `X-Qwen4-Loop-Depth: 2`):**
  1. Runs Pass 1 at full DFlash2 speed (~1.2s).
  2. Automatically short-circuits tool calls, vision, and >24K-char needle prompts (where Pass 1 already hits 100%).
  3. Runs a **KV-cache-hot Pass 2** on the exact same Spark (zero prompt re-prefill, live token-by-token SSE streaming when `stream=true` at **`236.8 tok/s`** Pass-2 decode vs **`175.1 tok/s`** `d=1` on a 512-token Dijkstra benchmark, `5.53s` vs `3.24s` wall) checking code edge cases, strict instruction constraints, and math accuracy — lifting intelligence from **`49/51` → `51/51 (100.0%)`** while completing all 51 checks in **`121.1s`**.

---

## Nighttime Dreaming (Tiers 1 + 2 + 3)

Run manually or install the nightly `02:30` systemd user timer (`dreaming/qwen4_dream.py install-schedule`):

| Tier | Mode | Downtime | What It Does |
|---:|---|---:|---|
| **Tier 1** | Memory + KV Pre-Warm | **0.0s** | Consolidates daily router traces (`episodes.jsonl`, `hot_prefixes.json`) and pre-warms hot system prefixes into each Spark's Basalt KV checkpoint pool. |
| **Tier 2** | **Default** (Calibration + Canary) | **0.0s** | Balances hot-prefix routing pins across Sparks, atomically hot-reloads `qwen4_router.py` (`POST /v1/dream/reload`), runs a live DFlash2 speed canary (`~195 tok/s`), and audits GB10 `/etc/chrony/chrony.conf` (`rtcsync` disabled) so GPUs cannot latch at 611 MHz / 12.5 W. |
| **Tier 3** | **Opt-In** (`--accept-downtime-window`) | Gated | Runs the mandatory **51-check intelligence gate** (`>= 49/51`, `100%` tools/vision/multi-needle) before atomically promoting staged adapters/packs, with instant rollback (`qwen4_dream.py rollback`). |

```bash
python3 dreaming/qwen4_dream.py status
python3 dreaming/qwen4_dream.py run --tier 2          # Default zero-downtime nightly dream
python3 dreaming/qwen4_dream.py run --tier 3 --dry-run
python3 dreaming/qwen4_dream.py rollback
```

---

## Quickstart

### 1. Build Native Arm64 `sm_121` Basalt (`+ cubit` v5 optional)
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

### 3. Launch 1× DGX Spark or 4× DGX Spark (`DP=4`)
```bash
cp configs/spark_cluster.env.example ~/qwen4/spark_cluster.env
# Edit SPARK_HOSTS / SPARK_BIND_IPS for your ConnectX-7 topology

./scripts/start_1x_spark.sh        # 1x DGX Spark (http://127.0.0.1:8080)
./scripts/start_4x_spark_dp4.sh    # 4x DGX Sparks DP=4 over 200G ConnectX-7
./scripts/stop_cluster.sh          # Stop cleanly
```

### 4. Optional: Pure Official FP8 `TP=4` on 4× Sparks (`vllm/vllm-openai:qwen4`)
```bash
MASTER_ADDR=<head_ip> ./scripts/start_4x_vllm_tp4_roce.sh
```

### 5. Run Property & Invariant Tests
```bash
python3 -m unittest discover -s tests -v
```
