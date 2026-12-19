# `int_ssm_rans`: Integer-Deterministic Causal-Routed SSM + 16-bit rANS Codec

Self-contained prototype extending BOA Constrictor / HydraBOA with three orthogonal upgrades:

1. **Direction 1: Zero-Float Integer-Deterministic SSM Inference + Parallel-Prefill 16-bit rANS (`IHM1`/`IHM2`/`IHM3` & `IHB2`):**
   - Eliminates the `~3-4×10⁻⁴` FP32 batch-size and parallel-vs-streaming drift that breaks entropy decoding on standard PyTorch/cuBLAS models.
   - Supports **multi-layer (`num_layers = 1..8`)**, **wide (`D ∈ {64, 128, 256}`, `ED ≤ 512`)**, and **flexible FFN (`ffn_mult ∈ {0, 1, 2, 4}`)** Mamba backbones via `IHM3` (with full backwards-compatible loading of `IHM2` and `IHM1`).
   - Uses associative integer GEMMs (`W8A8_bulk` with `W8A16` only on `x_proj`, `dt_proj`, `out_proj`, where `out_proj` alone accounts for 98.7% of naive `W8A8` loss), fixed-point sequential SSM recurrence (`Q14`/`Q12`/`Q16`), deterministic integer LayerNorm (`isqrt_u64`), serialized integer LUTs, cumulative 16-bit integer CDFs (`C[i] = i + floor((65536 - K) * P[i] / S)`), and **`IHB2` IEEE 802.3 CRC32** container verification over the full uncompressed payload.
   - Shared single source of truth ([int_hydra_common.hpp](int_hydra_common.hpp)) for both the CPU golden reference ([int_hydra_codec.cpp](int_hydra_codec.cpp)) and the CUDA GPU port ([int_hydra_gpu.cu](int_hydra_gpu.cu)).

2. **Direction 2: MSB-First Ordering + 3-Action Causal Routing (`GatedHydraBOA` + `--auto-route`):**
   - Reverses each 4-byte `float32` word to MSB-first (`L3 sign+exp -> L2 -> L1 -> L0 mantissa LSB`).
   - Three strictly causal routing actions (zero schema hardcoding, zero per-word bypass signaling), with a **shared `3D->D` ReLU trunk** between `low16_head` and `ent_gate` (`shared_low16_gate=True`, default in `IHM2`/`IHM3`):
     1. **Zero-word shortcut** (on decoded `L3 == 0`): 1 binary rANS flag skips heads `1, 2, 3`.
     2. **Low16-zero shortcut** (after `L2`): 1 binary rANS flag skips heads `2, 3` on integer/low-precision floats.
     3. **Causal entropy-gated raw bypass** (after `L2` on surviving words): skips heads `2, 3`, 2 softmaxes, and 2 rANS steps by writing `(L1, L0)` verbatim to a forward raw-byte side stream (CRC32-protected) when predicted conditional surprisal exceeds a validation-tuned integer threshold.
   - `--auto-route` searches routing flags + bypass thresholds on a disjoint validation split under an exact compressed-byte budget, minimizing total compute work across byte heads and auxiliary MLPs.

3. **Direction 3: Bit-Exact CPU SIMD & CUDA Tensor Core / Lazy-CDF Kernels:**
   - **CPU (`int_hydra_common.hpp` + `int_hydra_codec.cpp`):** Exact `AVX2` / `AVX-VNNI` (`4×2` tiled `QLinearHost`, handling `w=-128` via `abs_epi8(w)` + `sign_epi8(xq, w)` with zero saturation), lazy 2-division encode / 10-division binary-search decode CDFs, and branchless `floor_rshift_i64`, yielding **4.9×-6.2× CPU speedup** (Intel Core Ultra 7 155H: `0.37/0.36 -> 1.79/1.74 MB/s` at 16 threads, bit-identical to scalar C++ and GPU).
   - **CUDA (`int_hydra_gpu.cu`):** 32-byte-aligned exact INT8 Tensor Core (`wmma` `s8×s8->s32`, `sm_75+` with compiled `binaryVersion >= 75` + `__trap()` guard), register-only 2-division `warp_cdf256_sym` on encode, and register-only `warp_decode_cdf256_lazy` (5-step Hillis-Steele warp scan + 4 sequential divisions vs 256, slashing `<64, 128>` decode SMEM from `4,148 B -> 2,592 B`, 0-byte stack frame / 0 spills, 0-warning `nvcc` build).

## Files

| File | Role |
| :--- | :--- |
| `int_hydra_common.hpp` | Frozen integer arithmetic, AVX2/AVX-VNNI tiled `QLinearHost`, lazy-CDF primitives, `IHM3`/`IHM2`/`IHM1` loader, `IHB2`/`IHB1` CRC32 container I/O (shared by CPU & CUDA) |
| `int_hydra_codec.cpp` | Standalone zero-float CPU reference encoder (`encode-prefill`, `encode-stream`) & decoder (`decode`) |
| `int_hydra_gpu.cu` | Bit-exact CUDA GPU port (wave-batched encode & decode, 32B-aligned `wmma` INT8 Tensor Core + `__dp4a` GEMMs, `warp_cdf256_sym`, register-only `warp_decode_cdf256_lazy`, optional lockstep `--decode-group 1|2|4`, CUDA event + wall-clock profiling) |
| `int_hydra_core.py` | Python integer reference, multi-layer/flexible-FFN `W8A8` calibration (both `mambapy` & `mamba_ssm`), `IHM1`/`IHM2`/`IHM3` exporter with explicit runtime validation, cross-language trace builder |
| `gated_hydra.py` | `GatedHydraBOA` PyTorch model (multi-layer + flexible `ffn_mult` + shared `low16+gate` trunk), MSB-first helper, `--auto-route` selector, and train/export CLI |
| `test_cpu_golden.py` | End-to-end UBSan + AVX2 + AVX-VNNI suite: fixtures, real threshold ties, `IHB2` CRC32 corruption rejection, legacy `IHB1` compat, `D=128/256`, `IHM2` (`L=1,2`) & `IHM3` (`ffn_mult=0,1,2`) parity, batch invariance, and causality |
| `modal_gpu_bench.py` | One-command Modal cloud GPU build, CPU<->GPU bit-exactness test, and stage-by-stage GPU timing benchmark |

## Verified On-Device CPU Baseline & SIMD Speedup (CMS `float32`)

**480 KB Held-Out Ablation (shared `D=64, L=1` model):**

| Method | Held-Out Ratio | BPB | 256-way Heads Executed | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `raw + lzma(6)` | 3.0823× | 2.5955 | - | classical baseline |
| `col24_transpose + lzma(6)` | 3.2683× | 2.4477 | - | schema-aware classical baseline |
| `LSB_plain` (Hydra order, paired seed-42) | 3.2547× | 2.4580 | 480,000 | `W8A16_mixed` + 16-bit rANS |
| `MSB_plain` (MSB-first, paired seed-42) | 3.3765× | 2.3693 | 480,000 | -0.0887 bpb, zero extra params |
| `MSB_zero_low16_only` (gate off) | 3.3809× | 2.3662 | 268,801 | -44.0% head calls |
| **`MSB_full_W8A16_rateopt`** | **3.3892×** | **2.3604** | **197,391** | **-58.9% heads (-94.1% heads 2&3)** |
| **`MSB_full_W8A8bulk_rateopt`** | **3.3882×** | **2.3611** | **197,465** | **+42 B (+0.0007 bpb) vs W8A16** |

**Local CPU Codec Throughput (Intel Core Ultra 7 155H, unrouted `HydraBOA` `D=64, L=1`, `W8A8_bulk`, bit-exact across ISAs):**

| Build | 1 Thread (1.23 MB) | 16 Threads (4.92 MB) | Speedup vs Scalar |
| :--- | :---: | :---: | :---: |
| Scalar (`-mno-avx2`, naive CDF) | `0.04 / 0.05 MB/s` | `0.37 / 0.36 MB/s` | `1.0×` |
| `AVX2` QLinear only | `0.09 / 0.09 MB/s` | `0.72 / 0.71 MB/s` | `2.0×` |
| **`AVX-VNNI` + lazy-CDF + branchless shift** | **`0.26 / 0.25 MB/s`** | **`1.79 / 1.74 MB/s`** | **`4.9×-6.2×` (bit-exact)** |

*Model size accounting:* `264 KB` (`D=64, L=1, ffn=4`) / `309 KB` (`D=64, L=2, ffn=2`) / `924 KB` (`D=128, L=2, ffn=2`) per-model INT8 weights + `541 KB` universal math LUTs.

## Verified Tesla T4 Scaling, `IHM3` FFN Pareto & Full 80/10/10 CMS

Every CUDA config below passed NVIDIA Compute Sanitizer (`memcheck`, `racecheck`, `synccheck` including partial-final-block unequal-length inputs), 0-warning `nvcc` compilation, 0-byte stack frame / 0 register spills across all WMMA & decode kernels, and bit-exact CPU<->GPU `IHB2` parity.

### 1. Low-Data Regime (1.23 MB = 2.46% Train, 15 Epochs, Disjoint 4.92 MB Test)

| Method | Weights | Held-Out Ratio (`bpb`) | T4 GPU Time (Cold-CLI Wall) | Cross-HW Bit-Exact |
| :--- | ---: | :---: | :---: | :---: |
| `zstd -19` (CPU) | - | `2.861×` (`2.796`) | `4.0 / 463 MB/s` | Yes |
| `ByteShuf + lzma -9` (CPU) | - | `2.914×` (`2.745`) | `3.2 / 68 MB/s` | Yes |
| `lzma -9` (CPU) | - | `3.201×` (`2.499`) | `3.0 / 101 MB/s` | Yes |
| `int_ssm_rans` `D=64, L=1, ffn=0` (`IHM3`) | `229 KB` | `3.433×` (`2.330`) | **`16.35 / 9.66`** (`9.87 / 7.28`) MB/s | **Yes (`IHB2`)** |
| `int_ssm_rans` `D=64, L=1, ffn=2` (`IHM3`) | `247 KB` | `3.471×` (`2.305`) | `15.47 / 8.87` (`9.67 / 6.81`) MB/s | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=64, L=1, ffn=4` (`IHM2`)** | `264 KB` | **`3.507×` (`2.281`)** | **`14.83 / 8.45`** (`9.39 / 6.56`) MB/s | **Yes (`IHB2`)** |
| `int_ssm_rans` `D=64, L=2, ffn=0` (`IHM3`) | `273 KB` | `3.521×` (`2.272`) | `10.20 / 5.63` (`7.32 / 4.71`) MB/s | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=64, L=2, ffn=2` (`IHM3`)** | `309 KB` | **`3.573×` (`2.239`)** | **`9.48 / 5.09`** (`6.69 / 4.21`) MB/s | **Yes (`IHB2`)** |
| `int_ssm_rans` `D=64, L=2, ffn=4` (`IHM2`) | `344 KB` | `3.570×` (`2.241`) | `8.96 / 4.83` (`6.62 / 4.14`) MB/s | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=128, L=2, ffn=4` (`IHM2`)** | `1.06 MB` | **`3.683×` (`2.172`)** | **`3.76 / 1.80`** (`3.23 / 1.68`) MB/s | **Yes (`IHB2`)** |
| `int_ssm_rans` `D=256, L=1, ffn=4` (`IHM1`, pre-WMMA) | `2.81 MB` | `3.693×` (`2.166`) | `1.35 / 0.78` (`1.28 / 0.76`) MB/s | Yes (`IHB2`) |

*Key `IHM3` architectural finding:*
- **`ffn_mult=2` strictly Pareto-dominates `ffn_mult=4` at `L=2`**: `D=64, L=2, ffn=2` (`309 KB`) beats `ffn=4` (`344 KB`) simultaneously on compression ratio (`3.573×` vs `3.570×`), weight size (`-10.1%`), encode (`+5.7%`), and decode (`+5.3%`).
- **`ffn_mult=0` (removing `LN2` + FFN) hurts multi-layer PTQ**: At `L >= 2`, raw `out_proj` residuals without `LN2` incur `+0.07-0.12 bpb` PTQ loss (e.g. `D=128, L=2, ffn=0`: `3.696×` FP32 val -> `3.509×` W8A8 test), whereas `ffn_mult=2` and `4` keep `LN2` and maintain `~0.03 bpb` total FP32->W8A8 overhead.

### 2. Full 80/10/10 Disjoint CMS Benchmark (39.94 MB Train, 5 Epochs, Disjoint 4.99 MB Tail Test)

| Method | Weights | Disjoint Test Ratio (`bpb`) | T4 GPU Time (Cold-CLI Wall) | Cross-HW Bit-Exact |
| :--- | ---: | :---: | :---: | :---: |
| **`int_ssm_rans` `D=64, L=1, ffn=4` (`W8A8_auto`)** | `264 KB` | **`3.825×` (`2.091`)** | **`12.85 / 6.62`** (`8.63 / 5.40`) MB/s | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=64, L=2, ffn=2` (`W8A8_auto`)** | `309 KB` | **`3.906×` (`2.048`)** | **`8.35 / 4.02`** (`6.29 / 3.54`) MB/s | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=128, L=2, ffn=2` (`W8A8_auto`)** | `924 KB` | **`3.973×` (`2.013`)** | **`3.55 / 2.01`** (`3.12 / 1.88`) MB/s | **Yes (`IHB2`)** |

*Full 49.92 MB `CMS_DATA_float32.bin` throughput & prior-work context (same Tesla T4):*
- `int_ssm_rans` `D=64, L=1, ffn=4` runs at **`14.21 / 7.96 MB/s` GPU** (**`12.81 / 7.52 MB/s` full cold-CLI wall time**; `Full80` checkpoint: `13.69 / 7.90 MB/s` GPU, `12.22 / 7.46 MB/s` wall), and `D=64, L=1, ffn=0` reaches **`15.79 / 9.10 MB/s` GPU** (**`13.95 / 8.55 MB/s` wall**) on 49.92 MB CMS.
- Compare against warm-context FP32 `HydraBOA` (`4.83 / 5.46 MB/s`, `4.150×` in-sample `data_frac=1.0`, `823 KB`, non-deterministic), FP16 `BOA` (`0.85 / 0.88 MB/s`, `4.131×`, 80% train, `4.5 MB`, non-deterministic), and the repo's `K=1` software-FP32 [`portability_solved_cpp/`](../portability_solved_cpp/README.md) (`~7 / ~5 MB/s` on RTX 5090).
- *Lockstep decode A/B finding:* Keeping `--decode-group 1` (`16` warps/SM, `2,592 B` SMEM) strictly beat `--decode-group 2` and `4` (`5` warps/SM, `10.9 KB` SMEM) on T4 (`6.84 -> 4.69 MB/s` on `D=64 L=1`) because `D=64` weights already fit in T4's 4 MB L2 cache, whereas replacing 256-division `warp_build_cdf256` with register-only `warp_decode_cdf256_lazy` jumped `G=1` decode by **`+23%` to `+38%`**.
- *Quantization accounting:* `W8A16 -> W8A8_bulk` (INT8 activations) adds `<= +0.0007 bpb` across `D=64..256` and `L=1..3`; total post-training conversion from FP32 + 24-bit range coding to zero-float `W8A8_bulk` + 16-bit rANS adds `~+0.016-0.035 bpb` (`+0.055 bpb` on the un-retrained shipped `HydraBOA` checkpoint -> `4.052×` in-sample PTQ fidelity check, `246 KB` weights), more than offset (`-0.089` to `-0.143 bpb`) by MSB-first ordering + causal routing.

## Running Locally (CPU)

```bash
# Run full UBSan + AVX2 + AVX-VNNI fixture, tie, parity & causality suite
PYTHONPATH=.:int_ssm_rans .venv/bin/python int_ssm_rans/test_cpu_golden.py

# Build standalone CPU codec binary (g++ or clang++, 0 warnings)
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra \
  int_ssm_rans/int_hydra_codec.cpp -o int_hydra_cli
```

## Building & Running on CUDA GPU

```bash
# Build CUDA codec (sm_75 for T4; sm_80 A100; sm_86 A10G/RTX30xx; sm_89 L4/RTX40xx)
nvcc -O3 -std=c++17 -arch=sm_75 int_ssm_rans/int_hydra_gpu.cu -o int_hydra_gpu

# Or run end-to-end Modal cloud GPU benchmark (override GPU with BOA_MODAL_GPU=A10G or A100)
uv run modal run int_ssm_rans/modal_gpu_bench.py
```
