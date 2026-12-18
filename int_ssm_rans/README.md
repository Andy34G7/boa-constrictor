# `int_ssm_rans`: Integer-Deterministic Causal-Routed SSM + 16-bit rANS Codec

Self-contained prototype extending BOA Constrictor / HydraBOA with two orthogonal improvements:

1. **Direction 1 — Zero-Float Integer-Deterministic SSM Inference + Parallel-Prefill 16-bit rANS (`IHM1`/`IHM2` & `IHB2`):**
   - Eliminates the `~3–4×10⁻⁴` FP32 batch-size and parallel-vs-streaming drift that breaks entropy decoding on standard PyTorch/cuBLAS models.
   - Supports **multi-layer (`num_layers = 1..8`)** and **wide (`D ∈ {64, 128, 256}`, `ED ≤ 512`)** Mamba backbones via `IHM2` (with full backwards-compatible loading of `IHM1`).
   - Uses associative integer GEMMs (`W8A8_bulk` with `W8A16` only on `x_proj`, `dt_proj`, `out_proj` — where `out_proj` alone accounts for 98.7% of naive `W8A8` loss), fixed-point sequential SSM recurrence (`Q14`/`Q12`/`Q16`), deterministic integer LayerNorm (`isqrt_u64`), serialized integer LUTs, cumulative 16-bit integer CDFs (`C[i] = i + floor((65536 - K) * P[i] / S)`), and **`IHB2` IEEE 802.3 CRC32** container verification over the full uncompressed payload.
   - Shared single source of truth ([int_hydra_common.hpp](int_hydra_common.hpp)) for both the CPU golden reference ([int_hydra_codec.cpp](int_hydra_codec.cpp)) and the CUDA GPU port ([int_hydra_gpu.cu](int_hydra_gpu.cu)).

2. **Direction 2 — MSB-First Ordering + 3-Action Causal Routing (`GatedHydraBOA` + `--auto-route`):**
   - Reverses each 4-byte `float32` word to MSB-first (`L3 sign+exp → L2 → L1 → L0 mantissa LSB`).
   - Three strictly causal routing actions (zero schema hardcoding, zero per-word bypass signaling), with a **shared `3D→D` ReLU trunk** between `low16_head` and `ent_gate` (`shared_low16_gate=True`, default in `IHM2`):
     1. **Zero-word shortcut** (on decoded `L3 == 0`): 1 binary rANS flag skips heads `1, 2, 3`.
     2. **Low16-zero shortcut** (after `L2`): 1 binary rANS flag skips heads `2, 3` on integer/low-precision floats.
     3. **Causal entropy-gated raw bypass** (after `L2` on surviving words): skips heads `2, 3`, 2 softmaxes, and 2 rANS steps by writing `(L1, L0)` verbatim to a forward raw-byte side stream (CRC32-protected) when predicted conditional surprisal exceeds a validation-tuned integer threshold.
   - `--auto-route` searches routing flags + bypass thresholds on a disjoint validation split under an exact compressed-byte budget, minimizing total compute work across byte heads and auxiliary MLPs.

## Files

| File | Role |
| :--- | :--- |
| `int_hydra_common.hpp` | Frozen integer arithmetic, `IHM2`/`IHM1` multi-layer model loader, `IHB2`/`IHB1` CRC32 container I/O, 16-bit CDF/rANS primitives (shared by CPU & CUDA) |
| `int_hydra_codec.cpp` | Standalone zero-float CPU reference encoder (`encode-prefill`, `encode-stream`) & decoder (`decode`) |
| `int_hydra_gpu.cu` | Bit-exact CUDA GPU port (wave-batched encode & decode, `__dp4a` tiled INT8 GEMMs, coalesced K-major warp weights, zero-spill templated decode `<64,128>`/`<128,256>`/`<256,512>`, CUDA event + wall-clock profiling) |
| `int_hydra_core.py` | Python integer reference, multi-layer `W8A8` calibration (incl. `dt_proj`), `IHM1`/`IHM2` exporter, cross-language trace builder |
| `gated_hydra.py` | `GatedHydraBOA` PyTorch model (multi-layer + shared `low16+gate` trunk), MSB-first helper, `--auto-route` selector, and train/export CLI |
| `test_cpu_golden.py` | End-to-end UBSan suite: fixtures, real threshold ties, `IHB2` CRC32 corruption rejection, legacy `IHB1` compat, `D=128/256` & `L=1,2` `IHM2` parity, batch invariance, and causality |
| `modal_gpu_bench.py` | One-command Modal cloud GPU build, CPU↔GPU bit-exactness test, and stage-by-stage GPU timing benchmark |

## Verified On-Device CPU Baseline (CMS `float32`, 480 KB Held-Out Test)

| Method | Held-Out Ratio (shared model) | BPB | 256-way Heads Executed | Notes |
| :--- | :---: | :---: | :---: | :--- |
| `raw + lzma(6)` | 3.0823× | 2.5955 | — | classical baseline |
| `col24_transpose + lzma(6)` | 3.2683× | 2.4477 | — | schema-aware classical baseline |
| `LSB_plain` (Hydra order, paired seed-42) | 3.2547× | 2.4580 | 480,000 | `W8A16_mixed` + 16-bit rANS |
| `MSB_plain` (MSB-first, paired seed-42) | 3.3765× | 2.3693 | 480,000 | −0.0887 bpb, zero extra params |
| `MSB_zero_low16_only` (gate off) | 3.3809× | 2.3662 | 268,801 | −44.0% head calls |
| **`MSB_full_W8A16_rateopt`** | **3.3892×** | **2.3604** | **197,391** | **−58.9% heads (−94.1% heads 2&3)** |
| **`MSB_full_W8A8bulk_rateopt`** | **3.3882×** | **2.3611** | **197,465** | **+42 B (+0.0007 bpb) vs W8A16** |

*Model size accounting:* `277 KB` per-model INT8 weights/scales + `540 KB` universal math LUTs.

## Verified Tesla T4 Scaling & Baselines (4.92 MB Disjoint Held-Out Real CMS)

All `int_ssm_rans` models below were trained on the same `1.23 MB` (320-block, 2.46%) CMS train split (`15` epochs, `seed=42`), calibrated & auto-routed (`--bpb-budget 0.02`) on `246 KB` val, and evaluated on a disjoint `4.92 MB` (`1,280` blocks) test split. Every CUDA config passed NVIDIA Compute Sanitizer (`memcheck`, `racecheck`, `synccheck`) and bit-exact CPU↔GPU `IHB2` parity.

| Method | Weights | Held-Out Ratio (`bpb`) | T4 GPU Time (Cold-CLI Wall) | Cross-HW Bit-Exact |
| :--- | ---: | :---: | :---: | :---: |
| `zstd -19` (CPU) | — | `2.861×` (`2.796`) | `4.0 / 463 MB/s` | Yes |
| `ByteShuf + lzma -9` (CPU) | — | `2.914×` (`2.745`) | `3.2 / 68 MB/s` | Yes |
| `lzma -9` (CPU) | — | `3.201×` (`2.499`) | `3.0 / 101 MB/s` | Yes |
| **`int_ssm_rans` `D=64, L=1` (`W8A8_auto`, shared)** | `264 KB` | **`3.508×` (`2.281`)** | **`11.64 / 6.25` (`8.05 / 5.16`) MB/s** | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=64, L=2` (`W8A8_auto`, shared)** | `344 KB` | **`3.573×` (`2.239`)** | **`6.80 / 3.50` (`5.38 / 3.13`) MB/s** | **Yes (`IHB2`)** |
| **`int_ssm_rans` `D=64, L=3` (`W8A8_auto`, shared)** | `423 KB` | **`3.602×` (`2.221`)** | **`4.85 / 2.50` (`4.07 / 2.30`) MB/s** | **Yes (`IHB2`)** |
| `int_ssm_rans` `D=128, L=1` (`W8A8_auto`, sep) | `834 KB` | `3.600×` (`2.222`) | `3.91 / 2.34` (`3.36 / 2.17`) MB/s | Yes (`IHB2`) |
| **`int_ssm_rans` `D=128, L=2` (`W8A8_auto`, shared)** | `1.06 MB` | **`3.684×` (`2.171`)** | **`2.37 / 1.37` (`2.16 / 1.31`) MB/s** | **Yes (`IHB2`)** |
| `int_ssm_rans` `D=256, L=1` (`W8A8_auto`, sep) | `2.81 MB` | `3.693×` (`2.166`) | `1.35 / 0.78` (`1.28 / 0.76`) MB/s | Yes (`IHB2`) |

*Throughput & prior-work context:*
- On the matching **49.92 MB** `CMS_DATA_float32.bin` file, `int_ssm_rans` (`D=64, L=1`) runs at **`10.14 / 6.71 MB/s` GPU** and **`9.56 / 6.48 MB/s` full cold-CLI wall time** on a 2018 Tesla T4 — beating warm-context FP32 `HydraBOA` (`4.83 / 5.46 MB/s`, `4.150×` in-sample `data_frac=1.0`, non-deterministic), FP16 `BOA` (`0.85 / 0.88 MB/s`, `4.131×`, 80% train = 40 MB), and extending the repo's existing `K=1` software-FP32 [`portability_solved_cpp/`](../portability_solved_cpp/README.md) (`~7 / ~5 MB/s` on RTX 5090) to `K=4` `HydraBOA` with zero floating-point ops.
- *Quantization accounting:* `W8A16 → W8A8_bulk` (INT8 activations) adds `≤ +0.0007 bpb` across `D=64..256` and `L=1..3`; total post-training conversion from FP32 + 24-bit range coding to zero-float `W8A8_bulk` + 16-bit rANS adds `~+0.016–0.035 bpb` (`+0.055 bpb` on the un-retrained shipped `HydraBOA` checkpoint → `4.052×` in-sample PTQ fidelity check, `246 KB` weights), more than offset (`-0.089` to `-0.143 bpb`) by MSB-first ordering + causal routing.

## Running Locally (CPU)

```bash
# Run full UBSan fixture, tie, parity & causality suite
PYTHONPATH=.:int_ssm_rans .venv/bin/python int_ssm_rans/test_cpu_golden.py

# Build standalone CPU codec binary
g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra \
  int_ssm_rans/int_hydra_codec.cpp -o int_hydra_cli
```

## Running on Modal GPU (Next Month)

```bash
# Default T4 GPU (override with BOA_MODAL_GPU=A10G or A100)
uv run modal run int_ssm_rans/modal_gpu_bench.py
```

This compiles both `int_hydra_cli` and `int_hydra_gpu`, trains `GatedHydraBOA` on an 80/10/10 held-out CMS split, exports both `W8A16_mixed` and `W8A8_bulk`, asserts **CPU `.ihb` == GPU `.ihb` bit-for-bit** plus **CPU→GPU and GPU→CPU byte-exact roundtrips** on both modes, benchmarks wave-batched full 50 MB CMS (`--max-batch-blocks 512`, ~1.6 GiB VRAM peak on T4), and writes CUDA stage + wall-clock timings to `int_ssm_rans/modal_gpu_results.json`.
