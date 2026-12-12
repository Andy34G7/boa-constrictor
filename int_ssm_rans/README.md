# `int_ssm_rans`: Integer-Deterministic Causal-Routed SSM + 16-bit rANS Codec

Self-contained prototype extending BOA Constrictor / HydraBOA with two orthogonal improvements:

1. **Direction 1 — Zero-Float Integer-Deterministic SSM Inference + Parallel-Prefill 16-bit rANS (`IHM1` / `IHB1`):**
   - Eliminates the `~3–4×10⁻⁴` FP32 batch-size and parallel-vs-streaming drift that breaks entropy decoding on standard PyTorch/cuBLAS models.
   - Uses associative integer GEMMs (`W8A8_bulk` with `W8A16` only on `x_proj`, `dt_proj`, `out_proj` — where `out_proj` alone accounts for 98.7% of naive `W8A8` loss), fixed-point sequential SSM recurrence (`Q14`/`Q12`/`Q16`), deterministic integer LayerNorm (`isqrt_u64`), serialized integer LUTs, and a cumulative 16-bit integer CDF (`C[i] = i + floor((65536 - K) * P[i] / S)`).
   - Shared single source of truth ([int_hydra_common.hpp](int_hydra_common.hpp)) for both the CPU golden reference ([int_hydra_codec.cpp](int_hydra_codec.cpp)) and the CUDA GPU port ([int_hydra_gpu.cu](int_hydra_gpu.cu)).

2. **Direction 2 — MSB-First Ordering + 3-Action Causal Routing (`GatedHydraBOA`):**
   - Reverses each 4-byte `float32` word to MSB-first (`L3 sign+exp → L2 → L1 → L0 mantissa LSB`).
   - Three strictly causal routing actions (zero schema hardcoding, zero per-word bypass signaling):
     1. **Zero-word shortcut** (on decoded `L3 == 0`): 1 binary rANS flag skips heads `1, 2, 3`.
     2. **Low16-zero shortcut** (after `L2`): 1 binary rANS flag skips heads `2, 3` on integer/low-precision floats.
     3. **Causal entropy-gated raw bypass** (after `L2` on surviving words): skips heads `2, 3`, 2 softmaxes, and 2 rANS steps by writing `(L1, L0)` verbatim to a forward raw-byte side stream when predicted conditional surprisal exceeds a validation-tuned integer threshold.

## Files

| File | Role |
| :--- | :--- |
| `int_hydra_common.hpp` | Frozen integer arithmetic, `IHM1` model loader, `IHB1` container I/O, 16-bit CDF/rANS primitives (shared by CPU & CUDA) |
| `int_hydra_codec.cpp` | Standalone zero-float CPU reference encoder (`encode-prefill`, `encode-stream`) & decoder (`decode`) |
| `int_hydra_gpu.cu` | Bit-exact CUDA GPU port (wave-batched associative integer GEMMs with `--max-batch-blocks`, thread-local SSM scan, warp-parallel 16-bit CDF + 1-step symbol decode, CUDA event + wall-clock profiling) |
| `int_hydra_core.py` | Python integer reference, `W8A8` activation-shift calibration (incl. `dt_proj`), `.ihm` exporter, cross-language trace builder |
| `gated_hydra.py` | `GatedHydraBOA` PyTorch model, MSB-first helper, and train/export CLI (CPU or CUDA) |
| `test_cpu_golden.py` | End-to-end UBSan fixture suite, real threshold-tie check, batch invariance, causality, and Python==C++ trace verification |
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
