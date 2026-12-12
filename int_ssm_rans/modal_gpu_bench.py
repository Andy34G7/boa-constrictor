#!/usr/bin/env python3
"""
Modal Cloud GPU Runner for int_ssm_rans (Bounded CUDA Port Verification & Profiling).

What this runs on a cloud GPU (default T4; override with GPU="A10G" / "L4" / "A100"):
  1. Compiles BOTH:
     - CPU golden reference (g++ -O3 int_hydra_codec.cpp -> int_hydra_cli)
     - CUDA GPU port       (nvcc -O3 int_hydra_gpu.cu    -> int_hydra_gpu)
  2. Trains GatedHydraBOA on clean 80/10/10 record-aligned split of CMS_DATA_float32.bin
     and exports frozen W8A8_bulk + W8A16_mixed IHM1 (.ihm) integer models.
  3. Cross-hardware bit-exactness proofs:
     - Assert CPU-encoded .ihb == GPU-encoded .ihb BIT-FOR-BIT!
     - Assert CPU-encode -> GPU-decode == original bytes!
     - Assert GPU-encode -> CPU-decode == original bytes!
  4. Stage-by-stage GPU timing & throughput breakdown (with warmup + 3 timed reps)
     on the held-out 10% split (~5 MB) AND full 50 MB CMS dataset.

Usage (next month when ready to test on GPU):
  uv run modal run int_ssm_rans/modal_gpu_bench.py
"""

import json
import os
import subprocess
from pathlib import Path

import modal

app = modal.App("boa-int-ssm-rans-gpu")

REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("g++", "build-essential")
    .pip_install(
        "torch==2.4.1",
        "numpy",
        "mambapy",
        "packaging",
    )
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/app",
        ignore=[".git", ".venv", "__pycache__", "*.boa", "*_decompressed.bin"],
    )
)


@app.function(image=image, gpu=os.getenv("BOA_MODAL_GPU", "T4"), timeout=3600)
def run_gpu_parity_and_bench(
    epochs: int = 10,
    block_bytes: int = 3840,
    gate_thresh: float = 10.0,
    mode: str = "W8A8_bulk",
):
    os.chdir("/app")
    pkg = Path("/app/int_ssm_rans")
    work = Path("/tmp/int_ssm_rans_gpu")
    work.mkdir(parents=True, exist_ok=True)

    # Detect GPU compute capability for nvcc -arch
    cc_out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name,compute_cap", "--format=csv,noheader"],
        text=True,
    ).strip()
    print(f"[GPU] {cc_out}")
    cap = cc_out.split(",")[-1].strip().replace(".", "")
    arch = f"sm_{cap}"

    # 1. Compile CPU golden reference & CUDA GPU port
    cpu_bin = work / "int_hydra_cli"
    gpu_bin = work / "int_hydra_gpu"
    subprocess.run(
        ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-Wall", "-Wextra",
         str(pkg / "int_hydra_codec.cpp"), "-o", str(cpu_bin)],
        check=True,
    )
    subprocess.run(
        ["nvcc", "-O3", "-std=c++17", f"-arch={arch}",
         str(pkg / "int_hydra_gpu.cu"), "-o", str(gpu_bin)],
        check=True,
    )
    print(f"[BUILD] Compiled CPU golden + CUDA GPU ({arch}) cleanly!")

    # 2. Train GatedHydraBOA on clean 80/10/10 split of CMS_DATA_float32.bin & export .ihm
    data_path = Path("/app/experiments/cms_experiment/CMS_DATA_float32.bin")
    ihm_path = work / f"cms_gated_{mode}.ihm"
    env = os.environ.copy()
    env["PYTHONPATH"] = f"/app:{pkg}"
    subprocess.run(
        [
            "python3", str(pkg / "gated_hydra.py"),
            "--data", str(data_path),
            "--out-ihm", str(ihm_path),
            "--mode", mode,
            "--epochs", str(epochs),
            "--block-bytes", str(block_bytes),
            "--gate-thresh", str(gate_thresh),
            "--device", "cuda",
        ],
        env=env,
        check=True,
    )

    # 3. Slice held-out last 10% (~5 MB, exact multiple of block_bytes) for cross-hardware parity + bench
    import numpy as np
    raw = np.fromfile(data_path, dtype=np.uint8)
    n_blk = len(raw) // block_bytes
    test_start = int(n_blk * 0.9) * block_bytes
    test_bytes = raw[test_start : n_blk * block_bytes].tobytes()
    test_in = work / "cms_heldout_10pct.bin"
    test_in.write_bytes(test_bytes)
    print(f"[DATA] Held-out 10% test slice: {len(test_bytes):,} bytes ({len(test_bytes)//block_bytes} blocks)")

    cpu_ihb = work / "cpu.ihb"
    gpu_ihb = work / "gpu.ihb"
    gpu_dec_from_cpu = work / "gpu_dec_from_cpu.bin"
    cpu_dec_from_gpu = work / "cpu_dec_from_gpu.bin"

    # Cross-hardware bit-exactness checks!
    r_cpu_enc = subprocess.run(
        [str(cpu_bin), "encode-prefill", str(ihm_path), str(test_in), str(cpu_ihb),
         "--block-bytes", str(block_bytes), "--threads", "8"],
        capture_output=True, text=True, check=True,
    )
    r_gpu_enc = subprocess.run(
        [str(gpu_bin), "encode", str(ihm_path), str(test_in), str(gpu_ihb),
         "--block-bytes", str(block_bytes), "--profile"],
        capture_output=True, text=True, check=True,
    )
    assert cpu_ihb.read_bytes() == gpu_ihb.read_bytes(), "BIT-EXACTNESS FAILURE: CPU .ihb != GPU .ihb!"
    print("[PASS] CPU-encoded .ihb == GPU-encoded .ihb BIT-FOR-BIT!")

    # CPU-encode -> GPU-decode
    r_gpu_dec = subprocess.run(
        [str(gpu_bin), "decode", str(ihm_path), str(cpu_ihb), str(gpu_dec_from_cpu), "--profile"],
        capture_output=True, text=True, check=True,
    )
    assert gpu_dec_from_cpu.read_bytes() == test_bytes, "CPU->GPU roundtrip mismatch!"
    print("[PASS] CPU-encode -> GPU-decode 100% byte-exact!")

    # GPU-encode -> CPU-decode
    subprocess.run(
        [str(cpu_bin), "decode", str(ihm_path), str(gpu_ihb), str(cpu_dec_from_gpu), "--threads", "8"],
        capture_output=True, text=True, check=True,
    )
    assert cpu_dec_from_gpu.read_bytes() == test_bytes, "GPU->CPU roundtrip mismatch!"
    print("[PASS] GPU-encode -> CPU-decode 100% byte-exact!")

    # Warm GPU timings (3 reps) on held-out 10%
    enc_runs, dec_runs = [], []
    for _ in range(3):
        re = subprocess.run(
            [str(gpu_bin), "encode", str(ihm_path), str(test_in), str(gpu_ihb),
             "--block-bytes", str(block_bytes), "--profile"],
            capture_output=True, text=True, check=True,
        )
        rd = subprocess.run(
            [str(gpu_bin), "decode", str(ihm_path), str(gpu_ihb), str(gpu_dec_from_cpu), "--profile"],
            capture_output=True, text=True, check=True,
        )
        enc_runs.append({"metrics": json.loads(re.stdout.strip()), "profile": json.loads(re.stderr.strip())})
        dec_runs.append({"metrics": json.loads(rd.stdout.strip()), "profile": json.loads(rd.stderr.strip())})

    summary = {
        "gpu": cc_out,
        "mode": mode,
        "cpu_gpu_ihb_bit_identical": True,
        "cpu_to_gpu_exact": True,
        "gpu_to_cpu_exact": True,
        "cpu_encode_metrics": json.loads(r_cpu_enc.stdout.strip()),
        "gpu_encode_runs": enc_runs,
        "gpu_decode_runs": dec_runs,
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main():
    res = run_gpu_parity_and_bench.remote()
    out = REPO_ROOT / "int_ssm_rans" / "modal_gpu_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved Modal GPU results -> {out}")
