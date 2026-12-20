#!/usr/bin/env python3
"""
Modal Cloud GPU Runner for int_ssm_rans (Bounded CUDA Port Verification & Profiling).

What this runs on a cloud GPU (default T4; override with BOA_MODAL_GPU="A10G" / "L4" / "A100"):
  1. Compiles BOTH:
     - CPU golden reference (g++ -O3 -march=native -std=c++17 int_hydra_codec.cpp -> int_hydra_cli)
     - CUDA GPU port       (nvcc -O3 -std=c++17 -arch=sm_XX int_hydra_gpu.cu    -> int_hydra_gpu)
  2. Trains one GatedHydraBOA (default D=64, L=2, ffn_mult=2 IHM3) on a clean 80/10/10 split of
     CMS_DATA_float32.bin and exports BOTH `W8A16_mixed` and `W8A8_bulk` models for IHB2 CRC32 frames.
  3. Cross-hardware bit-exactness checks (explicit RuntimeErrors, never stripped by -O):
     - Partial-final-block unequal-length + 3B tail check across WMMA, --no-wmma, and --decode-group 1 & 4
     - On BOTH `W8A16_mixed` and `W8A8_bulk` (held-out 10% ~5 MB):
       * CPU-encoded .ihb == GPU (WMMA) .ihb == GPU (--no-wmma) .ihb BIT-FOR-BIT
       * CPU-encode -> GPU-decode == original bytes
       * GPU-encode -> CPU-decode == original bytes
  4. Bounded-VRAM (`--max-batch-blocks 512`) stage-by-stage GPU timing & wall-clock CLI benchmark
     on BOTH the held-out 10% (~5 MB) AND full 50 MB CMS dataset.

Usage:
  uv run modal run int_ssm_rans/modal_gpu_bench.py
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import modal

app = modal.App("boa-int-ssm-rans-gpu")

REPO_ROOT = Path(__file__).resolve().parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:12.1.1-devel-ubuntu22.04", add_python="3.11")
    .apt_install("g++", "build-essential")
    .pip_install("torch==2.4.1", "numpy", "mambapy", "packaging")
    .add_local_dir(
        str(REPO_ROOT),
        remote_path="/app",
        ignore=[".git", ".venv", "__pycache__", "*.boa", "*_decompressed.bin"],
    )
)


@app.function(image=image, gpu=os.getenv("BOA_MODAL_GPU", "T4"), timeout=3600)
def run_gpu_parity_and_bench(
    epochs: int = 10,
    d_model: int = 64,
    num_layers: int = 2,
    ffn_mult: int = 2,
    block_bytes: int = 3840,
    max_batch_blocks: int = 512,
    gate_thresh: float = 8.0,
):
    os.chdir("/app")
    pkg = Path("/app/int_ssm_rans")
    sys.path.insert(0, "/app")
    sys.path.insert(0, str(pkg))

    import numpy as np
    import torch
    from gated_hydra import to_msb_bytes, train_gated_hydra
    from int_hydra_core import calibrate_act_rshifts, export_int_model, quantize_hydra_from_torch

    work = Path("/tmp/int_ssm_rans_gpu")
    work.mkdir(parents=True, exist_ok=True)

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

    # 2. Train GatedHydraBOA once on 80/10/10 split and export BOTH W8A16_mixed and W8A8_bulk
    data_path = Path("/app/experiments/cms_experiment/CMS_DATA_float32.bin")
    raw = np.fromfile(data_path, dtype=np.uint8)
    n_blk = len(raw) // block_bytes
    n_tr = int(n_blk * 0.8)
    n_va = int(n_blk * 0.1)
    tr_msb = to_msb_bytes(raw[: n_tr * block_bytes])
    va_msb = to_msb_bytes(raw[n_tr * block_bytes : (n_tr + n_va) * block_bytes])

    model = train_gated_hydra(
        tr_msb, va_msb, d_model=d_model, num_layers=num_layers, ffn_mult=ffn_mult,
        block_bytes=block_bytes, epochs=epochs, batch_size=32, seed=42, device="cuda",
    )
    x_cal = torch.from_numpy(va_msb[: min(len(va_msb), 8 * block_bytes)].reshape(-1, block_bytes).astype(np.int64)).to("cuda")
    shifts = calibrate_act_rshifts(model.eval(), x_cal)
    model_cpu = model.to("cpu").eval()
    del model, x_cal
    torch.cuda.empty_cache()

    def parse_json_line(text: str, prefix: str = "{") -> dict:
        for line in reversed(text.strip().splitlines()):
            s = line.strip()
            if s.startswith(prefix) and s.endswith("}"):
                return json.loads(s)
        raise RuntimeError(f"Expected JSON line starting with {prefix!r}, got:\n{text}")

    ihm_paths = {}
    for mode in ["W8A16_mixed", "W8A8_bulk"]:
        im = quantize_hydra_from_torch(
            model_cpu, mode=mode, msb_first=True,
            ent_gate_thresh_bits=gate_thresh, calib_act_rshift=shifts,
        )
        p = work / f"cms_gated_{mode}.ihm"
        export_int_model(im, p)
        ihm_paths[mode] = p
        print(f"[EXPORT] {mode} -> {p} ({p.stat().st_size:,} B)")

    # 3. Partial-final-block unequal-length edge check (4*384 + 128 + 3B tail) across WMMA, --no-wmma & decode groups
    partial_in = work / "partial_edge.bin"
    partial_bytes = raw[: 4 * 384 + 128 + 3].tobytes()
    partial_in.write_bytes(partial_bytes)
    p_cpu, p_wmma, p_dp4a = work / "p_cpu.ihb", work / "p_wmma.ihb", work / "p_dp4a.ihb"
    subprocess.run([str(cpu_bin), "encode-prefill", str(ihm_paths["W8A8_bulk"]), str(partial_in), str(p_cpu), "--block-bytes", "384", "--threads", "2"], check=True, capture_output=True)
    subprocess.run([str(gpu_bin), "encode", str(ihm_paths["W8A8_bulk"]), str(partial_in), str(p_wmma), "--block-bytes", "384", "--max-batch-blocks", "3"], check=True, capture_output=True)
    subprocess.run([str(gpu_bin), "encode", str(ihm_paths["W8A8_bulk"]), str(partial_in), str(p_dp4a), "--block-bytes", "384", "--max-batch-blocks", "3", "--no-wmma"], check=True, capture_output=True)
    if not (p_cpu.read_bytes() == p_wmma.read_bytes() == p_dp4a.read_bytes()):
        raise RuntimeError("Partial-block bit-exactness failure across CPU / GPU(WMMA) / GPU(dp4a)!")
    for dg in ([1, 4] if d_model <= 64 else ([1, 2] if d_model <= 128 else [1])):
        p_dec = work / f"p_dec_g{dg}.bin"
        subprocess.run([str(gpu_bin), "decode", str(ihm_paths["W8A8_bulk"]), str(p_wmma), str(p_dec), "--max-batch-blocks", "3", "--decode-group", str(dg)], check=True, capture_output=True)
        if p_dec.read_bytes() != partial_bytes:
            raise RuntimeError(f"Partial-block GPU decode mismatch under --decode-group {dg}!")
    print("[PASS] Partial-final-block unequal-length parity across CPU / WMMA / dp4a / decode groups!")

    # 4. Held-out 10% slice (~5 MB)
    test_start = (n_tr + n_va) * block_bytes
    test_bytes = raw[test_start : n_blk * block_bytes].tobytes()
    test_in = work / "cms_heldout_10pct.bin"
    test_in.write_bytes(test_bytes)
    print(f"[DATA] Held-out 10% slice: {len(test_bytes):,} bytes ({len(test_bytes)//block_bytes} blocks)")

    mode_results = {}
    for mode, ihm_path in ihm_paths.items():
        cpu_ihb = work / f"cpu_{mode}.ihb"
        gpu_ihb = work / f"gpu_{mode}.ihb"
        gpu_now_ihb = work / f"gpu_now_{mode}.ihb"
        gpu_dec_from_cpu = work / f"gpu_dec_from_cpu_{mode}.bin"
        cpu_dec_from_gpu = work / f"cpu_dec_from_gpu_{mode}.bin"

        r_cpu_enc = subprocess.run(
            [str(cpu_bin), "encode-prefill", str(ihm_path), str(test_in), str(cpu_ihb),
             "--block-bytes", str(block_bytes), "--threads", "8"],
            capture_output=True, text=True, check=True,
        )
        r_gpu_enc = subprocess.run(
            [str(gpu_bin), "encode", str(ihm_path), str(test_in), str(gpu_ihb),
             "--block-bytes", str(block_bytes), "--max-batch-blocks", str(max_batch_blocks), "--profile"],
            capture_output=True, text=True, check=True,
        )
        subprocess.run(
            [str(gpu_bin), "encode", str(ihm_path), str(test_in), str(gpu_now_ihb),
             "--block-bytes", str(block_bytes), "--max-batch-blocks", str(max_batch_blocks), "--no-wmma"],
            capture_output=True, text=True, check=True,
        )
        if not (cpu_ihb.read_bytes() == gpu_ihb.read_bytes() == gpu_now_ihb.read_bytes()):
            raise RuntimeError(f"BIT-EXACTNESS FAILURE ({mode}): CPU .ihb != GPU(WMMA) != GPU(dp4a)!")

        r_gpu_dec = subprocess.run(
            [str(gpu_bin), "decode", str(ihm_path), str(cpu_ihb), str(gpu_dec_from_cpu), "--profile"],
            capture_output=True, text=True, check=True,
        )
        if gpu_dec_from_cpu.read_bytes() != test_bytes:
            raise RuntimeError(f"CPU->GPU roundtrip mismatch ({mode})!")

        subprocess.run(
            [str(cpu_bin), "decode", str(ihm_path), str(gpu_ihb), str(cpu_dec_from_gpu), "--threads", "8"],
            capture_output=True, text=True, check=True,
        )
        if cpu_dec_from_gpu.read_bytes() != test_bytes:
            raise RuntimeError(f"GPU->CPU roundtrip mismatch ({mode})!")
        print(f"[PASS] {mode}: CPU .ihb == GPU .ihb bit-for-bit, CPU->GPU & GPU->CPU exact!")

        # 3 fresh-CLI repetitions reporting BOTH CUDA stage timings and full process wall_ms
        enc_runs, dec_runs = [], []
        for _ in range(3):
            re = subprocess.run(
                [str(gpu_bin), "encode", str(ihm_path), str(test_in), str(gpu_ihb),
                 "--block-bytes", str(block_bytes), "--max-batch-blocks", str(max_batch_blocks), "--profile"],
                capture_output=True, text=True, check=True,
            )
            rd = subprocess.run(
                [str(gpu_bin), "decode", str(ihm_path), str(gpu_ihb), str(gpu_dec_from_cpu), "--profile"],
                capture_output=True, text=True, check=True,
            )
            enc_runs.append({"metrics": parse_json_line(re.stdout), "profile": parse_json_line(re.stderr, '{"profile":')})
            dec_runs.append({"metrics": parse_json_line(rd.stdout), "profile": parse_json_line(rd.stderr, '{"profile":')})

        mode_results[mode] = {
            "cpu_gpu_ihb_bit_identical": True,
            "cpu_to_gpu_exact": True,
            "gpu_to_cpu_exact": True,
            "cpu_encode_metrics": parse_json_line(r_cpu_enc.stdout),
            "gpu_encode_runs_5MB": enc_runs,
            "gpu_decode_runs_5MB": dec_runs,
        }

    # 4. Full 50 MB CMS wave-batched GPU encode + decode roundtrip (verifying bounded VRAM on T4!)
    full_ihb = work / "gpu_full50mb_W8A8_bulk.ihb"
    full_dec = work / "gpu_full50mb_W8A8_bulk.dec"
    re_full = subprocess.run(
        [str(gpu_bin), "encode", str(ihm_paths["W8A8_bulk"]), str(data_path), str(full_ihb),
         "--block-bytes", str(block_bytes), "--max-batch-blocks", str(max_batch_blocks), "--profile"],
        capture_output=True, text=True, check=True,
    )
    rd_full = subprocess.run(
        [str(gpu_bin), "decode", str(ihm_paths["W8A8_bulk"]), str(full_ihb), str(full_dec), "--profile"],
        capture_output=True, text=True, check=True,
    )
    if full_dec.read_bytes() != data_path.read_bytes():
        raise RuntimeError("Full 50 MB GPU roundtrip mismatch!")
    print("[PASS] Full 50 MB CMS wave-batched GPU encode + decode 100% byte-exact!")

    summary = {
        "gpu": cc_out,
        "block_bytes": block_bytes,
        "max_batch_blocks": max_batch_blocks,
        "heldout_10pct_modes": mode_results,
        "full_50MB_W8A8_bulk_diagnostic": {
            "note": "Full 50 MB throughput/VRAM test (includes 80% training split; use heldout_10pct_modes for generalization ratio)",
            "encode": {"metrics": parse_json_line(re_full.stdout), "profile": parse_json_line(re_full.stderr, '{"profile":')},
            "decode": {"metrics": parse_json_line(rd_full.stdout), "profile": parse_json_line(rd_full.stderr, '{"profile":')},
            "roundtrip_exact": True,
        },
    }
    print(json.dumps(summary, indent=2))
    return summary


@app.local_entrypoint()
def main():
    res = run_gpu_parity_and_bench.remote()
    out = REPO_ROOT / "int_ssm_rans" / "modal_gpu_results.json"
    out.write_text(json.dumps(res, indent=2))
    print(f"Saved Modal GPU results -> {out}")
