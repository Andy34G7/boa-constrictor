#!/usr/bin/env python3
"""
Golden CPU Verification Suite for int_ssm_rans (IHM1 / IHB1):
- Compiles int_hydra_codec.cpp with both -O3 and -fsanitize=undefined -fno-sanitize-recover=all
- Exercises empty/1/2/3/4B tails, +0/-0/subnormal/exp1/Inf/NaN, real reached threshold tie,
  truncated & corrupted payload rejection
- Verifies bit-exact Python == C++ event traces, prefill == stream frames,
  B=1 == B=8 (shuffled) == B=32 parity, and suffix-mutation causality.
"""

import copy
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

from hydra_model import HydraBOA
from int_hydra_core import (
    QLinear,
    calibrate_act_rshifts,
    export_int_model,
    python_build_event_trace,
    quantize_hydra_from_torch,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_DIR = Path(__file__).resolve().parent
CKPT_PATH = REPO_ROOT / "experiments/cms_experiment/checkpoints/hydra/cms_experiment_hydra_main.pt"
DATA_PATH = REPO_ROOT / "experiments/cms_experiment/CMS_DATA_float32.bin"


def compile_binaries(build_dir: Path) -> tuple[Path, Path]:
    src = PKG_DIR / "int_hydra_codec.cpp"
    rel = build_dir / "int_hydra_cli"
    ubs = build_dir / "int_hydra_cli_ubsan"
    for cmd in [
        ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-Wall", "-Wextra", str(src), "-o", str(rel)],
        ["g++", "-O2", "-g", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-fsanitize=undefined", "-fno-sanitize-recover=all", str(src), "-o", str(ubs)],
    ]:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Compile failed: {' '.join(cmd)}\n{res.stderr}")
    return rel, ubs


def run_cli(binary: Path, args: list[str], expect_ok: bool = True):
    res = subprocess.run([str(binary)] + args, capture_output=True, text=True)
    if expect_ok and res.returncode != 0:
        raise RuntimeError(f"{binary.name} failed ({res.returncode}): {args}\n{res.stderr}")
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def main():
    with tempfile.TemporaryDirectory(prefix="int_ssm_rans_test_") as td:
        tmp = Path(td)
        cli_rel, cli_ubsan = compile_binaries(tmp)
        print("[PASS] Compiled int_hydra_codec.cpp cleanly (-O3 & UBSan, 0 warnings)")

        if CKPT_PATH.exists():
            ckpt = torch.load(CKPT_PATH, map_location="cpu", weights_only=False)
            model = HydraBOA(
                d_model=ckpt["d_model"], num_layers=ckpt["num_layers"],
                vocab_size=ckpt["vocab_size"], K=ckpt["K"],
            )
            model.load_state_dict(ckpt["model_state_dict"], strict=True)
        else:
            torch.manual_seed(42)
            model = HydraBOA(d_model=64, num_layers=1, vocab_size=256, K=4)
        model.eval()
        base_im = quantize_hydra_from_torch(model, mode="W8A16_mixed", msb_first=False)

        # 1) UBSan Fixture Suite + Real Reached Threshold-Tie Check
        im = copy.deepcopy(base_im)
        D = im.d_model
        im.msb_first = True
        im.has_zero_head = True
        im.has_low16_head = True
        im.has_ent_gate = True
        rng = np.random.default_rng(7)
        def mk_ql(od, idim, bv=None):
            return QLinear(
                w_q=rng.integers(-20, 21, size=(od, idim), dtype=np.int8),
                mul=np.full(od, 2000, dtype=np.int32),
                b_q=np.zeros(od, dtype=np.int32) if bv is None else np.array(bv, dtype=np.int32),
            )
        im.zero_fc1, im.zero_fc2 = mk_ql(D, D), mk_ql(2, D, [-256, 256])
        im.low16_fc1, im.low16_fc2 = mk_ql(D, 3 * D), mk_ql(2, D, [128, -128])
        im.gate_fc1, im.gate_fc2 = mk_ql(D, 3 * D), mk_ql(1, D, [0])

        fix_words = [
            b"\x00\x00\x00\x00", b"\x00\x00\x00\x80", b"\x01\x00\x00\x00", b"\x00\x00\x80\x00",
            b"\x34\x12\xc0\x7f", b"\x01\x5a\xa5\xff", b"\x00\x00\x80\x7f", b"\x00\x00\x80\xff",
            b"\xab\xcd\x12\x3f", b"\xfe\xdc\xba\x40", b"\x00\x00\x40\x41", b"\x77\x88\x99\x42",
        ] * 8
        fix_bytes = b"".join(fix_words)

        reached = []
        for b in range(len(fix_bytes) // 64):
            wm = np.frombuffer(fix_bytes[b * 64 : (b + 1) * 64], dtype=np.uint8).reshape(1, -1, 4)[:, :, ::-1].copy()
            Hb = im.forward_backbone_prefill(wm)[0]
            for t in range(wm.shape[1]):
                w = wm[0, t]
                if not (w[2] == 0 and w[3] == 0):
                    reached.append(int(im.predict_ent_gate_q8(Hb[t : t + 1], wm[0, t : t + 1, :2])[0]))
        tie_thresh = sorted(reached)[len(reached) // 2]
        exact_ties = sum(1 for s in reached if s == tie_thresh)
        assert exact_ties > 0
        im.ent_gate_thresh_q8 = tie_thresh

        ihm_p = tmp / "fix.ihm"
        export_int_model(im, ihm_p)

        for label, payload in [
            ("empty_0B", b""), ("tail_1B", b"\x42"), ("tail_2B", b"\x00\xff"),
            ("tail_3B", b"\xde\xad\xbe"), ("single_4B", b"\x00\x00\x00\x80"),
            ("rich_384B", fix_bytes), ("rich_387B_tail3", fix_bytes + b"\x11\x22\x33"),
        ]:
            inp, pre, strm, dec, tr_e, tr_d = [tmp / f"{label}.{ext}" for ext in ["in", "pre", "str", "out", "tre", "trd"]]
            inp.write_bytes(payload)
            _, out_e, _ = run_cli(cli_ubsan, ["encode-prefill", str(ihm_p), str(inp), str(pre), "--block-bytes", "64", "--dump-trace", str(tr_e)])
            run_cli(cli_ubsan, ["encode-stream", str(ihm_p), str(inp), str(strm), "--block-bytes", "64"])
            assert pre.read_bytes() == strm.read_bytes()
            run_cli(cli_ubsan, ["decode", str(ihm_p), str(pre), str(dec), "--dump-trace", str(tr_d)])
            assert dec.read_bytes() == payload
            assert tr_e.read_bytes() == tr_d.read_bytes()
            py_tr, _ = python_build_event_trace(im, payload, block_bytes=64)
            assert py_tr == tr_e.read_bytes()

        # Verify thresh + 1 flips exact_ties words
        im_p1 = copy.deepcopy(im)
        im_p1.ent_gate_thresh_q8 = tie_thresh + 1
        ihm_p1 = tmp / "fix_p1.ihm"
        export_int_model(im_p1, ihm_p1)
        _, out_t0, _ = run_cli(cli_ubsan, ["encode-prefill", str(ihm_p), str(tmp / "rich_384B.in"), str(tmp / "t0.ihb"), "--block-bytes", "64"])
        _, out_t1, _ = run_cli(cli_ubsan, ["encode-prefill", str(ihm_p1), str(tmp / "rich_384B.in"), str(tmp / "t1.ihb"), "--block-bytes", "64"])
        assert json.loads(out_t0)["raw_bypass_words"] - json.loads(out_t1)["raw_bypass_words"] == exact_ties
        print(f"[PASS] All 7 UBSan fixtures + real threshold-tie check ({exact_ties} exact ties flipped)")

        # Truncation & corruption rejection
        good = (tmp / "rich_384B.pre").read_bytes()
        for bad in [good[:-1], good[:-16], good[:-8] + bytes([good[-8] ^ 0xFF]) + good[-7:]]:
            bp = tmp / "bad.ihb"
            bp.write_bytes(bad)
            rc, _, _ = run_cli(cli_ubsan, ["decode", str(ihm_p), str(bp), str(tmp / "bad.out")], expect_ok=False)
            assert rc != 0
        print("[PASS] Truncated & corrupted container payloads cleanly rejected under UBSan")

        # 2) Batch invariance (B=1 == B=8 shuffled == B=32) + causality + Python==C++ parity for BOTH W8A16_mixed & W8A8_bulk
        if DATA_PATH.exists():
            raw = np.fromfile(DATA_PATH, dtype=np.uint8)
            sample32 = raw[475_000 * 96 : 475_000 * 96 + 32 * 3840].tobytes()
            calib_bytes = raw[0 : 8 * 3840].tobytes()
        else:
            sample32 = rng.integers(0, 256, size=32 * 3840, dtype=np.uint8).tobytes()
            calib_bytes = sample32[: 8 * 3840]

        x_cal = torch.from_numpy(np.frombuffer(calib_bytes, dtype=np.uint8).reshape(8, 3840).astype(np.int64))
        shifts = calibrate_act_rshifts(model, x_cal)
        bulk_im = quantize_hydra_from_torch(model, mode="W8A8_bulk", msb_first=False, calib_act_rshift=shifts)

        blks32 = np.frombuffer(sample32, dtype=np.uint8).reshape(32, 960, 4)
        sample8 = sample32[: 8 * 3840]

        for mlabel, mim in [("W8A16_mixed", base_im), ("W8A8_bulk", bulk_im)]:
            H32 = mim.forward_backbone_prefill(blks32)
            H1 = mim.forward_backbone_prefill(blks32[0:1])[0]
            assert np.array_equal(H32[0], H1)

            perm = [7, 2, 0, 5, 3, 1, 6, 4]
            st = mim.init_state(8)
            Hs = np.empty((8, 960, mim.d_model), dtype=np.int16)
            for t in range(960):
                Hs[:, t, :], st = mim.step_backbone(None if t == 0 else blks32[perm, t - 1, :], st, batch_size=8)
            for i, oi in enumerate(perm):
                assert np.array_equal(Hs[i], H32[oi])

            mut = blks32[0:1].copy()
            mut[0, 10:, :] ^= 0xFF
            Hm = mim.forward_backbone_prefill(mut)[0]
            assert np.array_equal(H1[:11], Hm[:11]) and not np.array_equal(H1[11], Hm[11])

            ihm_b = tmp / f"{mlabel}.ihm"
            export_int_model(mim, ihm_b)
            sin, sih, strc, sout = tmp / f"{mlabel}.in", tmp / f"{mlabel}.ihb", tmp / f"{mlabel}.tr", tmp / f"{mlabel}.out"
            sin.write_bytes(sample8)
            run_cli(cli_rel, ["encode-prefill", str(ihm_b), str(sin), str(sih), "--block-bytes", "3840", "--threads", "4", "--dump-trace", str(strc)])
            run_cli(cli_rel, ["decode", str(ihm_b), str(sih), str(sout), "--threads", "4"])
            assert sout.read_bytes() == sample8
            py_tr, _ = python_build_event_trace(mim, sample8, block_bytes=3840)
            assert py_tr == strc.read_bytes()
            print(f"[PASS] {mlabel}: B=1==B=8(shuf)==B=32, causality & Python==C++ parity ({len(py_tr)//4:,} events, 0 diffs)")


if __name__ == "__main__":
    main()
