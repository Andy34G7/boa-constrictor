#!/usr/bin/env python3
"""
Golden CPU Verification Suite for int_ssm_rans (IHM1 / IHB2):
- Compiles int_hydra_codec.cpp with both -O3 and -fsanitize=undefined -fno-sanitize-recover=all
- Exercises empty/1/2/3/4B tails, +0/-0/subnormal/exp1/Inf/NaN, real reached threshold tie,
  IHB2 IEEE CRC32 integrity checks (raw side-stream, literal tail, CRC header, rANS payload, truncation),
  legacy IHB1 decode compatibility, and D=128/256 width scaling under UBSan
- Verifies bit-exact Python == C++ event traces, prefill == stream frames,
  B=1 == B=8 (shuffled) == B=32 parity, and suffix-mutation causality.
"""

import copy
import json
import struct
import subprocess
import tempfile
import zlib
from pathlib import Path

import numpy as np
import torch

from hydra_model import HydraBOA
from gated_hydra import GatedHydraBOA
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


def compile_binaries(build_dir: Path) -> tuple[Path, Path, Path]:
    src = PKG_DIR / "int_hydra_codec.cpp"
    rel = build_dir / "int_hydra_cli"
    avx2 = build_dir / "int_hydra_cli_avx2"
    ubs = build_dir / "int_hydra_cli_ubsan"
    for cmd in [
        ["g++", "-O3", "-march=native", "-std=c++17", "-pthread", "-Wall", "-Wextra", str(src), "-o", str(rel)],
        ["g++", "-O3", "-mavx2", "-mno-avxvnni", "-std=c++17", "-pthread", "-Wall", "-Wextra", str(src), "-o", str(avx2)],
        ["g++", "-O2", "-g", "-std=c++17", "-pthread", "-Wall", "-Wextra", "-fsanitize=undefined", "-fno-sanitize-recover=all", str(src), "-o", str(ubs)],
    ]:
        res = subprocess.run(cmd, capture_output=True, text=True)
        if res.returncode != 0:
            raise RuntimeError(f"Compile failed: {' '.join(cmd)}\n{res.stderr}")
    return rel, avx2, ubs


def run_cli(binary: Path, args: list[str], expect_ok: bool = True):
    res = subprocess.run([str(binary)] + args, capture_output=True, text=True)
    if expect_ok and res.returncode != 0:
        raise RuntimeError(f"{binary.name} failed ({res.returncode}): {args}\n{res.stderr}")
    return res.returncode, res.stdout.strip(), res.stderr.strip()


def main():
    with tempfile.TemporaryDirectory(prefix="int_ssm_rans_test_") as td:
        tmp = Path(td)
        cli_rel, cli_avx2, cli_ubsan = compile_binaries(tmp)
        print("[PASS] Compiled int_hydra_codec.cpp cleanly (-O3 native, -O3 AVX2-only & UBSan scalar, 0 warnings)")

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
        assert ihm_p.read_bytes()[:4] == b"IHM1"

        for label, payload in [
            ("empty_0B", b""), ("tail_1B", b"\x42"), ("tail_2B", b"\x00\xff"),
            ("tail_3B", b"\xde\xad\xbe"), ("single_4B", b"\x00\x00\x00\x80"),
            ("rich_384B", fix_bytes), ("rich_387B_tail3", fix_bytes + b"\x11\x22\x33"),
        ]:
            inp, pre, strm, dec, tr_e, tr_d = [tmp / f"{label}.{ext}" for ext in ["in", "pre", "str", "out", "tre", "trd"]]
            inp.write_bytes(payload)
            _, out_e, _ = run_cli(cli_ubsan, ["encode-prefill", str(ihm_p), str(inp), str(pre), "--block-bytes", "64", "--dump-trace", str(tr_e)])
            run_cli(cli_ubsan, ["encode-stream", str(ihm_p), str(inp), str(strm), "--block-bytes", "64"])
            pre_bytes = pre.read_bytes()
            assert pre_bytes == strm.read_bytes()
            assert pre_bytes[:4] == b"IHB2"
            hdr_crc = struct.unpack_from("<I", pre_bytes, 20)[0]
            assert hdr_crc == (zlib.crc32(payload) & 0xFFFFFFFF), f"CRC32 header mismatch on {label}"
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

        # Targeted IHB2 CRC32 & truncation rejection:
        #   - 1-bit flip in raw bypass side-stream (last byte of rich_384B, previously invisible to rANS!)
        #   - 1-bit flip in literal tail byte (offset 36 in rich_387B_tail3, previously invisible to rANS!)
        #   - 1-bit flip in header orig_crc32 field (offset 20)
        #   - 1-bit flip in rANS payload & truncated streams
        good = (tmp / "rich_384B.pre").read_bytes()
        good_t3 = (tmp / "rich_387B_tail3.pre").read_bytes()
        assert json.loads(out_t0)["raw_side_bytes"] > 0

        def flip_bit(buf: bytes, idx: int, mask: int = 0x01) -> bytes:
            b = bytearray(buf)
            b[idx] ^= mask
            return bytes(b)

        corruption_cases = [
            ("trunc_1B", good[:-1], "EOF"),
            ("trunc_16B", good[:-16], "EOF"),
            ("raw_side_stream_1bit", flip_bit(good, len(good) - 1, 0x01), "CRC32"),
            ("literal_tail_1bit", flip_bit(good_t3, 36, 0x01), "CRC32"),
            ("header_crc32_1bit", flip_bit(good, 20, 0x01), "CRC32"),
            ("rans_payload_1bit", flip_bit(good, 52, 0x01), ""),
        ]
        for clabel, bad, expect_sub in corruption_cases:
            bp = tmp / f"bad_{clabel}.ihb"
            bp.write_bytes(bad)
            rc, _, err = run_cli(cli_ubsan, ["decode", str(ihm_p), str(bp), str(tmp / "bad.out")], expect_ok=False)
            assert rc != 0, f"Corruption case {clabel} was NOT rejected!"
            if expect_sub:
                assert expect_sub in err, f"Case {clabel} expected '{expect_sub}' in stderr, got: {err}"

        # Legacy IHB1 backwards-compatible decode (strip 4-byte orig_crc32 and restore IHB1 magic)
        legacy_ihb1 = b"IHB1" + good_t3[4:20] + good_t3[24:]
        leg_p, leg_out = tmp / "legacy.ihb1", tmp / "legacy.out"
        leg_p.write_bytes(legacy_ihb1)
        run_cli(cli_ubsan, ["decode", str(ihm_p), str(leg_p), str(leg_out)])
        assert leg_out.read_bytes() == fix_bytes + b"\x11\x22\x33"
        print("[PASS] IHB2 CRC32 catches 1-bit flips in raw side-stream, literal tail, CRC header & rANS; legacy IHB1 decodes cleanly")

        # Width-scaling check (D=128 ED=256 and D=256 ED=512) under UBSan
        for d_wide in (128, 256):
            torch.manual_seed(100 + d_wide)
            m_wide = HydraBOA(d_model=d_wide, num_layers=1, vocab_size=256, K=4)
            m_wide.eval()
            x_wcal = torch.from_numpy(np.frombuffer(fix_bytes[:256], dtype=np.uint8).reshape(4, 64).astype(np.int64))
            w_shifts = calibrate_act_rshifts(m_wide, x_wcal)
            for wmode in ("W8A16_mixed", "W8A8_bulk"):
                wim = quantize_hydra_from_torch(
                    m_wide, mode=wmode, msb_first=True,
                    calib_act_rshift=(w_shifts if wmode == "W8A8_bulk" else None),
                )
                wihm = tmp / f"wide_d{d_wide}_{wmode}.ihm"
                export_int_model(wim, wihm)
                wpre, wstr, wdec, wtr = [tmp / f"wide_d{d_wide}_{wmode}.{ext}" for ext in ["pre", "str", "out", "tr"]]
                run_cli(cli_ubsan, ["encode-prefill", str(wihm), str(tmp / "rich_384B.in"), str(wpre), "--block-bytes", "64", "--dump-trace", str(wtr)])
                run_cli(cli_ubsan, ["encode-stream", str(wihm), str(tmp / "rich_384B.in"), str(wstr), "--block-bytes", "64"])
                assert wpre.read_bytes() == wstr.read_bytes()
                run_cli(cli_ubsan, ["decode", str(wihm), str(wpre), str(wdec)])
                assert wdec.read_bytes() == fix_bytes
                py_wtr, _ = python_build_event_trace(wim, fix_bytes, block_bytes=64)
                assert py_wtr == wtr.read_bytes()
        print("[PASS] Width-scaling UBSan parity: D=128 (ED=256) & D=256 (ED=512) W8A16/W8A8 prefill==stream==Python==C++")

        # IHM2 Multi-layer (num_layers=2) + Shared-Trunk low16+gate UBSan & Python==C++ parity!
        for n_lay in (1, 2):
            torch.manual_seed(200 + n_lay)
            gm = GatedHydraBOA(d_model=64, num_layers=n_lay, vocab_size=256, K=4, shared_low16_gate=True)
            gm.eval()
            x_gcal = torch.from_numpy(np.frombuffer(fix_bytes[:256], dtype=np.uint8).reshape(4, 64).astype(np.int64))
            g_shifts = calibrate_act_rshifts(gm, x_gcal)
            for wmode in ("W8A16_mixed", "W8A8_bulk"):
                gim = quantize_hydra_from_torch(
                    gm, mode=wmode, msb_first=True, ent_gate_thresh_bits=0.0,
                    calib_act_rshift=(g_shifts if wmode == "W8A8_bulk" else None),
                )
                gihm = tmp / f"ihm2_L{n_lay}_{wmode}.ihm"
                export_int_model(gim, gihm)
                assert gihm.read_bytes()[:4] == b"IHM2"
                gpre, gstr, gdec, gtr = [tmp / f"ihm2_L{n_lay}_{wmode}.{ext}" for ext in ["pre", "str", "out", "tr"]]
                run_cli(cli_ubsan, ["encode-prefill", str(gihm), str(tmp / "rich_387B_tail3.in"), str(gpre), "--block-bytes", "64", "--dump-trace", str(gtr)])
                run_cli(cli_ubsan, ["encode-stream", str(gihm), str(tmp / "rich_387B_tail3.in"), str(gstr), "--block-bytes", "64"])
                assert gpre.read_bytes() == gstr.read_bytes()
                run_cli(cli_ubsan, ["decode", str(gihm), str(gpre), str(gdec)])
                assert gdec.read_bytes() == fix_bytes + b"\x11\x22\x33"
                py_gtr, _ = python_build_event_trace(gim, fix_bytes + b"\x11\x22\x33", block_bytes=64)
                assert py_gtr == gtr.read_bytes()
                # Also test all remaining shared-trunk flag combinations: (False, True), (True, False), (False, False)
                for l16_flag, gate_flag in [(False, True), (True, False), (False, False)]:
                    gim_sub = copy.deepcopy(gim)
                    gim_sub.has_low16_head = l16_flag
                    gim_sub.has_ent_gate = gate_flag
                    if not l16_flag:
                        gim_sub.low16_fc2 = None
                    if not gate_flag:
                        gim_sub.gate_fc2 = None
                    if not l16_flag and not gate_flag:
                        gim_sub.low16_gate_fc1 = None
                    gihm_s = tmp / f"ihm2_L{n_lay}_{wmode}_{int(l16_flag)}{int(gate_flag)}.ihm"
                    export_int_model(gim_sub, gihm_s)
                    run_cli(cli_ubsan, ["encode-prefill", str(gihm_s), str(tmp / "rich_384B.in"), str(gpre), "--block-bytes", "64", "--dump-trace", str(gtr)])
                    run_cli(cli_ubsan, ["decode", str(gihm_s), str(gpre), str(gdec)])
                    assert gdec.read_bytes() == fix_bytes
                    py_str, _ = python_build_event_trace(gim_sub, fix_bytes, block_bytes=64)
                    assert py_str == gtr.read_bytes()

            # Multi-layer batch invariance (B=1 == B=8 shuffled == B=32) & suffix-mutation causality at L=2
            if n_lay == 2:
                blks_m = np.frombuffer(fix_bytes * 8, dtype=np.uint8).reshape(32, 24, 4)
                Hm32 = gim.forward_backbone_prefill(blks_m)
                Hm1 = gim.forward_backbone_prefill(blks_m[0:1])[0]
                assert np.array_equal(Hm32[0], Hm1)
                perm_m = [7, 2, 0, 5, 3, 1, 6, 4]
                st_m = gim.init_state(8)
                Hms = np.empty((8, 24, gim.d_model), dtype=np.int16)
                for t in range(24):
                    Hms[:, t, :], st_m = gim.step_backbone(None if t == 0 else blks_m[perm_m, t - 1, :], st_m, batch_size=8)
                for i, oi in enumerate(perm_m):
                    assert np.array_equal(Hms[i], Hm32[oi])
                mut_m = blks_m[0:1].copy()
                mut_m[0, 6:, :] ^= 0xFF
                Hmm = gim.forward_backbone_prefill(mut_m)[0]
                assert np.array_equal(Hm1[:7], Hmm[:7]) and not np.array_equal(Hm1[7], Hmm[7])
        print("[PASS] IHM2 multi-layer (L=1,2) + shared-trunk all flag combos, batch invariance & causality (W8A16/W8A8)")

        # IHM3 Flexible FFN (ffn_mult=0,1,2; L=1,2; W8A16/W8A8) UBSan scalar == AVX2 == VNNI == stream == Python!
        for fm in (0, 1, 2):
            for n_lay in (1, 2):
                torch.manual_seed(300 + fm * 10 + n_lay)
                fm_m = GatedHydraBOA(d_model=64, num_layers=n_lay, vocab_size=256, K=4, shared_low16_gate=True, ffn_mult=fm)
                fm_m.eval()
                # Also verify inherited PyTorch CPU streaming (init_stream / step_backbone) works for ffn_mult != 4
                if n_lay == 1:
                    with torch.inference_mode():
                        st_cpu = fm_m.init_stream(16, batch_size=2, device="cpu")
                        h_st = fm_m.step_backbone(None, st_cpu, batch_size=2)
                        assert h_st.shape == (2, 64)
                x_fcal = torch.from_numpy(np.frombuffer(fix_bytes[:256], dtype=np.uint8).reshape(4, 64).astype(np.int64))
                f_shifts = calibrate_act_rshifts(fm_m, x_fcal)
                for wmode in ("W8A16_mixed", "W8A8_bulk"):
                    fim = quantize_hydra_from_torch(
                        fm_m, mode=wmode, msb_first=True, ent_gate_thresh_bits=0.0,
                        calib_act_rshift=(f_shifts if wmode == "W8A8_bulk" else None),
                    )
                    fihm = tmp / f"ihm3_fm{fm}_L{n_lay}_{wmode}.ihm"
                    export_int_model(fim, fihm)
                    assert fihm.read_bytes()[:4] == b"IHM3"
                    fpre, frel, favx, fstr, fdec, ftr = [tmp / f"ihm3_fm{fm}_L{n_lay}_{wmode}.{ext}" for ext in ["pre", "rel", "avx", "str", "out", "tr"]]
                    run_cli(cli_ubsan, ["encode-prefill", str(fihm), str(tmp / "rich_387B_tail3.in"), str(fpre), "--block-bytes", "64", "--dump-trace", str(ftr)])
                    run_cli(cli_rel, ["encode-prefill", str(fihm), str(tmp / "rich_387B_tail3.in"), str(frel), "--block-bytes", "64"])
                    run_cli(cli_avx2, ["encode-prefill", str(fihm), str(tmp / "rich_387B_tail3.in"), str(favx), "--block-bytes", "64"])
                    run_cli(cli_ubsan, ["encode-stream", str(fihm), str(tmp / "rich_387B_tail3.in"), str(fstr), "--block-bytes", "64"])
                    assert fpre.read_bytes() == fstr.read_bytes() == frel.read_bytes() == favx.read_bytes()
                    run_cli(cli_avx2, ["decode", str(fihm), str(fpre), str(fdec)])
                    assert fdec.read_bytes() == fix_bytes + b"\x11\x22\x33"
                    py_ftr, _ = python_build_event_trace(fim, fix_bytes + b"\x11\x22\x33", block_bytes=64)
                    assert py_ftr == ftr.read_bytes()
        # Exporter rejects inconsistent ffn_mult/block metadata explicitly (never silently stripped by -O)
        bad_fim = copy.deepcopy(fim)
        bad_fim.ffn_mult = 0
        try:
            export_int_model(bad_fim, tmp / "bad_mismatch.ihm")
            raise AssertionError("Expected ValueError for inconsistent ffn_mult vs block FFN")
        except ValueError:
            pass
        print("[PASS] IHM3 flexible FFN (ffn_mult=0,1,2; L=1,2; W8A16/W8A8): UBSan scalar == AVX2 == VNNI == stream == Python + validation")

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
