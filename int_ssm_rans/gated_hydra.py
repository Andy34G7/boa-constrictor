#!/usr/bin/env python3
"""
GatedHydraBOA: MSB-First + 3-Action Causal Routed Multi-Head Mamba Predictor
(Zero-Word Shortcut + Low16-Zero Shortcut + Causal Entropy-Gated Raw Bypass).

Can train on either CPU (mambapy) or CUDA (mamba_ssm) and export directly to a frozen
bit-exact IHM1 integer model (.ihm) for both the CPU golden codec and CUDA GPU codec.
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hydra_model import (
    HydraBOA,
    IS_CUDA as _HYDRA_IS_CUDA,
    _tag_mamba_layers,
)
try:
    from hydra_model import _CudaMamba
except ImportError:
    _CudaMamba = None
try:
    from hydra_model import _CpuMamba, _CpuMambaConfig
except ImportError:
    _CpuMamba = None
    _CpuMambaConfig = None
from int_hydra_core import (
    calibrate_act_rshifts,
    export_int_model,
    quantize_hydra_from_torch,
)


class _FlexMambaBlock(nn.Module):
    """Mamba-v1 block with configurable FFN expansion (ffn_mult in {0, 1, 2, 4}).
    When ffn_mult == 0, omits LN2+FFN completely (canonical pure Mamba-1 residual: x + mamba(ln1(x)))."""

    def __init__(self, d_model: int, ffn_mult: int = 4):
        super().__init__()
        if ffn_mult not in (0, 1, 2, 4):
            raise ValueError(f"ffn_mult must be in (0, 1, 2, 4), got {ffn_mult}")
        self.ffn_mult = int(ffn_mult)
        self.ln1 = nn.LayerNorm(d_model)
        self._is_cuda_mamba = bool(_HYDRA_IS_CUDA and _CudaMamba is not None)
        if self._is_cuda_mamba:
            self.mamba = _CudaMamba(d_model=d_model)
        elif _CpuMamba is not None and _CpuMambaConfig is not None:
            cfg = _CpuMambaConfig(d_model=d_model, n_layers=0, use_cuda=False)
            self.mamba = _CpuMamba(cfg)
        else:
            raise ImportError("Neither mamba_ssm nor mambapy is available")
        if self.ffn_mult > 0:
            self.ln2 = nn.LayerNorm(d_model)
            self.ff = nn.Sequential(
                nn.Linear(d_model, self.ffn_mult * d_model),
                nn.GELU(),
                nn.Linear(self.ffn_mult * d_model, d_model),
            )
        else:
            self.ln2 = None
            self.ff = None

    def forward(self, x, inference_params=None):
        y = self.ln1(x)
        if self._is_cuda_mamba:
            y = self.mamba(y, inference_params=inference_params)
        else:
            y = self.mamba(y)
        if self.ff is not None:
            y = self.ff(self.ln2(y))
        return x + y

    def init_cache(self, batch_size: int, device):
        if self._is_cuda_mamba or not hasattr(self.mamba, "config"):
            raise RuntimeError("init_cache() is only supported on CPU mambapy backend")
        d_inner = self.mamba.config.d_inner
        d_conv = self.mamba.config.d_conv
        inputs = torch.zeros(batch_size, d_inner, d_conv - 1, device=device)
        return (None, inputs)

    def step(self, x, cache):
        if self._is_cuda_mamba or not hasattr(self.mamba, "step"):
            raise RuntimeError("step() is only supported on CPU mambapy backend")
        y = self.ln1(x)
        y, cache = self.mamba.step(y, cache)
        if self.ff is not None:
            y = self.ff(self.ln2(y))
        return x + y, cache


def to_msb_bytes(raw_u8: np.ndarray) -> np.ndarray:
    """Reversible per-4-byte MSB-first reversal ([b0,b1,b2,b3] -> [b3,b2,b1,b0])."""
    n4 = (len(raw_u8) // 4) * 4
    return np.ascontiguousarray(raw_u8[:n4].reshape(-1, 4)[:, ::-1]).reshape(-1)


class GatedHydraBOA(HydraBOA):
    """HydraBOA extended with 3 strictly causal routing heads (detached from backbone).
    When shared_low16_gate=True (default), low16_head and ent_gate share a single 3D->D ReLU trunk
    so gate evaluation after a low16 miss costs only a 1xD dot product instead of a second 3DxD MLP."""

    def __init__(
        self,
        d_model: int = 64,
        num_layers: int = 1,
        vocab_size: int = 256,
        K: int = 4,
        shared_low16_gate: bool = True,
        ffn_mult: int = 4,
    ):
        super().__init__(d_model=d_model, num_layers=num_layers, vocab_size=vocab_size, K=K)
        if ffn_mult not in (0, 1, 2, 4):
            raise ValueError(f"ffn_mult must be in (0, 1, 2, 4), got {ffn_mult}")
        self.ffn_mult = int(ffn_mult)
        if self.ffn_mult != 4:
            self.blocks = nn.ModuleList([_FlexMambaBlock(d_model, ffn_mult=self.ffn_mult) for _ in range(num_layers)])
            _tag_mamba_layers(self)
        self.shared_low16_gate = bool(shared_low16_gate)
        # 1) Triggered when decoded w[0] == 0 (L3 == 0): predicts P(w[1]==w[2]==w[3]==0 | H_t)
        self.zero_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 2))
        if self.shared_low16_gate:
            # 2+3) Shared 3D->D ReLU trunk feeding both low16 (2 logits) and ent_gate (1 scalar)
            self.low16_gate_trunk = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.ReLU())
            self.low16_head_out = nn.Linear(d_model, 2)
            self.ent_gate_out = nn.Linear(d_model, 1)
            self.low16_head = None
            self.ent_gate = None
        else:
            self.low16_gate_trunk = None
            self.low16_head_out = None
            self.ent_gate_out = None
            # Legacy separate trunks
            self.low16_head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 2))
            self.ent_gate = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 1))

    def forward_with_gates(self, x: torch.LongTensor):
        B, L = x.shape
        K, D = self.K, self.d_model
        T = L // K
        chunks = x.reshape(B, T, K)

        chunk_embs = self._make_chunk_embeds(chunks)
        bos = self.bos_embed.unsqueeze(0).unsqueeze(0).expand(B, 1, D)
        backbone_in = torch.cat([bos, chunk_embs[:, :-1, :]], dim=1)
        h = backbone_in
        for blk in self.blocks:
            h = blk(h)
        H = self.backbone_norm(h)

        byte_embs = self.byte_embed(chunks)
        logits_list = []
        for k in range(K):
            if k == 0:
                inp = H
            else:
                prev = byte_embs[:, :, :k, :].reshape(B, T, k * D)
                inp = torch.cat([H, prev], dim=-1)
            logits_list.append(self.heads[k](inp))
        logits = torch.stack(logits_list, dim=2).reshape(B, L, self.vocab_size)

        # Auxiliary heads consume DETACHED features so main backbone/heads are unaffected
        H_det = H.detach()
        b01_det = byte_embs[:, :, :2, :].detach().reshape(B, T, 2 * D)
        inp_01 = torch.cat([H_det, b01_det], dim=-1)
        if self.shared_low16_gate:
            trunk_h = self.low16_gate_trunk(inp_01)
            low16_logits = self.low16_head_out(trunk_h)
            gate_pred = self.ent_gate_out(trunk_h).squeeze(-1)
        else:
            low16_logits = self.low16_head(inp_01)
            gate_pred = self.ent_gate(inp_01).squeeze(-1)
        return (
            logits,
            H,
            self.zero_head(H_det),
            low16_logits,
            gate_pred,
        )


def train_gated_hydra(
    train_msb_u8: np.ndarray,
    val_msb_u8: np.ndarray,
    *,
    d_model: int = 64,
    num_layers: int = 1,
    shared_low16_gate: bool = True,
    ffn_mult: int = 4,
    block_bytes: int = 3840,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 2e-3,
    seed: int = 42,
    device: str = "cpu",
) -> GatedHydraBOA:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GatedHydraBOA(
        d_model=d_model, num_layers=num_layers, vocab_size=256, K=4,
        shared_low16_gate=shared_low16_gate, ffn_mult=ffn_mult,
    ).to(device)

    n_blk = len(train_msb_u8) // block_bytes
    blocks = train_msb_u8[: n_blk * block_bytes].reshape(n_blk, block_bytes)
    n_batches = n_blk // batch_size
    if n_batches <= 0:
        raise ValueError(f"Training split too small: {n_blk} blocks for batch_size={batch_size}")

    n_val = len(val_msb_u8) // block_bytes
    if n_val <= 0:
        raise ValueError(f"Validation split too small: {len(val_msb_u8)} bytes for block_bytes={block_bytes}")
    val_blocks = val_msb_u8[: n_val * block_bytes].reshape(n_val, block_bytes)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * n_batches))

    best_val = float("inf")
    best_sd = None

    for ep in range(1, epochs + 1):
        model.train()
        perm = np.random.RandomState(seed + ep * 1000).permutation(n_blk)
        ep_loss, ep_tok = 0.0, 0
        t0 = time.perf_counter()

        for bi in range(n_batches):
            idx = perm[bi * batch_size : (bi + 1) * batch_size]
            xb = torch.from_numpy(blocks[idx].astype(np.int64)).to(device)
            opt.zero_grad(set_to_none=True)

            logits, _H, z_logits, l16_logits, gate_pred = model.forward_with_gates(xb)
            ce_main = F.cross_entropy(logits.reshape(-1, 256), xb.reshape(-1))
            w = xb.reshape(batch_size, -1, 4)

            l3_zero = (w[:, :, 0] == 0)
            loss_z = (
                F.cross_entropy(z_logits[l3_zero], ((w[:, :, 1] == 0) & (w[:, :, 2] == 0) & (w[:, :, 3] == 0)).long()[l3_zero])
                if l3_zero.any() else torch.tensor(0.0, device=device)
            )
            not_all_zero = ~((w[:, :, 0] == 0) & (w[:, :, 1] == 0) & (w[:, :, 2] == 0) & (w[:, :, 3] == 0))
            l16_tgt = ((w[:, :, 2] == 0) & (w[:, :, 3] == 0)).long()
            loss_l16 = (
                F.cross_entropy(l16_logits[not_all_zero], l16_tgt[not_all_zero])
                if not_all_zero.any() else torch.tensor(0.0, device=device)
            )

            reaches_gate = not_all_zero & (~((w[:, :, 2] == 0) & (w[:, :, 3] == 0)))
            if reaches_gate.any():
                with torch.no_grad():
                    lp = F.log_softmax(logits.detach().reshape(batch_size, -1, 4, 256), dim=-1)
                    b2 = -lp[:, :, 2, :].gather(-1, w[:, :, 2:3]).squeeze(-1) / math.log(2.0)
                    b3 = -lp[:, :, 3, :].gather(-1, w[:, :, 3:4]).squeeze(-1) / math.log(2.0)
                    bits_23 = b2 + b3
                loss_gate = F.smooth_l1_loss(gate_pred[reaches_gate], bits_23[reaches_gate])
            else:
                loss_gate = torch.tensor(0.0, device=device)

            loss = ce_main + 0.1 * loss_z + 0.1 * loss_l16 + 0.05 * loss_gate
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()
            ep_loss += float(ce_main.item()) * xb.numel()
            ep_tok += xb.numel()

        # Val bpb
        model.eval()
        vnll, vtok = 0.0, 0
        with torch.inference_mode():
            for i in range(0, n_val, batch_size):
                xv = torch.from_numpy(val_blocks[i : i + batch_size].astype(np.int64)).to(device)
                vnll += float(F.cross_entropy(model(xv).reshape(-1, 256), xv.reshape(-1), reduction="sum").item())
                vtok += xv.numel()
        tr_bpb = (ep_loss / ep_tok) / math.log(2.0)
        val_bpb = (vnll / vtok) / math.log(2.0)
        if val_bpb < best_val:
            best_val = val_bpb
            best_sd = copy.deepcopy(model.state_dict())
        print(f"  ep {ep:2d}/{epochs} | train_bpb={tr_bpb:.4f} | val_bpb={val_bpb:.4f} ({8/val_bpb:.3f}x) | {time.perf_counter()-t0:.1f}s")

    model.load_state_dict(best_sd)
    model.eval()
    return model


def select_routing_config(
    model_cpu: GatedHydraBOA,
    shifts: dict[str, int],
    val_raw_bytes: bytes,
    codec_bin: Path,
    *,
    mode: str = "W8A8_bulk",
    block_bytes: int = 3840,
    thresholds: tuple[float, ...] = (8.0, 10.0, 12.0, 14.0, 15.5, 16.0),
    bpb_budget: float = 0.0,
    threads: int = 4,
) -> dict:
    """
    Validation-selected routing bitmask + threshold search using the actual deployed C++ codec.
    Uses an exact compressed-byte budget and a total compute-cost metric accounting for BOTH
    256-way byte heads and auxiliary routing MLPs/binary CDF builds (tie-breaking toward simpler
    bitmasks), preventing misaligned streams (ATLAS) from paying a flag tax and preventing dense
    continuous streams (CFD, CAMEL) from enabling useless zero/low16 heads.
    """
    if bpb_budget < 0.0:
        raise ValueError(f"bpb_budget must be >= 0, got {bpb_budget}")
    if len(val_raw_bytes) == 0:
        raise ValueError("val_raw_bytes must be non-empty")

    codec_exe = str(Path(codec_bin).resolve())
    D = int(model_cpu.d_model)

    candidates = [
        (False, False, False, 16.0),
        (True, False, False, 16.0),
        (False, True, False, 16.0),
        (True, True, False, 16.0),
    ]
    for z_on, l16_on in [(False, False), (True, False), (False, True), (True, True)]:
        for thr in thresholds:
            candidates.append((z_on, l16_on, True, thr))

    results = []
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        val_in = td_p / "val.bin"
        val_in.write_bytes(val_raw_bytes)
        tmp_ihm = td_p / "cand.ihm"
        tmp_ihb = td_p / "cand.ihb"

        for z_on, l16_on, byp_on, thr in candidates:
            im = quantize_hydra_from_torch(
                model_cpu, mode=mode, msb_first=True,
                ent_gate_thresh_bits=thr, calib_act_rshift=shifts,
            )
            if not z_on:
                im.has_zero_head = False
                im.zero_fc1 = im.zero_fc2 = None
            if not l16_on:
                im.has_low16_head = False
                im.low16_fc1 = im.low16_fc2 = None
            if not byp_on:
                im.has_ent_gate = False
                im.gate_fc1 = im.gate_fc2 = None
            if not l16_on and not byp_on:
                im.low16_gate_fc1 = None
            export_int_model(im, tmp_ihm)

            p = subprocess.run(
                [codec_exe, "encode-prefill", str(tmp_ihm), str(val_in), str(tmp_ihb),
                 "--block-bytes", str(block_bytes), "--threads", str(threads)],
                capture_output=True, text=True, check=True,
            )
            m = json.loads(p.stdout.strip().splitlines()[-1])
            he = m["head_exec"]
            z_evals = int(m["zero_hits"] + m["zero_misses"]) if z_on else 0
            l16_evals = int(m["low16_hits"] + m["low16_misses"]) if l16_on else 0
            gate_evals = int(he[1] - m["low16_hits"]) if byp_on else 0

            # Total compute cost proxy: exact MACs + CDF work across byte heads AND auxiliary routing heads
            head_work = (
                he[0] * (1 * D * D + 256 * D + 4096)
                + he[1] * (2 * D * D + 256 * D + 4096)
                + he[2] * (3 * D * D + 256 * D + 4096)
                + he[3] * (4 * D * D + 256 * D + 4096)
            )
            shared_trunk = bool(getattr(model_cpu, "shared_low16_gate", False))
            if shared_trunk and l16_on and byp_on:
                # Shared 3D->D ReLU trunk runs once for low16; gate only adds 1*D MACs on low16 misses!
                aux_work = (
                    z_evals * (1 * D * D + 2 * D + 32)
                    + l16_evals * (3 * D * D + 2 * D + 32)
                    + gate_evals * (1 * D)
                )
            else:
                aux_work = (
                    z_evals * (1 * D * D + 2 * D + 32)
                    + l16_evals * (3 * D * D + 2 * D + 32)
                    + gate_evals * (3 * D * D + 1 * D)
                )
            comp_bytes = int(m["comp_bytes"])
            results.append({
                "enable_zero": z_on,
                "enable_low16": l16_on,
                "enable_bypass": byp_on,
                "gate_thresh": thr,
                "comp_bytes": comp_bytes,
                "exact_bpb": 8.0 * comp_bytes / len(val_raw_bytes),
                "bpb": float(m["bpb"]),
                "head_total": int(sum(he)),
                "aux_evals": z_evals + l16_evals + gate_evals,
                "cdf_builds": int(m["cdf_builds"]),
                "total_work": int(head_work + aux_work),
                "n_flags_enabled": int(z_on) + int(l16_on) + int(byp_on),
                "bypass_words": int(m["raw_bypass_words"]),
            })

    best_bytes = min(r["comp_bytes"] for r in results)
    max_bytes = best_bytes + int(math.floor(bpb_budget * len(val_raw_bytes) / 8.0 + 1e-12))
    eligible = [r for r in results if r["comp_bytes"] <= max_bytes]
    chosen_ref = min(
        eligible,
        key=lambda r: (r["total_work"], r["n_flags_enabled"], r["comp_bytes"]),
    )
    chosen = dict(chosen_ref)  # Shallow copy so attaching all_candidates has no circular reference
    chosen["all_candidates"] = results
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Raw binary dataset")
    ap.add_argument("--out-ihm", type=str, required=True, help="Output .ihm integer model path")
    ap.add_argument("--out-pt", type=str, default=None, help="Optional PyTorch checkpoint save path")
    ap.add_argument("--mode", choices=["W8A16_mixed", "W8A8_bulk"], default="W8A8_bulk")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=1)
    ap.add_argument("--ffn-mult", type=int, choices=[0, 1, 2, 4], default=4, help="FFN hidden multiplier (0=pure Mamba, 1/2/4=GELU FFN)")
    ap.add_argument("--no-shared-low16-gate", action="store_true", help="Use legacy separate low16 & ent_gate MLPs")
    ap.add_argument("--block-bytes", type=int, default=3840)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--gate-thresh", type=float, default=10.0)
    ap.add_argument("--auto-route", action="store_true", help="Select optimal (zero, low16, bypass, thresh) on val via --codec-bin")
    ap.add_argument("--codec-bin", type=str, default=None, help="Compiled int_hydra_codec binary for --auto-route")
    ap.add_argument("--bpb-budget", type=float, default=0.0, help="Allowed bpb slack for faster routing under --auto-route")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    raw = np.fromfile(args.data, dtype=np.uint8)
    n_blk = len(raw) // args.block_bytes
    n_tr = int(n_blk * args.train_frac)
    n_va = int(n_blk * args.val_frac)
    tr_raw = raw[: n_tr * args.block_bytes]
    va_raw = raw[n_tr * args.block_bytes : (n_tr + n_va) * args.block_bytes]
    tr_msb = to_msb_bytes(tr_raw)
    va_msb = to_msb_bytes(va_raw)

    model = train_gated_hydra(
        tr_msb, va_msb,
        d_model=args.d_model, num_layers=args.num_layers,
        shared_low16_gate=(not args.no_shared_low16_gate),
        ffn_mult=args.ffn_mult,
        block_bytes=args.block_bytes,
        epochs=args.epochs, batch_size=args.batch_size,
        seed=args.seed, device=args.device,
    )
    if args.out_pt:
        torch.save(model.state_dict(), args.out_pt)

    # Calibrate on the active model device BEFORE moving to CPU (so CUDA-only mamba_ssm works cleanly)
    x_cal = torch.from_numpy(va_msb[: min(len(va_msb), 8 * args.block_bytes)].reshape(-1, args.block_bytes).astype(np.int64)).to(args.device)
    shifts = calibrate_act_rshifts(model.eval(), x_cal)
    model_cpu = model.to("cpu").eval()

    z_on, l16_on, byp_on, thr = True, True, True, args.gate_thresh
    if args.auto_route:
        if not args.codec_bin:
            raise ValueError("--auto-route requires --codec-bin pointing to compiled int_hydra_codec")
        sel = select_routing_config(
            model_cpu, shifts, va_raw.tobytes(), Path(args.codec_bin),
            mode=args.mode, block_bytes=args.block_bytes, bpb_budget=args.bpb_budget,
        )
        z_on, l16_on, byp_on, thr = sel["enable_zero"], sel["enable_low16"], sel["enable_bypass"], sel["gate_thresh"]
        print(f"[auto-route] Selected zero={z_on} low16={l16_on} bypass={byp_on} thr={thr} (val_bpb={sel['bpb']:.4f}, heads={sel['head_total']:,})")

    im = quantize_hydra_from_torch(
        model_cpu, mode=args.mode, msb_first=True,
        ent_gate_thresh_bits=thr, calib_act_rshift=shifts,
    )
    if not z_on:
        im.has_zero_head = False
        im.zero_fc1 = im.zero_fc2 = None
    if not l16_on:
        im.has_low16_head = False
        im.low16_fc1 = im.low16_fc2 = None
    if not byp_on:
        im.has_ent_gate = False
        im.gate_fc1 = im.gate_fc2 = None
    if not l16_on and not byp_on:
        im.low16_gate_fc1 = None
    export_int_model(im, Path(args.out_ihm))
    print(f"Exported {args.mode} integer model -> {args.out_ihm}")


if __name__ == "__main__":
    main()
