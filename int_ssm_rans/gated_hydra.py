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
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from hydra_model import HydraBOA
from int_hydra_core import (
    calibrate_act_rshifts,
    export_int_model,
    quantize_hydra_from_torch,
)


def to_msb_bytes(raw_u8: np.ndarray) -> np.ndarray:
    """Reversible per-4-byte MSB-first reversal ([b0,b1,b2,b3] -> [b3,b2,b1,b0])."""
    n4 = (len(raw_u8) // 4) * 4
    return np.ascontiguousarray(raw_u8[:n4].reshape(-1, 4)[:, ::-1]).reshape(-1)


class GatedHydraBOA(HydraBOA):
    """HydraBOA extended with 3 strictly causal routing heads (detached from backbone)."""

    def __init__(self, d_model: int = 64, num_layers: int = 1, vocab_size: int = 256, K: int = 4):
        super().__init__(d_model=d_model, num_layers=num_layers, vocab_size=vocab_size, K=K)
        # 1) Triggered when decoded w[0] == 0 (L3 == 0): predicts P(w[1]==w[2]==w[3]==0 | H_t)
        self.zero_head = nn.Sequential(nn.Linear(d_model, d_model), nn.ReLU(), nn.Linear(d_model, 2))
        # 2) Triggered after w[0], w[1]: predicts P(w[2]==0 & w[3]==0 | H_t, w[0], w[1])
        self.low16_head = nn.Sequential(nn.Linear(3 * d_model, d_model), nn.ReLU(), nn.Linear(d_model, 2))
        # 3) Triggered after w[0], w[1] (post-low16): predicts expected coded bits H(w[2]) + H(w[3])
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
        return (
            logits,
            H,
            self.zero_head(H_det),
            self.low16_head(inp_01),
            self.ent_gate(inp_01).squeeze(-1),
        )


def train_gated_hydra(
    train_msb_u8: np.ndarray,
    val_msb_u8: np.ndarray,
    *,
    d_model: int = 64,
    block_bytes: int = 3840,
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 2e-3,
    seed: int = 42,
    device: str = "cpu",
) -> GatedHydraBOA:
    torch.manual_seed(seed)
    np.random.seed(seed)
    model = GatedHydraBOA(d_model=d_model, num_layers=1, vocab_size=256, K=4).to(device)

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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", type=str, required=True, help="Raw binary float32 dataset")
    ap.add_argument("--out-ihm", type=str, required=True, help="Output .ihm integer model path")
    ap.add_argument("--out-pt", type=str, default=None, help="Optional PyTorch checkpoint save path")
    ap.add_argument("--mode", choices=["W8A16_mixed", "W8A8_bulk"], default="W8A8_bulk")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--d-model", type=int, default=64)
    ap.add_argument("--block-bytes", type=int, default=3840)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--train-frac", type=float, default=0.8)
    ap.add_argument("--val-frac", type=float, default=0.1)
    ap.add_argument("--gate-thresh", type=float, default=10.0)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    raw = np.fromfile(args.data, dtype=np.uint8)
    n_blk = len(raw) // args.block_bytes
    n_tr = int(n_blk * args.train_frac)
    n_va = int(n_blk * args.val_frac)
    tr_msb = to_msb_bytes(raw[: n_tr * args.block_bytes])
    va_msb = to_msb_bytes(raw[n_tr * args.block_bytes : (n_tr + n_va) * args.block_bytes])

    model = train_gated_hydra(
        tr_msb, va_msb,
        d_model=args.d_model, block_bytes=args.block_bytes,
        epochs=args.epochs, batch_size=args.batch_size,
        seed=args.seed, device=args.device,
    )
    if args.out_pt:
        torch.save(model.state_dict(), args.out_pt)

    model_cpu = model.to("cpu").eval()
    x_cal = torch.from_numpy(tr_msb[: 8 * args.block_bytes].reshape(8, args.block_bytes).astype(np.int64))
    shifts = calibrate_act_rshifts(model_cpu, x_cal)
    im = quantize_hydra_from_torch(
        model_cpu, mode=args.mode, msb_first=True,
        ent_gate_thresh_bits=args.gate_thresh, calib_act_rshift=shifts,
    )
    export_int_model(im, Path(args.out_ihm))
    print(f"Exported {args.mode} integer model -> {args.out_ihm}")


if __name__ == "__main__":
    main()
