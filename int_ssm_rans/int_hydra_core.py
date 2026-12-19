#!/usr/bin/env python3
"""
Frozen Integer-Deterministic HydraBOA Reference Engine (IHM1).
Zero floating-point operations in inference, gating, softmax, CDF construction, or rANS.

Supports:
  - Plain HydraBOA (LSB or MSB word order)
  - Gated MSB-first HydraBOA (zero_head, optional low16_head, causal ent_gate)
  - Precision modes:
      * 'W8A16_mixed': INT8 weights x INT16 activations (Q10), INT32 SSM state (Q16), INT16 logits (Q8)
      * 'W8A8_bulk'  : INT8 weights x INT8 quantized activations on bulk projections (chunk_proj,
                       in_proj, ff, heads), keeping sensitive SSM/out_proj/logits in W8A16
      * 'W8A8_all'   : INT8 weights x INT8 quantized activations on ALL linear layers (ablation)
  - Exact binary serialization (.ihm) for standalone C++ codec (int_hydra_codec.cpp)
"""

from __future__ import annotations

import hashlib
import math
import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

# ── Fixed-point constants (MUST match int_hydra_codec.cpp identically) ──
Q_ACT = 10          # 1.0 = 1024  (int16 range [-32.0, +32.0))
Q_DT = 14           # 1.0 = 16384 (uint32 softplus output)
Q_U = 12            # 1.0 = 4096  (-A * dt input to exp_neg LUT)
Q_STATE = 16        # 1.0 = 65536 (int32 SSM state h, uint32 decay dA in [0, 65536])
Q_LOGIT = 8         # 1.0 = 256   (int16 logits)
REQ_SHIFT = 20      # Requantization shift for per-channel mul
LN_EPS_Q20 = 10     # eps = 1e-5 in Q20 (1e-5 * 1024^2 = 10.48 -> 10)

SILU_MIN = -16384
SILU_MAX = 16383
SILU_LEN = SILU_MAX - SILU_MIN + 1  # 32768

EXP_NEG_LEN = 65536    # u_q12 in [0, 65535] -> [0.0, 16.0)
SM_EXP_LEN = 4096      # d_q8  in [0, 4095]  -> [0.0, 16.0)

IHM_MAGIC = b"IHM1"
IHM2_MAGIC = b"IHM2"
IHM3_MAGIC = b"IHM3"
IHB2_MAGIC = b"IHB2"


# ── Exact integer primitives (bit-identical to C++ int64/uint64) ──

def q_shift_round(x: np.ndarray, shift: int) -> np.ndarray:
    """Exact arithmetic right shift with half-up bias: (x + (1<<(s-1))) >> s on int64."""
    if shift == 0:
        return x.astype(np.int64, copy=False)
    half = np.int64(1 << (shift - 1))
    return (x.astype(np.int64, copy=False) + half) >> np.int64(shift)


def div_trunc_zero(num: np.ndarray, den: np.ndarray) -> np.ndarray:
    """Exact signed integer division truncating toward zero (matches C++ int64 / int64)."""
    num = num.astype(np.int64, copy=False)
    den = den.astype(np.int64, copy=False)
    sign = np.where((num < 0) ^ (den < 0), np.int64(-1), np.int64(1))
    return sign * (np.abs(num) // np.abs(den))


def isqrt_u64_array(x: np.ndarray) -> np.ndarray:
    """Exact floor(sqrt(x)) for non-negative int64/uint64 arrays (matches C++ Newton/bit isqrt)."""
    flat = x.reshape(-1)
    out = np.empty(len(flat), dtype=np.int64)
    for i in range(len(flat)):
        out[i] = math.isqrt(int(flat[i]))
    return out.reshape(x.shape)


def build_standard_luts() -> dict[str, np.ndarray]:
    """Deterministic integer math LUTs (identical between Python & C++)."""
    xs = np.arange(SILU_MIN, SILU_MAX + 1, dtype=np.float64) / float(1 << Q_ACT)
    # SiLU(x) = x / (1 + exp(-x)) in Q10
    silu_f = xs / (1.0 + np.exp(-xs))
    silu_lut = np.clip(np.rint(silu_f * (1 << Q_ACT)), -32768, 32767).astype(np.int16)

    # GELU exact erf: 0.5 * x * (1 + erf(x / sqrt(2))) in Q10
    gelu_f = 0.5 * xs * (1.0 + np.vectorize(math.erf)(xs / math.sqrt(2.0)))
    gelu_lut = np.clip(np.rint(gelu_f * (1 << Q_ACT)), -32768, 32767).astype(np.int16)

    # softplus(x) = log(1 + exp(x)) in Q14
    sp_f = np.log1p(np.exp(np.minimum(xs, 30.0)))
    sp_f = np.where(xs > 20.0, xs, sp_f)
    softplus_lut = np.clip(np.rint(sp_f * (1 << Q_DT)), 0, 0x7FFFFFFF).astype(np.uint32)

    # exp(-u) for u_q12 in [0..65535] -> Q16 in [0..65536]
    u = np.arange(EXP_NEG_LEN, dtype=np.float64) / float(1 << Q_U)
    exp_neg_lut = np.clip(np.rint(np.exp(-u) * (1 << Q_STATE)), 0, 1 << Q_STATE).astype(np.uint32)
    exp_neg_lut[0] = np.uint32(1 << Q_STATE)

    # softmax exp(-d) for d_q8 in [0..4095] -> Q16 in [0..65536], exp_lut[0] = 65536 > 0
    d = np.arange(SM_EXP_LEN, dtype=np.float64) / float(1 << Q_LOGIT)
    sm_exp_lut = np.clip(np.rint(np.exp(-d) * (1 << Q_STATE)), 0, 1 << Q_STATE).astype(np.uint32)
    sm_exp_lut[0] = np.uint32(1 << Q_STATE)

    return {
        "silu_lut": silu_lut,
        "gelu_lut": gelu_lut,
        "softplus_lut": softplus_lut,
        "exp_neg_lut": exp_neg_lut,
        "sm_exp_lut": sm_exp_lut,
    }


def lut_silu(x_q10: np.ndarray, silu_lut: np.ndarray) -> np.ndarray:
    x64 = x_q10.astype(np.int64, copy=False)
    idx = np.clip(x64 - SILU_MIN, 0, SILU_LEN - 1)
    val = silu_lut[idx].astype(np.int64)
    val = np.where(x64 > SILU_MAX, x64, np.where(x64 < SILU_MIN, 0, val))
    return np.clip(val, -32768, 32767).astype(np.int16)


def lut_gelu(x_q10: np.ndarray, gelu_lut: np.ndarray) -> np.ndarray:
    x64 = x_q10.astype(np.int64, copy=False)
    idx = np.clip(x64 - SILU_MIN, 0, SILU_LEN - 1)
    val = gelu_lut[idx].astype(np.int64)
    val = np.where(x64 > SILU_MAX, x64, np.where(x64 < SILU_MIN, 0, val))
    return np.clip(val, -32768, 32767).astype(np.int16)


def lut_softplus(x_q10: np.ndarray, softplus_lut: np.ndarray) -> np.ndarray:
    x64 = x_q10.astype(np.int64, copy=False)
    idx = np.clip(x64 - SILU_MIN, 0, SILU_LEN - 1)
    val = softplus_lut[idx].astype(np.int64)
    val = np.where(x64 > SILU_MAX, x64 << (Q_DT - Q_ACT), np.where(x64 < SILU_MIN, 0, val))
    return np.clip(val, 0, 0x7FFFFFFF).astype(np.int64)


def int_layernorm(x_q10: np.ndarray, gamma_q10: np.ndarray, beta_q10: np.ndarray) -> np.ndarray:
    """Exact integer LayerNorm along last axis (D must be power of 2, e.g. 64)."""
    D = x_q10.shape[-1]
    assert (D & (D - 1)) == 0, f"D={D} must be power of 2"
    log2_d = int(math.log2(D))
    x64 = x_q10.astype(np.int64)
    sum_x = np.sum(x64, axis=-1, keepdims=True, dtype=np.int64)
    mean = q_shift_round(sum_x, log2_d)
    diff = x64 - mean
    var_sum = np.sum(diff * diff, axis=-1, keepdims=True, dtype=np.int64)
    var = var_sum >> np.int64(log2_d)
    std = isqrt_u64_array(var + np.int64(LN_EPS_Q20))
    std = np.maximum(std, np.int64(1))
    z = div_trunc_zero(diff * np.int64(1 << Q_ACT), std)
    out = q_shift_round(z * gamma_q10.astype(np.int64), Q_ACT) + beta_q10.astype(np.int64)
    return np.clip(out, -32768, 32767).astype(np.int16)


def int_cdf_from_logits(logits_q8: np.ndarray, sm_exp_lut: np.ndarray) -> np.ndarray:
    """
    Cumulative 16-bit integer CDF (M=65536) for 1D int16 logits of length Ksym (2 or 256).
    C[i] = i + floor((65536 - Ksym) * P[i] / S), i = 0..Ksym
    Guarantees C[0]=0, C[Ksym]=65536, and freq[i] = C[i+1] - C[i] >= 1.
    """
    Ksym = int(logits_q8.shape[-1])
    z = logits_q8.astype(np.int64)
    max_z = int(np.max(z))
    d = np.clip(max_z - z, 0, SM_EXP_LEN - 1)
    w = sm_exp_lut[d].astype(np.uint64)
    S = int(np.sum(w, dtype=np.uint64))
    free_w = 65536 - Ksym
    cdf = np.empty(Ksym + 1, dtype=np.uint32)
    P = 0
    for i in range(Ksym):
        cdf[i] = i + (free_w * P) // S
        P += int(w[i])
    cdf[Ksym] = 65536
    return cdf


# ── Quantized Linear Layer ──

@dataclass
class QLinear:
    w_q: np.ndarray          # [out, in] int8
    mul: np.ndarray          # [out] int32  (multiplier for REQ_SHIFT=20)
    b_q: np.ndarray          # [out] int32  (in output Q-units)
    act_is_i8: bool = False  # If True, quantize input x_q10 -> int8 using fixed act_shift
    act_rshift: int = 0      # Right shift to convert input Q_in -> int8 (when act_is_i8=True)
    out_min: int = -32768
    out_max: int = 32767

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """Exact associative integer matmul: [..., in] -> [..., out] int16."""
        orig_shape = x.shape[:-1]
        x2 = x.reshape(-1, x.shape[-1]).astype(np.int64)
        if self.act_is_i8:
            xq = np.clip(q_shift_round(x2, self.act_rshift), -127, 127).astype(np.int64)
        else:
            xq = x2
        # Exact int64 matmul (identical to int32/int64 dot product in any batch/loop order)
        acc = xq @ self.w_q.astype(np.int64).T  # [M, out] int64
        scaled = q_shift_round(acc * self.mul.astype(np.int64)[None, :], REQ_SHIFT) + self.b_q.astype(np.int64)[None, :]
        out = np.clip(scaled, self.out_min, self.out_max).astype(np.int16)
        return out.reshape(*orig_shape, self.w_q.shape[0])


def quantize_linear_from_torch(
    lin: nn.Linear,
    in_q: int,
    out_q: int,
    act_is_i8: bool = False,
    act_rshift: int = 0,
    out_min: int = -32768,
    out_max: int = 32767,
) -> QLinear:
    W = lin.weight.detach().cpu().float().numpy()  # [out, in]
    b = lin.bias.detach().cpu().float().numpy() if lin.bias is not None else np.zeros(W.shape[0], dtype=np.float32)

    # Symmetric per-output-channel INT8 weight quantization
    w_max = np.max(np.abs(W), axis=1)
    w_scale = np.where(w_max > 1e-12, w_max / 127.0, 1.0 / 127.0)
    w_q = np.clip(np.rint(W / w_scale[:, None]), -127, 127).astype(np.int8)

    # Effective input scale: if act_is_i8, x was shifted right by act_rshift, so effective in_q is (in_q - act_rshift)
    eff_in_q = in_q - act_rshift if act_is_i8 else in_q
    # Real output in out_q units = (x_eff * 2^-eff_in_q) * (w_q * w_scale) * 2^out_q
    #   = (x_eff * w_q) * [w_scale * 2^(out_q - eff_in_q)]
    # Store mul = round(w_scale * 2^(out_q - eff_in_q + REQ_SHIFT))
    real_mult = w_scale * (2.0 ** (out_q - eff_in_q + REQ_SHIFT))
    mul = np.clip(np.rint(real_mult), 0, 0x7FFFFFFF).astype(np.int32)
    b_q = np.clip(np.rint(b * (2.0 ** out_q)), -0x7FFFFFFF, 0x7FFFFFFF).astype(np.int32)
    return QLinear(
        w_q=w_q, mul=mul, b_q=b_q,
        act_is_i8=act_is_i8, act_rshift=act_rshift,
        out_min=out_min, out_max=out_max,
    )


# ── Complete Integer Hydra Model Container ──

@dataclass
class MambaBlockInt:
    """Single frozen integer Mamba-v1 (+ optional FFN) block (IHM1/IHM2/IHM3)."""
    ln1_g: np.ndarray            # [D] int16 Q10
    ln1_b: np.ndarray            # [D] int16 Q10
    in_proj: QLinear             # [2*ED, D]
    conv_w_q: np.ndarray         # [ED, d_conv] int8
    conv_mul: np.ndarray         # [ED] int32
    conv_b_q: np.ndarray         # [ED] int32 Q10
    x_proj: QLinear              # [dt_rank + 2*N, ED]
    dt_proj: QLinear             # [ED, dt_rank]
    A_neg_q10: np.ndarray        # [ED, N] int32
    D_q10: np.ndarray            # [ED] int16
    out_proj: QLinear            # [D, ED]
    ln2_g: Optional[np.ndarray] = None  # [D] int16 Q10 (None when ffn_mult == 0)
    ln2_b: Optional[np.ndarray] = None  # [D] int16 Q10
    ff1: Optional[QLinear] = None       # [ffn_mult*D, D]
    ff2: Optional[QLinear] = None       # [D, ffn_mult*D]


@dataclass
class IntHydraModel:
    d_model: int
    d_inner: int
    d_state: int
    dt_rank: int
    d_conv: int
    K: int
    vocab_size: int
    msb_first: bool
    has_zero_head: bool
    has_low16_head: bool
    has_ent_gate: bool
    ent_gate_thresh_q8: int  # Gate triggers bypass iff gate_score_q8 >= ent_gate_thresh_q8

    # Embeddings (Q10 int16)
    byte_embed_q10: np.ndarray   # [256, D] int16
    bos_embed_q10: np.ndarray    # [D] int16

    # Backbone projections & multi-layer blocks (1..8)
    chunk_proj: QLinear          # [D, K*D]
    blocks: list[MambaBlockInt]
    bnorm_g: np.ndarray          # [D] int16 Q10
    bnorm_b: np.ndarray          # [D] int16 Q10

    # K chained heads: each is (fc1 -> ReLU -> fc2)
    head_fc1: list[QLinear]
    head_fc2: list[QLinear]

    # Optional gating heads
    ffn_mult: int = 4
    shared_low16_gate: bool = False
    zero_fc1: Optional[QLinear] = None
    zero_fc2: Optional[QLinear] = None        # [2, D] logits Q8 (idx 0 = not-zero, idx 1 = zero)
    low16_gate_fc1: Optional[QLinear] = None  # [D, 3*D] shared trunk when shared_low16_gate=True
    low16_fc1: Optional[QLinear] = None
    low16_fc2: Optional[QLinear] = None       # [2, D] logits Q8 (idx 0 = not-low16-zero, idx 1 = low16-zero)
    gate_fc1: Optional[QLinear] = None
    gate_fc2: Optional[QLinear] = None        # [1, D] scalar score Q8 (predicted bits for L1+L0)

    luts: dict[str, np.ndarray] = field(default_factory=build_standard_luts)

    # Diagnostics (accumulated during SSM execution)
    diag: dict[str, int] = field(default_factory=lambda: {
        "decay_zero": 0, "decay_one": 0, "decay_total": 0,
        "inj_zero": 0, "state_sat": 0,
    })

    @property
    def num_layers(self) -> int:
        return len(self.blocks)

    def reset_diag(self):
        for k in self.diag:
            self.diag[k] = 0

    def _conv1d_step(self, blk: MambaBlockInt, x_t: np.ndarray, conv_buf: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact 4-tap depthwise conv1d for x_t: [B, ED] int16, conv_buf: [B, ED, d_conv-1] int16."""
        window = np.concatenate([conv_buf, x_t[:, :, None]], axis=2).astype(np.int64)  # [B, ED, 4]
        acc = np.sum(window * blk.conv_w_q.astype(np.int64)[None, :, :], axis=2, dtype=np.int64)
        out = q_shift_round(acc * blk.conv_mul.astype(np.int64)[None, :], REQ_SHIFT) + blk.conv_b_q.astype(np.int64)[None, :]
        out_i16 = np.clip(out, -32768, 32767).astype(np.int16)
        new_buf = np.concatenate([conv_buf[:, :, 1:], x_t[:, :, None]], axis=2)
        return out_i16, new_buf

    def _ssm_step(self, blk: MambaBlockInt, x_t: np.ndarray, h_q16: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Exact fixed-point SSM step for x_t: [B, ED] int16, h_q16: [B, ED, N] int32."""
        N, R = self.d_state, self.dt_rank
        deltaBC = blk.x_proj(x_t)  # [B, R + 2N] int16 Q10
        delta_in = deltaBC[:, :R]
        B_q10 = deltaBC[:, R : R + N].astype(np.int64)      # [B, N]
        C_q10 = deltaBC[:, R + N :].astype(np.int64)        # [B, N]

        dt_pre = blk.dt_proj(delta_in)                      # [B, ED] int16 Q10
        dt_q14 = lut_softplus(dt_pre, self.luts["softplus_lut"])  # [B, ED] int64 Q14

        u_q12 = q_shift_round(dt_q14[:, :, None] * blk.A_neg_q10.astype(np.int64)[None, :, :], 12)
        u_idx = np.clip(u_q12, 0, EXP_NEG_LEN - 1)
        dA_q16 = self.luts["exp_neg_lut"][u_idx].astype(np.int64)  # [B, ED, N] in [0, 65536]

        dB_q14 = q_shift_round(dt_q14[:, :, None] * B_q10[:, None, :], 10)  # [B, ED, N]
        dBx_q16 = q_shift_round(dB_q14 * x_t.astype(np.int64)[:, :, None], 8)  # [B, ED, N]

        h_next_raw = q_shift_round(dA_q16 * h_q16.astype(np.int64), 16) + dBx_q16
        self.diag["decay_total"] += int(dA_q16.size)
        self.diag["decay_zero"] += int(np.sum(dA_q16 == 0))
        self.diag["decay_one"] += int(np.sum(dA_q16 == (1 << Q_STATE)))
        self.diag["inj_zero"] += int(np.sum(dBx_q16 == 0))
        self.diag["state_sat"] += int(np.sum((h_next_raw > 0x7FFFFFFF) | (h_next_raw < -0x7FFFFFFF)))

        h_next = np.clip(h_next_raw, -0x7FFFFFFF, 0x7FFFFFFF).astype(np.int32)
        y_sum_q26 = np.sum(h_next.astype(np.int64) * C_q10[:, None, :], axis=2, dtype=np.int64)
        y_q10 = q_shift_round(y_sum_q26, 16) + q_shift_round(blk.D_q10.astype(np.int64)[None, :] * x_t.astype(np.int64), 10)
        return np.clip(y_q10, -32768, 32767).astype(np.int16), h_next

    def init_state(self, batch_size: int) -> list[tuple[np.ndarray, np.ndarray]]:
        return [
            (
                np.zeros((batch_size, self.d_inner, self.d_conv - 1), dtype=np.int16),
                np.zeros((batch_size, self.d_inner, self.d_state), dtype=np.int32),
            )
            for _ in self.blocks
        ]

    def step_backbone(
        self,
        prev_word: Optional[np.ndarray],
        state: list[tuple[np.ndarray, np.ndarray]],
        batch_size: int = 1,
    ) -> tuple[np.ndarray, list[tuple[np.ndarray, np.ndarray]]]:
        """Single-step streaming backbone across all layers. prev_word: [B, K] uint8/int64 or None for BOS."""
        if prev_word is None:
            x = np.broadcast_to(self.bos_embed_q10[None, :], (batch_size, self.d_model)).copy()
        else:
            emb = self.byte_embed_q10[prev_word]  # [B, K, D]
            x = self.chunk_proj(emb.reshape(prev_word.shape[0], self.K * self.d_model))

        new_state = []
        for l, blk in enumerate(self.blocks):
            conv_buf, h_q16 = state[l]
            ln1_out = int_layernorm(x, blk.ln1_g, blk.ln1_b)
            xz = blk.in_proj(ln1_out)  # [B, 2*ED]
            x_b, z_b = xz[:, : self.d_inner], xz[:, self.d_inner :]

            xc, conv_buf = self._conv1d_step(blk, x_b, conv_buf)
            xs = lut_silu(xc, self.luts["silu_lut"])
            y_ssm, h_q16 = self._ssm_step(blk, xs, h_q16)
            zs = lut_silu(z_b, self.luts["silu_lut"])
            gated = np.clip(q_shift_round(y_ssm.astype(np.int64) * zs.astype(np.int64), Q_ACT), -32768, 32767).astype(np.int16)
            m_out = blk.out_proj(gated)

            if blk.ff1 is not None:
                ln2_out = int_layernorm(m_out, blk.ln2_g, blk.ln2_b)
                ff_h = lut_gelu(blk.ff1(ln2_out), self.luts["gelu_lut"])
                res_add = blk.ff2(ff_h)
            else:
                res_add = m_out
            x = np.clip(x.astype(np.int64) + res_add.astype(np.int64), -32768, 32767).astype(np.int16)
            new_state.append((conv_buf, h_q16))

        H_t = int_layernorm(x, self.bnorm_g, self.bnorm_b)
        return H_t, new_state

    def forward_backbone_prefill(self, words: np.ndarray) -> np.ndarray:
        """
        Parallel-prefill backbone for a batch of blocks words: [B, T, K] uint8 across all layers.
        Batches ALL GEMMs across [B*T], runs exact sequential fixed-point SSM across T.
        Guaranteed BIT-IDENTICAL to calling step_backbone() T times!
        """
        B, T, K = words.shape
        assert K == self.K
        bos = np.broadcast_to(self.bos_embed_q10[None, None, :], (B, 1, self.d_model))
        if T > 1:
            emb = self.byte_embed_q10[words[:, :-1, :]]  # [B, T-1, K, D]
            c_embs = self.chunk_proj(emb.reshape(B, T - 1, K * self.d_model))
            x_seq = np.concatenate([bos, c_embs], axis=1)  # [B, T, D]
        else:
            x_seq = bos.copy()

        R, N = self.dt_rank, self.d_state
        exp_lut = self.luts["exp_neg_lut"]

        for blk in self.blocks:
            ln1_seq = int_layernorm(x_seq, blk.ln1_g, blk.ln1_b)
            xz_seq = blk.in_proj(ln1_seq)  # [B, T, 2*ED]
            x_b_seq = xz_seq[:, :, : self.d_inner]
            z_b_seq = xz_seq[:, :, self.d_inner :]

            pad = np.zeros((B, self.d_conv - 1, self.d_inner), dtype=np.int16)
            xp = np.concatenate([pad, x_b_seq], axis=1).astype(np.int64)
            acc = np.zeros((B, T, self.d_inner), dtype=np.int64)
            for tap in range(self.d_conv):
                acc += xp[:, tap : tap + T, :] * blk.conv_w_q.astype(np.int64)[None, None, :, tap]
            xc_seq = np.clip(
                q_shift_round(acc * blk.conv_mul.astype(np.int64)[None, None, :], REQ_SHIFT) + blk.conv_b_q.astype(np.int64)[None, None, :],
                -32768, 32767
            ).astype(np.int16)
            xs_seq = lut_silu(xc_seq, self.luts["silu_lut"])

            deltaBC_seq = blk.x_proj(xs_seq)
            dt_pre_seq = blk.dt_proj(deltaBC_seq[:, :, :R])
            dt_q14_seq = lut_softplus(dt_pre_seq, self.luts["softplus_lut"])
            B_seq = deltaBC_seq[:, :, R : R + N].astype(np.int64)
            C_seq = deltaBC_seq[:, :, R + N :].astype(np.int64)

            h_q16 = np.zeros((B, self.d_inner, N), dtype=np.int32)
            y_seq = np.empty((B, T, self.d_inner), dtype=np.int16)
            A_neg = blk.A_neg_q10.astype(np.int64)[None, :, :]
            D_q10 = blk.D_q10.astype(np.int64)[None, :]
            for t in range(T):
                dt_t = dt_q14_seq[:, t, :]
                u_q12 = q_shift_round(dt_t[:, :, None] * A_neg, 12)
                dA_q16 = exp_lut[np.clip(u_q12, 0, EXP_NEG_LEN - 1)].astype(np.int64)
                dB_q14 = q_shift_round(dt_t[:, :, None] * B_seq[:, t, None, :], 10)
                dBx_q16 = q_shift_round(dB_q14 * xs_seq[:, t, :].astype(np.int64)[:, :, None], 8)
                h_raw = q_shift_round(dA_q16 * h_q16.astype(np.int64), 16) + dBx_q16
                h_q16 = np.clip(h_raw, -0x7FFFFFFF, 0x7FFFFFFF).astype(np.int32)
                y_sum = np.sum(h_q16.astype(np.int64) * C_seq[:, t, None, :], axis=2, dtype=np.int64)
                yt = q_shift_round(y_sum, 16) + q_shift_round(D_q10 * xs_seq[:, t, :].astype(np.int64), 10)
                y_seq[:, t, :] = np.clip(yt, -32768, 32767).astype(np.int16)

            zs_seq = lut_silu(z_b_seq, self.luts["silu_lut"])
            gated_seq = np.clip(q_shift_round(y_seq.astype(np.int64) * zs_seq.astype(np.int64), Q_ACT), -32768, 32767).astype(np.int16)
            m_out_seq = blk.out_proj(gated_seq)
            if blk.ff1 is not None:
                ln2_seq = int_layernorm(m_out_seq, blk.ln2_g, blk.ln2_b)
                ff_h_seq = lut_gelu(blk.ff1(ln2_seq), self.luts["gelu_lut"])
                res_add_seq = blk.ff2(ff_h_seq)
            else:
                res_add_seq = m_out_seq
            x_seq = np.clip(x_seq.astype(np.int64) + res_add_seq.astype(np.int64), -32768, 32767).astype(np.int16)

        H_seq = int_layernorm(x_seq, self.bnorm_g, self.bnorm_b)
        return H_seq  # [B, T, D] int16 Q10

    def predict_head(self, k: int, H: np.ndarray, prev_bytes: Optional[np.ndarray] = None) -> np.ndarray:
        """H: [..., D] int16 Q10, prev_bytes: [..., k] uint8 -> logits [..., 256] int16 Q8."""
        if k == 0:
            inp = H
        else:
            emb = self.byte_embed_q10[prev_bytes]  # [..., k, D]
            inp = np.concatenate([H, emb.reshape(*H.shape[:-1], k * self.d_model)], axis=-1)
        h1 = np.maximum(self.head_fc1[k](inp), np.int16(0))  # ReLU
        return self.head_fc2[k](h1)

    def predict_zero_logits(self, H: np.ndarray) -> np.ndarray:
        h1 = np.maximum(self.zero_fc1(H), np.int16(0))
        return self.zero_fc2(h1)  # [..., 2] int16 Q8

    def predict_low16_logits(self, H: np.ndarray, b01: np.ndarray) -> np.ndarray:
        emb = self.byte_embed_q10[b01].reshape(*H.shape[:-1], 2 * self.d_model)
        inp = np.concatenate([H, emb], axis=-1)
        fc1 = self.low16_gate_fc1 if self.shared_low16_gate else self.low16_fc1
        h1 = np.maximum(fc1(inp), np.int16(0))
        return self.low16_fc2(h1)  # [..., 2] int16 Q8

    def predict_ent_gate_q8(self, H: np.ndarray, b01: np.ndarray) -> np.ndarray:
        emb = self.byte_embed_q10[b01].reshape(*H.shape[:-1], 2 * self.d_model)
        inp = np.concatenate([H, emb], axis=-1)
        fc1 = self.low16_gate_fc1 if self.shared_low16_gate else self.gate_fc1
        h1 = np.maximum(fc1(inp), np.int16(0))
        return self.gate_fc2(h1)[..., 0]  # [...] int16 Q8 (predicted bits for L1+L0)


# ── Quantize from PyTorch HydraBOA (or GatedHydraBOA) ──

def _mamba_dims(mamba: nn.Module) -> tuple[int, int, int, int]:
    """Read (d_inner, d_state, dt_rank, d_conv) from either mambapy (mamba.config) or mamba_ssm (attrs)."""
    src = getattr(mamba, "config", mamba)
    return int(src.d_inner), int(src.d_state), int(src.dt_rank), int(src.d_conv)


def _validate_model_dims(
    *, d_model: int, d_inner: int, d_state: int, dt_rank: int, d_conv: int,
    K: int, vocab_size: int, num_layers: int, ffn_mult: int,
) -> None:
    """Explicit runtime validation (never stripped by python -O) matching int_hydra_common.hpp loader."""
    if not (1 <= num_layers <= 8):
        raise ValueError(f"num_layers must be in [1..8], got {num_layers}")
    if ffn_mult not in (0, 1, 2, 4):
        raise ValueError(f"ffn_mult must be in (0, 1, 2, 4), got {ffn_mult}")
    if K != 4:
        raise ValueError(f"Unsupported K={K} (expected 4)")
    if vocab_size != 256:
        raise ValueError(f"Unsupported vocab_size={vocab_size} (expected 256)")
    if d_model <= 0 or d_model > 256 or (d_model & (d_model - 1)) != 0:
        raise ValueError(f"d_model must be a power of 2 in [1..256], got {d_model}")
    if d_inner <= 0 or d_inner > 512:
        raise ValueError(f"d_inner must be in [1..512], got {d_inner}")
    if dt_rank <= 0 or d_state <= 0 or (dt_rank + 2 * d_state) > 128:
        raise ValueError(f"Invalid dt_rank={dt_rank}, d_state={d_state} (must be >0 and dt_rank+2*d_state <= 128)")
    if not (2 <= d_conv <= 8):
        raise ValueError(f"d_conv must be in [2..8], got {d_conv}")
    if ffn_mult * d_model > 1024:
        raise ValueError(f"ffn_mult * d_model ({ffn_mult * d_model}) exceeds 1024")


def quantize_hydra_from_torch(
    model: nn.Module,
    mode: str = "W8A16_mixed",
    msb_first: bool = False,
    ent_gate_thresh_bits: float = 15.5,
    calib_act_rshift: Optional[dict[str, int]] = None,
    w8a16_layers: Optional[set[str]] = None,
) -> IntHydraModel:
    """
    Convert a trained PyTorch HydraBOA / GatedHydraBOA into a frozen IntHydraModel.
    mode:
      - 'W8A16_mixed': INT8 weights, INT16 Q10 activations everywhere (int32 SSM state)
      - 'W8A8_bulk'  : W8A8 on bulk layers; W8A16 on w8a16_layers (default: x_proj, dt_proj, out_proj)
      - 'W8A8_all'   : W8A8 on ALL linear layers (unless overridden by w8a16_layers)
    """
    if mode not in {"W8A16_mixed", "W8A8_bulk", "W8A8_all"}:
        raise ValueError(f"Unsupported mode: {mode}")
    n_layers = len(model.blocks)
    d_model = int(model.d_model)
    K = int(model.K)
    V = int(model.vocab_size)
    d_inner, d_state, dt_rank, d_conv = _mamba_dims(model.blocks[0].mamba)
    shifts = calib_act_rshift or {}
    keep_a16 = w8a16_layers if w8a16_layers is not None else (
        {"x_proj", "dt_proj", "out_proj"} if mode == "W8A8_bulk" else set()
    )

    def use_i8(layer_name: str, fallback_name: Optional[str] = None) -> tuple[bool, int]:
        if mode == "W8A16_mixed":
            return False, 0
        base_name = layer_name.split(".")[-1]
        if layer_name in keep_a16 or base_name in keep_a16:
            return False, 0
        if layer_name in shifts:
            return True, int(shifts[layer_name])
        if fallback_name and fallback_name in shifts:
            return True, int(shifts[fallback_name])
        raise KeyError(f"Missing calibrated act_rshift for W8A8 layer '{layer_name}'")

    def to_q10_i16(t: torch.Tensor) -> np.ndarray:
        return np.clip(np.rint(t.detach().cpu().float().numpy() * (1 << Q_ACT)), -32768, 32767).astype(np.int16)

    byte_embed_q10 = to_q10_i16(model.byte_embed.weight)
    bos_embed_q10 = to_q10_i16(model.bos_embed)

    def qlin(mod: nn.Linear, name: str, out_q: int = Q_ACT, fallback_name: Optional[str] = None) -> QLinear:
        i8, rs = use_i8(name, fallback_name=fallback_name)
        return quantize_linear_from_torch(mod, in_q=Q_ACT, out_q=out_q, act_is_i8=i8, act_rshift=rs)

    blocks_int: list[MambaBlockInt] = []
    detected_ffn_mult: Optional[int] = None
    for l_idx, blk in enumerate(model.blocks):
        mamba = blk.mamba
        if _mamba_dims(mamba) != (d_inner, d_state, dt_rank, d_conv):
            raise ValueError(f"Block {l_idx} mamba dims {_mamba_dims(mamba)} differ from block 0 {(d_inner, d_state, dt_rank, d_conv)}")
        pfx = f"blk{l_idx}."
        fb = (lambda n: n) if l_idx == 0 else (lambda n: None)

        blk_ff = getattr(blk, "ff", None)
        if blk_ff is None:
            blk_ffn_mult = 0
        else:
            ff_hidden = int(blk_ff[0].out_features)
            if ff_hidden % d_model != 0:
                raise ValueError(f"FFN hidden {ff_hidden} not a multiple of d_model {d_model}")
            blk_ffn_mult = ff_hidden // d_model
        if detected_ffn_mult is None:
            detected_ffn_mult = blk_ffn_mult
        elif blk_ffn_mult != detected_ffn_mult:
            raise ValueError("All backbone layers must share the same ffn_mult")
        _validate_model_dims(
            d_model=d_model, d_inner=d_inner, d_state=d_state, dt_rank=dt_rank, d_conv=d_conv,
            K=K, vocab_size=V, num_layers=n_layers, ffn_mult=blk_ffn_mult,
        )

        cw = mamba.conv1d.weight.detach().cpu().float().numpy().reshape(d_inner, d_conv)
        cb = mamba.conv1d.bias.detach().cpu().float().numpy() if mamba.conv1d.bias is not None else np.zeros(d_inner, dtype=np.float32)
        cw_max = np.max(np.abs(cw), axis=1)
        cw_scale = np.where(cw_max > 1e-12, cw_max / 127.0, 1.0 / 127.0)
        conv_w_q = np.clip(np.rint(cw / cw_scale[:, None]), -127, 127).astype(np.int8)
        conv_mul = np.clip(np.rint(cw_scale * (2.0 ** REQ_SHIFT)), 0, 0x7FFFFFFF).astype(np.int32)
        conv_b_q = np.clip(np.rint(cb * (1 << Q_ACT)), -0x7FFFFFFF, 0x7FFFFFFF).astype(np.int32)

        A_neg = np.exp(mamba.A_log.detach().cpu().float().numpy())
        A_neg_q10 = np.clip(np.rint(A_neg * (1 << Q_ACT)), 0, 0x7FFFFFFF).astype(np.int32)
        D_q10 = to_q10_i16(mamba.D)

        blocks_int.append(MambaBlockInt(
            ln1_g=to_q10_i16(blk.ln1.weight), ln1_b=to_q10_i16(blk.ln1.bias),
            in_proj=qlin(mamba.in_proj, f"{pfx}in_proj", fallback_name=fb("in_proj")),
            conv_w_q=conv_w_q, conv_mul=conv_mul, conv_b_q=conv_b_q,
            x_proj=qlin(mamba.x_proj, f"{pfx}x_proj", fallback_name=fb("x_proj")),
            dt_proj=qlin(mamba.dt_proj, f"{pfx}dt_proj", fallback_name=fb("dt_proj")),
            A_neg_q10=A_neg_q10, D_q10=D_q10,
            out_proj=qlin(mamba.out_proj, f"{pfx}out_proj", fallback_name=fb("out_proj")),
            ln2_g=to_q10_i16(blk.ln2.weight) if blk_ff is not None else None,
            ln2_b=to_q10_i16(blk.ln2.bias) if blk_ff is not None else None,
            ff1=qlin(blk_ff[0], f"{pfx}ff1", fallback_name=fb("ff1")) if blk_ff is not None else None,
            ff2=qlin(blk_ff[2], f"{pfx}ff2", fallback_name=fb("ff2")) if blk_ff is not None else None,
        ))

    head_fc1 = [qlin(model.heads[k][0], f"head{k}_fc1", out_q=Q_ACT) for k in range(K)]
    head_fc2 = [qlin(model.heads[k][2], f"head{k}_fc2", out_q=Q_LOGIT) for k in range(K)]

    has_zero = hasattr(model, "zero_head") and model.zero_head is not None
    shared_l16_gate = bool(getattr(model, "shared_low16_gate", False))

    zero_fc1 = qlin(model.zero_head[0], "zero_fc1", out_q=Q_ACT) if has_zero else None
    zero_fc2 = qlin(model.zero_head[2], "zero_fc2", out_q=Q_LOGIT) if has_zero else None

    if shared_l16_gate:
        has_low16 = hasattr(model, "low16_head_out") and model.low16_head_out is not None
        has_gate = hasattr(model, "ent_gate_out") and model.ent_gate_out is not None
        low16_gate_fc1 = qlin(model.low16_gate_trunk[0], "low16_gate_fc1", out_q=Q_ACT) if (has_low16 or has_gate) else None
        low16_fc1 = None
        low16_fc2 = qlin(model.low16_head_out, "low16_fc2", out_q=Q_LOGIT) if has_low16 else None
        gate_fc1 = None
        gate_fc2 = qlin(model.ent_gate_out, "gate_fc2", out_q=Q_LOGIT) if has_gate else None
    else:
        has_low16 = hasattr(model, "low16_head") and model.low16_head is not None
        has_gate = hasattr(model, "ent_gate") and model.ent_gate is not None
        low16_gate_fc1 = None
        low16_fc1 = qlin(model.low16_head[0], "low16_fc1", out_q=Q_ACT) if has_low16 else None
        low16_fc2 = qlin(model.low16_head[2], "low16_fc2", out_q=Q_LOGIT) if has_low16 else None
        gate_fc1 = qlin(model.ent_gate[0], "gate_fc1", out_q=Q_ACT) if has_gate else None
        gate_fc2 = qlin(model.ent_gate[2], "gate_fc2", out_q=Q_LOGIT) if has_gate else None

    return IntHydraModel(
        d_model=d_model, d_inner=d_inner, d_state=d_state, dt_rank=dt_rank, d_conv=d_conv,
        K=K, vocab_size=V, msb_first=msb_first,
        has_zero_head=has_zero, has_low16_head=has_low16, has_ent_gate=has_gate,
        ffn_mult=int(detected_ffn_mult if detected_ffn_mult is not None else 4),
        shared_low16_gate=shared_l16_gate,
        ent_gate_thresh_q8=int(round(ent_gate_thresh_bits * (1 << Q_LOGIT))),
        byte_embed_q10=byte_embed_q10, bos_embed_q10=bos_embed_q10,
        chunk_proj=qlin(model.chunk_proj, "chunk_proj"),
        blocks=blocks_int,
        bnorm_g=to_q10_i16(model.backbone_norm.weight), bnorm_b=to_q10_i16(model.backbone_norm.bias),
        head_fc1=head_fc1, head_fc2=head_fc2,
        zero_fc1=zero_fc1, zero_fc2=zero_fc2,
        low16_gate_fc1=low16_gate_fc1,
        low16_fc1=low16_fc1, low16_fc2=low16_fc2,
        gate_fc1=gate_fc1, gate_fc2=gate_fc2,
    )


def calibrate_act_rshifts(model: nn.Module, x_calib: torch.LongTensor) -> dict[str, int]:
    """Calibrate per-layer integer right-shifts for W8A8 mode on a calibration slice (so max|x| <= 127).
    Supports multi-layer HydraBOA/GatedHydraBOA (blk{l}.* keys + legacy unprefixed aliases for blk0)
    and both shared-trunk and separate low16/ent_gate routers."""
    max_abs: dict[str, float] = {}
    hooks = []

    def reg(mod: nn.Module, name: str, alias: Optional[str] = None):
        def hook(_m, inp, _out):
            v = float(inp[0].detach().abs().max().item())
            max_abs[name] = max(max_abs.get(name, 0.0), v)
            if alias is not None:
                max_abs[alias] = max(max_abs.get(alias, 0.0), v)
        hooks.append(mod.register_forward_hook(hook))

    reg(model.chunk_proj, "chunk_proj")
    for l_idx, blk in enumerate(model.blocks):
        mamba = blk.mamba
        _di, _ds, dt_rank, _dc = _mamba_dims(mamba)
        pfx = f"blk{l_idx}."
        al = (lambda n: n) if l_idx == 0 else (lambda n: None)

        def make_x_proj_hook(prefix: str, is_first: bool, dtr: int):
            def x_proj_hook(_m, inp, out):
                v_in = float(inp[0].detach().abs().max().item())
                v_dt_in = float(out[..., :dtr].detach().abs().max().item())
                max_abs[f"{prefix}x_proj"] = max(max_abs.get(f"{prefix}x_proj", 0.0), v_in)
                max_abs[f"{prefix}dt_proj"] = max(max_abs.get(f"{prefix}dt_proj", 0.0), v_dt_in)
                if is_first:
                    max_abs["x_proj"] = max(max_abs.get("x_proj", 0.0), v_in)
                    max_abs["dt_proj"] = max(max_abs.get("dt_proj", 0.0), v_dt_in)
            return x_proj_hook

        # Hook blk.mamba input directly for in_proj (matches ln1 output even if mamba_ssm's fused fast path skips in_proj.forward)
        reg(mamba, f"{pfx}in_proj", alias=al("in_proj"))
        hooks.append(mamba.x_proj.register_forward_hook(make_x_proj_hook(pfx, l_idx == 0, dt_rank)))
        reg(mamba.out_proj, f"{pfx}out_proj", alias=al("out_proj"))
        if getattr(blk, "ff", None) is not None:
            reg(blk.ff[0], f"{pfx}ff1", alias=al("ff1"))
            reg(blk.ff[2], f"{pfx}ff2", alias=al("ff2"))

    for k in range(model.K):
        reg(model.heads[k][0], f"head{k}_fc1")
        reg(model.heads[k][2], f"head{k}_fc2")
    has_gates = hasattr(model, "forward_with_gates")
    if hasattr(model, "zero_head") and model.zero_head is not None:
        reg(model.zero_head[0], "zero_fc1")
        reg(model.zero_head[2], "zero_fc2")
    if bool(getattr(model, "shared_low16_gate", False)):
        if getattr(model, "low16_gate_trunk", None) is not None:
            reg(model.low16_gate_trunk[0], "low16_gate_fc1")
        if getattr(model, "low16_head_out", None) is not None:
            reg(model.low16_head_out, "low16_fc2")
        if getattr(model, "ent_gate_out", None) is not None:
            reg(model.ent_gate_out, "gate_fc2")
    else:
        if hasattr(model, "low16_head") and model.low16_head is not None:
            reg(model.low16_head[0], "low16_fc1")
            reg(model.low16_head[2], "low16_fc2")
        if hasattr(model, "ent_gate") and model.ent_gate is not None:
            reg(model.ent_gate[0], "gate_fc1")
            reg(model.ent_gate[2], "gate_fc2")

    # Temporarily disable mamba_ssm's fused fast path during calibration so x_proj/dt_proj/out_proj hooks always fire
    saved_fast_path = []
    for blk in model.blocks:
        if hasattr(blk.mamba, "use_fast_path"):
            saved_fast_path.append((blk.mamba, blk.mamba.use_fast_path))
            blk.mamba.use_fast_path = False

    model.eval()
    try:
        with torch.inference_mode():
            if has_gates:
                _ = model.forward_with_gates(x_calib)
            else:
                _ = model(x_calib)
    finally:
        for m_mod, old_fp in saved_fast_path:
            m_mod.use_fast_path = old_fp
        for h in hooks:
            h.remove()

    shifts = {}
    for name, mval in max_abs.items():
        # Activations entering QLinear at runtime are int16 Q10 in [-32768, 32767], so cap shift <= 9
        q10_max = min(max(mval * (1 << Q_ACT), 1.0), 32768.0)
        rs = max(0, int(math.ceil(math.log2(q10_max / 127.0))))
        shifts[name] = rs
    return shifts


def python_build_event_trace(im: IntHydraModel, raw_bytes: bytes, block_bytes: int = 3840) -> tuple[bytes, bytes]:
    """
    Reference Python event-trace + raw-side-stream generator matching int_hydra_codec.cpp bit-for-bit.
    Returns (trace_bytes_le_u16_pairs, raw_side_bytes) across all complete blocks for cross-language parity checks.
    """
    body_len = (len(raw_bytes) // im.K) * im.K
    n_blocks = (body_len + block_bytes - 1) // block_bytes if body_len > 0 else 0
    sm_lut = im.luts["sm_exp_lut"]
    trace_out = bytearray()
    raw_out = bytearray()

    for b in range(n_blocks):
        off = b * block_bytes
        blen = min(block_bytes, body_len - off)
        nw = blen // im.K
        arr = np.frombuffer(raw_bytes, dtype=np.uint8, count=blen, offset=off).reshape(1, nw, im.K)
        words_m = arr[:, :, ::-1].copy() if im.msb_first else arr.copy()
        H_all = im.forward_backbone_prefill(words_m)[0]  # [nw, D]
        wm = words_m[0]

        for t in range(nw):
            H_t = H_all[t : t + 1]
            w = wm[t]
            l0 = im.predict_head(0, H_t, None)[0]
            c0 = int_cdf_from_logits(l0, sm_lut)
            s0 = int(w[0])
            trace_out += struct.pack("<HH", int(c0[s0]), int(c0[s0 + 1]) - int(c0[s0]))

            if im.has_zero_head and s0 == 0:
                lz = im.predict_zero_logits(H_t)[0]
                cz = int_cdf_from_logits(lz, sm_lut)
                zf = 1 if (w[1] == 0 and w[2] == 0 and w[3] == 0) else 0
                trace_out += struct.pack("<HH", int(cz[zf]), int(cz[zf + 1]) - int(cz[zf]))
                if zf == 1:
                    continue

            l1 = im.predict_head(1, H_t, wm[t : t + 1, :1])[0]
            c1 = int_cdf_from_logits(l1, sm_lut)
            s1 = int(w[1])
            trace_out += struct.pack("<HH", int(c1[s1]), int(c1[s1 + 1]) - int(c1[s1]))

            if im.has_low16_head:
                ll = im.predict_low16_logits(H_t, wm[t : t + 1, :2])[0]
                cl = int_cdf_from_logits(ll, sm_lut)
                l16 = 1 if (w[2] == 0 and w[3] == 0) else 0
                trace_out += struct.pack("<HH", int(cl[l16]), int(cl[l16 + 1]) - int(cl[l16]))
                if l16 == 1:
                    continue

            if im.has_ent_gate:
                sc = int(im.predict_ent_gate_q8(H_t, wm[t : t + 1, :2])[0])
                if sc >= im.ent_gate_thresh_q8:
                    raw_out.append(int(w[2]))
                    raw_out.append(int(w[3]))
                    continue

            l2 = im.predict_head(2, H_t, wm[t : t + 1, :2])[0]
            c2 = int_cdf_from_logits(l2, sm_lut)
            s2 = int(w[2])
            trace_out += struct.pack("<HH", int(c2[s2]), int(c2[s2 + 1]) - int(c2[s2]))

            l3 = im.predict_head(3, H_t, wm[t : t + 1, :3])[0]
            c3 = int_cdf_from_logits(l3, sm_lut)
            s3 = int(w[3])
            trace_out += struct.pack("<HH", int(c3[s3]), int(c3[s3 + 1]) - int(c3[s3]))

    return bytes(trace_out), bytes(raw_out)


# ── Binary Serializer (.ihm) for Standalone C++ Codec ──

def _write_qlinear(buf: bytearray, ql: QLinear):
    out_dim, in_dim = ql.w_q.shape
    buf += struct.pack("<IIII", out_dim, in_dim, 1 if ql.act_is_i8 else 0, ql.act_rshift)
    buf += np.ascontiguousarray(ql.w_q, dtype="<i1").tobytes()
    buf += np.ascontiguousarray(ql.mul, dtype="<i4").tobytes()
    buf += np.ascontiguousarray(ql.b_q, dtype="<i4").tobytes()


def export_int_model(im: IntHydraModel, path: Path) -> bytes:
    """Serialize frozen IntHydraModel into binary .ihm:
      - IHM1: legacy 1-layer, ffn_mult=4, unshared low16/gate
      - IHM2: multi-layer (1..8) and/or shared low16+gate trunk, ffn_mult=4
      - IHM3: flexible ffn_mult in {0, 1, 2, 4} (0 = pure Mamba residual, no LN2/FFN)."""
    buf = bytearray()
    ffn_mult = int(getattr(im, "ffn_mult", 4))
    _validate_model_dims(
        d_model=int(im.d_model), d_inner=int(im.d_inner), d_state=int(im.d_state),
        dt_rank=int(im.dt_rank), d_conv=int(im.d_conv), K=int(im.K),
        vocab_size=int(im.vocab_size), num_layers=len(im.blocks), ffn_mult=ffn_mult,
    )
    for l_idx, blk in enumerate(im.blocks):
        if ffn_mult == 0:
            if blk.ff1 is not None or blk.ff2 is not None or blk.ln2_g is not None or blk.ln2_b is not None:
                raise ValueError(f"Block {l_idx} has FFN/LN2 fields populated despite ffn_mult=0")
        else:
            if blk.ff1 is None or blk.ff2 is None or blk.ln2_g is None or blk.ln2_b is None:
                raise ValueError(f"Block {l_idx} missing FFN/LN2 fields for ffn_mult={ffn_mult}")
            if blk.ff1.w_q.shape != (ffn_mult * im.d_model, im.d_model) or blk.ff2.w_q.shape != (im.d_model, ffn_mult * im.d_model):
                raise ValueError(f"Block {l_idx} FFN shapes {blk.ff1.w_q.shape}/{blk.ff2.w_q.shape} do not match ffn_mult={ffn_mult}")
    use_v3 = (ffn_mult != 4)
    use_v2 = (not use_v3) and ((len(im.blocks) > 1) or bool(im.shared_low16_gate))
    has_v2_flags = use_v3 or use_v2
    flags = (
        (1 if im.msb_first else 0)
        | (2 if im.has_zero_head else 0)
        | (4 if im.has_low16_head else 0)
        | (8 if im.has_ent_gate else 0)
        | (16 if (has_v2_flags and im.shared_low16_gate) else 0)
    )
    if use_v3:
        buf += IHM3_MAGIC
        buf += struct.pack("<II", len(im.blocks), ffn_mult)
    elif use_v2:
        buf += IHM2_MAGIC
        buf += struct.pack("<I", len(im.blocks))
    else:
        buf += IHM_MAGIC
    buf += struct.pack(
        "<IIIIIIIIi",
        im.d_model, im.d_inner, im.d_state, im.dt_rank, im.d_conv,
        im.K, im.vocab_size, flags, im.ent_gate_thresh_q8,
    )
    buf += np.ascontiguousarray(im.byte_embed_q10, dtype="<i2").tobytes()
    buf += np.ascontiguousarray(im.bos_embed_q10, dtype="<i2").tobytes()

    _write_qlinear(buf, im.chunk_proj)
    for blk in im.blocks:
        buf += np.ascontiguousarray(blk.ln1_g, dtype="<i2").tobytes()
        buf += np.ascontiguousarray(blk.ln1_b, dtype="<i2").tobytes()
        _write_qlinear(buf, blk.in_proj)

        buf += np.ascontiguousarray(blk.conv_w_q, dtype="<i1").tobytes()
        buf += np.ascontiguousarray(blk.conv_mul, dtype="<i4").tobytes()
        buf += np.ascontiguousarray(blk.conv_b_q, dtype="<i4").tobytes()

        _write_qlinear(buf, blk.x_proj)
        _write_qlinear(buf, blk.dt_proj)
        buf += np.ascontiguousarray(blk.A_neg_q10, dtype="<i4").tobytes()
        buf += np.ascontiguousarray(blk.D_q10, dtype="<i2").tobytes()
        _write_qlinear(buf, blk.out_proj)

        if ffn_mult > 0:
            buf += np.ascontiguousarray(blk.ln2_g, dtype="<i2").tobytes()
            buf += np.ascontiguousarray(blk.ln2_b, dtype="<i2").tobytes()
            _write_qlinear(buf, blk.ff1)
            _write_qlinear(buf, blk.ff2)

    buf += np.ascontiguousarray(im.bnorm_g, dtype="<i2").tobytes()
    buf += np.ascontiguousarray(im.bnorm_b, dtype="<i2").tobytes()

    for k in range(im.K):
        _write_qlinear(buf, im.head_fc1[k])
        _write_qlinear(buf, im.head_fc2[k])

    if im.has_zero_head:
        _write_qlinear(buf, im.zero_fc1)
        _write_qlinear(buf, im.zero_fc2)
    if has_v2_flags and im.shared_low16_gate:
        if im.has_low16_head or im.has_ent_gate:
            _write_qlinear(buf, im.low16_gate_fc1)
        if im.has_low16_head:
            _write_qlinear(buf, im.low16_fc2)
        if im.has_ent_gate:
            _write_qlinear(buf, im.gate_fc2)
    else:
        if im.has_low16_head:
            _write_qlinear(buf, im.low16_fc1)
            _write_qlinear(buf, im.low16_fc2)
        if im.has_ent_gate:
            _write_qlinear(buf, im.gate_fc1)
            _write_qlinear(buf, im.gate_fc2)

    # Append serialized LUTs so C++ has zero float generation
    buf += np.ascontiguousarray(im.luts["silu_lut"], dtype="<i2").tobytes()
    buf += np.ascontiguousarray(im.luts["gelu_lut"], dtype="<i2").tobytes()
    buf += np.ascontiguousarray(im.luts["softplus_lut"], dtype="<u4").tobytes()
    buf += np.ascontiguousarray(im.luts["exp_neg_lut"], dtype="<u4").tobytes()
    buf += np.ascontiguousarray(im.luts["sm_exp_lut"], dtype="<u4").tobytes()

    data = bytes(buf)
    path.write_bytes(data)
    return hashlib.blake2s(data, digest_size=8).digest()
