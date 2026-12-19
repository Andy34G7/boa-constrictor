// Bit-Exact CUDA GPU Port of Integer-Deterministic HydraBOA + 16-bit rANS Codec (IHM1 / IHB2)
// Shares frozen integer arithmetic, IHM1 loader, and IHB2/IHB1 container format with int_hydra_codec.cpp
// via int_hydra_common.hpp.
//
// Guarantees bit-for-bit identical compressed .ihb streams and reconstructed bytes between
// CPU (int_hydra_cli) and CUDA GPU (int_hydra_gpu) across batch sizes and hardware!
//
// Compile (on CUDA machine / Modal):
//   nvcc -O3 -std=c++17 -arch=sm_75 int_hydra_gpu.cu -o int_hydra_gpu
//   (use -arch=sm_80 for A100, -arch=sm_86 for A10G/RTX30xx, -arch=sm_89 for L4/RTX40xx, -arch=sm_120 for RTX50xx)
//
// Usage:
//   ./int_hydra_gpu encode <model.ihm> <input.bin> <output.ihb> [--block-bytes 3840] [--profile]
//   ./int_hydra_gpu decode <model.ihm> <input.ihb> <output.bin> [--profile]

#include "int_hydra_common.hpp"

#include <chrono>
#include <cuda_runtime.h>
#include <iostream>
#include <mma.h>

using namespace ih;

#define CUDA_CHECK(call)                                                                          \
    do {                                                                                          \
        cudaError_t _err = (call);                                                                \
        if (_err != cudaSuccess) {                                                                \
            throw std::runtime_error(std::string("CUDA error at ") + __FILE__ + ":" +             \
                                     std::to_string(__LINE__) + ": " + cudaGetErrorString(_err)); \
        }                                                                                         \
    } while (0)

// ── Device Model Descriptors (POD, passed by value to kernels) ──

struct QLinearDev {
    uint32_t out_dim;
    uint32_t in_dim;
    uint32_t act_is_i8;
    uint32_t act_rshift;
    const int8_t* w_q;     // [out_dim, in_dim] row-major (for tiled batch GEMM)
    const int32_t* w_q_k4; // [ceil(in_dim/4), out_dim] packed-4 K-major (for coalesced warp reads)
    const int32_t* mul;
    const int32_t* b_q;
};

struct MambaBlockDev {
    const int16_t* ln1_g;
    const int16_t* ln1_b;
    QLinearDev in_proj;
    const int8_t* conv_w_q;
    const int32_t* conv_mul;
    const int32_t* conv_b_q;
    QLinearDev x_proj;
    QLinearDev dt_proj;
    const int32_t* A_neg_q10;
    const int16_t* D_q10;
    QLinearDev out_proj;
    const int16_t* ln2_g;
    const int16_t* ln2_b;
    QLinearDev ff1;
    QLinearDev ff2;
};

struct IntHydraModelDev {
    uint32_t num_layers;
    uint32_t ffn_mult;
    uint32_t d_model, d_inner, d_state, dt_rank, d_conv, K, vocab_size;
    int32_t ent_gate_thresh_q8;
    bool msb_first, has_zero_head, has_low16_head, has_ent_gate, shared_low16_gate;

    const int16_t* byte_embed_q10;
    const int16_t* bos_embed_q10;
    QLinearDev chunk_proj;
    const MambaBlockDev* blocks; // Device array [num_layers] (keeps kernel arg struct < 1.5 KB!)
    const int16_t* bnorm_g;
    const int16_t* bnorm_b;

    QLinearDev head_fc1[4];
    QLinearDev head_fc2[4];
    QLinearDev zero_fc1, zero_fc2;
    QLinearDev low16_gate_fc1; // Shared 3D->D ReLU trunk when shared_low16_gate==true
    QLinearDev low16_fc1, low16_fc2;
    QLinearDev gate_fc1, gate_fc2;

    const int16_t* silu_lut;
    const int16_t* gelu_lut;
    const uint32_t* softplus_lut;
    const uint32_t* exp_neg_lut;
    const uint32_t* sm_exp_lut;
};

// RAII holder for all device model allocations
struct DeviceModelOwner {
    IntHydraModelDev d{};
    std::vector<MambaBlockDev> h_blocks;
    std::vector<void*> ptrs;

    template <typename T>
    const T* upload(const std::vector<T>& v) {
        if (v.empty()) return nullptr;
        T* p = nullptr;
        CUDA_CHECK(cudaMalloc(&p, v.size() * sizeof(T)));
        CUDA_CHECK(cudaMemcpy(p, v.data(), v.size() * sizeof(T), cudaMemcpyHostToDevice));
        ptrs.push_back(p);
        return p;
    }

    QLinearDev upload_ql(const QLinearHost& h) {
        QLinearDev q{};
        q.out_dim = h.out_dim;
        q.in_dim = h.in_dim;
        q.act_is_i8 = h.act_is_i8;
        q.act_rshift = h.act_rshift;
        q.w_q = upload(h.w_q);

        // Pre-pack [ceil(in_dim/4), out_dim] int32 words so warp lanes (o = lane + 32*m) perform 100% coalesced loads
        uint32_t k4 = (h.in_dim + 3U) >> 2;
        std::vector<int32_t> packed(static_cast<size_t>(k4) * h.out_dim, 0);
        for (uint32_t o = 0; o < h.out_dim; ++o) {
            for (uint32_t j = 0; j < k4; ++j) {
                uint32_t v = 0;
                for (uint32_t t = 0; t < 4U; ++t) {
                    uint32_t idx = (j << 2) + t;
                    uint8_t b = (idx < h.in_dim)
                        ? static_cast<uint8_t>(h.w_q[static_cast<size_t>(o) * h.in_dim + idx])
                        : 0U;
                    v |= (static_cast<uint32_t>(b) << (t << 3));
                }
                packed[static_cast<size_t>(j) * h.out_dim + o] = static_cast<int32_t>(v);
            }
        }
        q.w_q_k4 = upload(packed);
        q.mul = upload(h.mul);
        q.b_q = upload(h.b_q);
        return q;
    }

    explicit DeviceModelOwner(const IntHydraModelHost& m) {
        d.num_layers = m.num_layers;
        d.ffn_mult = m.ffn_mult;
        d.d_model = m.d_model;
        d.d_inner = m.d_inner;
        d.d_state = m.d_state;
        d.dt_rank = m.dt_rank;
        d.d_conv = m.d_conv;
        d.K = m.K;
        d.vocab_size = m.vocab_size;
        d.ent_gate_thresh_q8 = m.ent_gate_thresh_q8;
        d.msb_first = m.msb_first;
        d.has_zero_head = m.has_zero_head;
        d.has_low16_head = m.has_low16_head;
        d.has_ent_gate = m.has_ent_gate;
        d.shared_low16_gate = m.shared_low16_gate;

        d.byte_embed_q10 = upload(m.byte_embed_q10);
        d.bos_embed_q10 = upload(m.bos_embed_q10);
        d.chunk_proj = upload_ql(m.chunk_proj);

        h_blocks.resize(m.num_layers);
        for (uint32_t l = 0; l < m.num_layers; ++l) {
            const MambaBlockHost& b = m.blocks[l];
            MambaBlockDev& bd = h_blocks[l];
            bd.ln1_g = upload(b.ln1_g);
            bd.ln1_b = upload(b.ln1_b);
            bd.in_proj = upload_ql(b.in_proj);
            bd.conv_w_q = upload(b.conv_w_q);
            bd.conv_mul = upload(b.conv_mul);
            bd.conv_b_q = upload(b.conv_b_q);
            bd.x_proj = upload_ql(b.x_proj);
            bd.dt_proj = upload_ql(b.dt_proj);
            bd.A_neg_q10 = upload(b.A_neg_q10);
            bd.D_q10 = upload(b.D_q10);
            bd.out_proj = upload_ql(b.out_proj);
            if (m.ffn_mult > 0) {
                bd.ln2_g = upload(b.ln2_g);
                bd.ln2_b = upload(b.ln2_b);
                bd.ff1 = upload_ql(b.ff1);
                bd.ff2 = upload_ql(b.ff2);
            } else {
                bd.ln2_g = nullptr;
                bd.ln2_b = nullptr;
                bd.ff1 = QLinearDev{};
                bd.ff2 = QLinearDev{};
            }
        }
        d.blocks = upload(h_blocks);
        d.bnorm_g = upload(m.bnorm_g);
        d.bnorm_b = upload(m.bnorm_b);

        for (uint32_t k = 0; k < m.K; ++k) {
            d.head_fc1[k] = upload_ql(m.head_fc1[k]);
            d.head_fc2[k] = upload_ql(m.head_fc2[k]);
        }
        if (m.has_zero_head) {
            d.zero_fc1 = upload_ql(m.zero_fc1);
            d.zero_fc2 = upload_ql(m.zero_fc2);
        }
        if (m.shared_low16_gate) {
            if (m.has_low16_head || m.has_ent_gate) d.low16_gate_fc1 = upload_ql(m.low16_gate_fc1);
            if (m.has_low16_head) d.low16_fc2 = upload_ql(m.low16_fc2);
            if (m.has_ent_gate) d.gate_fc2 = upload_ql(m.gate_fc2);
        } else {
            if (m.has_low16_head) {
                d.low16_fc1 = upload_ql(m.low16_fc1);
                d.low16_fc2 = upload_ql(m.low16_fc2);
            }
            if (m.has_ent_gate) {
                d.gate_fc1 = upload_ql(m.gate_fc1);
                d.gate_fc2 = upload_ql(m.gate_fc2);
            }
        }

        d.silu_lut = upload(m.silu_lut);
        d.gelu_lut = upload(m.gelu_lut);
        d.softplus_lut = upload(m.softplus_lut);
        d.exp_neg_lut = upload(m.exp_neg_lut);
        d.sm_exp_lut = upload(m.sm_exp_lut);
    }

    ~DeviceModelOwner() {
        for (void* p : ptrs) cudaFree(p);
    }
};

// Warp-cooperative QLinear with 100% coalesced packed-4 weight loads (ql.w_q_k4):
// x is in __shared__, out is in __shared__, s_xq[1024] is 4-byte-aligned scratch
__device__ static inline void warp_qlinear_row(
    const QLinearDev& ql,
    const int16_t* s_x,
    int16_t* s_out,
    int8_t* s_xq,
    int lane
) {
    const uint32_t k4 = (ql.in_dim + 3U) >> 2;
    const uint32_t in_pad = k4 << 2;
    if (ql.act_is_i8) {
        for (uint32_t j = static_cast<uint32_t>(lane); j < in_pad; j += 32U) {
            s_xq[j] = (j < ql.in_dim)
                ? clamp_i8_sym(q_shift_round(static_cast<int64_t>(s_x[j]), static_cast<int>(ql.act_rshift)))
                : static_cast<int8_t>(0);
        }
        __syncwarp();
        const int* x4 = reinterpret_cast<const int*>(s_xq);
        for (uint32_t o = static_cast<uint32_t>(lane); o < ql.out_dim; o += 32U) {
            int32_t acc32 = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
            for (uint32_t j = 0; j < k4; ++j) {
                int w4 = __ldg(ql.w_q_k4 + static_cast<size_t>(j) * ql.out_dim + o);
                acc32 = __dp4a(x4[j], w4, acc32);
            }
#else
            const int8_t* wrow = ql.w_q + static_cast<size_t>(o) * ql.in_dim;
            for (uint32_t j = 0; j < ql.in_dim; ++j) {
                acc32 += static_cast<int32_t>(s_xq[j]) * static_cast<int32_t>(wrow[j]);
            }
#endif
            int64_t scaled = q_shift_round(static_cast<int64_t>(acc32) * static_cast<int64_t>(__ldg(ql.mul + o)), REQ_SHIFT)
                           + static_cast<int64_t>(__ldg(ql.b_q + o));
            s_out[o] = clamp_i16(scaled);
        }
    } else {
        const uint32_t k4_full = ql.in_dim >> 2;
        for (uint32_t o = static_cast<uint32_t>(lane); o < ql.out_dim; o += 32U) {
            int64_t acc = 0;
            for (uint32_t j = 0; j < k4_full; ++j) {
                uint32_t w4 = static_cast<uint32_t>(__ldg(ql.w_q_k4 + static_cast<size_t>(j) * ql.out_dim + o));
                uint32_t base = j << 2;
                int32_t w0 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4)));
                int32_t w1 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4 >> 8)));
                int32_t w2 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4 >> 16)));
                int32_t w3 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4 >> 24)));
                acc += static_cast<int64_t>(s_x[base + 0]) * w0
                     + static_cast<int64_t>(s_x[base + 1]) * w1
                     + static_cast<int64_t>(s_x[base + 2]) * w2
                     + static_cast<int64_t>(s_x[base + 3]) * w3;
            }
            for (uint32_t j = (k4_full << 2); j < ql.in_dim; ++j) {
                acc += static_cast<int64_t>(s_x[j]) * static_cast<int64_t>(__ldg(ql.w_q + static_cast<size_t>(o) * ql.in_dim + j));
            }
            int64_t scaled = q_shift_round(acc * static_cast<int64_t>(__ldg(ql.mul + o)), REQ_SHIFT)
                           + static_cast<int64_t>(__ldg(ql.b_q + o));
            s_out[o] = clamp_i16(scaled);
        }
    }
    __syncwarp();
}

// Warp-parallel 256-way cumulative integer CDF (100% bit-identical to ih::int_cdf_from_logits)
__device__ static inline void warp_build_cdf256(
    const int16_t* s_logits,
    const uint32_t* sm_lut,
    uint32_t* s_w,
    uint32_t* s_cdf,
    uint64_t* s_lane_pref,
    int lane
) {
    // 1. Warp max reduction across 256 int16 logits (8 per lane)
    int32_t lmax = static_cast<int32_t>(s_logits[lane * 8]);
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        int32_t v = static_cast<int32_t>(s_logits[lane * 8 + i]);
        if (v > lmax) lmax = v;
    }
    for (int off = 16; off > 0; off >>= 1) {
        int32_t other = __shfl_down_sync(0xFFFFFFFFU, lmax, off);
        if (other > lmax) lmax = other;
    }
    int64_t max_z = static_cast<int64_t>(__shfl_sync(0xFFFFFFFFU, lmax, 0));

    // 2. Lookup exp weights & local 8-element sum
    uint64_t lsum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane * 8 + i;
        int64_t d = max_z - static_cast<int64_t>(s_logits[idx]);
        if (d < 0) d = 0;
        if (d >= SM_EXP_LEN) d = SM_EXP_LEN - 1;
        uint32_t wi = sm_lut[d];
        s_w[idx] = wi;
        lsum += static_cast<uint64_t>(wi);
    }
    s_lane_pref[lane] = lsum;
    __syncwarp();

    // 3. Exact uint64 prefix sum over 32 lane totals on lane 0 (strictly deterministic)
    if (lane == 0) {
        uint64_t running = 0;
        for (int l = 0; l < 32; ++l) {
            uint64_t v = s_lane_pref[l];
            s_lane_pref[l] = running;
            running += v;
        }
        s_lane_pref[32] = running; // Total S
        s_cdf[256] = RANS_M;
    }
    __syncwarp();

    // 4. Parallel cumulative CDF write (8 entries per lane)
    uint64_t S = s_lane_pref[32];
    uint64_t P = s_lane_pref[lane];
    constexpr uint64_t FREE_W = static_cast<uint64_t>(RANS_M - 256U);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t idx = static_cast<uint32_t>(lane * 8 + i);
        s_cdf[idx] = idx + static_cast<uint32_t>((FREE_W * P) / S);
        P += static_cast<uint64_t>(s_w[idx]);
    }
    __syncwarp();
}

// Warp-parallel 1-step 256-way symbol search (replaces 256-iteration linear scan!)
__device__ static inline uint32_t warp_find_symbol256(
    const uint32_t* s_cdf,
    uint32_t slot,
    uint32_t* s_found,
    int lane
) {
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t idx = static_cast<uint32_t>(lane * 8 + i);
        if (s_cdf[idx] <= slot && slot < s_cdf[idx + 1]) {
            *s_found = idx;
        }
    }
    __syncwarp();
    return *s_found;
}

__device__ static inline int64_t warp_sum_i64(int64_t val) {
    long long v = static_cast<long long>(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    }
    return static_cast<int64_t>(__shfl_sync(0xFFFFFFFFU, v, 0));
}

__device__ static inline uint64_t warp_sum_u64(uint64_t val) {
    unsigned long long v = static_cast<unsigned long long>(val);
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFU, v, off);
    }
    return static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFU, v, 0));
}

// Fast exact warp-cooperative single-symbol CDF for ENCODE (2 divisions instead of 256, zero SMEM!)
// Bit-identical to warp_build_cdf256 + indexing cdf[sym] / cdf[sym+1].
__device__ static inline void warp_cdf256_sym(
    const int16_t* s_logits,
    const uint32_t* sm_lut,
    uint32_t sym,
    int lane,
    uint32_t& start_out,
    uint32_t& freq_out
) {
    int32_t lmax = static_cast<int32_t>(s_logits[lane * 8]);
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        int32_t v = static_cast<int32_t>(s_logits[lane * 8 + i]);
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int32_t other = __shfl_down_sync(0xFFFFFFFFU, lmax, off);
        if (other > lmax) lmax = other;
    }
    int64_t max_z = static_cast<int64_t>(__shfl_sync(0xFFFFFFFFU, lmax, 0));

    uint64_t lsum = 0;
    uint64_t lpref = 0;
    uint64_t lwsym = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        uint32_t idx = static_cast<uint32_t>(lane * 8 + i);
        int64_t d = max_z - static_cast<int64_t>(s_logits[idx]);
        if (d < 0) d = 0;
        if (d >= SM_EXP_LEN) d = SM_EXP_LEN - 1;
        uint64_t wi = static_cast<uint64_t>(__ldg(sm_lut + d));
        lsum += wi;
        if (idx < sym) lpref += wi;
        else if (idx == sym) lwsym = wi;
    }
    uint64_t S = warp_sum_u64(lsum);
    uint64_t P_sym = warp_sum_u64(lpref);
    uint64_t w_sym = warp_sum_u64(lwsym);
    if (lane == 0) {
        constexpr uint64_t FREE_W = static_cast<uint64_t>(RANS_M - 256U);
        uint32_t st = sym + static_cast<uint32_t>((FREE_W * P_sym) / S);
        uint32_t en = (sym == 255U) ? RANS_M : ((sym + 1U) + static_cast<uint32_t>((FREE_W * (P_sym + w_sym)) / S));
        start_out = st;
        freq_out = en - st;
    }
}

// Register-only warp-parallel 256-way lazy CDF decode:
// 5-step warp Hillis-Steele uint64 scan + 1 parallel division per lane + 3-step unrolled register binary search
// on the single winning lane (4 sequential divisions vs 256, zero SMEM, zero stack frame!).
// 100% bit-identical to warp_build_cdf256 + warp_find_symbol256 for all slots in [0..65535].
__device__ static inline void warp_decode_cdf256_lazy(
    const int16_t* s_logits,
    const uint32_t* sm_lut,
    uint32_t slot,
    int lane,
    uint32_t& sym_out,
    uint32_t& start_out,
    uint32_t& freq_out
) {
    int32_t lmax = static_cast<int32_t>(s_logits[lane * 8]);
    #pragma unroll
    for (int i = 1; i < 8; ++i) {
        int32_t v = static_cast<int32_t>(s_logits[lane * 8 + i]);
        if (v > lmax) lmax = v;
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        int32_t other = __shfl_down_sync(0xFFFFFFFFU, lmax, off);
        if (other > lmax) lmax = other;
    }
    int64_t max_z = static_cast<int64_t>(__shfl_sync(0xFFFFFFFFU, lmax, 0));

    uint32_t w_loc[8];
    uint64_t lsum = 0;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int idx = lane * 8 + i;
        int64_t d = max_z - static_cast<int64_t>(s_logits[idx]);
        if (d < 0) d = 0;
        if (d >= SM_EXP_LEN) d = SM_EXP_LEN - 1;
        uint32_t wi = __ldg(sm_lut + d);
        w_loc[i] = wi;
        lsum += static_cast<uint64_t>(wi);
    }

    uint64_t incl = lsum;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        unsigned long long prev = __shfl_up_sync(0xFFFFFFFFU, static_cast<unsigned long long>(incl), off);
        if (lane >= off) incl += static_cast<uint64_t>(prev);
    }
    uint64_t S = static_cast<uint64_t>(__shfl_sync(0xFFFFFFFFU, static_cast<unsigned long long>(incl), 31));
    uint64_t lane_P0 = incl - lsum;

    constexpr uint64_t FREE_W = static_cast<uint64_t>(RANS_M - 256U);
    uint32_t base_sym = static_cast<uint32_t>(lane * 8);
    uint32_t c_lo = base_sym + static_cast<uint32_t>((FREE_W * lane_P0) / S);
    uint32_t c_hi_next = __shfl_down_sync(0xFFFFFFFFU, c_lo, 1);
    uint32_t c_hi = (lane == 31) ? RANS_M : c_hi_next;

    uint32_t win_mask = __ballot_sync(0xFFFFFFFFU, (c_lo <= slot) && (slot < c_hi));
    int win_lane = __ffs(static_cast<int>(win_mask)) - 1;

    uint32_t sym = 0, st = 0, fr = 0;
    if (lane == win_lane) {
        uint32_t lo = 0U;
        uint64_t p_lo = lane_P0;
        uint32_t lo_c = c_lo;
        uint32_t hi_c = c_hi;

        uint64_t p4 = p_lo + static_cast<uint64_t>(w_loc[0]) + static_cast<uint64_t>(w_loc[1])
                    + static_cast<uint64_t>(w_loc[2]) + static_cast<uint64_t>(w_loc[3]);
        uint32_t c4 = (base_sym + 4U) + static_cast<uint32_t>((FREE_W * p4) / S);
        if (c4 <= slot) { lo = 4U; p_lo = p4; lo_c = c4; } else { hi_c = c4; }

        uint64_t p2 = p_lo + ((lo == 0U)
            ? (static_cast<uint64_t>(w_loc[0]) + static_cast<uint64_t>(w_loc[1]))
            : (static_cast<uint64_t>(w_loc[4]) + static_cast<uint64_t>(w_loc[5])));
        uint32_t c2 = (base_sym + lo + 2U) + static_cast<uint32_t>((FREE_W * p2) / S);
        if (c2 <= slot) { lo += 2U; p_lo = p2; lo_c = c2; } else { hi_c = c2; }

        uint32_t w_step = (lo == 0U) ? w_loc[0]
                        : ((lo == 2U) ? w_loc[2]
                        : ((lo == 4U) ? w_loc[4] : w_loc[6]));
        uint64_t p1 = p_lo + static_cast<uint64_t>(w_step);
        uint32_t c1 = (base_sym + lo + 1U) + static_cast<uint32_t>((FREE_W * p1) / S);
        if (c1 <= slot) { lo += 1U; lo_c = c1; } else { hi_c = c1; }

        sym = base_sym + lo;
        st = lo_c;
        fr = hi_c - lo_c;
    }
    sym_out = __shfl_sync(0xFFFFFFFFU, sym, win_lane);
    start_out = __shfl_sync(0xFFFFFFFFU, st, win_lane);
    freq_out = __shfl_sync(0xFFFFFFFFU, fr, win_lane);
}

// Lockstep multi-block warp-cooperative QLinear: loads each weight word ONCE across G active blocks!
template <uint32_t G, uint32_t STRIDE_X, uint32_t STRIDE_OUT, uint32_t STRIDE_XQ>
__device__ static inline void warp_qlinear_row_multi(
    const QLinearDev& ql,
    const int16_t* s_x_base,
    int16_t* s_out_base,
    int8_t* s_xq_base,
    uint32_t active_mask,
    int lane
) {
    if (active_mask == 0U) return;
    const uint32_t k4 = (ql.in_dim + 3U) >> 2;
    const uint32_t in_pad = k4 << 2;
    if (ql.act_is_i8) {
        const int rshift = static_cast<int>(ql.act_rshift);
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            if (active_mask & (1U << g)) {
                const int16_t* sx = s_x_base + g * STRIDE_X;
                int8_t* sxq = s_xq_base + g * STRIDE_XQ;
                for (uint32_t j = static_cast<uint32_t>(lane); j < in_pad; j += 32U) {
                    sxq[j] = (j < ql.in_dim)
                        ? clamp_i8_sym(q_shift_round(static_cast<int64_t>(sx[j]), rshift))
                        : static_cast<int8_t>(0);
                }
            }
        }
        __syncwarp();
        for (uint32_t o = static_cast<uint32_t>(lane); o < ql.out_dim; o += 32U) {
            int32_t acc[G];
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) acc[g] = 0;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
            for (uint32_t j = 0; j < k4; ++j) {
                int w4 = __ldg(ql.w_q_k4 + static_cast<size_t>(j) * ql.out_dim + o);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (active_mask & (1U << g)) {
                        const int* x4 = reinterpret_cast<const int*>(s_xq_base + g * STRIDE_XQ);
                        acc[g] = __dp4a(x4[j], w4, acc[g]);
                    }
                }
            }
#else
            const int8_t* wrow = ql.w_q + static_cast<size_t>(o) * ql.in_dim;
            for (uint32_t j = 0; j < ql.in_dim; ++j) {
                int32_t wv = static_cast<int32_t>(__ldg(wrow + j));
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (active_mask & (1U << g)) {
                        acc[g] += static_cast<int32_t>((s_xq_base + g * STRIDE_XQ)[j]) * wv;
                    }
                }
            }
#endif
            int64_t mul_o = static_cast<int64_t>(__ldg(ql.mul + o));
            int64_t b_o = static_cast<int64_t>(__ldg(ql.b_q + o));
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                if (active_mask & (1U << g)) {
                    int64_t scaled = q_shift_round(static_cast<int64_t>(acc[g]) * mul_o, REQ_SHIFT) + b_o;
                    (s_out_base + g * STRIDE_OUT)[o] = clamp_i16(scaled);
                }
            }
        }
    } else {
        const uint32_t k4_full = ql.in_dim >> 2;
        for (uint32_t o = static_cast<uint32_t>(lane); o < ql.out_dim; o += 32U) {
            int64_t acc[G];
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) acc[g] = 0;
            for (uint32_t j = 0; j < k4_full; ++j) {
                uint32_t w4 = static_cast<uint32_t>(__ldg(ql.w_q_k4 + static_cast<size_t>(j) * ql.out_dim + o));
                uint32_t base = j << 2;
                int32_t w0 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4)));
                int32_t w1 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4 >> 8)));
                int32_t w2 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4 >> 16)));
                int32_t w3 = static_cast<int32_t>(static_cast<int8_t>(static_cast<uint8_t>(w4 >> 24)));
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (active_mask & (1U << g)) {
                        const int16_t* sx = s_x_base + g * STRIDE_X;
                        acc[g] += static_cast<int64_t>(sx[base + 0]) * w0
                                + static_cast<int64_t>(sx[base + 1]) * w1
                                + static_cast<int64_t>(sx[base + 2]) * w2
                                + static_cast<int64_t>(sx[base + 3]) * w3;
                    }
                }
            }
            for (uint32_t j = (k4_full << 2); j < ql.in_dim; ++j) {
                int64_t wv = static_cast<int64_t>(__ldg(ql.w_q + static_cast<size_t>(o) * ql.in_dim + j));
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (active_mask & (1U << g)) {
                        acc[g] += static_cast<int64_t>((s_x_base + g * STRIDE_X)[j]) * wv;
                    }
                }
            }
            int64_t mul_o = static_cast<int64_t>(__ldg(ql.mul + o));
            int64_t b_o = static_cast<int64_t>(__ldg(ql.b_q + o));
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                if (active_mask & (1U << g)) {
                    int64_t scaled = q_shift_round(acc[g] * mul_o, REQ_SHIFT) + b_o;
                    (s_out_base + g * STRIDE_OUT)[o] = clamp_i16(scaled);
                }
            }
        }
    }
    __syncwarp();
}

// Warp-parallel exact integer LayerNorm (0-byte stack frame; bit-identical to ih::int_layernorm_row!)
__device__ static inline void warp_layernorm_row(
    const int16_t* x,
    const int16_t* g,
    const int16_t* b,
    int16_t* out,
    uint32_t D,
    int lane
) {
    int log2_d = 0;
    while ((1U << log2_d) < D) ++log2_d;

    int64_t lsum = 0;
    for (uint32_t i = static_cast<uint32_t>(lane); i < D; i += 32U) {
        lsum += static_cast<int64_t>(x[i]);
    }
    int64_t sum_x = warp_sum_i64(lsum);
    int64_t mean = q_shift_round(sum_x, log2_d);

    int64_t lvar = 0;
    for (uint32_t i = static_cast<uint32_t>(lane); i < D; i += 32U) {
        int64_t di = static_cast<int64_t>(x[i]) - mean;
        lvar += di * di;
    }
    int64_t var_sum = warp_sum_i64(lvar);
    int64_t var = var_sum >> log2_d;

    long long std_ll = 0;
    if (lane == 0) {
        int64_t s = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(var + LN_EPS_Q20)));
        if (s < 1) s = 1;
        std_ll = static_cast<long long>(s);
    }
    int64_t std_v = static_cast<int64_t>(__shfl_sync(0xFFFFFFFFU, std_ll, 0));

    for (uint32_t i = static_cast<uint32_t>(lane); i < D; i += 32U) {
        int64_t di = static_cast<int64_t>(x[i]) - mean;
        int64_t z = (di * (1LL << Q_ACT)) / std_v;
        int64_t val = q_shift_round(z * static_cast<int64_t>(__ldg(g + i)), Q_ACT)
                    + static_cast<int64_t>(__ldg(b + i));
        out[i] = clamp_i16(val);
    }
    __syncwarp();
}

// ── PREFILL ENCODE KERNELS (Parallel across ALL blocks x timesteps!) ──

// 1. Coalesced word-order transform + shifted embedding gather (grid=(n_blocks, max_nw), block=D; zero cudaMemset!)
__global__ void ker_prepare_words_and_embeds(
    IntHydraModelDev m,
    const uint8_t* __restrict__ raw_in,
    const uint32_t* __restrict__ blk_word_offs,
    const uint32_t* __restrict__ blk_nwords,
    uint32_t n_blocks,
    uint8_t* __restrict__ words_m_out,
    int16_t* __restrict__ chunk_in_out
) {
    uint32_t b = blockIdx.x;
    uint32_t t = blockIdx.y;
    uint32_t d = threadIdx.x;
    if (b >= n_blocks || d >= m.d_model) return;
    uint32_t nw = blk_nwords[b];
    if (t >= nw) return;

    uint32_t widx = blk_word_offs[b] + t;
    const uint8_t* src = raw_in + static_cast<size_t>(widx) * 4;
    uint8_t w0, w1, w2, w3;
    if (m.msb_first) {
        w0 = src[3]; w1 = src[2]; w2 = src[1]; w3 = src[0];
    } else {
        w0 = src[0]; w1 = src[1]; w2 = src[2]; w3 = src[3];
    }
    if (d == 0) {
        uint8_t* dst = words_m_out + static_cast<size_t>(widx) * 4;
        dst[0] = w0; dst[1] = w1; dst[2] = w2; dst[3] = w3;
    }

    const uint32_t D = m.d_model;
    if (t == 0) {
        int16_t* c0 = chunk_in_out + static_cast<size_t>(widx) * (4 * D);
        c0[0 * D + d] = 0;
        c0[1 * D + d] = 0;
        c0[2 * D + d] = 0;
        c0[3 * D + d] = 0;
    }
    if (t + 1 < nw) {
        int16_t* cdst = chunk_in_out + static_cast<size_t>(widx + 1) * (4 * D);
        cdst[0 * D + d] = __ldg(m.byte_embed_q10 + static_cast<size_t>(w0) * D + d);
        cdst[1 * D + d] = __ldg(m.byte_embed_q10 + static_cast<size_t>(w1) * D + d);
        cdst[2 * D + d] = __ldg(m.byte_embed_q10 + static_cast<size_t>(w2) * D + d);
        cdst[3 * D + d] = __ldg(m.byte_embed_q10 + static_cast<size_t>(w3) * D + d);
    }
}

// 2. Shared-Memory Tiled, Bank-Conflict-Free Associative Integer GEMM kernels:
//    [M, in_dim] x [out_dim, in_dim]^T -> [M, out_dim]
//    BM=32, BN=32, BK=32, block=(32, 8) -> 4 outputs/thread, 100% coalesced X/W/Out, hardware __dp4a for W8A8.
//    Integer addition is strictly associative -> bit-identical to CPU across any M, in_dim, out_dim!
__global__ void ker_qlinear_batch_i8(
    QLinearDev ql,
    const int16_t* __restrict__ X,
    int16_t* __restrict__ Out,
    uint32_t M
) {
    constexpr uint32_t BM = 32;
    constexpr uint32_t BN = 32;
    constexpr uint32_t BK = 32;
    __shared__ alignas(4) int8_t s_X[BM][BK + 4]; // +4B pad: 4B-aligned rows, zero bank conflicts
    __shared__ alignas(4) int8_t s_W[BN][BK + 4];

    const uint32_t row0 = blockIdx.x * BM;
    const uint32_t col0 = blockIdx.y * BN;
    const uint32_t tx = threadIdx.x; // 0..31
    const uint32_t ty = threadIdx.y; // 0..7
    const int rshift = static_cast<int>(ql.act_rshift);

    int32_t acc[4] = {0, 0, 0, 0};

    for (uint32_t k0 = 0; k0 < ql.in_dim; k0 += BK) {
        const uint32_t gk = k0 + tx;
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            uint32_t r = ty + (p << 3);
            uint32_t gr = row0 + r;
            if (gr < M && gk < ql.in_dim) {
                int16_t xv = X[static_cast<size_t>(gr) * ql.in_dim + gk];
                s_X[r][tx] = clamp_i8_sym(q_shift_round(static_cast<int64_t>(xv), rshift));
            } else {
                s_X[r][tx] = 0;
            }
            uint32_t gn = col0 + r;
            s_W[r][tx] = (gn < ql.out_dim && gk < ql.in_dim)
                ? __ldg(ql.w_q + static_cast<size_t>(gn) * ql.in_dim + gk)
                : static_cast<int8_t>(0);
        }
        __syncthreads();

        const int* w4 = reinterpret_cast<const int*>(s_W[tx]);
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            const int* x4 = reinterpret_cast<const int*>(s_X[ty + (p << 3)]);
            int32_t a = acc[p];
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 610)
            #pragma unroll
            for (uint32_t j = 0; j < (BK >> 2); ++j) {
                a = __dp4a(x4[j], w4[j], a);
            }
#else
            const int8_t* xb = s_X[ty + (p << 3)];
            const int8_t* wb = s_W[tx];
            #pragma unroll
            for (uint32_t j = 0; j < BK; ++j) {
                a += static_cast<int32_t>(xb[j]) * static_cast<int32_t>(wb[j]);
            }
#endif
            acc[p] = a;
        }
        __syncthreads();
    }

    const uint32_t col = col0 + tx;
    if (col < ql.out_dim) {
        const int64_t mul_c = static_cast<int64_t>(__ldg(ql.mul + col));
        const int64_t b_c = static_cast<int64_t>(__ldg(ql.b_q + col));
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            uint32_t row = row0 + ty + (p << 3);
            if (row < M) {
                int64_t scaled = q_shift_round(static_cast<int64_t>(acc[p]) * mul_c, REQ_SHIFT) + b_c;
                Out[static_cast<size_t>(row) * ql.out_dim + col] = clamp_i16(scaled);
            }
        }
    }
}

// Exact INT8 Tensor Core (WMMA s8 x s8 -> s32, 16x16x16) Tiled Integer GEMM for sm_75+!
// BM=64, BN=64, BK=32, 4 warps (128 threads), 2x2 warp grid (each warp owns a 32x32 output tile).
// Integer s8*s8 -> s32 accumulation over in_dim <= 1024 has zero overflow & exact associativity ->
// 100% bit-identical to CPU scalar/AVX2/VNNI and GPU __dp4a!
__global__ void ker_qlinear_batch_i8_wmma(
    QLinearDev ql,
    const int16_t* __restrict__ X,
    int16_t* __restrict__ Out,
    uint32_t M
) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 750)
    using namespace nvcuda;
    constexpr uint32_t BM = 64;
    constexpr uint32_t BN = 64;
    constexpr uint32_t BK = 32;
    constexpr uint32_t LDK = 32; // Split into 2 K=16 sub-tiles with stride 32 -> every WMMA pointer is 32B-aligned!

    __shared__ alignas(32) union {
        struct {
            alignas(32) signed char X[2][BM][LDK]; // 2 * 64 * 32 = 4096 B
            alignas(32) signed char W[2][BN][LDK]; // 2 * 64 * 32 = 4096 B
        } ab;
        alignas(32) int32_t C[BM][BN];             // 64 * 64 * 4 = 16384 B
    } smem;

    const uint32_t row0 = blockIdx.x * BM;
    const uint32_t col0 = blockIdx.y * BN;
    const uint32_t tid = threadIdx.x; // 0..127
    const uint32_t wid = tid >> 5;    // 0..3
    const uint32_t wm = wid >> 1;     // 0..1
    const uint32_t wn = wid & 1U;     // 0..1
    const uint32_t tx = tid & 31U;    // 0..31 (along K)
    const uint32_t kh_t = tx >> 4;    // 0 or 1 (which K=16 sub-tile)
    const uint32_t kl_t = tx & 15U;   // 0..15
    const uint32_t ty = tid >> 5;     // 0..3
    const int rshift = static_cast<int>(ql.act_rshift);

    wmma::fragment<wmma::accumulator, 16, 16, 16, int> c_frag[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::fill_fragment(c_frag[i][j], 0);
        }
    }

    for (uint32_t k0 = 0; k0 < ql.in_dim; k0 += BK) {
        const uint32_t gk = k0 + tx;
        #pragma unroll
        for (uint32_t p = 0; p < 16U; ++p) {
            uint32_t r = (p << 2) + ty;
            uint32_t gr = row0 + r;
            if (gr < M && gk < ql.in_dim) {
                int16_t xv = X[static_cast<size_t>(gr) * ql.in_dim + gk];
                smem.ab.X[kh_t][r][kl_t] = static_cast<signed char>(clamp_i8_sym(q_shift_round(static_cast<int64_t>(xv), rshift)));
            } else {
                smem.ab.X[kh_t][r][kl_t] = 0;
            }
            uint32_t gn = col0 + r;
            smem.ab.W[kh_t][r][kl_t] = (gn < ql.out_dim && gk < ql.in_dim)
                ? static_cast<signed char>(__ldg(ql.w_q + static_cast<size_t>(gn) * ql.in_dim + gk))
                : static_cast<signed char>(0);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t kh = 0; kh < 2U; ++kh) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, signed char, wmma::row_major> a_frag[2];
            wmma::fragment<wmma::matrix_b, 16, 16, 16, signed char, wmma::col_major> b_frag[2];
            wmma::load_matrix_sync(a_frag[0], &smem.ab.X[kh][wm * 32U + 0U][0], LDK);
            wmma::load_matrix_sync(a_frag[1], &smem.ab.X[kh][wm * 32U + 16U][0], LDK);
            wmma::load_matrix_sync(b_frag[0], &smem.ab.W[kh][wn * 32U + 0U][0], LDK);
            wmma::load_matrix_sync(b_frag[1], &smem.ab.W[kh][wn * 32U + 16U][0], LDK);
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    wmma::mma_sync(c_frag[i][j], a_frag[i], b_frag[j], c_frag[i][j]);
                }
            }
        }
        __syncthreads();
    }

    // Store 64x64 int32 tile into unioned 32B-aligned SMEM, then cooperatively requantize & write coalesced outputs
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            wmma::store_matrix_sync(&smem.C[wm * 32U + i * 16U][wn * 32U + j * 16U], c_frag[i][j], BN, wmma::mem_row_major);
        }
    }
    __syncthreads();

    for (uint32_t idx = tid; idx < BM * BN; idx += 128U) {
        uint32_t lr = idx >> 6;
        uint32_t lc = idx & 63U;
        uint32_t gr = row0 + lr;
        uint32_t gc = col0 + lc;
        if (gr < M && gc < ql.out_dim) {
            int64_t acc64 = static_cast<int64_t>(smem.C[lr][lc]);
            int64_t scaled = q_shift_round(acc64 * static_cast<int64_t>(__ldg(ql.mul + gc)), REQ_SHIFT)
                           + static_cast<int64_t>(__ldg(ql.b_q + gc));
            Out[static_cast<size_t>(gr) * ql.out_dim + gc] = clamp_i16(scaled);
        }
    }
#else
    (void)ql; (void)X; (void)Out; (void)M;
    __trap(); // Guard: never silently no-op if launched on a < sm_75 binary image
#endif
}

__global__ void ker_qlinear_batch_i16(
    QLinearDev ql,
    const int16_t* __restrict__ X,
    int16_t* __restrict__ Out,
    uint32_t M
) {
    constexpr uint32_t BM = 32;
    constexpr uint32_t BN = 32;
    constexpr uint32_t BK = 32;
    __shared__ int16_t s_X[BM][BK + 2];
    __shared__ int8_t s_W[BN][BK + 4];

    const uint32_t row0 = blockIdx.x * BM;
    const uint32_t col0 = blockIdx.y * BN;
    const uint32_t tx = threadIdx.x;
    const uint32_t ty = threadIdx.y;

    int64_t acc[4] = {0, 0, 0, 0};

    for (uint32_t k0 = 0; k0 < ql.in_dim; k0 += BK) {
        const uint32_t gk = k0 + tx;
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            uint32_t r = ty + (p << 3);
            uint32_t gr = row0 + r;
            s_X[r][tx] = (gr < M && gk < ql.in_dim)
                ? X[static_cast<size_t>(gr) * ql.in_dim + gk]
                : static_cast<int16_t>(0);
            uint32_t gn = col0 + r;
            s_W[r][tx] = (gn < ql.out_dim && gk < ql.in_dim)
                ? __ldg(ql.w_q + static_cast<size_t>(gn) * ql.in_dim + gk)
                : static_cast<int8_t>(0);
        }
        __syncthreads();

        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            const int16_t* xr = s_X[ty + (p << 3)];
            const int8_t* wr = s_W[tx];
            int64_t a = acc[p];
            #pragma unroll
            for (uint32_t j = 0; j < BK; ++j) {
                a += static_cast<int64_t>(xr[j]) * static_cast<int64_t>(wr[j]);
            }
            acc[p] = a;
        }
        __syncthreads();
    }

    const uint32_t col = col0 + tx;
    if (col < ql.out_dim) {
        const int64_t mul_c = static_cast<int64_t>(__ldg(ql.mul + col));
        const int64_t b_c = static_cast<int64_t>(__ldg(ql.b_q + col));
        #pragma unroll
        for (uint32_t p = 0; p < 4U; ++p) {
            uint32_t row = row0 + ty + (p << 3);
            if (row < M) {
                int64_t scaled = q_shift_round(acc[p] * mul_c, REQ_SHIFT) + b_c;
                Out[static_cast<size_t>(row) * ql.out_dim + col] = clamp_i16(scaled);
            }
        }
    }
}

// Overwrite position t==0 of each block in x_seq with bos_embed_q10
__global__ void ker_insert_bos(
    const int16_t* bos_embed,
    const uint32_t* blk_word_offs,
    uint32_t n_blocks,
    uint32_t D,
    int16_t* x_seq
) {
    uint32_t b = blockIdx.x;
    uint32_t d = threadIdx.x;
    if (b >= n_blocks || d >= D) return;
    x_seq[static_cast<size_t>(blk_word_offs[b]) * D + d] = bos_embed[d];
}

// 3. Coalesced Warp-Per-Row Integer LayerNorm across M rows (4 warps/block, 0-byte stack frame!)
__global__ void ker_layernorm_batch(
    const int16_t* __restrict__ X,
    const int16_t* __restrict__ g,
    const int16_t* __restrict__ b,
    int16_t* __restrict__ Out,
    uint32_t M,
    uint32_t D
) {
    uint32_t row = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int lane = static_cast<int>(threadIdx.x & 31U);
    if (row >= M) return;
    warp_layernorm_row(X + static_cast<size_t>(row) * D, g, b, Out + static_cast<size_t>(row) * D, D, lane);
}

// 4. Parallel Causal Conv1D + SiLU across (block, t, ed) for layer `blk`
__global__ void ker_conv1d_silu_prefill(
    MambaBlockDev blk,
    const int16_t* silu_lut,
    uint32_t d_inner,
    uint32_t d_conv,
    const int16_t* xz_seq,   // [total_words, 2*ED]
    const uint32_t* blk_word_offs,
    const uint32_t* blk_nwords,
    uint32_t n_blocks,
    int16_t* xs_seq,         // [total_words, ED]
    int16_t* zs_seq          // [total_words, ED]
) {
    // n_blocks on blockIdx.x (up to 2^31-1); timestep t on blockIdx.y (<= 65535)
    uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    uint32_t nw = blk_nwords[b];
    uint32_t ed = threadIdx.x;
    uint32_t t = blockIdx.y;
    if (t >= nw || ed >= d_inner) return;

    uint32_t base_w = blk_word_offs[b];
    uint32_t widx = base_w + t;
    const int8_t* cw = blk.conv_w_q + static_cast<size_t>(ed) * d_conv;
    int64_t acc = 0;
    for (uint32_t tap = 0; tap < d_conv; ++tap) {
        int src_t = static_cast<int>(t) - static_cast<int>(d_conv - 1 - tap);
        int16_t xv = (src_t >= 0) ? xz_seq[static_cast<size_t>(base_w + src_t) * (2 * d_inner) + ed] : 0;
        acc += static_cast<int64_t>(xv) * static_cast<int64_t>(cw[tap]);
    }
    int16_t xc = clamp_i16(q_shift_round(acc * static_cast<int64_t>(blk.conv_mul[ed]), REQ_SHIFT) + static_cast<int64_t>(blk.conv_b_q[ed]));
    int16_t zv = xz_seq[static_cast<size_t>(widx) * (2 * d_inner) + d_inner + ed];
    xs_seq[static_cast<size_t>(widx) * d_inner + ed] = lut_silu(xc, silu_lut);
    zs_seq[static_cast<size_t>(widx) * d_inner + ed] = lut_silu(zv, silu_lut);
}

// Extract delta slice [:, :R] from deltaBC_seq [M, R+2N] for batched dt_proj
__global__ void ker_extract_delta(
    const int16_t* deltaBC,
    int16_t* delta_out,
    uint32_t M,
    uint32_t R,
    uint32_t stride
) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    uint32_t total = M * R;
    if (idx >= total) return;
    uint32_t r = idx / R;
    uint32_t c = idx % R;
    delta_out[idx] = deltaBC[static_cast<size_t>(r) * stride + c];
}

// 5. Sequential-in-t, Massively-Parallel-in-(block, ed) Fixed-Point SSM Recurrence
//    Fast-path template for N==16 keeps all 16 int32 states purely in registers (0-byte stack frame!).
template <uint32_t FIXED_N>
__global__ void ker_ssm_scan_blocks_tpl(
    MambaBlockDev blk,
    const uint32_t* __restrict__ softplus_lut,
    const uint32_t* __restrict__ exp_neg_lut,
    uint32_t d_inner,
    uint32_t d_state,
    uint32_t dt_rank,
    const int16_t* __restrict__ xs_seq,
    const int16_t* __restrict__ zs_seq,
    const int16_t* __restrict__ deltaBC_seq,
    const int16_t* __restrict__ dt_pre_seq,
    const uint32_t* __restrict__ blk_word_offs,
    const uint32_t* __restrict__ blk_nwords,
    uint32_t n_blocks,
    int16_t* __restrict__ gated_seq
) {
    uint32_t b = blockIdx.x;
    uint32_t ed = threadIdx.x;
    if (b >= n_blocks || ed >= d_inner) return;

    const uint32_t N = (FIXED_N > 0U) ? FIXED_N : d_state;
    const uint32_t R = dt_rank;
    const uint32_t dbc_stride = R + 2 * N;
    const uint32_t base_w = blk_word_offs[b];
    const uint32_t nw = blk_nwords[b];

    constexpr uint32_t ARR_N = (FIXED_N > 0U) ? FIXED_N : 64U;
    int32_t h_reg[ARR_N];
    #pragma unroll
    for (uint32_t n = 0; n < ARR_N; ++n) {
        if (FIXED_N > 0U || n < N) h_reg[n] = 0;
    }

    const int32_t* A_row = blk.A_neg_q10 + static_cast<size_t>(ed) * N;
    const int64_t D_val = static_cast<int64_t>(__ldg(blk.D_q10 + ed));

    for (uint32_t t = 0; t < nw; ++t) {
        uint32_t widx = base_w + t;
        int64_t x_val = static_cast<int64_t>(xs_seq[static_cast<size_t>(widx) * d_inner + ed]);
        int64_t z_val = static_cast<int64_t>(zs_seq[static_cast<size_t>(widx) * d_inner + ed]);
        int64_t dt_q14 = lut_softplus(dt_pre_seq[static_cast<size_t>(widx) * d_inner + ed], softplus_lut);
        const int16_t* B_q10 = deltaBC_seq + static_cast<size_t>(widx) * dbc_stride + R;
        const int16_t* C_q10 = B_q10 + N;

        int64_t y_sum = 0;
        #pragma unroll
        for (uint32_t n = 0; n < ARR_N; ++n) {
            if (FIXED_N == 0U && n >= N) break;
            int64_t u_q12 = q_shift_round(dt_q14 * static_cast<int64_t>(__ldg(A_row + n)), 12);
            if (u_q12 < 0) u_q12 = 0;
            if (u_q12 >= EXP_NEG_LEN) u_q12 = EXP_NEG_LEN - 1;
            int64_t dA_q16 = static_cast<int64_t>(__ldg(exp_neg_lut + u_q12));
            int64_t dB_q14 = q_shift_round(dt_q14 * static_cast<int64_t>(B_q10[n]), 10);
            int64_t dBx_q16 = q_shift_round(dB_q14 * x_val, 8);
            int64_t h_raw = q_shift_round(dA_q16 * static_cast<int64_t>(h_reg[n]), 16) + dBx_q16;
            int32_t h_new = clamp_i32_sym(h_raw);
            h_reg[n] = h_new;
            y_sum += static_cast<int64_t>(h_new) * static_cast<int64_t>(C_q10[n]);
        }
        int64_t yt = q_shift_round(y_sum, 16) + q_shift_round(D_val * x_val, 10);
        int16_t y_ssm = clamp_i16(yt);
        gated_seq[static_cast<size_t>(widx) * d_inner + ed] =
            clamp_i16(q_shift_round(static_cast<int64_t>(y_ssm) * z_val, Q_ACT));
    }
}

__global__ void ker_gelu_inplace(int16_t* X, const int16_t* gelu_lut, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) X[i] = lut_gelu(X[i], gelu_lut);
}

__global__ void ker_residual_add_inplace(int16_t* x_seq, const int16_t* ff_out, size_t n) {
    size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) x_seq[i] = clamp_i16(static_cast<int64_t>(x_seq[i]) + static_cast<int64_t>(ff_out[i]));
}

// Coalesced Warp-Per-Row Residual + LayerNorm (4 warps/block, 0-byte stack frame!)
__global__ void ker_residual_bnorm(
    const int16_t* __restrict__ x_seq,
    const int16_t* __restrict__ ff_out,
    const int16_t* __restrict__ g,
    const int16_t* __restrict__ b,
    int16_t* __restrict__ H_all,
    uint32_t M,
    uint32_t D
) {
    __shared__ int16_t s_tmp[4][256];
    uint32_t wid = threadIdx.x >> 5;
    int lane = static_cast<int>(threadIdx.x & 31U);
    uint32_t row = (blockIdx.x << 2) + wid;
    if (row >= M) return;

    const int16_t* xr = x_seq + static_cast<size_t>(row) * D;
    const int16_t* fr = ff_out + static_cast<size_t>(row) * D;
    int16_t* tmp = s_tmp[wid];
    for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
        tmp[d] = clamp_i16(static_cast<int64_t>(xr[d]) + static_cast<int64_t>(fr[d]));
    }
    __syncwarp();
    warp_layernorm_row(tmp, g, b, H_all + static_cast<size_t>(row) * D, D, lane);
}

// Compact 32-byte per-word output of parallel routed head evaluation (zero inter-warp contention)
struct alignas(4) WordRoutedOut {
    RansEvent ev[6];   // 24 B (max 6 coded events per word)
    uint8_t raw[2];    // 2 B (max 2 raw bypass bytes)
    uint8_t n_ev;      // 1 B
    uint8_t n_raw;     // 1 B
    uint8_t head_mask; // 1 B (bit k set if head k executed)
    uint8_t flags;     // 1 B (bit0=z_hit, bit1=z_miss, bit2=l16_hit, bit3=l16_miss, bit4=byp)
    uint8_t cdf_cnt;   // 1 B
    uint8_t pad;       // 1 B -> total 32 B
};

// 6a. Multi-Warp Parallel Routed Head Evaluation + Cumulative 16-bit CDF!
//     grid = (n_blocks, WPB), block = 32: WPB warps per block evaluate words in parallel across all SMs!
__global__ void ker_routed_eval_words(
    IntHydraModelDev m,
    const int16_t* __restrict__ H_all,
    const uint8_t* __restrict__ words_m,
    const uint32_t* __restrict__ blk_word_offs,
    const uint32_t* __restrict__ blk_nwords,
    uint32_t n_blocks,
    WordRoutedOut* __restrict__ d_word_out
) {
    uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    uint32_t w_id = blockIdx.y;
    uint32_t n_w = gridDim.y;
    int lane = threadIdx.x;

    // Compact shared memory (~4.5 KB -> high SM occupancy; zero CDF array via warp_cdf256_sym!)
    __shared__ int16_t s_H[256];
    __shared__ int16_t s_h1[256];
    __shared__ int16_t s_logits[256];
    __shared__ int16_t s_inp[1024];
    __shared__ alignas(4) int8_t s_xq[1024];
    __shared__ uint32_t s_cdf2[3];
    __shared__ int s_skip_flag;

    const uint32_t base_w = blk_word_offs[b];
    const uint32_t nw = blk_nwords[b];
    const uint32_t D = m.d_model;

    auto warp_eval_head_sym = [&](int k, const uint8_t* w, uint32_t sym, uint32_t& st_out, uint32_t& fr_out) {
        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_inp[d] = s_H[d];
        for (int j = 0; j < k; ++j) {
            const int16_t* emb = m.byte_embed_q10 + static_cast<size_t>(w[j]) * D;
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_inp[(j + 1) * D + d] = __ldg(emb + d);
        }
        __syncwarp();
        warp_qlinear_row(m.head_fc1[k], s_inp, s_h1, s_xq, lane);
        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
        __syncwarp();
        warp_qlinear_row(m.head_fc2[k], s_h1, s_logits, s_xq, lane);
        warp_cdf256_sym(s_logits, m.sm_exp_lut, sym, lane, st_out, fr_out);
    };

    for (uint32_t t = w_id; t < nw; t += n_w) {
        const uint32_t widx = base_w + t;
        const int16_t* H_g = H_all + static_cast<size_t>(widx) * D;
        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_H[d] = H_g[d];
        __syncwarp();
        const uint8_t* w = words_m + static_cast<size_t>(widx) * 4;

        WordRoutedOut rec{};
        uint32_t ev_st = 0, ev_fr = 0;

        // 1) Head 0
        warp_eval_head_sym(0, w, w[0], ev_st, ev_fr);
        if (lane == 0) {
            rec.head_mask |= 1U;
            rec.cdf_cnt++;
            rec.ev[rec.n_ev++] = {static_cast<uint16_t>(ev_st), static_cast<uint16_t>(ev_fr)};
        }

        // 2) Zero-word shortcut
        if (m.has_zero_head && w[0] == 0) {
            warp_qlinear_row(m.zero_fc1, s_H, s_h1, s_xq, lane);
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
            __syncwarp();
            warp_qlinear_row(m.zero_fc2, s_h1, s_logits, s_xq, lane);
            if (lane == 0) {
                int_cdf2_from_logits(s_logits, m.sm_exp_lut, s_cdf2);
                rec.cdf_cnt++;
                uint32_t is_z = (w[1] == 0 && w[2] == 0 && w[3] == 0) ? 1U : 0U;
                rec.ev[rec.n_ev++] = {static_cast<uint16_t>(s_cdf2[is_z]),
                                      static_cast<uint16_t>(s_cdf2[is_z + 1] - s_cdf2[is_z])};
                s_skip_flag = static_cast<int>(is_z);
                rec.flags |= is_z ? 1U : 2U;
            }
            __syncwarp();
            if (s_skip_flag) {
                if (lane == 0) d_word_out[widx] = rec;
                continue;
            }
        }

        // 3) Head 1
        warp_eval_head_sym(1, w, w[1], ev_st, ev_fr);
        if (lane == 0) {
            rec.head_mask |= 2U;
            rec.cdf_cnt++;
            rec.ev[rec.n_ev++] = {static_cast<uint16_t>(ev_st), static_cast<uint16_t>(ev_fr)};
        }

        // Prepare shared [H, emb(w0), emb(w1)] once for low16_head & ent_gate
        if (m.has_low16_head || m.has_ent_gate) {
            const int16_t* e0 = m.byte_embed_q10 + static_cast<size_t>(w[0]) * D;
            const int16_t* e1 = m.byte_embed_q10 + static_cast<size_t>(w[1]) * D;
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
                s_inp[d] = s_H[d];
                s_inp[D + d] = __ldg(e0 + d);
                s_inp[2 * D + d] = __ldg(e1 + d);
            }
            __syncwarp();
            if (m.shared_low16_gate) {
                warp_qlinear_row(m.low16_gate_fc1, s_inp, s_h1, s_xq, lane);
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
                __syncwarp();
            }
        }

        // 4) Low16-zero shortcut
        if (m.has_low16_head) {
            if (!m.shared_low16_gate) {
                warp_qlinear_row(m.low16_fc1, s_inp, s_h1, s_xq, lane);
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
                __syncwarp();
            }
            warp_qlinear_row(m.low16_fc2, s_h1, s_logits, s_xq, lane);
            if (lane == 0) {
                int_cdf2_from_logits(s_logits, m.sm_exp_lut, s_cdf2);
                rec.cdf_cnt++;
                uint32_t is_l16 = (w[2] == 0 && w[3] == 0) ? 1U : 0U;
                rec.ev[rec.n_ev++] = {static_cast<uint16_t>(s_cdf2[is_l16]),
                                      static_cast<uint16_t>(s_cdf2[is_l16 + 1] - s_cdf2[is_l16])};
                s_skip_flag = static_cast<int>(is_l16);
                rec.flags |= is_l16 ? 4U : 8U;
            }
            __syncwarp();
            if (s_skip_flag) {
                if (lane == 0) d_word_out[widx] = rec;
                continue;
            }
        }

        // 5) Causal entropy-gated raw bypass (reuses s_h1 when shared_low16_gate, else s_inp!)
        if (m.has_ent_gate) {
            if (!m.shared_low16_gate) {
                warp_qlinear_row(m.gate_fc1, s_inp, s_h1, s_xq, lane);
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
                __syncwarp();
            }
            warp_qlinear_row(m.gate_fc2, s_h1, s_logits, s_xq, lane);
            if (lane == 0) {
                int skip = (static_cast<int32_t>(s_logits[0]) >= m.ent_gate_thresh_q8) ? 1 : 0;
                s_skip_flag = skip;
                if (skip) {
                    rec.raw[0] = w[2];
                    rec.raw[1] = w[3];
                    rec.n_raw = 2;
                    rec.flags |= 16U;
                }
            }
            __syncwarp();
            if (s_skip_flag) {
                if (lane == 0) d_word_out[widx] = rec;
                continue;
            }
        }

        // 6) Heads 2 & 3
        warp_eval_head_sym(2, w, w[2], ev_st, ev_fr);
        if (lane == 0) {
            rec.head_mask |= 4U;
            rec.cdf_cnt++;
            rec.ev[rec.n_ev++] = {static_cast<uint16_t>(ev_st), static_cast<uint16_t>(ev_fr)};
        }
        warp_eval_head_sym(3, w, w[3], ev_st, ev_fr);
        if (lane == 0) {
            rec.head_mask |= 8U;
            rec.cdf_cnt++;
            rec.ev[rec.n_ev++] = {static_cast<uint16_t>(ev_st), static_cast<uint16_t>(ev_fr)};
            d_word_out[widx] = rec;
        }
        __syncwarp();
    }
}

// 6b. Per-Block Backward 16-bit rANS Packer + Forward Raw Side-Stream Collector (1 thread per block)
__global__ void ker_pack_rans_blocks(
    const WordRoutedOut* __restrict__ d_word_out,
    const uint32_t* __restrict__ blk_word_offs,
    const uint32_t* __restrict__ blk_nwords,
    uint32_t n_blocks,
    uint32_t max_rans_words_per_blk,
    uint32_t max_raw_bytes_per_blk,
    uint32_t* __restrict__ d_rans_out,
    uint32_t* __restrict__ d_rans_lens,
    uint8_t* __restrict__ d_raw_out,
    uint32_t* __restrict__ d_raw_lens,
    BlockStats* __restrict__ d_stats
) {
    uint32_t b = blockIdx.x * blockDim.x + threadIdx.x;
    if (b >= n_blocks) return;

    const uint32_t base_w = blk_word_offs[b];
    const uint32_t nw = blk_nwords[b];
    const WordRoutedOut* wout = d_word_out + base_w;
    uint8_t* raw_dst = d_raw_out + static_cast<size_t>(b) * max_raw_bytes_per_blk;
    uint32_t* rdst = d_rans_out + static_cast<size_t>(b) * max_rans_words_per_blk;

    BlockStats st{};
    uint32_t n_raw = 0;
    uint32_t n_ev_tot = 0;

    // Forward pass: collect raw bypass bytes in exact forward word order + stats
    for (uint32_t t = 0; t < nw; ++t) {
        const WordRoutedOut& r = wout[t];
        n_ev_tot += r.n_ev;
        st.cdf_builds += r.cdf_cnt;
        uint8_t hm = r.head_mask;
        if (hm & 1U) st.head_exec[0]++;
        if (hm & 2U) st.head_exec[1]++;
        if (hm & 4U) st.head_exec[2]++;
        if (hm & 8U) st.head_exec[3]++;
        uint8_t fl = r.flags;
        if (fl & 1U) st.zero_hits++;
        if (fl & 2U) st.zero_misses++;
        if (fl & 4U) st.low16_hits++;
        if (fl & 8U) st.low16_misses++;
        if (fl & 16U) {
            st.raw_bypass_words++;
            st.raw_side_bytes += r.n_raw;
            raw_dst[n_raw++] = r.raw[0];
            raw_dst[n_raw++] = r.raw[1];
        }
    }

    // Backward pass: exact 16-bit rANS reverse encoding matching CPU bit-for-bit
    uint64_t state = RANS_L;
    uint32_t widx = 0;
    for (int t = static_cast<int>(nw) - 1; t >= 0; --t) {
        const WordRoutedOut& r = wout[t];
        for (int i = static_cast<int>(r.n_ev) - 1; i >= 0; --i) {
            uint64_t start = r.ev[i].start;
            uint64_t freq = r.ev[i].freq;
            uint64_t max_state = ((RANS_L >> RANS_P) << 32) * freq;
            if (state >= max_state) {
                rdst[widx++] = static_cast<uint32_t>(state & 0xFFFFFFFFULL);
                state >>= 32;
            }
            state = ((state / freq) << RANS_P) + (state % freq) + start;
        }
    }
    rdst[widx++] = static_cast<uint32_t>(state & 0xFFFFFFFFULL);
    rdst[widx++] = static_cast<uint32_t>(state >> 32);
    for (uint32_t l = 0, r = widx - 1; l < r; ++l, --r) {
        uint32_t tmp = rdst[l];
        rdst[l] = rdst[r];
        rdst[r] = tmp;
    }

    d_rans_lens[b] = widx;
    d_raw_lens[b] = n_raw;
    st.rans_events = n_ev_tot;
    d_stats[b] = st;
}

// ── STREAMING DECODE KERNEL (1 warp per independent block, parallel across N_blocks!) ──
// Templated on <MAX_D, MAX_ED>: <64, 128> uses ~2.6 KB SMEM (16 warps/SM on T4), <128, 256> and <256, 512> handle wider models.
template <uint32_t MAX_D, uint32_t MAX_ED>
__global__ void ker_routed_decode_warp(
    IntHydraModelDev m,
    const uint64_t* blk_word_offs,
    const uint32_t* blk_nwords,
    const uint32_t* d_rans_in,
    const uint64_t* d_rans_offs,
    const uint32_t* d_rans_lens,
    const uint8_t* d_raw_in,
    const uint64_t* d_raw_offs,
    const uint32_t* d_raw_lens,
    uint32_t n_blocks,
    int16_t* d_conv_state, // [n_blocks * (d_conv - 1) * ED]
    int32_t* d_ssm_state,  // [n_blocks * N * ED]
    uint8_t* d_out_raw,
    int* d_ok_flags,
    BlockStats* d_stats
) {
    uint32_t b = blockIdx.x;
    if (b >= n_blocks) return;
    int lane = threadIdx.x;

    __shared__ int16_t s_x[MAX_D];
    __shared__ int16_t s_H[MAX_D];
    __shared__ int16_t s_ln[MAX_D];
    __shared__ int16_t s_h1[MAX_D];
    __shared__ int16_t s_inp[4 * MAX_D]; // also aliased as s_ffh[4*MAX_D] during FF1->GELU->FF2
    __shared__ alignas(4) int8_t s_xq[4 * MAX_D];
    __shared__ union {
        struct {
            int16_t xs[MAX_ED];
            int16_t zs[MAX_ED];
            union {
                int16_t xz[2 * MAX_ED];
                struct {
                    int16_t deltaBC[128];
                    int16_t dt[MAX_ED];
                    int16_t gated[MAX_ED];
                } ssm;
            } sub;
        } mamba;
        int16_t logits[256];
    } u_mid;
    __shared__ uint32_t s_cdf2[3];
    __shared__ uint32_t s_slot;
    __shared__ uint8_t s_prev_w[4];
    __shared__ uint8_t s_cur_w[4];
    __shared__ int s_done_word;
    __shared__ int s_err;

    int16_t* s_ffh = s_inp;
    int16_t* s_xs = u_mid.mamba.xs;
    int16_t* s_zs = u_mid.mamba.zs;
    int16_t* s_xz = u_mid.mamba.sub.xz;
    int16_t* s_deltaBC = u_mid.mamba.sub.ssm.deltaBC;
    int16_t* s_dt = u_mid.mamba.sub.ssm.dt;
    int16_t* s_gated = u_mid.mamba.sub.ssm.gated;
    int16_t* s_logits = u_mid.logits;

    const uint32_t D = m.d_model, ED = m.d_inner, N = m.d_state, R = m.dt_rank, DC = m.d_conv, NL = m.num_layers;
    // Coalesced [NL, DC-1, ED] and [NL, N, ED] state layouts per block (adjacent lanes read adjacent ed!)
    int16_t* conv_buf_all = d_conv_state + static_cast<size_t>(b) * NL * (DC - 1) * ED;
    int32_t* h_q16_all = d_ssm_state + static_cast<size_t>(b) * NL * N * ED;

    for (uint32_t i = static_cast<uint32_t>(lane); i < NL * ED * (DC - 1); i += 32U) conv_buf_all[i] = 0;
    for (uint32_t i = static_cast<uint32_t>(lane); i < NL * ED * N; i += 32U) h_q16_all[i] = 0;

    const uint32_t* rwords = d_rans_in + d_rans_offs[b];
    uint32_t nrw = d_rans_lens[b];
    const uint8_t* raw_ptr = d_raw_in + d_raw_offs[b];
    uint32_t nrb = d_raw_lens[b];
    uint32_t nw = blk_nwords[b];
    uint8_t* out_base = d_out_raw + static_cast<size_t>(blk_word_offs[b]) * 4;

    uint64_t state = 0;
    uint32_t ridx = 0;
    uint32_t raw_pos = 0;
    BlockStats st{};

    if (lane == 0) {
        s_err = 0;
        if (nrw < 2) {
            s_err = 1;
        } else {
            state = (static_cast<uint64_t>(rwords[0]) << 32) | static_cast<uint64_t>(rwords[1]);
            ridx = 2;
        }
    }
    __syncwarp();
    if (s_err) {
        if (lane == 0) d_ok_flags[b] = 0;
        return;
    }

    auto rans_advance_sf_lane0 = [&](uint32_t start, uint32_t freq) -> bool {
        uint32_t slot = static_cast<uint32_t>(state & (RANS_M - 1));
        state = static_cast<uint64_t>(freq) * (state >> RANS_P) + static_cast<uint64_t>(slot - start);
        if (state < RANS_L) {
            if (ridx >= nrw) return false;
            state = (state << 32) | static_cast<uint64_t>(rwords[ridx++]);
        }
        return true;
    };

    auto rans_advance_lane0 = [&](uint32_t sym, const uint32_t* cdf_tbl) -> bool {
        uint32_t start = cdf_tbl[sym];
        uint32_t freq = cdf_tbl[sym + 1] - start;
        return rans_advance_sf_lane0(start, freq);
    };

    auto warp_decode_head = [&](int k) -> uint8_t {
        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_inp[d] = s_H[d];
        for (int j = 0; j < k; ++j) {
            const int16_t* emb = m.byte_embed_q10 + static_cast<size_t>(s_cur_w[j]) * D;
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_inp[(j + 1) * D + d] = __ldg(emb + d);
        }
        __syncwarp();
        warp_qlinear_row(m.head_fc1[k], s_inp, s_h1, s_xq, lane);
        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
        __syncwarp();
        warp_qlinear_row(m.head_fc2[k], s_h1, s_logits, s_xq, lane);
        if (lane == 0) s_slot = static_cast<uint32_t>(state & (RANS_M - 1));
        __syncwarp();
        uint32_t sym = 0, st_c = 0, fr_c = 0;
        warp_decode_cdf256_lazy(s_logits, m.sm_exp_lut, s_slot, lane, sym, st_c, fr_c);
        if (lane == 0) {
            st.head_exec[k]++;
            st.cdf_builds++;
            st.rans_events++;
            if (!rans_advance_sf_lane0(st_c, fr_c)) s_err = 1;
        }
        __syncwarp();
        return static_cast<uint8_t>(sym);
    };

    for (uint32_t t = 0; t < nw; ++t) {
        // ── Warp-parallel streaming step_backbone ──
        if (t == 0) {
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_x[d] = __ldg(m.bos_embed_q10 + d);
            __syncwarp();
        } else {
            for (uint32_t k = 0; k < 4; ++k) {
                const int16_t* emb = m.byte_embed_q10 + static_cast<size_t>(s_prev_w[k]) * D;
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_inp[k * D + d] = __ldg(emb + d);
            }
            __syncwarp();
            warp_qlinear_row(m.chunk_proj, s_inp, s_x, s_xq, lane);
        }

        for (uint32_t l = 0; l < NL; ++l) {
            const MambaBlockDev& blk = m.blocks[l];
            int16_t* conv_buf = conv_buf_all + static_cast<size_t>(l) * (DC - 1) * ED;
            int32_t* h_q16 = h_q16_all + static_cast<size_t>(l) * N * ED;

            warp_layernorm_row(s_x, blk.ln1_g, blk.ln1_b, s_ln, D, lane);
            warp_qlinear_row(blk.in_proj, s_ln, s_xz, s_xq, lane);

            // Warp-parallel conv1d + SiLU across ED channels (coalesced [tap * ED + ed] state!)
            for (uint32_t ed = static_cast<uint32_t>(lane); ed < ED; ed += 32U) {
                const int8_t* cw = blk.conv_w_q + ed * DC;
                int64_t acc = 0;
                for (uint32_t tap = 0; tap < DC - 1; ++tap) {
                    acc += static_cast<int64_t>(conv_buf[tap * ED + ed]) * static_cast<int64_t>(__ldg(cw + tap));
                }
                int16_t x_in = s_xz[ed];
                acc += static_cast<int64_t>(x_in) * static_cast<int64_t>(__ldg(cw + DC - 1));
                int16_t xc = clamp_i16(q_shift_round(acc * static_cast<int64_t>(__ldg(blk.conv_mul + ed)), REQ_SHIFT) + static_cast<int64_t>(__ldg(blk.conv_b_q + ed)));
                s_xs[ed] = lut_silu(xc, m.silu_lut);
                s_zs[ed] = lut_silu(s_xz[ED + ed], m.silu_lut);
                for (uint32_t tap = 0; tap + 1 < DC - 1; ++tap) conv_buf[tap * ED + ed] = conv_buf[(tap + 1) * ED + ed];
                conv_buf[(DC - 2) * ED + ed] = x_in;
            }
            __syncwarp();

            warp_qlinear_row(blk.x_proj, s_xs, s_deltaBC, s_xq, lane);
            warp_qlinear_row(blk.dt_proj, s_deltaBC, s_dt, s_xq, lane);

            // Warp-parallel SSM step across ED channels (coalesced [n * ED + ed] state!)
            const int16_t* B_q10 = s_deltaBC + R;
            const int16_t* C_q10 = s_deltaBC + R + N;
            for (uint32_t ed = static_cast<uint32_t>(lane); ed < ED; ed += 32U) {
                int64_t dt_q14 = lut_softplus(s_dt[ed], m.softplus_lut);
                const int32_t* A_row = blk.A_neg_q10 + ed * N;
                int64_t x_val = static_cast<int64_t>(s_xs[ed]);
                int64_t y_sum = 0;
                for (uint32_t n = 0; n < N; ++n) {
                    int64_t u_q12 = q_shift_round(dt_q14 * static_cast<int64_t>(__ldg(A_row + n)), 12);
                    if (u_q12 < 0) u_q12 = 0;
                    if (u_q12 >= EXP_NEG_LEN) u_q12 = EXP_NEG_LEN - 1;
                    int64_t dA_q16 = static_cast<int64_t>(__ldg(m.exp_neg_lut + u_q12));
                    int64_t dB_q14 = q_shift_round(dt_q14 * static_cast<int64_t>(B_q10[n]), 10);
                    int64_t dBx_q16 = q_shift_round(dB_q14 * x_val, 8);
                    int64_t h_raw = q_shift_round(dA_q16 * static_cast<int64_t>(h_q16[n * ED + ed]), 16) + dBx_q16;
                    int32_t h_new = clamp_i32_sym(h_raw);
                    h_q16[n * ED + ed] = h_new;
                    y_sum += static_cast<int64_t>(h_new) * static_cast<int64_t>(C_q10[n]);
                }
                int64_t yt = q_shift_round(y_sum, 16) + q_shift_round(static_cast<int64_t>(__ldg(blk.D_q10 + ed)) * x_val, 10);
                int16_t y_ssm = clamp_i16(yt);
                s_gated[ed] = clamp_i16(q_shift_round(static_cast<int64_t>(y_ssm) * static_cast<int64_t>(s_zs[ed]), Q_ACT));
            }
            __syncwarp();

            warp_qlinear_row(blk.out_proj, s_gated, s_h1, s_xq, lane);
            if (m.ffn_mult > 0U) {
                const uint32_t ff_dim = m.ffn_mult * D;
                warp_layernorm_row(s_h1, blk.ln2_g, blk.ln2_b, s_ln, D, lane);
                warp_qlinear_row(blk.ff1, s_ln, s_ffh, s_xq, lane);
                for (uint32_t i = static_cast<uint32_t>(lane); i < ff_dim; i += 32U) s_ffh[i] = lut_gelu(s_ffh[i], m.gelu_lut);
                __syncwarp();
                warp_qlinear_row(blk.ff2, s_ffh, s_h1, s_xq, lane);
            }
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
                s_x[d] = clamp_i16(static_cast<int64_t>(s_x[d]) + static_cast<int64_t>(s_h1[d]));
            }
            __syncwarp();
        }
        warp_layernorm_row(s_x, m.bnorm_g, m.bnorm_b, s_H, D, lane);

        // ── 3-Action Causal Routed Decode ──
        uint8_t b0 = warp_decode_head(0);
        if (s_err) break;
        if (lane == 0) {
            s_cur_w[0] = b0;
            s_done_word = 0;
        }
        __syncwarp();

        if (m.has_zero_head && s_cur_w[0] == 0) {
            warp_qlinear_row(m.zero_fc1, s_H, s_h1, s_xq, lane);
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
            __syncwarp();
            warp_qlinear_row(m.zero_fc2, s_h1, s_logits, s_xq, lane);
            if (lane == 0) {
                int_cdf2_from_logits(s_logits, m.sm_exp_lut, s_cdf2);
                st.cdf_builds++;
                st.rans_events++;
                uint32_t slot = static_cast<uint32_t>(state & (RANS_M - 1));
                uint32_t zf = (slot >= s_cdf2[1]) ? 1U : 0U;
                if (!rans_advance_lane0(zf, s_cdf2)) s_err = 1;
                else if (zf == 1) {
                    s_cur_w[1] = s_cur_w[2] = s_cur_w[3] = 0;
                    st.zero_hits++;
                    s_done_word = 1;
                } else {
                    st.zero_misses++;
                }
            }
            __syncwarp();
            if (s_err) break;
        }

        if (!s_done_word) {
            uint8_t b1 = warp_decode_head(1);
            if (s_err) break;
            if (lane == 0) s_cur_w[1] = b1;
            __syncwarp();

            if (m.has_low16_head || m.has_ent_gate) {
                const int16_t* e0 = m.byte_embed_q10 + static_cast<size_t>(s_cur_w[0]) * D;
                const int16_t* e1 = m.byte_embed_q10 + static_cast<size_t>(s_cur_w[1]) * D;
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
                    s_inp[d] = s_H[d];
                    s_inp[D + d] = __ldg(e0 + d);
                    s_inp[2 * D + d] = __ldg(e1 + d);
                }
                __syncwarp();
                if (m.shared_low16_gate) {
                    warp_qlinear_row(m.low16_gate_fc1, s_inp, s_h1, s_xq, lane);
                    for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
                    __syncwarp();
                }
            }

            if (m.has_low16_head) {
                if (!m.shared_low16_gate) {
                    warp_qlinear_row(m.low16_fc1, s_inp, s_h1, s_xq, lane);
                    for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
                    __syncwarp();
                }
                warp_qlinear_row(m.low16_fc2, s_h1, s_logits, s_xq, lane);
                if (lane == 0) {
                    int_cdf2_from_logits(s_logits, m.sm_exp_lut, s_cdf2);
                    st.cdf_builds++;
                    st.rans_events++;
                    uint32_t slot = static_cast<uint32_t>(state & (RANS_M - 1));
                    uint32_t l16 = (slot >= s_cdf2[1]) ? 1U : 0U;
                    if (!rans_advance_lane0(l16, s_cdf2)) s_err = 1;
                    else if (l16 == 1) {
                        s_cur_w[2] = s_cur_w[3] = 0;
                        st.low16_hits++;
                        s_done_word = 1;
                    } else {
                        st.low16_misses++;
                    }
                }
                __syncwarp();
                if (s_err) break;
            }
        }

        if (!s_done_word && m.has_ent_gate) {
            if (!m.shared_low16_gate) {
                warp_qlinear_row(m.gate_fc1, s_inp, s_h1, s_xq, lane);
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[d] < 0) s_h1[d] = 0;
                __syncwarp();
            }
            warp_qlinear_row(m.gate_fc2, s_h1, s_logits, s_xq, lane);
            if (lane == 0) {
                if (static_cast<int32_t>(s_logits[0]) >= m.ent_gate_thresh_q8) {
                    if (raw_pos + 2 > nrb) {
                        s_err = 1;
                    } else {
                        s_cur_w[2] = raw_ptr[raw_pos++];
                        s_cur_w[3] = raw_ptr[raw_pos++];
                        st.raw_bypass_words++;
                        st.raw_side_bytes += 2;
                        s_done_word = 1;
                    }
                }
            }
            __syncwarp();
            if (s_err) break;
        }

        if (!s_done_word) {
            uint8_t b2 = warp_decode_head(2);
            if (s_err) break;
            if (lane == 0) s_cur_w[2] = b2;
            __syncwarp();
            uint8_t b3 = warp_decode_head(3);
            if (s_err) break;
            if (lane == 0) s_cur_w[3] = b3;
            __syncwarp();
        }

        if (lane == 0) {
            uint8_t* dst = out_base + static_cast<size_t>(t) * 4;
            if (m.msb_first) {
                dst[0] = s_cur_w[3]; dst[1] = s_cur_w[2]; dst[2] = s_cur_w[1]; dst[3] = s_cur_w[0];
            } else {
                dst[0] = s_cur_w[0]; dst[1] = s_cur_w[1]; dst[2] = s_cur_w[2]; dst[3] = s_cur_w[3];
            }
            for (int k = 0; k < 4; ++k) s_prev_w[k] = s_cur_w[k];
        }
        __syncwarp();
    }

    if (lane == 0) {
        bool ok = (!s_err) && (raw_pos == nrb) && (ridx == nrw) && (state == RANS_L);
        d_ok_flags[b] = ok ? 1 : 0;
        d_stats[b] = st;
    }
}

// Trivially default-constructible POD mirror of ih::BlockStats (required by strict C++17 / clang++ -x cuda __shared__ rules)
struct BlockStatsPod {
    uint64_t head_exec[4];
    uint64_t cdf_builds;
    uint64_t rans_events;
    uint64_t zero_hits;
    uint64_t zero_misses;
    uint64_t low16_hits;
    uint64_t low16_misses;
    uint64_t raw_bypass_words;
    uint64_t raw_side_bytes;

    __device__ inline void zero() {
        head_exec[0] = head_exec[1] = head_exec[2] = head_exec[3] = 0ULL;
        cdf_builds = rans_events = zero_hits = zero_misses = 0ULL;
        low16_hits = low16_misses = raw_bypass_words = raw_side_bytes = 0ULL;
    }

    __device__ inline BlockStats to_stats() const {
        BlockStats s{};
        for (int i = 0; i < 4; ++i) s.head_exec[i] = head_exec[i];
        s.cdf_builds = cdf_builds;
        s.rans_events = rans_events;
        s.zero_hits = zero_hits;
        s.zero_misses = zero_misses;
        s.low16_hits = low16_hits;
        s.low16_misses = low16_misses;
        s.raw_bypass_words = raw_bypass_words;
        s.raw_side_bytes = raw_side_bytes;
        return s;
    }
};

// ── LOCKSTEP MULTI-BLOCK WARP DECODE KERNEL (1 warp decodes G blocks in lockstep!) ──
// Loads EVERY backbone & head weight word ONCE across G blocks (cutting weight L1/L2 traffic up to Gx)
// and eliminates inter-warp phase desynchronization under causal routing!
template <uint32_t MAX_D, uint32_t MAX_ED, uint32_t G>
__global__ void ker_routed_decode_warp_multi(
    IntHydraModelDev m,
    const uint64_t* blk_word_offs,
    const uint32_t* blk_nwords,
    const uint32_t* d_rans_in,
    const uint64_t* d_rans_offs,
    const uint32_t* d_rans_lens,
    const uint8_t* d_raw_in,
    const uint64_t* d_raw_offs,
    const uint32_t* d_raw_lens,
    uint32_t n_blocks,
    int16_t* d_conv_state, // [n_blocks * NL * (d_conv - 1) * ED]
    int32_t* d_ssm_state,  // [n_blocks * NL * N * ED]
    uint8_t* d_out_raw,
    int* d_ok_flags,
    BlockStats* d_stats
) {
    const uint32_t b_base = blockIdx.x * G;
    if (b_base >= n_blocks) return;
    const int lane = threadIdx.x;

    __shared__ int16_t s_x[G][MAX_D];
    __shared__ int16_t s_H[G][MAX_D];
    __shared__ int16_t s_ln[G][MAX_D];
    __shared__ int16_t s_h1[G][MAX_D];
    __shared__ int16_t s_inp_arr[G][4 * MAX_D]; // also aliased as s_ffh during FF1->GELU->FF2
    __shared__ alignas(4) int8_t s_xq_arr[G][4 * MAX_D];
    __shared__ union {
        struct {
            int16_t xs[G][MAX_ED];
            int16_t zs[G][MAX_ED];
            union {
                int16_t xz[G][2 * MAX_ED];
                struct {
                    int16_t deltaBC[G][128];
                    int16_t dt[G][MAX_ED];
                    int16_t gated[G][MAX_ED];
                } ssm;
            } sub;
        } mamba;
        int16_t logits[G][256];
    } u_mid;

    // Lane-0 per-slot stream metadata lives in __shared__ so all 32 lanes stay at 0 register spills!
    __shared__ uint64_t s_state[G];
    __shared__ const uint32_t* s_rwords[G];
    __shared__ const uint8_t* s_raw_ptr[G];
    __shared__ uint8_t* s_out_base[G];
    __shared__ uint32_t s_ridx[G];
    __shared__ uint32_t s_nrw[G];
    __shared__ uint32_t s_raw_pos[G];
    __shared__ uint32_t s_nrb[G];
    __shared__ uint32_t s_nw[G];
    __shared__ BlockStatsPod s_st[G];
    __shared__ uint8_t s_prev_w[G][4];
    __shared__ uint8_t s_cur_w[G][4];
    __shared__ uint32_t s_cdf2[3];
    __shared__ uint32_t s_slot;
    __shared__ uint32_t s_valid_mask;
    __shared__ uint32_t s_err_mask;
    __shared__ uint32_t s_done_mask;
    __shared__ uint32_t s_max_nw;

    int16_t* s_inp = &s_inp_arr[0][0];
    int16_t* s_ffh = &s_inp_arr[0][0];
    int8_t* s_xq = &s_xq_arr[0][0];
    int16_t* s_xs = &u_mid.mamba.xs[0][0];
    int16_t* s_zs = &u_mid.mamba.zs[0][0];
    int16_t* s_xz = &u_mid.mamba.sub.xz[0][0];
    int16_t* s_deltaBC = &u_mid.mamba.sub.ssm.deltaBC[0][0];
    int16_t* s_dt = &u_mid.mamba.sub.ssm.dt[0][0];
    int16_t* s_gated = &u_mid.mamba.sub.ssm.gated[0][0];
    int16_t* s_logits = &u_mid.logits[0][0];

    const uint32_t D = m.d_model, ED = m.d_inner, N = m.d_state, R = m.dt_rank, DC = m.d_conv, NL = m.num_layers;
    const size_t conv_blk_stride = static_cast<size_t>(NL) * (DC - 1) * ED;
    const size_t ssm_blk_stride = static_cast<size_t>(NL) * N * ED;

    if (lane == 0) {
        uint32_t vm = 0U, em = 0U, mnw = 0U;
        for (uint32_t g = 0; g < G; ++g) {
            uint32_t b = b_base + g;
            if (b < n_blocks) {
                vm |= (1U << g);
                s_rwords[g] = d_rans_in + d_rans_offs[b];
                s_nrw[g] = d_rans_lens[b];
                s_raw_ptr[g] = d_raw_in + d_raw_offs[b];
                s_nrb[g] = d_raw_lens[b];
                s_nw[g] = blk_nwords[b];
                if (s_nw[g] > mnw) mnw = s_nw[g];
                s_out_base[g] = d_out_raw + static_cast<size_t>(blk_word_offs[b]) * 4;
                s_raw_pos[g] = 0U;
                s_st[g].zero();
                if (s_nrw[g] < 2U) {
                    em |= (1U << g);
                    s_state[g] = 0ULL;
                    s_ridx[g] = 0U;
                } else {
                    s_state[g] = (static_cast<uint64_t>(s_rwords[g][0]) << 32) | static_cast<uint64_t>(s_rwords[g][1]);
                    s_ridx[g] = 2U;
                }
            } else {
                s_nw[g] = 0U;
            }
        }
        s_valid_mask = vm;
        s_err_mask = em;
        s_max_nw = mnw;
    }
    __syncwarp();

    for (uint32_t g = 0; g < G; ++g) {
        if (s_valid_mask & (1U << g)) {
            int16_t* cb = d_conv_state + static_cast<size_t>(b_base + g) * conv_blk_stride;
            int32_t* hs = d_ssm_state + static_cast<size_t>(b_base + g) * ssm_blk_stride;
            for (uint32_t i = static_cast<uint32_t>(lane); i < NL * ED * (DC - 1); i += 32U) cb[i] = 0;
            for (uint32_t i = static_cast<uint32_t>(lane); i < NL * ED * N; i += 32U) hs[i] = 0;
        }
    }
    __syncwarp();

    auto rans_advance_sf_lane0 = [&](uint32_t g, uint32_t start, uint32_t freq) -> bool {
        uint64_t stv = s_state[g];
        uint32_t slot = static_cast<uint32_t>(stv & (RANS_M - 1));
        stv = static_cast<uint64_t>(freq) * (stv >> RANS_P) + static_cast<uint64_t>(slot - start);
        if (stv < RANS_L) {
            if (s_ridx[g] >= s_nrw[g]) return false;
            stv = (stv << 32) | static_cast<uint64_t>(s_rwords[g][s_ridx[g]++]);
        }
        s_state[g] = stv;
        return true;
    };

    auto rans_advance_lane0 = [&](uint32_t g, uint32_t sym, const uint32_t* cdf_tbl) -> bool {
        uint32_t start = cdf_tbl[sym];
        uint32_t freq = cdf_tbl[sym + 1] - start;
        return rans_advance_sf_lane0(g, start, freq);
    };

    auto warp_decode_head_multi = [&](int k, uint32_t mask) {
        if (mask == 0U) return;
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            if (mask & (1U << g)) {
                int16_t* dst = &s_inp_arr[g][0];
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) dst[d] = s_H[g][d];
                for (int j = 0; j < k; ++j) {
                    const int16_t* emb = m.byte_embed_q10 + static_cast<size_t>(s_cur_w[g][j]) * D;
                    for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) dst[(j + 1) * D + d] = __ldg(emb + d);
                }
            }
        }
        __syncwarp();
        warp_qlinear_row_multi<G, 4 * MAX_D, MAX_D, 4 * MAX_D>(m.head_fc1[k], s_inp, &s_h1[0][0], s_xq, mask, lane);
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            if (mask & (1U << g)) {
                for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[g][d] < 0) s_h1[g][d] = 0;
            }
        }
        __syncwarp();
        warp_qlinear_row_multi<G, MAX_D, 256U, 4 * MAX_D>(m.head_fc2[k], &s_h1[0][0], s_logits, s_xq, mask, lane);
        // Decode each active slot via register-only warp_decode_cdf256_lazy (zero SMEM!)
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            if (mask & (1U << g)) {
                if (lane == 0) s_slot = static_cast<uint32_t>(s_state[g] & (RANS_M - 1));
                __syncwarp();
                uint32_t sym = 0, st_c = 0, fr_c = 0;
                warp_decode_cdf256_lazy(&u_mid.logits[g][0], m.sm_exp_lut, s_slot, lane, sym, st_c, fr_c);
                if (lane == 0) {
                    s_cur_w[g][k] = static_cast<uint8_t>(sym);
                    s_st[g].head_exec[k]++;
                    s_st[g].cdf_builds++;
                    s_st[g].rans_events++;
                    if (!rans_advance_sf_lane0(g, st_c, fr_c)) s_err_mask |= (1U << g);
                }
                __syncwarp();
            }
        }
    };

    const uint32_t max_nw = s_max_nw;
    for (uint32_t t = 0; t < max_nw; ++t) {
        uint32_t alive = 0U;
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            if ((s_valid_mask & (1U << g)) && !(s_err_mask & (1U << g)) && (t < s_nw[g])) {
                alive |= (1U << g);
            }
        }
        if (alive == 0U) break;

        // ── Lockstep multi-block streaming step_backbone ──
        if (t == 0) {
            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
                int16_t bv = __ldg(m.bos_embed_q10 + d);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (alive & (1U << g)) s_x[g][d] = bv;
                }
            }
            __syncwarp();
        } else {
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                if (alive & (1U << g)) {
                    for (uint32_t k = 0; k < 4; ++k) {
                        const int16_t* emb = m.byte_embed_q10 + static_cast<size_t>(s_prev_w[g][k]) * D;
                        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) s_inp_arr[g][k * D + d] = __ldg(emb + d);
                    }
                }
            }
            __syncwarp();
            warp_qlinear_row_multi<G, 4 * MAX_D, MAX_D, 4 * MAX_D>(m.chunk_proj, s_inp, &s_x[0][0], s_xq, alive, lane);
        }

        for (uint32_t l = 0; l < NL; ++l) {
            const MambaBlockDev& blk = m.blocks[l];
            const size_t conv_l_off = static_cast<size_t>(l) * (DC - 1) * ED;
            const size_t ssm_l_off = static_cast<size_t>(l) * N * ED;

            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                if (alive & (1U << g)) warp_layernorm_row(&s_x[g][0], blk.ln1_g, blk.ln1_b, &s_ln[g][0], D, lane);
            }
            warp_qlinear_row_multi<G, MAX_D, 2 * MAX_ED, 4 * MAX_D>(blk.in_proj, &s_ln[0][0], s_xz, s_xq, alive, lane);

            // Lockstep conv1d + SiLU (loads conv weights ONCE per ED channel across G blocks!)
            for (uint32_t ed = static_cast<uint32_t>(lane); ed < ED; ed += 32U) {
                const int8_t* cw = blk.conv_w_q + ed * DC;
                int64_t cmul = static_cast<int64_t>(__ldg(blk.conv_mul + ed));
                int64_t cbias = static_cast<int64_t>(__ldg(blk.conv_b_q + ed));
                int64_t cw_last = static_cast<int64_t>(__ldg(cw + DC - 1));
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (alive & (1U << g)) {
                        int16_t* conv_buf = d_conv_state + static_cast<size_t>(b_base + g) * conv_blk_stride + conv_l_off;
                        int64_t acc = 0;
                        for (uint32_t tap = 0; tap < DC - 1; ++tap) {
                            acc += static_cast<int64_t>(conv_buf[tap * ED + ed]) * static_cast<int64_t>(__ldg(cw + tap));
                        }
                        int16_t x_in = u_mid.mamba.sub.xz[g][ed];
                        acc += static_cast<int64_t>(x_in) * cw_last;
                        int16_t xc = clamp_i16(q_shift_round(acc * cmul, REQ_SHIFT) + cbias);
                        u_mid.mamba.xs[g][ed] = lut_silu(xc, m.silu_lut);
                        u_mid.mamba.zs[g][ed] = lut_silu(u_mid.mamba.sub.xz[g][ED + ed], m.silu_lut);
                        for (uint32_t tap = 0; tap + 1 < DC - 1; ++tap) conv_buf[tap * ED + ed] = conv_buf[(tap + 1) * ED + ed];
                        conv_buf[(DC - 2) * ED + ed] = x_in;
                    }
                }
            }
            __syncwarp();

            warp_qlinear_row_multi<G, MAX_ED, 128U, 4 * MAX_D>(blk.x_proj, s_xs, s_deltaBC, s_xq, alive, lane);
            warp_qlinear_row_multi<G, 128U, MAX_ED, 4 * MAX_D>(blk.dt_proj, s_deltaBC, s_dt, s_xq, alive, lane);

            // Lockstep SSM step (loads A_row[n] and D_q10[ed] ONCE across G blocks!)
            for (uint32_t ed = static_cast<uint32_t>(lane); ed < ED; ed += 32U) {
                const int32_t* A_row = blk.A_neg_q10 + ed * N;
                const int64_t D_val = static_cast<int64_t>(__ldg(blk.D_q10 + ed));
                int64_t dt_q14[G];
                int64_t x_val[G];
                int64_t y_sum[G];
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (alive & (1U << g)) {
                        dt_q14[g] = lut_softplus(u_mid.mamba.sub.ssm.dt[g][ed], m.softplus_lut);
                        x_val[g] = static_cast<int64_t>(u_mid.mamba.xs[g][ed]);
                    } else {
                        dt_q14[g] = 0;
                        x_val[g] = 0;
                    }
                    y_sum[g] = 0;
                }
                for (uint32_t n = 0; n < N; ++n) {
                    int64_t A_val = static_cast<int64_t>(__ldg(A_row + n));
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        if (alive & (1U << g)) {
                            int32_t* h_q16 = d_ssm_state + static_cast<size_t>(b_base + g) * ssm_blk_stride + ssm_l_off;
                            int64_t u_q12 = q_shift_round(dt_q14[g] * A_val, 12);
                            if (u_q12 < 0) u_q12 = 0;
                            if (u_q12 >= EXP_NEG_LEN) u_q12 = EXP_NEG_LEN - 1;
                            int64_t dA_q16 = static_cast<int64_t>(__ldg(m.exp_neg_lut + u_q12));
                            int64_t B_val = static_cast<int64_t>(u_mid.mamba.sub.ssm.deltaBC[g][R + n]);
                            int64_t C_val = static_cast<int64_t>(u_mid.mamba.sub.ssm.deltaBC[g][R + N + n]);
                            int64_t dB_q14 = q_shift_round(dt_q14[g] * B_val, 10);
                            int64_t dBx_q16 = q_shift_round(dB_q14 * x_val[g], 8);
                            int64_t h_raw = q_shift_round(dA_q16 * static_cast<int64_t>(h_q16[n * ED + ed]), 16) + dBx_q16;
                            int32_t h_new = clamp_i32_sym(h_raw);
                            h_q16[n * ED + ed] = h_new;
                            y_sum[g] += static_cast<int64_t>(h_new) * C_val;
                        }
                    }
                }
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (alive & (1U << g)) {
                        int64_t yt = q_shift_round(y_sum[g], 16) + q_shift_round(D_val * x_val[g], 10);
                        int16_t y_ssm = clamp_i16(yt);
                        u_mid.mamba.sub.ssm.gated[g][ed] = clamp_i16(
                            q_shift_round(static_cast<int64_t>(y_ssm) * static_cast<int64_t>(u_mid.mamba.zs[g][ed]), Q_ACT)
                        );
                    }
                }
            }
            __syncwarp();

            warp_qlinear_row_multi<G, MAX_ED, MAX_D, 4 * MAX_D>(blk.out_proj, s_gated, &s_h1[0][0], s_xq, alive, lane);
            if (m.ffn_mult > 0U) {
                const uint32_t ff_dim = m.ffn_mult * D;
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (alive & (1U << g)) warp_layernorm_row(&s_h1[g][0], blk.ln2_g, blk.ln2_b, &s_ln[g][0], D, lane);
                }
                warp_qlinear_row_multi<G, MAX_D, 4 * MAX_D, 4 * MAX_D>(blk.ff1, &s_ln[0][0], s_ffh, s_xq, alive, lane);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (alive & (1U << g)) {
                        for (uint32_t i = static_cast<uint32_t>(lane); i < ff_dim; i += 32U) {
                            s_inp_arr[g][i] = lut_gelu(s_inp_arr[g][i], m.gelu_lut);
                        }
                    }
                }
                __syncwarp();
                warp_qlinear_row_multi<G, 4 * MAX_D, MAX_D, 4 * MAX_D>(blk.ff2, s_ffh, &s_h1[0][0], s_xq, alive, lane);
            }
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                if (alive & (1U << g)) {
                    for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
                        s_x[g][d] = clamp_i16(static_cast<int64_t>(s_x[g][d]) + static_cast<int64_t>(s_h1[g][d]));
                    }
                }
            }
            __syncwarp();
        }
        #pragma unroll
        for (uint32_t g = 0; g < G; ++g) {
            if (alive & (1U << g)) warp_layernorm_row(&s_x[g][0], m.bnorm_g, m.bnorm_b, &s_H[g][0], D, lane);
        }

        if (lane == 0) s_done_mask = 0U;
        __syncwarp();

        // ── 1) Head 0 (runs on ALL alive blocks in lockstep!) ──
        warp_decode_head_multi(0, alive);
        uint32_t cur_alive = alive & ~s_err_mask;

        // ── 2) Zero-word shortcut ──
        if (m.has_zero_head && cur_alive != 0U) {
            uint32_t z_mask = 0U;
            #pragma unroll
            for (uint32_t g = 0; g < G; ++g) {
                if ((cur_alive & (1U << g)) && s_cur_w[g][0] == 0U) z_mask |= (1U << g);
            }
            if (z_mask != 0U) {
                warp_qlinear_row_multi<G, MAX_D, MAX_D, 4 * MAX_D>(m.zero_fc1, &s_H[0][0], &s_h1[0][0], s_xq, z_mask, lane);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (z_mask & (1U << g)) {
                        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[g][d] < 0) s_h1[g][d] = 0;
                    }
                }
                __syncwarp();
                warp_qlinear_row_multi<G, MAX_D, 256U, 4 * MAX_D>(m.zero_fc2, &s_h1[0][0], s_logits, s_xq, z_mask, lane);
                if (lane == 0) {
                    for (uint32_t g = 0; g < G; ++g) {
                        if (z_mask & (1U << g)) {
                            int_cdf2_from_logits(&u_mid.logits[g][0], m.sm_exp_lut, s_cdf2);
                            s_st[g].cdf_builds++;
                            s_st[g].rans_events++;
                            uint32_t slot = static_cast<uint32_t>(s_state[g] & (RANS_M - 1));
                            uint32_t zf = (slot >= s_cdf2[1]) ? 1U : 0U;
                            if (!rans_advance_lane0(g, zf, s_cdf2)) s_err_mask |= (1U << g);
                            else if (zf == 1U) {
                                s_cur_w[g][1] = s_cur_w[g][2] = s_cur_w[g][3] = 0U;
                                s_st[g].zero_hits++;
                                s_done_mask |= (1U << g);
                            } else {
                                s_st[g].zero_misses++;
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }

        // ── 3) Head 1 ──
        uint32_t h1_mask = alive & ~s_err_mask & ~s_done_mask;
        if (h1_mask != 0U) {
            warp_decode_head_multi(1, h1_mask);
            uint32_t lg_mask = h1_mask & ~s_err_mask;

            if (lg_mask != 0U && (m.has_low16_head || m.has_ent_gate)) {
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (lg_mask & (1U << g)) {
                        const int16_t* e0 = m.byte_embed_q10 + static_cast<size_t>(s_cur_w[g][0]) * D;
                        const int16_t* e1 = m.byte_embed_q10 + static_cast<size_t>(s_cur_w[g][1]) * D;
                        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) {
                            s_inp_arr[g][d] = s_H[g][d];
                            s_inp_arr[g][D + d] = __ldg(e0 + d);
                            s_inp_arr[g][2 * D + d] = __ldg(e1 + d);
                        }
                    }
                }
                __syncwarp();
                if (m.shared_low16_gate) {
                    warp_qlinear_row_multi<G, 4 * MAX_D, MAX_D, 4 * MAX_D>(m.low16_gate_fc1, s_inp, &s_h1[0][0], s_xq, lg_mask, lane);
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        if (lg_mask & (1U << g)) {
                            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[g][d] < 0) s_h1[g][d] = 0;
                        }
                    }
                    __syncwarp();
                }
            }

            // ── 4) Low16-zero shortcut ──
            if (m.has_low16_head && lg_mask != 0U) {
                if (!m.shared_low16_gate) {
                    warp_qlinear_row_multi<G, 4 * MAX_D, MAX_D, 4 * MAX_D>(m.low16_fc1, s_inp, &s_h1[0][0], s_xq, lg_mask, lane);
                    #pragma unroll
                    for (uint32_t g = 0; g < G; ++g) {
                        if (lg_mask & (1U << g)) {
                            for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[g][d] < 0) s_h1[g][d] = 0;
                        }
                    }
                    __syncwarp();
                }
                warp_qlinear_row_multi<G, MAX_D, 256U, 4 * MAX_D>(m.low16_fc2, &s_h1[0][0], s_logits, s_xq, lg_mask, lane);
                if (lane == 0) {
                    for (uint32_t g = 0; g < G; ++g) {
                        if (lg_mask & (1U << g)) {
                            int_cdf2_from_logits(&u_mid.logits[g][0], m.sm_exp_lut, s_cdf2);
                            s_st[g].cdf_builds++;
                            s_st[g].rans_events++;
                            uint32_t slot = static_cast<uint32_t>(s_state[g] & (RANS_M - 1));
                            uint32_t l16 = (slot >= s_cdf2[1]) ? 1U : 0U;
                            if (!rans_advance_lane0(g, l16, s_cdf2)) s_err_mask |= (1U << g);
                            else if (l16 == 1U) {
                                s_cur_w[g][2] = s_cur_w[g][3] = 0U;
                                s_st[g].low16_hits++;
                                s_done_mask |= (1U << g);
                            } else {
                                s_st[g].low16_misses++;
                            }
                        }
                    }
                }
                __syncwarp();
            }
        }

        // ── 5) Causal entropy-gated raw bypass ──
        uint32_t eg_mask = alive & ~s_err_mask & ~s_done_mask;
        if (m.has_ent_gate && eg_mask != 0U) {
            if (!m.shared_low16_gate) {
                warp_qlinear_row_multi<G, 4 * MAX_D, MAX_D, 4 * MAX_D>(m.gate_fc1, s_inp, &s_h1[0][0], s_xq, eg_mask, lane);
                #pragma unroll
                for (uint32_t g = 0; g < G; ++g) {
                    if (eg_mask & (1U << g)) {
                        for (uint32_t d = static_cast<uint32_t>(lane); d < D; d += 32U) if (s_h1[g][d] < 0) s_h1[g][d] = 0;
                    }
                }
                __syncwarp();
            }
            warp_qlinear_row_multi<G, MAX_D, 256U, 4 * MAX_D>(m.gate_fc2, &s_h1[0][0], s_logits, s_xq, eg_mask, lane);
            if (lane == 0) {
                for (uint32_t g = 0; g < G; ++g) {
                    if (eg_mask & (1U << g)) {
                        if (static_cast<int32_t>(u_mid.logits[g][0]) >= m.ent_gate_thresh_q8) {
                            if (s_raw_pos[g] + 2U > s_nrb[g]) {
                                s_err_mask |= (1U << g);
                            } else {
                                s_cur_w[g][2] = s_raw_ptr[g][s_raw_pos[g]++];
                                s_cur_w[g][3] = s_raw_ptr[g][s_raw_pos[g]++];
                                s_st[g].raw_bypass_words++;
                                s_st[g].raw_side_bytes += 2U;
                                s_done_mask |= (1U << g);
                            }
                        }
                    }
                }
            }
            __syncwarp();
        }

        // ── 6) Heads 2 & 3 ──
        uint32_t h2_mask = alive & ~s_err_mask & ~s_done_mask;
        if (h2_mask != 0U) {
            warp_decode_head_multi(2, h2_mask);
            uint32_t h3_mask = h2_mask & ~s_err_mask;
            if (h3_mask != 0U) {
                warp_decode_head_multi(3, h3_mask);
            }
        }

        // ── 7) Write decoded words & update prev_w ──
        uint32_t ok_t = alive & ~s_err_mask;
        if (lane == 0) {
            for (uint32_t g = 0; g < G; ++g) {
                if (ok_t & (1U << g)) {
                    uint8_t* dst = s_out_base[g] + static_cast<size_t>(t) * 4;
                    if (m.msb_first) {
                        dst[0] = s_cur_w[g][3]; dst[1] = s_cur_w[g][2]; dst[2] = s_cur_w[g][1]; dst[3] = s_cur_w[g][0];
                    } else {
                        dst[0] = s_cur_w[g][0]; dst[1] = s_cur_w[g][1]; dst[2] = s_cur_w[g][2]; dst[3] = s_cur_w[g][3];
                    }
                    for (int k = 0; k < 4; ++k) s_prev_w[g][k] = s_cur_w[g][k];
                }
            }
        }
        __syncwarp();
    }

    if (lane == 0) {
        for (uint32_t g = 0; g < G; ++g) {
            if (s_valid_mask & (1U << g)) {
                uint32_t b = b_base + g;
                bool ok = !(s_err_mask & (1U << g)) && (s_raw_pos[g] == s_nrb[g]) && (s_ridx[g] == s_nrw[g]) && (s_state[g] == RANS_L);
                d_ok_flags[b] = ok ? 1 : 0;
                d_stats[b] = s_st[g].to_stats();
            }
        }
    }
}

// ── Host Driver with CUDA Event Stage Profiling ──

static void launch_qlinear(QLinearDev ql, const int16_t* d_X, int16_t* d_Out, uint32_t M, bool use_wmma) {
    if (ql.act_is_i8 && use_wmma && ql.out_dim >= 32U && ql.in_dim >= 32U && M >= 32U) {
        dim3 grd((M + 63U) >> 6, (ql.out_dim + 63U) >> 6);
        ker_qlinear_batch_i8_wmma<<<grd, 128>>>(ql, d_X, d_Out, M);
    } else {
        dim3 blk(32, 8);
        dim3 grd((M + 31U) >> 5, (ql.out_dim + 31U) >> 5);
        if (ql.act_is_i8) {
            ker_qlinear_batch_i8<<<grd, blk>>>(ql, d_X, d_Out, M);
        } else {
            ker_qlinear_batch_i16<<<grd, blk>>>(ql, d_X, d_Out, M);
        }
    }
    CUDA_CHECK(cudaGetLastError());
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: int_hydra_gpu <encode|decode> <model.ihm> <in> <out> [--block-bytes N] [--max-batch-blocks B] [--decode-group 1|2|4] [--no-wmma] [--profile]\n";
        return 2;
    }
    std::string mode = argv[1];
    std::string model_path = argv[2];
    std::string in_path = argv[3];
    std::string out_path = argv[4];
    uint32_t block_bytes = 3840;
    uint32_t max_batch_blocks = 512; // ~1.97 MB/wave -> ~1.6 GiB VRAM peak on T4 even for 50 MB+ files
    bool user_set_max_batch = false;
    uint32_t decode_group = 1; // Default G=1 (highest occupancy on T4); explicit 2 or 4 optional
    bool no_wmma = false;
    bool profile = false;

    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--block-bytes" && i + 1 < argc) block_bytes = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--max-batch-blocks" && i + 1 < argc) {
            max_batch_blocks = std::max<uint32_t>(1U, static_cast<uint32_t>(std::stoul(argv[++i])));
            user_set_max_batch = true;
        }
        else if (a == "--decode-group" && i + 1 < argc) {
            decode_group = static_cast<uint32_t>(std::stoul(argv[++i]));
            if (decode_group != 1 && decode_group != 2 && decode_group != 4) {
                std::cerr << "ERROR: --decode-group must be 1, 2, or 4\n";
                return 2;
            }
        }
        else if (a == "--no-wmma") no_wmma = true;
        else if (a == "--profile") profile = true;
    }

    try {
        auto wall_t0 = std::chrono::steady_clock::now();
        int dev_id = 0;
        CUDA_CHECK(cudaGetDevice(&dev_id));
        cudaDeviceProp dev_prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&dev_prop, dev_id));
        cudaFuncAttributes wmma_attr{};
        CUDA_CHECK(cudaFuncGetAttributes(&wmma_attr, ker_qlinear_batch_i8_wmma));
        const bool use_wmma = (!no_wmma)
                           && ((dev_prop.major * 10 + dev_prop.minor) >= 75)
                           && (wmma_attr.binaryVersion >= 75);

        IntHydraModelHost m = load_ihm1_model(model_path);
        DeviceModelOwner dmod(m);

        std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
        if (!fin) throw std::runtime_error("Failed to open input: " + in_path);
        size_t in_sz = static_cast<size_t>(fin.tellg());
        fin.seekg(0);
        std::vector<uint8_t> in_buf(in_sz);
        if (in_sz > 0) fin.read(reinterpret_cast<char*>(in_buf.data()), in_sz);

        struct EventPool {
            cudaEvent_t ev0{}, ev1{}, ev2{}, ev3{}, ev5{}, ev6{};
            cudaEvent_t ev_l[8][3]{};
            EventPool() {
                CUDA_CHECK(cudaEventCreate(&ev0));
                CUDA_CHECK(cudaEventCreate(&ev1));
                CUDA_CHECK(cudaEventCreate(&ev2));
                CUDA_CHECK(cudaEventCreate(&ev3));
                CUDA_CHECK(cudaEventCreate(&ev5));
                CUDA_CHECK(cudaEventCreate(&ev6));
                for (int l = 0; l < 8; ++l) {
                    for (int k = 0; k < 3; ++k) CUDA_CHECK(cudaEventCreate(&ev_l[l][k]));
                }
            }
            ~EventPool() {
                cudaEventDestroy(ev0); cudaEventDestroy(ev1); cudaEventDestroy(ev2);
                cudaEventDestroy(ev3); cudaEventDestroy(ev5); cudaEventDestroy(ev6);
                for (int l = 0; l < 8; ++l) {
                    for (int k = 0; k < 3; ++k) cudaEventDestroy(ev_l[l][k]);
                }
            }
        } ev;
        cudaEvent_t ev0 = ev.ev0, ev1 = ev.ev1, ev2 = ev.ev2, ev3 = ev.ev3, ev5 = ev.ev5, ev6 = ev.ev6;

        if (mode == "encode") {
            if (block_bytes == 0 || (block_bytes % m.K) != 0) throw std::runtime_error("Invalid block_bytes");
            uint32_t max_words_per_block = block_bytes / m.K;
            if (max_words_per_block > 65535U) {
                throw std::runtime_error("block_bytes / K exceeds CUDA grid.y limit (65535)");
            }
            uint64_t orig_len = in_sz;
            uint32_t tail_len = static_cast<uint32_t>(orig_len % m.K);
            uint64_t body_len = orig_len - tail_len;
            uint64_t n_blocks_u64 = (body_len == 0ULL) ? 0ULL : ((body_len + block_bytes - 1ULL) / block_bytes);
            if (n_blocks_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                throw std::runtime_error("Input exceeds IHB2 32-bit block count limit");
            }
            uint32_t n_blocks = static_cast<uint32_t>(n_blocks_u64);

            std::vector<uint8_t> out_buf;
            const uint8_t magic_ihb[4] = {'I', 'H', 'B', '2'};
            uint32_t orig_crc32 = crc32_ieee(in_buf.data(), in_buf.size());
            out_buf.insert(out_buf.end(), magic_ihb, magic_ihb + 4);
            append_le64(out_buf, m.model_hash);
            append_le64(out_buf, orig_len);
            append_le32(out_buf, orig_crc32);
            append_le32(out_buf, block_bytes);
            append_le32(out_buf, n_blocks);
            append_le32(out_buf, tail_len);
            if (tail_len > 0) out_buf.insert(out_buf.end(), in_buf.data() + body_len, in_buf.data() + orig_len);

            BlockStats tot{};
            double h2d_ms = 0, pre_gemm_ms = 0, ssm_ms = 0, post_gemm_ms = 0, routed_ms = 0, d2h_ms = 0, gpu_span_ms = 0;

            if (n_blocks > 0) {
                const uint32_t D = m.d_model, ED = m.d_inner, N = m.d_state, R = m.dt_rank;
                const uint32_t cap_blocks = std::min<uint32_t>(n_blocks, max_batch_blocks);
                const uint64_t cap_words_u64 = static_cast<uint64_t>(cap_blocks) * max_words_per_block;
                if (cap_words_u64 > static_cast<uint64_t>(UINT32_MAX) ||
                    cap_words_u64 * static_cast<uint64_t>(R) > static_cast<uint64_t>(UINT32_MAX)) {
                    throw std::runtime_error("Wave batch exceeds 32-bit kernel index limit; reduce --max-batch-blocks");
                }
                const uint32_t cap_words = static_cast<uint32_t>(cap_words_u64);
                const uint32_t max_rw = max_words_per_block * 4 + 16;
                const uint32_t max_rb = max_words_per_block * 2 + 4;

                uint8_t *d_raw_in = nullptr, *d_words_m = nullptr, *d_raw_out = nullptr;
                uint32_t *d_offs = nullptr, *d_nws = nullptr, *d_rans_out = nullptr, *d_rans_lens = nullptr, *d_raw_lens = nullptr;
                int16_t *d_chunk_in = nullptr, *d_x_seq = nullptr, *d_ln1 = nullptr, *d_xz = nullptr;
                int16_t *d_xs = nullptr, *d_zs = nullptr, *d_dbc = nullptr, *d_delta = nullptr, *d_dt = nullptr;
                int16_t *d_gated = nullptr, *d_mout = nullptr, *d_ln2 = nullptr, *d_ffh = nullptr, *d_ffout = nullptr, *d_H = nullptr;
                WordRoutedOut* d_word_out = nullptr;
                BlockStats* d_st = nullptr;

                // Allocate bounded wave workspace ONCE and reuse across all waves
                CUDA_CHECK(cudaMalloc(&d_raw_in, static_cast<size_t>(cap_words) * 4));
                CUDA_CHECK(cudaMalloc(&d_words_m, static_cast<size_t>(cap_words) * 4));
                CUDA_CHECK(cudaMalloc(&d_offs, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_nws, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_chunk_in, static_cast<size_t>(cap_words) * 4 * D * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_x_seq, static_cast<size_t>(cap_words) * D * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_ln1, static_cast<size_t>(cap_words) * D * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_xz, static_cast<size_t>(cap_words) * 2 * ED * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_xs, static_cast<size_t>(cap_words) * ED * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_zs, static_cast<size_t>(cap_words) * ED * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_dbc, static_cast<size_t>(cap_words) * (R + 2 * N) * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_delta, static_cast<size_t>(cap_words) * R * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_dt, static_cast<size_t>(cap_words) * ED * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_gated, static_cast<size_t>(cap_words) * ED * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_mout, static_cast<size_t>(cap_words) * D * sizeof(int16_t)));
                if (m.ffn_mult > 0U) {
                    CUDA_CHECK(cudaMalloc(&d_ln2, static_cast<size_t>(cap_words) * D * sizeof(int16_t)));
                    CUDA_CHECK(cudaMalloc(&d_ffh, static_cast<size_t>(cap_words) * m.ffn_mult * D * sizeof(int16_t)));
                    CUDA_CHECK(cudaMalloc(&d_ffout, static_cast<size_t>(cap_words) * D * sizeof(int16_t)));
                }
                CUDA_CHECK(cudaMalloc(&d_H, static_cast<size_t>(cap_words) * D * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_word_out, static_cast<size_t>(cap_words) * sizeof(WordRoutedOut)));
                CUDA_CHECK(cudaMalloc(&d_rans_out, static_cast<size_t>(cap_blocks) * max_rw * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_rans_lens, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_raw_out, static_cast<size_t>(cap_blocks) * max_rb));
                CUDA_CHECK(cudaMalloc(&d_raw_lens, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_st, cap_blocks * sizeof(BlockStats)));

                // Preallocate host scratch buffers BEFORE CUDA event recording
                std::vector<uint32_t> blk_word_offs(cap_blocks), blk_nwords(cap_blocks);
                std::vector<uint32_t> h_rans_lens(cap_blocks), h_raw_lens(cap_blocks);
                std::vector<uint32_t> h_rans_out(static_cast<size_t>(cap_blocks) * max_rw);
                std::vector<uint8_t> h_raw_out(static_cast<size_t>(cap_blocks) * max_rb);
                std::vector<BlockStats> h_st(cap_blocks);

                for (uint32_t b0 = 0; b0 < n_blocks; b0 += cap_blocks) {
                    uint32_t nb = std::min<uint32_t>(cap_blocks, n_blocks - b0);
                    uint32_t wave_words = 0, wave_max_nw = 0;
                    size_t wave_off_bytes = static_cast<size_t>(b0) * block_bytes;
                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        size_t off = static_cast<size_t>(b0 + bi) * block_bytes;
                        size_t blen = std::min<size_t>(block_bytes, body_len - off);
                        uint32_t nw = static_cast<uint32_t>(blen / m.K);
                        blk_word_offs[bi] = wave_words;
                        blk_nwords[bi] = nw;
                        wave_words += nw;
                        if (nw > wave_max_nw) wave_max_nw = nw;
                    }
                    size_t wave_bytes = static_cast<size_t>(wave_words) * 4;

                    CUDA_CHECK(cudaEventRecord(ev0));
                    CUDA_CHECK(cudaMemcpy(d_raw_in, in_buf.data() + wave_off_bytes, wave_bytes, cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_offs, blk_word_offs.data(), nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_nws, blk_nwords.data(), nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaEventRecord(ev1));

                    ker_prepare_words_and_embeds<<<dim3(nb, wave_max_nw), D>>>(
                        dmod.d, d_raw_in, d_offs, d_nws, nb, d_words_m, d_chunk_in
                    );
                    launch_qlinear(dmod.d.chunk_proj, d_chunk_in, d_x_seq, wave_words, use_wmma);
                    ker_insert_bos<<<nb, D>>>(dmod.d.bos_embed_q10, d_offs, nb, D, d_x_seq);

                    // Enqueue all L layers asynchronously with ZERO inter-layer host syncs
                    for (uint32_t l = 0; l < m.num_layers; ++l) {
                        const MambaBlockDev& blk = dmod.h_blocks[l];
                        ker_layernorm_batch<<<(wave_words + 3U) >> 2, 128>>>(d_x_seq, blk.ln1_g, blk.ln1_b, d_ln1, wave_words, D);
                        launch_qlinear(blk.in_proj, d_ln1, d_xz, wave_words, use_wmma);
                        ker_conv1d_silu_prefill<<<dim3(nb, wave_max_nw), ED>>>(
                            blk, dmod.d.silu_lut, ED, m.d_conv, d_xz, d_offs, d_nws, nb, d_xs, d_zs
                        );
                        launch_qlinear(blk.x_proj, d_xs, d_dbc, wave_words, use_wmma);
                        ker_extract_delta<<<(static_cast<size_t>(wave_words) * R + 255U) / 256U, 256U>>>(d_dbc, d_delta, wave_words, R, R + 2 * N);
                        launch_qlinear(blk.dt_proj, d_delta, d_dt, wave_words, use_wmma);
                        if (profile) CUDA_CHECK(cudaEventRecord(ev.ev_l[l][0]));

                        if (N == 16U) {
                            ker_ssm_scan_blocks_tpl<16U><<<nb, ED>>>(
                                blk, dmod.d.softplus_lut, dmod.d.exp_neg_lut, ED, N, R,
                                d_xs, d_zs, d_dbc, d_dt, d_offs, d_nws, nb, d_gated
                            );
                        } else {
                            ker_ssm_scan_blocks_tpl<0U><<<nb, ED>>>(
                                blk, dmod.d.softplus_lut, dmod.d.exp_neg_lut, ED, N, R,
                                d_xs, d_zs, d_dbc, d_dt, d_offs, d_nws, nb, d_gated
                            );
                        }
                        if (profile) CUDA_CHECK(cudaEventRecord(ev.ev_l[l][1]));

                        launch_qlinear(blk.out_proj, d_gated, d_mout, wave_words, use_wmma);
                        const int16_t* res_in = d_mout;
                        if (m.ffn_mult > 0U) {
                            ker_layernorm_batch<<<(wave_words + 3U) >> 2, 128>>>(d_mout, blk.ln2_g, blk.ln2_b, d_ln2, wave_words, D);
                            launch_qlinear(blk.ff1, d_ln2, d_ffh, wave_words, use_wmma);
                            size_t ffh_n = static_cast<size_t>(wave_words) * m.ffn_mult * D;
                            ker_gelu_inplace<<<(ffh_n + 255) / 256, 256>>>(d_ffh, dmod.d.gelu_lut, ffh_n);
                            launch_qlinear(blk.ff2, d_ffh, d_ffout, wave_words, use_wmma);
                            res_in = d_ffout;
                        }
                        if (l + 1 < m.num_layers) {
                            size_t x_n = static_cast<size_t>(wave_words) * D;
                            ker_residual_add_inplace<<<(x_n + 255) / 256, 256>>>(d_x_seq, res_in, x_n);
                        } else {
                            ker_residual_bnorm<<<(wave_words + 3U) >> 2, 128>>>(d_x_seq, res_in, dmod.d.bnorm_g, dmod.d.bnorm_b, d_H, wave_words, D);
                        }
                        if (profile) CUDA_CHECK(cudaEventRecord(ev.ev_l[l][2]));
                    }

                    // Multi-warp parallel per-word routing & CDF evaluation + per-block rANS packer
                    uint32_t wpb = std::min<uint32_t>(16U, std::max<uint32_t>(1U, wave_max_nw));
                    ker_routed_eval_words<<<dim3(nb, wpb), 32>>>(
                        dmod.d, d_H, d_words_m, d_offs, d_nws, nb, d_word_out
                    );
                    ker_pack_rans_blocks<<<(nb + 63U) / 64U, 64U>>>(
                        d_word_out, d_offs, d_nws, nb,
                        max_rw, max_rb, d_rans_out, d_rans_lens, d_raw_out, d_raw_lens, d_st
                    );
                    CUDA_CHECK(cudaGetLastError());
                    if (profile) CUDA_CHECK(cudaEventRecord(ev5));

                    CUDA_CHECK(cudaMemcpy(h_rans_lens.data(), d_rans_lens, nb * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_raw_lens.data(), d_raw_lens, nb * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_rans_out.data(), d_rans_out, static_cast<size_t>(nb) * max_rw * sizeof(uint32_t), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_raw_out.data(), d_raw_out, static_cast<size_t>(nb) * max_rb, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_st.data(), d_st, nb * sizeof(BlockStats), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaEventRecord(ev6));
                    CUDA_CHECK(cudaEventSynchronize(ev6));

                    float t_span = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&t_span, ev0, ev6));
                    gpu_span_ms += t_span;
                    if (profile) {
                        float t_h2d = 0, t_rout = 0, t_d2h = 0;
                        CUDA_CHECK(cudaEventElapsedTime(&t_h2d, ev0, ev1));
                        for (uint32_t l = 0; l < m.num_layers; ++l) {
                            float lp = 0, ls = 0, lpo = 0;
                            cudaEvent_t l_start = (l == 0) ? ev1 : ev.ev_l[l - 1][2];
                            CUDA_CHECK(cudaEventElapsedTime(&lp, l_start, ev.ev_l[l][0]));
                            CUDA_CHECK(cudaEventElapsedTime(&ls, ev.ev_l[l][0], ev.ev_l[l][1]));
                            CUDA_CHECK(cudaEventElapsedTime(&lpo, ev.ev_l[l][1], ev.ev_l[l][2]));
                            pre_gemm_ms += lp; ssm_ms += ls; post_gemm_ms += lpo;
                        }
                        CUDA_CHECK(cudaEventElapsedTime(&t_rout, ev.ev_l[m.num_layers - 1][2], ev5));
                        CUDA_CHECK(cudaEventElapsedTime(&t_d2h, ev5, ev6));
                        h2d_ms += t_h2d; routed_ms += t_rout; d2h_ms += t_d2h;
                    }

                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        uint32_t nrw = h_rans_lens[bi];
                        uint32_t nrb = h_raw_lens[bi];
                        append_le32(out_buf, blk_nwords[bi]);
                        append_le32(out_buf, nrw);
                        append_le32(out_buf, nrb);
                        const uint32_t* rw = h_rans_out.data() + static_cast<size_t>(bi) * max_rw;
                        for (uint32_t i = 0; i < nrw; ++i) append_le32(out_buf, rw[i]);
                        const uint8_t* rb = h_raw_out.data() + static_cast<size_t>(bi) * max_rb;
                        if (nrb > 0) out_buf.insert(out_buf.end(), rb, rb + nrb);
                        tot.add(h_st[bi]);
                    }
                }

                cudaFree(d_raw_in); cudaFree(d_words_m); cudaFree(d_offs); cudaFree(d_nws);
                cudaFree(d_chunk_in); cudaFree(d_x_seq); cudaFree(d_ln1); cudaFree(d_xz);
                cudaFree(d_xs); cudaFree(d_zs); cudaFree(d_dbc); cudaFree(d_delta); cudaFree(d_dt);
                cudaFree(d_gated); cudaFree(d_mout); cudaFree(d_ln2); cudaFree(d_ffh); cudaFree(d_ffout);
                cudaFree(d_H); cudaFree(d_word_out); cudaFree(d_rans_out); cudaFree(d_rans_lens);
                cudaFree(d_raw_out); cudaFree(d_raw_lens); cudaFree(d_st);
            }

            std::ofstream fout(out_path, std::ios::binary);
            if (!fout) throw std::runtime_error("Failed to open output: " + out_path);
            fout.write(reinterpret_cast<const char*>(out_buf.data()), out_buf.size());

            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
            double gpu_ms = gpu_span_ms;
            print_json_metrics("gpu-encode", orig_len, out_buf.size(), m.model_file_bytes, gpu_ms, block_bytes, 1, tot);
            if (profile) {
                std::fprintf(stderr,
                    "{\"profile\":\"gpu-encode\",\"max_batch_blocks\":%u,\"use_wmma\":%s,\"h2d_ms\":%.3f,\"pre_ssm_gemm_ms\":%.3f,"
                    "\"ssm_scan_ms\":%.3f,\"post_ssm_gemm_ms\":%.3f,\"routed_rans_ms\":%.3f,\"d2h_ms\":%.3f,"
                    "\"gpu_total_ms\":%.3f,\"wall_ms\":%.3f}\n",
                    max_batch_blocks, use_wmma ? "true" : "false", h2d_ms, pre_gemm_ms, ssm_ms, post_gemm_ms, routed_ms, d2h_ms, gpu_ms, wall_ms);
            }
            return 0;
        } else if (mode == "decode") {
            DecodedContainerHeader h = parse_ihb_container(m, in_buf);
            std::vector<uint8_t> out_buf(h.orig_len);
            if (h.tail_len > 0) std::memcpy(out_buf.data() + (h.orig_len - h.tail_len), h.tail.data(), h.tail_len);

            BlockStats tot{};
            double h2d_ms = 0, dec_ms = 0, d2h_ms = 0;
            const uint32_t dec_batch_blocks = user_set_max_batch ? max_batch_blocks : 4096U;

            if (h.n_blocks > 0) {
                const uint32_t cap_blocks = std::min<uint32_t>(h.n_blocks, dec_batch_blocks);

                // Pre-scan wave sizes so device workspace is allocated ONCE with strictly bounded VRAM
                size_t max_wave_words = 0, max_wave_rans = 0, max_wave_raw = 0;
                for (uint32_t b0 = 0; b0 < h.n_blocks; b0 += cap_blocks) {
                    uint32_t nb = std::min<uint32_t>(cap_blocks, h.n_blocks - b0);
                    size_t ww = 0, wr = 0, wrb = 0;
                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        const auto& blk = h.blocks[b0 + bi];
                        ww += blk.n_words;
                        wr += blk.rans_words.size();
                        wrb += blk.raw_bytes.size();
                    }
                    if (ww > max_wave_words) max_wave_words = ww;
                    if (wr > max_wave_rans) max_wave_rans = wr;
                    if (wrb > max_wave_raw) max_wave_raw = wrb;
                }

                uint64_t *d_wo = nullptr, *d_ro = nullptr, *d_rawo = nullptr;
                uint32_t *d_nw = nullptr, *d_ri = nullptr, *d_rl = nullptr, *d_rawl = nullptr;
                uint8_t *d_rawi = nullptr, *d_out = nullptr;
                int16_t* d_conv_st = nullptr;
                int32_t* d_ssm_st = nullptr;
                int* d_ok = nullptr;
                BlockStats* d_st = nullptr;

                CUDA_CHECK(cudaMalloc(&d_wo, cap_blocks * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_nw, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_ri, std::max<size_t>(1, max_wave_rans) * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_ro, cap_blocks * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_rl, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_rawi, std::max<size_t>(1, max_wave_raw)));
                CUDA_CHECK(cudaMalloc(&d_rawo, cap_blocks * sizeof(uint64_t)));
                CUDA_CHECK(cudaMalloc(&d_rawl, cap_blocks * sizeof(uint32_t)));
                CUDA_CHECK(cudaMalloc(&d_conv_st, static_cast<size_t>(cap_blocks) * m.num_layers * m.d_inner * (m.d_conv - 1) * sizeof(int16_t)));
                CUDA_CHECK(cudaMalloc(&d_ssm_st, static_cast<size_t>(cap_blocks) * m.num_layers * m.d_inner * m.d_state * sizeof(int32_t)));
                CUDA_CHECK(cudaMalloc(&d_out, std::max<size_t>(1, max_wave_words) * 4));
                CUDA_CHECK(cudaMalloc(&d_ok, cap_blocks * sizeof(int)));
                CUDA_CHECK(cudaMalloc(&d_st, cap_blocks * sizeof(BlockStats)));

                // Preallocate host scratch buffers BEFORE CUDA event timing
                std::vector<uint64_t> blk_word_offs(cap_blocks), rans_offs(cap_blocks), raw_offs(cap_blocks);
                std::vector<uint32_t> blk_nwords(cap_blocks), rans_lens(cap_blocks), raw_lens(cap_blocks);
                std::vector<uint32_t> flat_rans;
                std::vector<uint8_t> flat_raw;
                flat_rans.reserve(max_wave_rans);
                flat_raw.reserve(max_wave_raw);
                std::vector<int> h_ok(cap_blocks, 0);
                std::vector<BlockStats> h_st(cap_blocks);

                size_t out_byte_cursor = 0;
                for (uint32_t b0 = 0; b0 < h.n_blocks; b0 += cap_blocks) {
                    uint32_t nb = std::min<uint32_t>(cap_blocks, h.n_blocks - b0);
                    flat_rans.clear();
                    flat_raw.clear();
                    uint64_t wave_words = 0;

                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        const auto& blk = h.blocks[b0 + bi];
                        blk_word_offs[bi] = wave_words;
                        blk_nwords[bi] = blk.n_words;
                        wave_words += blk.n_words;
                        rans_offs[bi] = static_cast<uint64_t>(flat_rans.size());
                        rans_lens[bi] = static_cast<uint32_t>(blk.rans_words.size());
                        flat_rans.insert(flat_rans.end(), blk.rans_words.begin(), blk.rans_words.end());
                        raw_offs[bi] = static_cast<uint64_t>(flat_raw.size());
                        raw_lens[bi] = static_cast<uint32_t>(blk.raw_bytes.size());
                        flat_raw.insert(flat_raw.end(), blk.raw_bytes.begin(), blk.raw_bytes.end());
                    }

                    CUDA_CHECK(cudaEventRecord(ev0));
                    CUDA_CHECK(cudaMemcpy(d_wo, blk_word_offs.data(), nb * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_nw, blk_nwords.data(), nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
                    if (!flat_rans.empty()) CUDA_CHECK(cudaMemcpy(d_ri, flat_rans.data(), flat_rans.size() * sizeof(uint32_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_ro, rans_offs.data(), nb * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_rl, rans_lens.data(), nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
                    if (!flat_raw.empty()) CUDA_CHECK(cudaMemcpy(d_rawi, flat_raw.data(), flat_raw.size(), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_rawo, raw_offs.data(), nb * sizeof(uint64_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaMemcpy(d_rawl, raw_lens.data(), nb * sizeof(uint32_t), cudaMemcpyHostToDevice));
                    CUDA_CHECK(cudaEventRecord(ev1));

                    if (m.d_model <= 64U && m.d_inner <= 128U) {
                        if (decode_group == 4U) {
                            ker_routed_decode_warp_multi<64U, 128U, 4U><<<(nb + 3U) >> 2, 32>>>(
                                dmod.d, d_wo, d_nw, d_ri, d_ro, d_rl, d_rawi, d_rawo, d_rawl,
                                nb, d_conv_st, d_ssm_st, d_out, d_ok, d_st
                            );
                        } else if (decode_group == 2U) {
                            ker_routed_decode_warp_multi<64U, 128U, 2U><<<(nb + 1U) >> 1, 32>>>(
                                dmod.d, d_wo, d_nw, d_ri, d_ro, d_rl, d_rawi, d_rawo, d_rawl,
                                nb, d_conv_st, d_ssm_st, d_out, d_ok, d_st
                            );
                        } else {
                            ker_routed_decode_warp<64U, 128U><<<nb, 32>>>(
                                dmod.d, d_wo, d_nw, d_ri, d_ro, d_rl, d_rawi, d_rawo, d_rawl,
                                nb, d_conv_st, d_ssm_st, d_out, d_ok, d_st
                            );
                        }
                    } else if (m.d_model <= 128U && m.d_inner <= 256U) {
                        if (decode_group == 4U) {
                            throw std::runtime_error("--decode-group 4 is only supported for d_model <= 64, d_inner <= 128");
                        } else if (decode_group == 2U) {
                            ker_routed_decode_warp_multi<128U, 256U, 2U><<<(nb + 1U) >> 1, 32>>>(
                                dmod.d, d_wo, d_nw, d_ri, d_ro, d_rl, d_rawi, d_rawo, d_rawl,
                                nb, d_conv_st, d_ssm_st, d_out, d_ok, d_st
                            );
                        } else {
                            ker_routed_decode_warp<128U, 256U><<<nb, 32>>>(
                                dmod.d, d_wo, d_nw, d_ri, d_ro, d_rl, d_rawi, d_rawo, d_rawl,
                                nb, d_conv_st, d_ssm_st, d_out, d_ok, d_st
                            );
                        }
                    } else {
                        if (decode_group != 1U) {
                            throw std::runtime_error("--decode-group > 1 is not supported for d_model > 128");
                        }
                        ker_routed_decode_warp<256U, 512U><<<nb, 32>>>(
                            dmod.d, d_wo, d_nw, d_ri, d_ro, d_rl, d_rawi, d_rawo, d_rawl,
                            nb, d_conv_st, d_ssm_st, d_out, d_ok, d_st
                        );
                    }
                    CUDA_CHECK(cudaGetLastError());
                    CUDA_CHECK(cudaEventRecord(ev2));

                    size_t wave_out_bytes = static_cast<size_t>(wave_words) * 4;
                    CUDA_CHECK(cudaMemcpy(out_buf.data() + out_byte_cursor, d_out, wave_out_bytes, cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_ok.data(), d_ok, nb * sizeof(int), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaMemcpy(h_st.data(), d_st, nb * sizeof(BlockStats), cudaMemcpyDeviceToHost));
                    CUDA_CHECK(cudaEventRecord(ev3));
                    CUDA_CHECK(cudaEventSynchronize(ev3));

                    float t_h2d = 0, t_dec = 0, t_d2h = 0;
                    CUDA_CHECK(cudaEventElapsedTime(&t_h2d, ev0, ev1));
                    CUDA_CHECK(cudaEventElapsedTime(&t_dec, ev1, ev2));
                    CUDA_CHECK(cudaEventElapsedTime(&t_d2h, ev2, ev3));
                    h2d_ms += t_h2d; dec_ms += t_dec; d2h_ms += t_d2h;

                    for (uint32_t bi = 0; bi < nb; ++bi) {
                        if (!h_ok[bi]) throw std::runtime_error("GPU decode failed or state/cursor mismatch in block " + std::to_string(b0 + bi));
                        tot.add(h_st[bi]);
                    }
                    out_byte_cursor += wave_out_bytes;
                }

                cudaFree(d_wo); cudaFree(d_nw); cudaFree(d_ri); cudaFree(d_ro); cudaFree(d_rl);
                cudaFree(d_rawi); cudaFree(d_rawo); cudaFree(d_rawl); cudaFree(d_conv_st);
                cudaFree(d_ssm_st); cudaFree(d_out); cudaFree(d_ok); cudaFree(d_st);
            }

            if (h.has_crc32) {
                uint32_t got_crc = crc32_ieee(out_buf.data(), out_buf.size());
                if (got_crc != h.orig_crc32) {
                    throw std::runtime_error("IHB2 CRC32 mismatch (corrupted raw side-stream, tail, or payload)");
                }
            }

            std::ofstream fout(out_path, std::ios::binary);
            if (!fout) throw std::runtime_error("Failed to open output: " + out_path);
            if (!out_buf.empty()) fout.write(reinterpret_cast<const char*>(out_buf.data()), out_buf.size());

            double wall_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - wall_t0).count();
            double gpu_ms = h2d_ms + dec_ms + d2h_ms;
            print_json_metrics("gpu-decode", h.orig_len, in_buf.size(), m.model_file_bytes, gpu_ms, h.block_bytes, 1, tot);
            if (profile) {
                std::fprintf(stderr,
                    "{\"profile\":\"gpu-decode\",\"max_batch_blocks\":%u,\"decode_group\":%u,\"h2d_ms\":%.3f,\"decode_kernel_ms\":%.3f,\"d2h_ms\":%.3f,\"gpu_total_ms\":%.3f,\"wall_ms\":%.3f}\n",
                    dec_batch_blocks, decode_group, h2d_ms, dec_ms, d2h_ms, gpu_ms, wall_ms);
            }
            return 0;
        } else {
            throw std::runtime_error("Unknown mode: " + mode);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
