#pragma once
// Shared Frozen Integer Arithmetic, IHM1 Model Loader, IHB2/IHB1 Container I/O,
// CRC32 Integrity Check, Cumulative 16-bit CDF, and 16-bit rANS Primitives.
//
// Single source of truth for BOTH:
//   - CPU Golden Reference (int_hydra_codec.cpp)
//   - CUDA GPU Port        (int_hydra_gpu.cu)
//
// ZERO floating-point operations anywhere in inference, gating, CDF, or rANS.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__AVX2__) && !defined(__CUDACC__)
#include <immintrin.h>
#endif

#ifdef __CUDACC__
#define HD __host__ __device__
#else
#define HD
#endif

namespace ih {

static constexpr int Q_ACT = 10;          // 1.0 = 1024  (int16 activations)
static constexpr int Q_DT = 14;           // 1.0 = 16384 (uint32 softplus output)
static constexpr int Q_U = 12;            // 1.0 = 4096  (-A * dt input to exp_neg LUT)
static constexpr int Q_STATE = 16;        // 1.0 = 65536 (int32 SSM state h, uint32 decay dA in [0..65536])
static constexpr int Q_LOGIT = 8;         // 1.0 = 256   (int16 logits & gate scores)
static constexpr int REQ_SHIFT = 20;      // Per-channel requantization right shift
static constexpr int64_t LN_EPS_Q20 = 10; // eps = 1e-5 in Q20

static constexpr int SILU_MIN = -16384;
static constexpr int SILU_MAX = 16383;
static constexpr int SILU_LEN = 32768;
static constexpr int EXP_NEG_LEN = 65536;
static constexpr int SM_EXP_LEN = 4096;

static constexpr uint64_t RANS_L = 1ULL << 31;
static constexpr uint32_t RANS_P = 16;
static constexpr uint32_t RANS_M = 1U << RANS_P; // 65536

static constexpr size_t LUTS_BYTES =
    SILU_LEN * 2 + SILU_LEN * 2 + SILU_LEN * 4 + EXP_NEG_LEN * 4 + SM_EXP_LEN * 4; // 540,672 B

// ── Exact Portable Integer Primitives (Standard C++17 & CUDA, zero UB) ──

HD static inline int64_t floor_rshift_i64(int64_t x, int shift) {
    if (shift <= 0) return x;
#if defined(__GNUC__) || defined(__clang__) || defined(__CUDACC__)
    static_assert((static_cast<int64_t>(-1) >> 1) == -1 && (static_cast<int64_t>(-3) >> 1) == -2,
                  "Expected two's-complement arithmetic right shift");
    return x >> shift;
#else
    if (x >= 0) {
        return static_cast<int64_t>(static_cast<uint64_t>(x) >> shift);
    }
    uint64_t mag = static_cast<uint64_t>(-(x + 1)) + 1ULL;
    uint64_t q = (mag + ((1ULL << shift) - 1ULL)) >> shift;
    return -static_cast<int64_t>(q);
#endif
}

HD static inline int64_t q_shift_round(int64_t x, int shift) {
    if (shift <= 0) return x;
    return floor_rshift_i64(x + (1LL << (shift - 1)), shift);
}

HD static inline int16_t clamp_i16(int64_t x) {
    if (x < -32768) return -32768;
    if (x > 32767) return 32767;
    return static_cast<int16_t>(x);
}

HD static inline int32_t clamp_i32_sym(int64_t x) {
    if (x < -0x7FFFFFFFLL) return -0x7FFFFFFF;
    if (x > 0x7FFFFFFFLL) return 0x7FFFFFFF;
    return static_cast<int32_t>(x);
}

HD static inline int8_t clamp_i8_sym(int64_t x) {
    if (x < -127) return -127;
    if (x > 127) return 127;
    return static_cast<int8_t>(x);
}

HD static inline uint64_t isqrt_u64(uint64_t x) {
    if (x == 0) return 0;
    uint64_t res = 0;
    uint64_t bit = 1ULL << 62;
    while (bit > x) bit >>= 2;
    while (bit != 0) {
        if (x >= res + bit) {
            x -= res + bit;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    return res;
}

HD static inline int16_t lut_silu(int16_t x, const int16_t* lut) {
    int64_t x64 = x;
    if (x64 > SILU_MAX) return x;
    if (x64 < SILU_MIN) return 0;
    return lut[x64 - SILU_MIN];
}

HD static inline int16_t lut_gelu(int16_t x, const int16_t* lut) {
    int64_t x64 = x;
    if (x64 > SILU_MAX) return x;
    if (x64 < SILU_MIN) return 0;
    return lut[x64 - SILU_MIN];
}

HD static inline int64_t lut_softplus(int16_t x, const uint32_t* lut) {
    int64_t x64 = x;
    if (x64 > SILU_MAX) return x64 << (Q_DT - Q_ACT);
    if (x64 < SILU_MIN) return 0;
    return static_cast<int64_t>(lut[x64 - SILU_MIN]);
}

HD static inline void int_layernorm_row(const int16_t* x, const int16_t* g, const int16_t* b, int16_t* out, uint32_t D) {
    int log2_d = 0;
    while ((1U << log2_d) < D) ++log2_d;
    int64_t sum_x = 0;
    for (uint32_t i = 0; i < D; ++i) sum_x += static_cast<int64_t>(x[i]);
    int64_t mean = q_shift_round(sum_x, log2_d);
    int64_t var_sum = 0;
    for (uint32_t i = 0; i < D; ++i) {
        int64_t di = static_cast<int64_t>(x[i]) - mean;
        var_sum += di * di;
    }
    int64_t var = var_sum >> log2_d;
    int64_t std_v = static_cast<int64_t>(isqrt_u64(static_cast<uint64_t>(var + LN_EPS_Q20)));
    if (std_v < 1) std_v = 1;
    for (uint32_t i = 0; i < D; ++i) {
        int64_t di = static_cast<int64_t>(x[i]) - mean;
        int64_t z = (di * (1LL << Q_ACT)) / std_v; // truncates toward zero
        int64_t val = q_shift_round(z * static_cast<int64_t>(g[i]), Q_ACT) + static_cast<int64_t>(b[i]);
        out[i] = clamp_i16(val);
    }
}

// Register-only 2-symbol cumulative CDF (0-byte stack frame; bit-identical to int_cdf_from_logits(..., 2, ...))
HD static inline void int_cdf2_from_logits(const int16_t* logits_q8, const uint32_t* sm_lut, uint32_t* cdf) {
    int64_t z0 = static_cast<int64_t>(logits_q8[0]);
    int64_t z1 = static_cast<int64_t>(logits_q8[1]);
    int64_t max_z = (z0 > z1) ? z0 : z1;
    int64_t d0 = max_z - z0;
    if (d0 < 0) d0 = 0;
    if (d0 >= SM_EXP_LEN) d0 = SM_EXP_LEN - 1;
    int64_t d1 = max_z - z1;
    if (d1 < 0) d1 = 0;
    if (d1 >= SM_EXP_LEN) d1 = SM_EXP_LEN - 1;
    uint64_t w0 = static_cast<uint64_t>(sm_lut[d0]);
    uint64_t w1 = static_cast<uint64_t>(sm_lut[d1]);
    uint64_t S = w0 + w1;
    constexpr uint64_t FREE_W = static_cast<uint64_t>(RANS_M - 2U);
    cdf[0] = 0;
    cdf[1] = 1U + static_cast<uint32_t>((FREE_W * w0) / S);
    cdf[2] = RANS_M;
}

HD static inline void int_cdf_from_logits(const int16_t* logits_q8, int Ksym, const uint32_t* sm_lut, uint32_t* cdf) {
    int64_t max_z = logits_q8[0];
    for (int i = 1; i < Ksym; ++i) {
        if (logits_q8[i] > max_z) max_z = logits_q8[i];
    }
    uint32_t w[256];
    uint64_t S = 0;
    for (int i = 0; i < Ksym; ++i) {
        int64_t d = max_z - static_cast<int64_t>(logits_q8[i]);
        if (d < 0) d = 0;
        if (d >= SM_EXP_LEN) d = SM_EXP_LEN - 1;
        uint32_t wi = sm_lut[d];
        w[i] = wi;
        S += static_cast<uint64_t>(wi);
    }
    uint64_t free_w = static_cast<uint64_t>(RANS_M - static_cast<uint32_t>(Ksym));
    uint64_t P = 0;
    for (int i = 0; i < Ksym; ++i) {
        cdf[i] = static_cast<uint32_t>(i) + static_cast<uint32_t>((free_w * P) / S);
        P += static_cast<uint64_t>(w[i]);
    }
    cdf[Ksym] = RANS_M;
}

// Fast exact single-symbol CDF query for ENCODE (2 divisions instead of 256; bit-identical to int_cdf_from_logits)
HD static inline void int_cdf_sym_from_logits(
    const int16_t* logits_q8,
    int Ksym,
    const uint32_t* sm_lut,
    uint32_t sym,
    uint32_t& start_out,
    uint32_t& freq_out
) {
    int64_t max_z = logits_q8[0];
    for (int i = 1; i < Ksym; ++i) {
        if (logits_q8[i] > max_z) max_z = logits_q8[i];
    }
    uint64_t P_sym = 0;
    uint64_t w_sym = 0;
    uint64_t S = 0;
    const int isym = static_cast<int>(sym);
    for (int i = 0; i < Ksym; ++i) {
        int64_t d = max_z - static_cast<int64_t>(logits_q8[i]);
        if (d < 0) d = 0;
        if (d >= SM_EXP_LEN) d = SM_EXP_LEN - 1;
        uint64_t wi = static_cast<uint64_t>(sm_lut[d]);
        if (i < isym) P_sym += wi;
        else if (i == isym) w_sym = wi;
        S += wi;
    }
    const uint64_t free_w = static_cast<uint64_t>(RANS_M - static_cast<uint32_t>(Ksym));
    const uint32_t start = sym + static_cast<uint32_t>((free_w * P_sym) / S);
    const uint32_t end = (isym + 1 == Ksym)
        ? RANS_M
        : ((sym + 1U) + static_cast<uint32_t>((free_w * (P_sym + w_sym)) / S));
    start_out = start;
    freq_out = end - start;
}

// Fast exact lazy-CDF symbol decode (10 divisions instead of 256; bit-identical to int_cdf_from_logits + bsearch)
HD static inline void int_cdf_decode_from_logits(
    const int16_t* logits_q8,
    int Ksym,
    const uint32_t* sm_lut,
    uint32_t slot,
    uint32_t& sym_out,
    uint32_t& start_out,
    uint32_t& freq_out
) {
    int64_t max_z = logits_q8[0];
    for (int i = 1; i < Ksym; ++i) {
        if (logits_q8[i] > max_z) max_z = logits_q8[i];
    }
    uint64_t pref[257];
    uint64_t S = 0;
    pref[0] = 0;
    for (int i = 0; i < Ksym; ++i) {
        int64_t d = max_z - static_cast<int64_t>(logits_q8[i]);
        if (d < 0) d = 0;
        if (d >= SM_EXP_LEN) d = SM_EXP_LEN - 1;
        S += static_cast<uint64_t>(sm_lut[d]);
        pref[i + 1] = S;
    }
    const uint64_t free_w = static_cast<uint64_t>(RANS_M - static_cast<uint32_t>(Ksym));
    int lo = 0, hi = Ksym;
    while (lo + 1 < hi) {
        int mid = (lo + hi) >> 1;
        uint32_t c_mid = static_cast<uint32_t>(mid) + static_cast<uint32_t>((free_w * pref[mid]) / S);
        if (c_mid <= slot) lo = mid;
        else hi = mid;
    }
    uint32_t s = static_cast<uint32_t>(lo);
    uint32_t start = s + static_cast<uint32_t>((free_w * pref[lo]) / S);
    uint32_t end = (lo + 1 == Ksym)
        ? RANS_M
        : ((s + 1U) + static_cast<uint32_t>((free_w * pref[lo + 1]) / S));
    sym_out = s;
    start_out = start;
    freq_out = end - start;
}

// ── Alignment-safe explicit little-endian helpers (Host) ──

static inline uint16_t read_le16(const uint8_t* p) {
    return static_cast<uint16_t>(p[0]) | (static_cast<uint16_t>(p[1]) << 8);
}

static inline uint32_t read_le32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0])
         | (static_cast<uint32_t>(p[1]) << 8)
         | (static_cast<uint32_t>(p[2]) << 16)
         | (static_cast<uint32_t>(p[3]) << 24);
}

static inline uint64_t read_le64(const uint8_t* p) {
    return static_cast<uint64_t>(read_le32(p)) | (static_cast<uint64_t>(read_le32(p + 4)) << 32);
}

static inline void append_le32(std::vector<uint8_t>& out, uint32_t v) {
    out.push_back(static_cast<uint8_t>(v & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 8) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 16) & 0xFFU));
    out.push_back(static_cast<uint8_t>((v >> 24) & 0xFFU));
}

static inline void append_le64(std::vector<uint8_t>& out, uint64_t v) {
    append_le32(out, static_cast<uint32_t>(v & 0xFFFFFFFFULL));
    append_le32(out, static_cast<uint32_t>(v >> 32));
}

static inline uint64_t fnv1a_64(const uint8_t* data, size_t len) {
    uint64_t h = 14695981039346656037ULL;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= 1099511628211ULL;
    }
    return h;
}

// Standard IEEE 802.3 CRC32 (0xEDB88320 reflected polynomial; bit-identical to zlib.crc32)
// Thread-safe C++11 magic-static table initialization.
static inline uint32_t crc32_ieee(const uint8_t* data, size_t len) {
    static const std::array<uint32_t, 256> table = []() {
        std::array<uint32_t, 256> t{};
        for (uint32_t i = 0; i < 256U; ++i) {
            uint32_t c = i;
            for (int k = 0; k < 8; ++k) {
                c = (c & 1U) ? (0xEDB88320U ^ (c >> 1)) : (c >> 1);
            }
            t[i] = c;
        }
        return t;
    }();
    uint32_t crc = 0xFFFFFFFFU;
    for (size_t i = 0; i < len; ++i) {
        crc = table[(crc ^ data[i]) & 0xFFU] ^ (crc >> 8);
    }
    return crc ^ 0xFFFFFFFFU;
}

// ── Shared Event & Metrics Structs ──

struct RansEvent {
    uint16_t start;
    uint16_t freq;
};

struct BlockStats {
    uint64_t head_exec[4] = {0, 0, 0, 0};
    uint64_t cdf_builds = 0;
    uint64_t rans_events = 0;
    uint64_t zero_hits = 0;
    uint64_t zero_misses = 0;
    uint64_t low16_hits = 0;
    uint64_t low16_misses = 0;
    uint64_t raw_bypass_words = 0;
    uint64_t raw_side_bytes = 0;

    void add(const BlockStats& o) {
        for (int i = 0; i < 4; ++i) head_exec[i] += o.head_exec[i];
        cdf_builds += o.cdf_builds;
        rans_events += o.rans_events;
        zero_hits += o.zero_hits;
        zero_misses += o.zero_misses;
        low16_hits += o.low16_hits;
        low16_misses += o.low16_misses;
        raw_bypass_words += o.raw_bypass_words;
        raw_side_bytes += o.raw_side_bytes;
    }
};

// ── Exact AVX2 / AVX-VNNI Dot-Product Helpers (100% Bit-Exact with Scalar int64) ──
#if defined(__AVX2__) && !defined(__CUDACC__)
static inline int32_t avx2_hsum_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s = _mm_add_epi32(lo, hi);
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(1, 0, 3, 2)));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, _MM_SHUFFLE(2, 3, 0, 1)));
    return _mm_cvtsi128_si32(s);
}

static inline int64_t avx2_hsum_epi32_to_i64(__m256i v) {
    alignas(32) int32_t lanes[8];
    _mm256_store_si256(reinterpret_cast<__m256i*>(lanes), v);
    return static_cast<int64_t>(lanes[0]) + static_cast<int64_t>(lanes[1])
         + static_cast<int64_t>(lanes[2]) + static_cast<int64_t>(lanes[3])
         + static_cast<int64_t>(lanes[4]) + static_cast<int64_t>(lanes[5])
         + static_cast<int64_t>(lanes[6]) + static_cast<int64_t>(lanes[7]);
}

// Exact signed int8 x signed int8 -> int32 accumulation.
// Precondition: vx bytes in [-127, 127] (from clamp_i8_sym), vw bytes in [-128, 127].
// Proof: abs_epi8(vw) produces uint8 in [0..128] (including |-128| = 0x80 = 128),
// sign_epi8(vx, vw) produces int8 in [-127..127] (zero overflow since -(-127)=+127).
// Each pair sum in maddubs is in [-32512, +32512], strictly inside int16 [-32768, 32767] -> never saturates!
static inline void avx2_accum_i8_i8(__m256i vx, __m256i vw, __m256i& acc, __m256i ones16) {
    __m256i aw = _mm256_abs_epi8(vw);
    __m256i sx = _mm256_sign_epi8(vx, vw);
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    (void)ones16;
    acc = _mm256_dpbusd_epi32(acc, aw, sx);
#elif defined(__AVXVNNI__)
    (void)ones16;
    acc = _mm256_dpbusd_avx_epi32(acc, aw, sx);
#else
    __m256i prod16 = _mm256_maddubs_epi16(aw, sx);
    acc = _mm256_add_epi32(acc, _mm256_madd_epi16(prod16, ones16));
#endif
}
#endif

// ── Host Model Struct & IHM Loader ──

struct QLinearHost {
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t act_is_i8 = 0;
    uint32_t act_rshift = 0;
    std::vector<int8_t> w_q;
    std::vector<int32_t> mul;
    std::vector<int32_t> b_q;

    inline void quantize_row_i8(const int16_t* x, int8_t* xq) const {
        const int rs = static_cast<int>(act_rshift);
        for (uint32_t j = 0; j < in_dim; ++j) {
            xq[j] = clamp_i8_sym(q_shift_round(static_cast<int64_t>(x[j]), rs));
        }
    }

    inline void forward_row(const int16_t* x, int16_t* out) const {
        if (in_dim > 1024) throw std::runtime_error("QLinear in_dim exceeds 1024");
#if defined(__AVX2__) && !defined(__CUDACC__)
        if (act_is_i8) {
            alignas(32) int8_t xq_stack[1024];
            quantize_row_i8(x, xq_stack);
            const __m256i ones16 = _mm256_set1_epi16(1);
            uint32_t o = 0;
            for (; o + 4 <= out_dim; o += 4) {
                const int8_t* w0 = w_q.data() + static_cast<size_t>(o + 0) * in_dim;
                const int8_t* w1 = w_q.data() + static_cast<size_t>(o + 1) * in_dim;
                const int8_t* w2 = w_q.data() + static_cast<size_t>(o + 2) * in_dim;
                const int8_t* w3 = w_q.data() + static_cast<size_t>(o + 3) * in_dim;
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                uint32_t j = 0;
                for (; j + 32 <= in_dim; j += 32) {
                    __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_stack + j));
                    avx2_accum_i8_i8(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + j)), acc0, ones16);
                    avx2_accum_i8_i8(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + j)), acc1, ones16);
                    avx2_accum_i8_i8(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w2 + j)), acc2, ones16);
                    avx2_accum_i8_i8(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w3 + j)), acc3, ones16);
                }
                int64_t a0 = avx2_hsum_epi32(acc0);
                int64_t a1 = avx2_hsum_epi32(acc1);
                int64_t a2 = avx2_hsum_epi32(acc2);
                int64_t a3 = avx2_hsum_epi32(acc3);
                for (; j < in_dim; ++j) {
                    int64_t xv = static_cast<int64_t>(xq_stack[j]);
                    a0 += xv * static_cast<int64_t>(w0[j]);
                    a1 += xv * static_cast<int64_t>(w1[j]);
                    a2 += xv * static_cast<int64_t>(w2[j]);
                    a3 += xv * static_cast<int64_t>(w3[j]);
                }
                out[o + 0] = clamp_i16(q_shift_round(a0 * static_cast<int64_t>(mul[o + 0]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 0]));
                out[o + 1] = clamp_i16(q_shift_round(a1 * static_cast<int64_t>(mul[o + 1]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 1]));
                out[o + 2] = clamp_i16(q_shift_round(a2 * static_cast<int64_t>(mul[o + 2]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 2]));
                out[o + 3] = clamp_i16(q_shift_round(a3 * static_cast<int64_t>(mul[o + 3]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 3]));
            }
            for (; o < out_dim; ++o) {
                const int8_t* wrow = w_q.data() + static_cast<size_t>(o) * in_dim;
                __m256i accv = _mm256_setzero_si256();
                uint32_t j = 0;
                for (; j + 32 <= in_dim; j += 32) {
                    __m256i vx = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq_stack + j));
                    avx2_accum_i8_i8(vx, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(wrow + j)), accv, ones16);
                }
                int64_t acc = avx2_hsum_epi32(accv);
                for (; j < in_dim; ++j) {
                    acc += static_cast<int64_t>(xq_stack[j]) * static_cast<int64_t>(wrow[j]);
                }
                out[o] = clamp_i16(q_shift_round(acc * static_cast<int64_t>(mul[o]), REQ_SHIFT) + static_cast<int64_t>(b_q[o]));
            }
        } else {
            // Exact int16 x int8: per-lane max over in_dim <= 1024 is 64 * 2^23 = 2^29 < INT32_MAX;
            // horizontal sum widens all 8 lanes to int64 -> zero overflow!
            uint32_t o = 0;
            for (; o + 4 <= out_dim; o += 4) {
                const int8_t* w0 = w_q.data() + static_cast<size_t>(o + 0) * in_dim;
                const int8_t* w1 = w_q.data() + static_cast<size_t>(o + 1) * in_dim;
                const int8_t* w2 = w_q.data() + static_cast<size_t>(o + 2) * in_dim;
                const int8_t* w3 = w_q.data() + static_cast<size_t>(o + 3) * in_dim;
                __m256i acc0 = _mm256_setzero_si256();
                __m256i acc1 = _mm256_setzero_si256();
                __m256i acc2 = _mm256_setzero_si256();
                __m256i acc3 = _mm256_setzero_si256();
                uint32_t j = 0;
                for (; j + 16 <= in_dim; j += 16) {
                    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));
                    acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(vx, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + j)))));
                    acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(vx, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + j)))));
                    acc2 = _mm256_add_epi32(acc2, _mm256_madd_epi16(vx, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + j)))));
                    acc3 = _mm256_add_epi32(acc3, _mm256_madd_epi16(vx, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + j)))));
                }
                int64_t a0 = avx2_hsum_epi32_to_i64(acc0);
                int64_t a1 = avx2_hsum_epi32_to_i64(acc1);
                int64_t a2 = avx2_hsum_epi32_to_i64(acc2);
                int64_t a3 = avx2_hsum_epi32_to_i64(acc3);
                for (; j < in_dim; ++j) {
                    int64_t xv = static_cast<int64_t>(x[j]);
                    a0 += xv * static_cast<int64_t>(w0[j]);
                    a1 += xv * static_cast<int64_t>(w1[j]);
                    a2 += xv * static_cast<int64_t>(w2[j]);
                    a3 += xv * static_cast<int64_t>(w3[j]);
                }
                out[o + 0] = clamp_i16(q_shift_round(a0 * static_cast<int64_t>(mul[o + 0]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 0]));
                out[o + 1] = clamp_i16(q_shift_round(a1 * static_cast<int64_t>(mul[o + 1]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 1]));
                out[o + 2] = clamp_i16(q_shift_round(a2 * static_cast<int64_t>(mul[o + 2]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 2]));
                out[o + 3] = clamp_i16(q_shift_round(a3 * static_cast<int64_t>(mul[o + 3]), REQ_SHIFT) + static_cast<int64_t>(b_q[o + 3]));
            }
            for (; o < out_dim; ++o) {
                const int8_t* wrow = w_q.data() + static_cast<size_t>(o) * in_dim;
                __m256i accv = _mm256_setzero_si256();
                uint32_t j = 0;
                for (; j + 16 <= in_dim; j += 16) {
                    __m256i vx = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x + j));
                    accv = _mm256_add_epi32(accv, _mm256_madd_epi16(vx, _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wrow + j)))));
                }
                int64_t acc = avx2_hsum_epi32_to_i64(accv);
                for (; j < in_dim; ++j) {
                    acc += static_cast<int64_t>(x[j]) * static_cast<int64_t>(wrow[j]);
                }
                out[o] = clamp_i16(q_shift_round(acc * static_cast<int64_t>(mul[o]), REQ_SHIFT) + static_cast<int64_t>(b_q[o]));
            }
        }
#else
        if (act_is_i8) {
            int8_t xq_stack[1024];
            quantize_row_i8(x, xq_stack);
            for (uint32_t o = 0; o < out_dim; ++o) {
                const int8_t* wrow = w_q.data() + static_cast<size_t>(o) * in_dim;
                int64_t acc = 0;
                for (uint32_t j = 0; j < in_dim; ++j) {
                    acc += static_cast<int64_t>(xq_stack[j]) * static_cast<int64_t>(wrow[j]);
                }
                int64_t scaled = q_shift_round(acc * static_cast<int64_t>(mul[o]), REQ_SHIFT) + static_cast<int64_t>(b_q[o]);
                out[o] = clamp_i16(scaled);
            }
        } else {
            for (uint32_t o = 0; o < out_dim; ++o) {
                const int8_t* wrow = w_q.data() + static_cast<size_t>(o) * in_dim;
                int64_t acc = 0;
                for (uint32_t j = 0; j < in_dim; ++j) {
                    acc += static_cast<int64_t>(x[j]) * static_cast<int64_t>(wrow[j]);
                }
                int64_t scaled = q_shift_round(acc * static_cast<int64_t>(mul[o]), REQ_SHIFT) + static_cast<int64_t>(b_q[o]);
                out[o] = clamp_i16(scaled);
            }
        }
#endif
    }

    inline void forward_batch(const int16_t* X, int16_t* Out, int M) const {
        if (in_dim > 1024) throw std::runtime_error("QLinear in_dim exceeds 1024");
#if defined(__AVX2__) && !defined(__CUDACC__)
        // 4-input-row x 2-output-channel tiled GEMM: 4x weight reuse, 8 YMM accumulators (zero spills!)
        int r = 0;
        if (act_is_i8) {
            alignas(32) int8_t xq[4][1024];
            const __m256i ones16 = _mm256_set1_epi16(1);
            for (; r + 4 <= M; r += 4) {
                for (int k = 0; k < 4; ++k) {
                    quantize_row_i8(X + static_cast<size_t>(r + k) * in_dim, xq[k]);
                }
                int16_t* out0 = Out + static_cast<size_t>(r + 0) * out_dim;
                int16_t* out1 = Out + static_cast<size_t>(r + 1) * out_dim;
                int16_t* out2 = Out + static_cast<size_t>(r + 2) * out_dim;
                int16_t* out3 = Out + static_cast<size_t>(r + 3) * out_dim;
                uint32_t o = 0;
                for (; o + 2 <= out_dim; o += 2) {
                    const int8_t* w0 = w_q.data() + static_cast<size_t>(o + 0) * in_dim;
                    const int8_t* w1 = w_q.data() + static_cast<size_t>(o + 1) * in_dim;
                    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
                    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
                    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
                    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
                    uint32_t j = 0;
                    for (; j + 32 <= in_dim; j += 32) {
                        __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + j));
                        __m256i vw1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w1 + j));
                        __m256i vx0 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[0] + j));
                        avx2_accum_i8_i8(vx0, vw0, c00, ones16); avx2_accum_i8_i8(vx0, vw1, c01, ones16);
                        __m256i vx1 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[1] + j));
                        avx2_accum_i8_i8(vx1, vw0, c10, ones16); avx2_accum_i8_i8(vx1, vw1, c11, ones16);
                        __m256i vx2 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[2] + j));
                        avx2_accum_i8_i8(vx2, vw0, c20, ones16); avx2_accum_i8_i8(vx2, vw1, c21, ones16);
                        __m256i vx3 = _mm256_load_si256(reinterpret_cast<const __m256i*>(xq[3] + j));
                        avx2_accum_i8_i8(vx3, vw0, c30, ones16); avx2_accum_i8_i8(vx3, vw1, c31, ones16);
                    }
                    int64_t a00 = avx2_hsum_epi32(c00), a01 = avx2_hsum_epi32(c01);
                    int64_t a10 = avx2_hsum_epi32(c10), a11 = avx2_hsum_epi32(c11);
                    int64_t a20 = avx2_hsum_epi32(c20), a21 = avx2_hsum_epi32(c21);
                    int64_t a30 = avx2_hsum_epi32(c30), a31 = avx2_hsum_epi32(c31);
                    for (; j < in_dim; ++j) {
                        int64_t v0 = w0[j], v1 = w1[j];
                        a00 += static_cast<int64_t>(xq[0][j]) * v0; a01 += static_cast<int64_t>(xq[0][j]) * v1;
                        a10 += static_cast<int64_t>(xq[1][j]) * v0; a11 += static_cast<int64_t>(xq[1][j]) * v1;
                        a20 += static_cast<int64_t>(xq[2][j]) * v0; a21 += static_cast<int64_t>(xq[2][j]) * v1;
                        a30 += static_cast<int64_t>(xq[3][j]) * v0; a31 += static_cast<int64_t>(xq[3][j]) * v1;
                    }
                    int64_t m0 = mul[o + 0], b0 = b_q[o + 0];
                    int64_t m1 = mul[o + 1], b1 = b_q[o + 1];
                    out0[o + 0] = clamp_i16(q_shift_round(a00 * m0, REQ_SHIFT) + b0);
                    out0[o + 1] = clamp_i16(q_shift_round(a01 * m1, REQ_SHIFT) + b1);
                    out1[o + 0] = clamp_i16(q_shift_round(a10 * m0, REQ_SHIFT) + b0);
                    out1[o + 1] = clamp_i16(q_shift_round(a11 * m1, REQ_SHIFT) + b1);
                    out2[o + 0] = clamp_i16(q_shift_round(a20 * m0, REQ_SHIFT) + b0);
                    out2[o + 1] = clamp_i16(q_shift_round(a21 * m1, REQ_SHIFT) + b1);
                    out3[o + 0] = clamp_i16(q_shift_round(a30 * m0, REQ_SHIFT) + b0);
                    out3[o + 1] = clamp_i16(q_shift_round(a31 * m1, REQ_SHIFT) + b1);
                }
                for (; o < out_dim; ++o) {
                    const int8_t* w0 = w_q.data() + static_cast<size_t>(o) * in_dim;
                    __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
                    __m256i c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
                    uint32_t j = 0;
                    for (; j + 32 <= in_dim; j += 32) {
                        __m256i vw0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(w0 + j));
                        avx2_accum_i8_i8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq[0] + j)), vw0, c0, ones16);
                        avx2_accum_i8_i8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq[1] + j)), vw0, c1, ones16);
                        avx2_accum_i8_i8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq[2] + j)), vw0, c2, ones16);
                        avx2_accum_i8_i8(_mm256_load_si256(reinterpret_cast<const __m256i*>(xq[3] + j)), vw0, c3, ones16);
                    }
                    int64_t a0 = avx2_hsum_epi32(c0), a1 = avx2_hsum_epi32(c1);
                    int64_t a2 = avx2_hsum_epi32(c2), a3 = avx2_hsum_epi32(c3);
                    for (; j < in_dim; ++j) {
                        int64_t v0 = w0[j];
                        a0 += static_cast<int64_t>(xq[0][j]) * v0;
                        a1 += static_cast<int64_t>(xq[1][j]) * v0;
                        a2 += static_cast<int64_t>(xq[2][j]) * v0;
                        a3 += static_cast<int64_t>(xq[3][j]) * v0;
                    }
                    int64_t m0 = mul[o], b0 = b_q[o];
                    out0[o] = clamp_i16(q_shift_round(a0 * m0, REQ_SHIFT) + b0);
                    out1[o] = clamp_i16(q_shift_round(a1 * m0, REQ_SHIFT) + b0);
                    out2[o] = clamp_i16(q_shift_round(a2 * m0, REQ_SHIFT) + b0);
                    out3[o] = clamp_i16(q_shift_round(a3 * m0, REQ_SHIFT) + b0);
                }
            }
        } else {
            for (; r + 4 <= M; r += 4) {
                const int16_t* x0 = X + static_cast<size_t>(r + 0) * in_dim;
                const int16_t* x1 = X + static_cast<size_t>(r + 1) * in_dim;
                const int16_t* x2 = X + static_cast<size_t>(r + 2) * in_dim;
                const int16_t* x3 = X + static_cast<size_t>(r + 3) * in_dim;
                int16_t* out0 = Out + static_cast<size_t>(r + 0) * out_dim;
                int16_t* out1 = Out + static_cast<size_t>(r + 1) * out_dim;
                int16_t* out2 = Out + static_cast<size_t>(r + 2) * out_dim;
                int16_t* out3 = Out + static_cast<size_t>(r + 3) * out_dim;
                uint32_t o = 0;
                for (; o + 2 <= out_dim; o += 2) {
                    const int8_t* w0 = w_q.data() + static_cast<size_t>(o + 0) * in_dim;
                    const int8_t* w1 = w_q.data() + static_cast<size_t>(o + 1) * in_dim;
                    __m256i c00 = _mm256_setzero_si256(), c01 = _mm256_setzero_si256();
                    __m256i c10 = _mm256_setzero_si256(), c11 = _mm256_setzero_si256();
                    __m256i c20 = _mm256_setzero_si256(), c21 = _mm256_setzero_si256();
                    __m256i c30 = _mm256_setzero_si256(), c31 = _mm256_setzero_si256();
                    uint32_t j = 0;
                    for (; j + 16 <= in_dim; j += 16) {
                        __m256i vw0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + j)));
                        __m256i vw1 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + j)));
                        __m256i vx0 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + j));
                        c00 = _mm256_add_epi32(c00, _mm256_madd_epi16(vx0, vw0));
                        c01 = _mm256_add_epi32(c01, _mm256_madd_epi16(vx0, vw1));
                        __m256i vx1 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + j));
                        c10 = _mm256_add_epi32(c10, _mm256_madd_epi16(vx1, vw0));
                        c11 = _mm256_add_epi32(c11, _mm256_madd_epi16(vx1, vw1));
                        __m256i vx2 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + j));
                        c20 = _mm256_add_epi32(c20, _mm256_madd_epi16(vx2, vw0));
                        c21 = _mm256_add_epi32(c21, _mm256_madd_epi16(vx2, vw1));
                        __m256i vx3 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + j));
                        c30 = _mm256_add_epi32(c30, _mm256_madd_epi16(vx3, vw0));
                        c31 = _mm256_add_epi32(c31, _mm256_madd_epi16(vx3, vw1));
                    }
                    int64_t a00 = avx2_hsum_epi32_to_i64(c00), a01 = avx2_hsum_epi32_to_i64(c01);
                    int64_t a10 = avx2_hsum_epi32_to_i64(c10), a11 = avx2_hsum_epi32_to_i64(c11);
                    int64_t a20 = avx2_hsum_epi32_to_i64(c20), a21 = avx2_hsum_epi32_to_i64(c21);
                    int64_t a30 = avx2_hsum_epi32_to_i64(c30), a31 = avx2_hsum_epi32_to_i64(c31);
                    for (; j < in_dim; ++j) {
                        int64_t v0 = w0[j], v1 = w1[j];
                        a00 += static_cast<int64_t>(x0[j]) * v0; a01 += static_cast<int64_t>(x0[j]) * v1;
                        a10 += static_cast<int64_t>(x1[j]) * v0; a11 += static_cast<int64_t>(x1[j]) * v1;
                        a20 += static_cast<int64_t>(x2[j]) * v0; a21 += static_cast<int64_t>(x2[j]) * v1;
                        a30 += static_cast<int64_t>(x3[j]) * v0; a31 += static_cast<int64_t>(x3[j]) * v1;
                    }
                    int64_t m0 = mul[o + 0], b0 = b_q[o + 0];
                    int64_t m1 = mul[o + 1], b1 = b_q[o + 1];
                    out0[o + 0] = clamp_i16(q_shift_round(a00 * m0, REQ_SHIFT) + b0);
                    out0[o + 1] = clamp_i16(q_shift_round(a01 * m1, REQ_SHIFT) + b1);
                    out1[o + 0] = clamp_i16(q_shift_round(a10 * m0, REQ_SHIFT) + b0);
                    out1[o + 1] = clamp_i16(q_shift_round(a11 * m1, REQ_SHIFT) + b1);
                    out2[o + 0] = clamp_i16(q_shift_round(a20 * m0, REQ_SHIFT) + b0);
                    out2[o + 1] = clamp_i16(q_shift_round(a21 * m1, REQ_SHIFT) + b1);
                    out3[o + 0] = clamp_i16(q_shift_round(a30 * m0, REQ_SHIFT) + b0);
                    out3[o + 1] = clamp_i16(q_shift_round(a31 * m1, REQ_SHIFT) + b1);
                }
                for (; o < out_dim; ++o) {
                    const int8_t* w0 = w_q.data() + static_cast<size_t>(o) * in_dim;
                    __m256i c0 = _mm256_setzero_si256(), c1 = _mm256_setzero_si256();
                    __m256i c2 = _mm256_setzero_si256(), c3 = _mm256_setzero_si256();
                    uint32_t j = 0;
                    for (; j + 16 <= in_dim; j += 16) {
                        __m256i vw0 = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + j)));
                        c0 = _mm256_add_epi32(c0, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x0 + j)), vw0));
                        c1 = _mm256_add_epi32(c1, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x1 + j)), vw0));
                        c2 = _mm256_add_epi32(c2, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x2 + j)), vw0));
                        c3 = _mm256_add_epi32(c3, _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(x3 + j)), vw0));
                    }
                    int64_t a0 = avx2_hsum_epi32_to_i64(c0), a1 = avx2_hsum_epi32_to_i64(c1);
                    int64_t a2 = avx2_hsum_epi32_to_i64(c2), a3 = avx2_hsum_epi32_to_i64(c3);
                    for (; j < in_dim; ++j) {
                        int64_t v0 = w0[j];
                        a0 += static_cast<int64_t>(x0[j]) * v0;
                        a1 += static_cast<int64_t>(x1[j]) * v0;
                        a2 += static_cast<int64_t>(x2[j]) * v0;
                        a3 += static_cast<int64_t>(x3[j]) * v0;
                    }
                    int64_t m0 = mul[o], b0 = b_q[o];
                    out0[o] = clamp_i16(q_shift_round(a0 * m0, REQ_SHIFT) + b0);
                    out1[o] = clamp_i16(q_shift_round(a1 * m0, REQ_SHIFT) + b0);
                    out2[o] = clamp_i16(q_shift_round(a2 * m0, REQ_SHIFT) + b0);
                    out3[o] = clamp_i16(q_shift_round(a3 * m0, REQ_SHIFT) + b0);
                }
            }
        }
        for (; r < M; ++r) {
            forward_row(X + static_cast<size_t>(r) * in_dim, Out + static_cast<size_t>(r) * out_dim);
        }
#else
        for (int r = 0; r < M; ++r) {
            forward_row(X + static_cast<size_t>(r) * in_dim, Out + static_cast<size_t>(r) * out_dim);
        }
#endif
    }
};

struct MambaBlockHost {
    std::vector<int16_t> ln1_g, ln1_b;
    QLinearHost in_proj;
    std::vector<int8_t> conv_w_q;
    std::vector<int32_t> conv_mul, conv_b_q;
    QLinearHost x_proj, dt_proj;
    std::vector<int32_t> A_neg_q10;
    std::vector<int16_t> D_q10;
    QLinearHost out_proj;
    std::vector<int16_t> ln2_g, ln2_b;
    QLinearHost ff1, ff2;
};

struct IntHydraModelHost {
    uint32_t model_version = 1;
    uint32_t num_layers = 1;
    uint32_t ffn_mult = 4;
    uint32_t d_model = 0, d_inner = 0, d_state = 0, dt_rank = 0, d_conv = 0, K = 0, vocab_size = 0, flags = 0;
    int32_t ent_gate_thresh_q8 = 0;
    bool msb_first = false;
    bool has_zero_head = false;
    bool has_low16_head = false;
    bool has_ent_gate = false;
    bool shared_low16_gate = false;
    uint64_t model_hash = 0;
    size_t model_file_bytes = 0;

    std::vector<int16_t> byte_embed_q10;
    std::vector<int16_t> bos_embed_q10;
    QLinearHost chunk_proj;
    std::vector<MambaBlockHost> blocks;
    std::vector<int16_t> bnorm_g, bnorm_b;

    std::vector<QLinearHost> head_fc1, head_fc2;
    QLinearHost zero_fc1, zero_fc2;
    QLinearHost low16_gate_fc1; // Shared 3D->D ReLU trunk when shared_low16_gate==true
    QLinearHost low16_fc1, low16_fc2;
    QLinearHost gate_fc1, gate_fc2;

    std::vector<int16_t> silu_lut;
    std::vector<int16_t> gelu_lut;
    std::vector<uint32_t> softplus_lut;
    std::vector<uint32_t> exp_neg_lut;
    std::vector<uint32_t> sm_exp_lut;
};

struct ByteReader {
    const uint8_t* ptr;
    size_t pos;
    size_t len;

    void read_bytes(uint8_t* dst, size_t n) {
        if (pos + n > len) throw std::runtime_error("Unexpected EOF in binary stream");
        if (n > 0) std::memcpy(dst, ptr + pos, n);
        pos += n;
    }

    void read_u32(uint32_t& v) {
        if (pos + 4 > len) throw std::runtime_error("Unexpected EOF reading u32");
        v = read_le32(ptr + pos);
        pos += 4;
    }

    void read_i32(int32_t& v) {
        uint32_t u = 0;
        read_u32(u);
        v = static_cast<int32_t>(u);
    }

    void read_u64(uint64_t& v) {
        if (pos + 8 > len) throw std::runtime_error("Unexpected EOF reading u64");
        v = read_le64(ptr + pos);
        pos += 8;
    }

    void read_vec_u8(std::vector<uint8_t>& v, size_t n) {
        if (pos + n > len) throw std::runtime_error("Unexpected EOF reading u8 vector");
        v.resize(n);
        read_bytes(v.data(), n);
    }

    void read_vec_i8(std::vector<int8_t>& v, size_t n) {
        if (pos + n > len) throw std::runtime_error("Unexpected EOF reading i8 vector");
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<int8_t>(ptr[pos + i]);
        pos += n;
    }

    void read_vec_i16(std::vector<int16_t>& v, size_t n) {
        if (n > (len - pos) / 2) throw std::runtime_error("Unexpected EOF reading i16 vector");
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<int16_t>(read_le16(ptr + pos + i * 2));
        pos += n * 2;
    }

    void read_vec_i32(std::vector<int32_t>& v, size_t n) {
        if (n > (len - pos) / 4) throw std::runtime_error("Unexpected EOF reading i32 vector");
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = static_cast<int32_t>(read_le32(ptr + pos + i * 4));
        pos += n * 4;
    }

    void read_vec_u32(std::vector<uint32_t>& v, size_t n) {
        if (n > (len - pos) / 4) throw std::runtime_error("Unexpected EOF reading u32 vector");
        v.resize(n);
        for (size_t i = 0; i < n; ++i) v[i] = read_le32(ptr + pos + i * 4);
        pos += n * 4;
    }

    void read_qlinear(QLinearHost& ql, uint32_t exp_out, uint32_t exp_in, const char* name) {
        read_u32(ql.out_dim);
        read_u32(ql.in_dim);
        read_u32(ql.act_is_i8);
        read_u32(ql.act_rshift);
        if (ql.out_dim != exp_out || ql.in_dim != exp_in) {
            throw std::runtime_error(std::string("QLinear dimension mismatch in ") + name);
        }
        if (ql.in_dim > 1024 || ql.act_rshift > 30) {
            throw std::runtime_error(std::string("QLinear unsupported shape/shift in ") + name);
        }
        read_vec_i8(ql.w_q, static_cast<size_t>(ql.out_dim) * ql.in_dim);
        read_vec_i32(ql.mul, ql.out_dim);
        read_vec_i32(ql.b_q, ql.out_dim);
    }
};

static inline IntHydraModelHost load_ihm1_model(const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Failed to open model: " + path);
    size_t sz = static_cast<size_t>(f.tellg());
    f.seekg(0);
    std::vector<uint8_t> raw(sz);
    if (sz > 0) f.read(reinterpret_cast<char*>(raw.data()), sz);

    ByteReader r{raw.data(), 0, sz};
    uint8_t magic[4];
    r.read_bytes(magic, 4);

    IntHydraModelHost m;
    if (std::memcmp(magic, "IHM3", 4) == 0) {
        m.model_version = 3;
        r.read_u32(m.num_layers);
        r.read_u32(m.ffn_mult);
    } else if (std::memcmp(magic, "IHM2", 4) == 0) {
        m.model_version = 2;
        r.read_u32(m.num_layers);
        m.ffn_mult = 4;
    } else if (std::memcmp(magic, "IHM1", 4) == 0) {
        m.model_version = 1;
        m.num_layers = 1;
        m.ffn_mult = 4;
    } else {
        throw std::runtime_error("Bad IHM magic (expected IHM3, IHM2, or IHM1)");
    }

    if (m.num_layers == 0 || m.num_layers > 8) {
        throw std::runtime_error("num_layers must be in [1..8]");
    }
    if (m.ffn_mult != 0 && m.ffn_mult != 1 && m.ffn_mult != 2 && m.ffn_mult != 4) {
        throw std::runtime_error("ffn_mult must be in {0, 1, 2, 4}");
    }

    m.model_hash = fnv1a_64(raw.data(), raw.size());
    m.model_file_bytes = sz;
    r.read_u32(m.d_model);
    r.read_u32(m.d_inner);
    r.read_u32(m.d_state);
    r.read_u32(m.dt_rank);
    r.read_u32(m.d_conv);
    r.read_u32(m.K);
    r.read_u32(m.vocab_size);
    r.read_u32(m.flags);
    r.read_i32(m.ent_gate_thresh_q8);

    if (m.K != 4) throw std::runtime_error("Unsupported K (expected 4)");
    if (m.vocab_size != 256) throw std::runtime_error("Unsupported vocab_size (expected 256)");
    if (m.d_model == 0 || m.d_model > 256 || (m.d_model & (m.d_model - 1)) != 0) {
        throw std::runtime_error("d_model must be power of 2 in [1..256]");
    }
    if (m.d_inner == 0 || m.d_inner > 512) throw std::runtime_error("d_inner must be in [1..512]");
    if (m.dt_rank == 0 || m.d_state == 0) throw std::runtime_error("dt_rank and d_state must be positive");
    if (static_cast<uint64_t>(m.dt_rank) + 2ULL * static_cast<uint64_t>(m.d_state) > 128ULL) {
        throw std::runtime_error("dt_rank + 2*d_state exceeds 128");
    }
    if (m.d_conv < 2 || m.d_conv > 8) throw std::runtime_error("d_conv must be in [2..8]");

    m.msb_first = (m.flags & 1) != 0;
    m.has_zero_head = (m.flags & 2) != 0;
    m.has_low16_head = (m.flags & 4) != 0;
    m.has_ent_gate = (m.flags & 8) != 0;
    m.shared_low16_gate = (m.model_version >= 2) && ((m.flags & 16) != 0);

    r.read_vec_i16(m.byte_embed_q10, static_cast<size_t>(m.vocab_size) * m.d_model);
    r.read_vec_i16(m.bos_embed_q10, m.d_model);
    r.read_qlinear(m.chunk_proj, m.d_model, m.K * m.d_model, "chunk_proj");

    m.blocks.resize(m.num_layers);
    for (uint32_t l = 0; l < m.num_layers; ++l) {
        MambaBlockHost& blk = m.blocks[l];
        r.read_vec_i16(blk.ln1_g, m.d_model);
        r.read_vec_i16(blk.ln1_b, m.d_model);
        r.read_qlinear(blk.in_proj, 2 * m.d_inner, m.d_model, "in_proj");

        r.read_vec_i8(blk.conv_w_q, static_cast<size_t>(m.d_inner) * m.d_conv);
        r.read_vec_i32(blk.conv_mul, m.d_inner);
        r.read_vec_i32(blk.conv_b_q, m.d_inner);

        r.read_qlinear(blk.x_proj, m.dt_rank + 2 * m.d_state, m.d_inner, "x_proj");
        r.read_qlinear(blk.dt_proj, m.d_inner, m.dt_rank, "dt_proj");
        r.read_vec_i32(blk.A_neg_q10, static_cast<size_t>(m.d_inner) * m.d_state);
        r.read_vec_i16(blk.D_q10, m.d_inner);
        r.read_qlinear(blk.out_proj, m.d_model, m.d_inner, "out_proj");

        if (m.ffn_mult > 0) {
            r.read_vec_i16(blk.ln2_g, m.d_model);
            r.read_vec_i16(blk.ln2_b, m.d_model);
            r.read_qlinear(blk.ff1, m.ffn_mult * m.d_model, m.d_model, "ff1");
            r.read_qlinear(blk.ff2, m.d_model, m.ffn_mult * m.d_model, "ff2");
        }
    }
    r.read_vec_i16(m.bnorm_g, m.d_model);
    r.read_vec_i16(m.bnorm_b, m.d_model);

    m.head_fc1.resize(m.K);
    m.head_fc2.resize(m.K);
    for (uint32_t k = 0; k < m.K; ++k) {
        r.read_qlinear(m.head_fc1[k], m.d_model, (1 + k) * m.d_model, "head_fc1");
        r.read_qlinear(m.head_fc2[k], m.vocab_size, m.d_model, "head_fc2");
    }
    if (m.has_zero_head) {
        r.read_qlinear(m.zero_fc1, m.d_model, m.d_model, "zero_fc1");
        r.read_qlinear(m.zero_fc2, 2, m.d_model, "zero_fc2");
    }
    if (m.shared_low16_gate) {
        if (m.has_low16_head || m.has_ent_gate) {
            r.read_qlinear(m.low16_gate_fc1, m.d_model, 3 * m.d_model, "low16_gate_fc1");
        }
        if (m.has_low16_head) {
            r.read_qlinear(m.low16_fc2, 2, m.d_model, "low16_fc2");
        }
        if (m.has_ent_gate) {
            r.read_qlinear(m.gate_fc2, 1, m.d_model, "gate_fc2");
        }
    } else {
        if (m.has_low16_head) {
            r.read_qlinear(m.low16_fc1, m.d_model, 3 * m.d_model, "low16_fc1");
            r.read_qlinear(m.low16_fc2, 2, m.d_model, "low16_fc2");
        }
        if (m.has_ent_gate) {
            r.read_qlinear(m.gate_fc1, m.d_model, 3 * m.d_model, "gate_fc1");
            r.read_qlinear(m.gate_fc2, 1, m.d_model, "gate_fc2");
        }
    }

    r.read_vec_i16(m.silu_lut, SILU_LEN);
    r.read_vec_i16(m.gelu_lut, SILU_LEN);
    r.read_vec_u32(m.softplus_lut, SILU_LEN);
    for (uint32_t v : m.softplus_lut) {
        if (v > 0x7FFFFFFFU) throw std::runtime_error("softplus_lut entry exceeds INT32_MAX");
    }
    r.read_vec_u32(m.exp_neg_lut, EXP_NEG_LEN);
    r.read_vec_u32(m.sm_exp_lut, SM_EXP_LEN);
    if (m.sm_exp_lut[0] == 0) throw std::runtime_error("sm_exp_lut[0] must be > 0");

    if (r.pos != r.len) throw std::runtime_error("Trailing bytes in IHM model file");
    return m;
}

// ── Shared IHB2 / IHB1 Container Structs & Helpers ──
// IHB2 layout:
//   magic[4]      = "IHB2"
//   model_hash    = u64 LE (FNV-1a of .ihm file)
//   orig_len      = u64 LE (uncompressed byte length)
//   orig_crc32    = u32 LE (IEEE 802.3 CRC32 of full uncompressed bytes, body + tail)
//   block_bytes   = u32 LE
//   n_blocks      = u32 LE
//   tail_len      = u32 LE
//   tail[tail_len], followed by per-block (n_words, n_rans_words, n_raw_bytes, rans_words[], raw_bytes[])
// Legacy IHB1 containers (omitting orig_crc32) are also accepted on decode for backwards compatibility.

struct DecodedContainerHeader {
    uint32_t version = 2;
    bool has_crc32 = false;
    uint32_t orig_crc32 = 0;
    uint64_t orig_len = 0;
    uint32_t block_bytes = 0;
    uint32_t n_blocks = 0;
    uint32_t tail_len = 0;
    std::vector<uint8_t> tail;
    struct BlockView {
        uint32_t n_words = 0;
        size_t out_off = 0;
        std::vector<uint32_t> rans_words;
        std::vector<uint8_t> raw_bytes;
    };
    std::vector<BlockView> blocks;
};

static inline DecodedContainerHeader parse_ihb_container(const IntHydraModelHost& m, const std::vector<uint8_t>& in_buf) {
    ByteReader r{in_buf.data(), 0, in_buf.size()};
    uint8_t magic[4];
    r.read_bytes(magic, 4);

    DecodedContainerHeader h;
    if (std::memcmp(magic, "IHB2", 4) == 0) {
        h.version = 2;
        h.has_crc32 = true;
    } else if (std::memcmp(magic, "IHB1", 4) == 0) {
        h.version = 1;
        h.has_crc32 = false;
    } else {
        throw std::runtime_error("Bad IHB container magic (expected IHB2 or IHB1)");
    }

    uint64_t mhash = 0;
    r.read_u64(mhash);
    if (mhash != m.model_hash) throw std::runtime_error("Model hash mismatch");
    r.read_u64(h.orig_len);
    if (h.has_crc32) {
        r.read_u32(h.orig_crc32);
    }
    r.read_u32(h.block_bytes);
    r.read_u32(h.n_blocks);
    r.read_u32(h.tail_len);

    if (h.block_bytes == 0 || (h.block_bytes % m.K) != 0) throw std::runtime_error("Invalid block_bytes in header");
    if (h.tail_len >= m.K || h.tail_len > h.orig_len) throw std::runtime_error("Invalid tail_len");
    r.read_vec_u8(h.tail, h.tail_len);

    if (static_cast<uint64_t>(h.n_blocks) * 12ULL > static_cast<uint64_t>(r.len - r.pos)) {
        throw std::runtime_error("Header n_blocks exceeds remaining container bytes");
    }

    h.blocks.resize(h.n_blocks);
    size_t total_body = 0;
    uint32_t max_words_per_block = h.block_bytes / m.K;
    for (uint32_t b = 0; b < h.n_blocks; ++b) {
        uint32_t nw = 0, nrw = 0, nrb = 0;
        r.read_u32(nw);
        r.read_u32(nrw);
        r.read_u32(nrb);
        if (nw == 0 || nw > max_words_per_block) throw std::runtime_error("Block word count exceeds serialized block_bytes");
        if (b + 1 < h.n_blocks && nw != max_words_per_block) {
            throw std::runtime_error("Non-final block word count != block_bytes / K");
        }
        h.blocks[b].n_words = nw;
        h.blocks[b].out_off = total_body;
        r.read_vec_u32(h.blocks[b].rans_words, nrw);
        r.read_vec_u8(h.blocks[b].raw_bytes, nrb);
        total_body += static_cast<size_t>(nw) * m.K;
    }
    if (r.pos != r.len) throw std::runtime_error("Trailing garbage in IHB container");
    if (total_body + h.tail_len != h.orig_len) throw std::runtime_error("Block word total != orig_len");
    return h;
}

static inline void print_json_metrics(const std::string& mode, size_t orig_bytes, size_t comp_bytes, size_t model_bytes,
                                      double elapsed_ms, uint32_t block_bytes, int threads, const BlockStats& st) {
    size_t weights_bytes = (model_bytes > LUTS_BYTES) ? (model_bytes - LUTS_BYTES) : 0;
    double ratio = (comp_bytes > 0) ? (static_cast<double>(orig_bytes) / static_cast<double>(comp_bytes)) : 0.0;
    double bpb = (orig_bytes > 0) ? (8.0 * static_cast<double>(comp_bytes) / static_cast<double>(orig_bytes)) : 0.0;
    double bpb_with_weights = (orig_bytes > 0) ? (8.0 * static_cast<double>(comp_bytes + weights_bytes) / static_cast<double>(orig_bytes)) : 0.0;
    double bpb_with_model = (orig_bytes > 0) ? (8.0 * static_cast<double>(comp_bytes + model_bytes) / static_cast<double>(orig_bytes)) : 0.0;
    double mbps = (elapsed_ms > 0.0) ? (static_cast<double>(orig_bytes) / 1e6 / (elapsed_ms / 1000.0)) : 0.0;
    std::printf(
        "{\"mode\":\"%s\",\"orig_bytes\":%zu,\"comp_bytes\":%zu,\"weights_bytes\":%zu,\"luts_bytes\":%zu,\"model_bytes\":%zu,"
        "\"ratio\":%.5f,\"bpb\":%.5f,\"bpb_with_weights\":%.5f,\"bpb_with_model\":%.5f,\"elapsed_ms\":%.3f,\"MBps\":%.4f,"
        "\"block_bytes\":%u,\"threads\":%d,"
        "\"head_exec\":[%llu,%llu,%llu,%llu],\"cdf_builds\":%llu,\"rans_events\":%llu,"
        "\"zero_hits\":%llu,\"zero_misses\":%llu,\"low16_hits\":%llu,\"low16_misses\":%llu,"
        "\"raw_bypass_words\":%llu,\"raw_side_bytes\":%llu}\n",
        mode.c_str(), orig_bytes, comp_bytes, weights_bytes, LUTS_BYTES, model_bytes, ratio, bpb, bpb_with_weights, bpb_with_model, elapsed_ms, mbps,
        block_bytes, threads,
        (unsigned long long)st.head_exec[0], (unsigned long long)st.head_exec[1],
        (unsigned long long)st.head_exec[2], (unsigned long long)st.head_exec[3],
        (unsigned long long)st.cdf_builds, (unsigned long long)st.rans_events,
        (unsigned long long)st.zero_hits, (unsigned long long)st.zero_misses,
        (unsigned long long)st.low16_hits, (unsigned long long)st.low16_misses,
        (unsigned long long)st.raw_bypass_words, (unsigned long long)st.raw_side_bytes
    );
}

} // namespace ih
