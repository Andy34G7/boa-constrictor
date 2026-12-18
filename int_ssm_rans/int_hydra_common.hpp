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
    if (x >= 0) {
        return static_cast<int64_t>(static_cast<uint64_t>(x) >> shift);
    }
    uint64_t mag = static_cast<uint64_t>(-(x + 1)) + 1ULL;
    uint64_t q = (mag + ((1ULL << shift) - 1ULL)) >> shift;
    return -static_cast<int64_t>(q);
}

HD static inline int64_t q_shift_round(int64_t x, int shift) {
    if (shift == 0) return x;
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

// ── Host Model Struct & IHM1 Loader ──

struct QLinearHost {
    uint32_t out_dim = 0;
    uint32_t in_dim = 0;
    uint32_t act_is_i8 = 0;
    uint32_t act_rshift = 0;
    std::vector<int8_t> w_q;
    std::vector<int32_t> mul;
    std::vector<int32_t> b_q;

    inline void forward_row(const int16_t* x, int16_t* out) const {
        if (act_is_i8) {
            int8_t xq_stack[1024];
            if (in_dim > 1024) throw std::runtime_error("QLinear in_dim exceeds 1024");
            for (uint32_t j = 0; j < in_dim; ++j) {
                xq_stack[j] = clamp_i8_sym(q_shift_round(static_cast<int64_t>(x[j]), static_cast<int>(act_rshift)));
            }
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
    }

    inline void forward_batch(const int16_t* X, int16_t* Out, int M) const {
        for (int r = 0; r < M; ++r) {
            forward_row(X + static_cast<size_t>(r) * in_dim, Out + static_cast<size_t>(r) * out_dim);
        }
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
    if (std::memcmp(magic, "IHM2", 4) == 0) {
        m.model_version = 2;
        r.read_u32(m.num_layers);
    } else if (std::memcmp(magic, "IHM1", 4) == 0) {
        m.model_version = 1;
        m.num_layers = 1;
    } else {
        throw std::runtime_error("Bad IHM magic (expected IHM2 or IHM1)");
    }

    if (m.num_layers == 0 || m.num_layers > 8) {
        throw std::runtime_error("num_layers must be in [1..8]");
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

        r.read_vec_i16(blk.ln2_g, m.d_model);
        r.read_vec_i16(blk.ln2_b, m.d_model);
        r.read_qlinear(blk.ff1, 4 * m.d_model, m.d_model, "ff1");
        r.read_qlinear(blk.ff2, m.d_model, 4 * m.d_model, "ff2");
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
