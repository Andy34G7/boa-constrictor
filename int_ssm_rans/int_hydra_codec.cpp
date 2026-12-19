// Standalone Bit-Exact Integer-Deterministic HydraBOA + 16-bit rANS CPU Reference Codec (IHM1 / IHB2)
// Shares frozen integer arithmetic, model loader, and container I/O with int_hydra_gpu.cu via int_hydra_common.hpp.
//
// Compile:
//   g++ -O3 -march=native -std=c++17 -pthread -Wall -Wextra int_hydra_codec.cpp -o int_hydra_cli
//
// Usage:
//   ./int_hydra_cli encode-prefill <model.ihm> <input.bin> <output.ihb> [--block-bytes 3840] [--threads 1] [--dump-trace path]
//   ./int_hydra_cli encode-stream  <model.ihm> <input.bin> <output.ihb> [--block-bytes 3840] [--threads 1] [--dump-trace path]
//   ./int_hydra_cli decode         <model.ihm> <input.ihb> <output.bin> [--threads 1] [--dump-trace path]

#include "int_hydra_common.hpp"

#include <chrono>
#include <iostream>
#include <thread>

using namespace ih;

struct BackboneState {
    std::vector<int16_t> conv_buf; // [num_layers * ED * (d_conv - 1)]
    std::vector<int32_t> h_q16;    // [num_layers * ED * N]

    void reset(const IntHydraModelHost& m) {
        conv_buf.assign(static_cast<size_t>(m.num_layers) * m.d_inner * (m.d_conv - 1), 0);
        h_q16.assign(static_cast<size_t>(m.num_layers) * m.d_inner * m.d_state, 0);
    }
};

static void step_backbone(const IntHydraModelHost& m, const uint8_t* prev_word, BackboneState& st, int16_t* H_out) {
    const uint32_t D = m.d_model, ED = m.d_inner, N = m.d_state, R = m.dt_rank, DC = m.d_conv;
    int16_t x[256], ln1_out[256], xz[1024], xs[512], zs[512], deltaBC[128], dt_pre[512];
    int16_t y_ssm[512], gated[512], m_out[256], ln2_out[256], ff_h[1024], ff_out[256];
    int16_t c_in[1024];

    if (prev_word == nullptr) {
        std::memcpy(x, m.bos_embed_q10.data(), D * sizeof(int16_t));
    } else {
        for (uint32_t k = 0; k < m.K; ++k) {
            std::memcpy(c_in + k * D, m.byte_embed_q10.data() + static_cast<size_t>(prev_word[k]) * D, D * sizeof(int16_t));
        }
        m.chunk_proj.forward_row(c_in, x);
    }

    for (uint32_t l = 0; l < m.num_layers; ++l) {
        const MambaBlockHost& blk = m.blocks[l];
        int16_t* l_conv = st.conv_buf.data() + static_cast<size_t>(l) * ED * (DC - 1);
        int32_t* l_hq16 = st.h_q16.data() + static_cast<size_t>(l) * ED * N;

        int_layernorm_row(x, blk.ln1_g.data(), blk.ln1_b.data(), ln1_out, D);
        blk.in_proj.forward_row(ln1_out, xz);
        const int16_t* x_b = xz;
        const int16_t* z_b = xz + ED;

        for (uint32_t ed = 0; ed < ED; ++ed) {
            int16_t* cb = l_conv + ed * (DC - 1);
            const int8_t* cw = blk.conv_w_q.data() + ed * DC;
            int64_t acc = 0;
            for (uint32_t tap = 0; tap < DC - 1; ++tap) {
                acc += static_cast<int64_t>(cb[tap]) * static_cast<int64_t>(cw[tap]);
            }
            acc += static_cast<int64_t>(x_b[ed]) * static_cast<int64_t>(cw[DC - 1]);
            int16_t xc = clamp_i16(q_shift_round(acc * static_cast<int64_t>(blk.conv_mul[ed]), REQ_SHIFT) + static_cast<int64_t>(blk.conv_b_q[ed]));
            xs[ed] = lut_silu(xc, m.silu_lut.data());
            zs[ed] = lut_silu(z_b[ed], m.silu_lut.data());
            for (uint32_t tap = 0; tap + 1 < DC - 1; ++tap) cb[tap] = cb[tap + 1];
            cb[DC - 2] = x_b[ed];
        }

        blk.x_proj.forward_row(xs, deltaBC);
        blk.dt_proj.forward_row(deltaBC, dt_pre);
        const int16_t* B_q10 = deltaBC + R;
        const int16_t* C_q10 = deltaBC + R + N;

        for (uint32_t ed = 0; ed < ED; ++ed) {
            int64_t dt_q14 = lut_softplus(dt_pre[ed], m.softplus_lut.data());
            int32_t* h_row = l_hq16 + ed * N;
            const int32_t* A_row = blk.A_neg_q10.data() + ed * N;
            int64_t x_val = static_cast<int64_t>(xs[ed]);
            int64_t y_sum = 0;
            for (uint32_t n = 0; n < N; ++n) {
                int64_t u_q12 = q_shift_round(dt_q14 * static_cast<int64_t>(A_row[n]), 12);
                if (u_q12 < 0) u_q12 = 0;
                if (u_q12 >= EXP_NEG_LEN) u_q12 = EXP_NEG_LEN - 1;
                int64_t dA_q16 = static_cast<int64_t>(m.exp_neg_lut[u_q12]);
                int64_t dB_q14 = q_shift_round(dt_q14 * static_cast<int64_t>(B_q10[n]), 10);
                int64_t dBx_q16 = q_shift_round(dB_q14 * x_val, 8);
                int64_t h_raw = q_shift_round(dA_q16 * static_cast<int64_t>(h_row[n]), 16) + dBx_q16;
                int32_t h_new = clamp_i32_sym(h_raw);
                h_row[n] = h_new;
                y_sum += static_cast<int64_t>(h_new) * static_cast<int64_t>(C_q10[n]);
            }
            int64_t yt = q_shift_round(y_sum, 16) + q_shift_round(static_cast<int64_t>(blk.D_q10[ed]) * x_val, 10);
            y_ssm[ed] = clamp_i16(yt);
            gated[ed] = clamp_i16(q_shift_round(static_cast<int64_t>(y_ssm[ed]) * static_cast<int64_t>(zs[ed]), Q_ACT));
        }

        blk.out_proj.forward_row(gated, m_out);
        if (m.ffn_mult > 0) {
            const uint32_t ff_dim = m.ffn_mult * D;
            int_layernorm_row(m_out, blk.ln2_g.data(), blk.ln2_b.data(), ln2_out, D);
            blk.ff1.forward_row(ln2_out, ff_h);
            for (uint32_t i = 0; i < ff_dim; ++i) ff_h[i] = lut_gelu(ff_h[i], m.gelu_lut.data());
            blk.ff2.forward_row(ff_h, ff_out);
            for (uint32_t i = 0; i < D; ++i) x[i] = clamp_i16(static_cast<int64_t>(x[i]) + static_cast<int64_t>(ff_out[i]));
        } else {
            for (uint32_t i = 0; i < D; ++i) x[i] = clamp_i16(static_cast<int64_t>(x[i]) + static_cast<int64_t>(m_out[i]));
        }
    }
    int_layernorm_row(x, m.bnorm_g.data(), m.bnorm_b.data(), H_out, D);
}

static void prefill_backbone_block(const IntHydraModelHost& m, const uint8_t* words_model_order, int T, std::vector<int16_t>& H_all) {
    const uint32_t D = m.d_model, ED = m.d_inner, N = m.d_state, R = m.dt_rank, DC = m.d_conv;
    std::vector<int16_t> x_seq(static_cast<size_t>(T) * D);
    std::memcpy(x_seq.data(), m.bos_embed_q10.data(), D * sizeof(int16_t));
    if (T > 1) {
        std::vector<int16_t> c_in(static_cast<size_t>(T - 1) * m.K * D);
        for (int t = 0; t < T - 1; ++t) {
            const uint8_t* w = words_model_order + static_cast<size_t>(t) * m.K;
            for (uint32_t k = 0; k < m.K; ++k) {
                std::memcpy(c_in.data() + (static_cast<size_t>(t) * m.K + k) * D,
                            m.byte_embed_q10.data() + static_cast<size_t>(w[k]) * D, D * sizeof(int16_t));
            }
        }
        m.chunk_proj.forward_batch(c_in.data(), x_seq.data() + D, T - 1);
    }

    std::vector<int16_t> ln1_seq(static_cast<size_t>(T) * D);
    std::vector<int16_t> xz_seq(static_cast<size_t>(T) * 2 * ED);
    std::vector<int16_t> xs_seq(static_cast<size_t>(T) * ED);
    std::vector<int16_t> zs_seq(static_cast<size_t>(T) * ED);
    std::vector<int16_t> deltaBC_seq(static_cast<size_t>(T) * (R + 2 * N));
    std::vector<int16_t> dt_in(static_cast<size_t>(T) * R);
    std::vector<int16_t> dt_pre_seq(static_cast<size_t>(T) * ED);
    std::vector<int32_t> h_q16(static_cast<size_t>(ED) * N, 0);
    std::vector<int16_t> gated_seq(static_cast<size_t>(T) * ED);
    std::vector<int16_t> m_out_seq(static_cast<size_t>(T) * D);
    std::vector<int16_t> ln2_seq(m.ffn_mult > 0 ? static_cast<size_t>(T) * D : 0);
    std::vector<int16_t> ff_h_seq(m.ffn_mult > 0 ? static_cast<size_t>(T) * m.ffn_mult * D : 0);
    std::vector<int16_t> ff_out_seq(m.ffn_mult > 0 ? static_cast<size_t>(T) * D : 0);

    for (uint32_t l = 0; l < m.num_layers; ++l) {
        const MambaBlockHost& blk = m.blocks[l];
        for (int t = 0; t < T; ++t) {
            int_layernorm_row(x_seq.data() + static_cast<size_t>(t) * D, blk.ln1_g.data(), blk.ln1_b.data(), ln1_seq.data() + static_cast<size_t>(t) * D, D);
        }
        blk.in_proj.forward_batch(ln1_seq.data(), xz_seq.data(), T);

        for (int t = 0; t < T; ++t) {
            const int16_t* z_t = xz_seq.data() + static_cast<size_t>(t) * 2 * ED + ED;
            for (uint32_t ed = 0; ed < ED; ++ed) {
                const int8_t* cw = blk.conv_w_q.data() + ed * DC;
                int64_t acc = 0;
                for (uint32_t tap = 0; tap < DC; ++tap) {
                    int src_t = t - static_cast<int>(DC - 1 - tap);
                    int16_t xv = (src_t >= 0) ? xz_seq[static_cast<size_t>(src_t) * 2 * ED + ed] : 0;
                    acc += static_cast<int64_t>(xv) * static_cast<int64_t>(cw[tap]);
                }
                int16_t xc = clamp_i16(q_shift_round(acc * static_cast<int64_t>(blk.conv_mul[ed]), REQ_SHIFT) + static_cast<int64_t>(blk.conv_b_q[ed]));
                xs_seq[static_cast<size_t>(t) * ED + ed] = lut_silu(xc, m.silu_lut.data());
                zs_seq[static_cast<size_t>(t) * ED + ed] = lut_silu(z_t[ed], m.silu_lut.data());
            }
        }

        blk.x_proj.forward_batch(xs_seq.data(), deltaBC_seq.data(), T);
        for (int t = 0; t < T; ++t) {
            std::memcpy(dt_in.data() + static_cast<size_t>(t) * R, deltaBC_seq.data() + static_cast<size_t>(t) * (R + 2 * N), R * sizeof(int16_t));
        }
        blk.dt_proj.forward_batch(dt_in.data(), dt_pre_seq.data(), T);

        std::fill(h_q16.begin(), h_q16.end(), 0);
        for (int t = 0; t < T; ++t) {
            const int16_t* B_q10 = deltaBC_seq.data() + static_cast<size_t>(t) * (R + 2 * N) + R;
            const int16_t* C_q10 = B_q10 + N;
            const int16_t* xs_t = xs_seq.data() + static_cast<size_t>(t) * ED;
            const int16_t* zs_t = zs_seq.data() + static_cast<size_t>(t) * ED;
            const int16_t* dt_t = dt_pre_seq.data() + static_cast<size_t>(t) * ED;
            int16_t* g_t = gated_seq.data() + static_cast<size_t>(t) * ED;

            for (uint32_t ed = 0; ed < ED; ++ed) {
                int64_t dt_q14 = lut_softplus(dt_t[ed], m.softplus_lut.data());
                int32_t* h_row = h_q16.data() + ed * N;
                const int32_t* A_row = blk.A_neg_q10.data() + ed * N;
                int64_t x_val = static_cast<int64_t>(xs_t[ed]);
                int64_t y_sum = 0;
                for (uint32_t n = 0; n < N; ++n) {
                    int64_t u_q12 = q_shift_round(dt_q14 * static_cast<int64_t>(A_row[n]), 12);
                    if (u_q12 < 0) u_q12 = 0;
                    if (u_q12 >= EXP_NEG_LEN) u_q12 = EXP_NEG_LEN - 1;
                    int64_t dA_q16 = static_cast<int64_t>(m.exp_neg_lut[u_q12]);
                    int64_t dB_q14 = q_shift_round(dt_q14 * static_cast<int64_t>(B_q10[n]), 10);
                    int64_t dBx_q16 = q_shift_round(dB_q14 * x_val, 8);
                    int64_t h_raw = q_shift_round(dA_q16 * static_cast<int64_t>(h_row[n]), 16) + dBx_q16;
                    int32_t h_new = clamp_i32_sym(h_raw);
                    h_row[n] = h_new;
                    y_sum += static_cast<int64_t>(h_new) * static_cast<int64_t>(C_q10[n]);
                }
                int64_t yt = q_shift_round(y_sum, 16) + q_shift_round(static_cast<int64_t>(blk.D_q10[ed]) * x_val, 10);
                int16_t y_ssm = clamp_i16(yt);
                g_t[ed] = clamp_i16(q_shift_round(static_cast<int64_t>(y_ssm) * static_cast<int64_t>(zs_t[ed]), Q_ACT));
            }
        }

        blk.out_proj.forward_batch(gated_seq.data(), m_out_seq.data(), T);
        if (m.ffn_mult > 0) {
            for (int t = 0; t < T; ++t) {
                int_layernorm_row(m_out_seq.data() + static_cast<size_t>(t) * D, blk.ln2_g.data(), blk.ln2_b.data(), ln2_seq.data() + static_cast<size_t>(t) * D, D);
            }
            blk.ff1.forward_batch(ln2_seq.data(), ff_h_seq.data(), T);
            for (size_t i = 0; i < ff_h_seq.size(); ++i) ff_h_seq[i] = lut_gelu(ff_h_seq[i], m.gelu_lut.data());
            blk.ff2.forward_batch(ff_h_seq.data(), ff_out_seq.data(), T);
            for (size_t i = 0; i < x_seq.size(); ++i) {
                x_seq[i] = clamp_i16(static_cast<int64_t>(x_seq[i]) + static_cast<int64_t>(ff_out_seq[i]));
            }
        } else {
            for (size_t i = 0; i < x_seq.size(); ++i) {
                x_seq[i] = clamp_i16(static_cast<int64_t>(x_seq[i]) + static_cast<int64_t>(m_out_seq[i]));
            }
        }
    }

    H_all.resize(static_cast<size_t>(T) * D);
    for (int t = 0; t < T; ++t) {
        int_layernorm_row(x_seq.data() + static_cast<size_t>(t) * D, m.bnorm_g.data(), m.bnorm_b.data(), H_all.data() + static_cast<size_t>(t) * D, D);
    }
}

static inline void eval_head(const IntHydraModelHost& m, int k, const int16_t* H_t, const uint8_t* prev_b, int16_t* logits_out) {
    const uint32_t D = m.d_model;
    int16_t inp[1024], h1[256];
    std::memcpy(inp, H_t, D * sizeof(int16_t));
    for (int j = 0; j < k; ++j) {
        std::memcpy(inp + (j + 1) * D, m.byte_embed_q10.data() + static_cast<size_t>(prev_b[j]) * D, D * sizeof(int16_t));
    }
    m.head_fc1[k].forward_row(inp, h1);
    for (uint32_t i = 0; i < D; ++i) if (h1[i] < 0) h1[i] = 0;
    m.head_fc2[k].forward_row(h1, logits_out);
}

static inline void eval_zero_head(const IntHydraModelHost& m, const int16_t* H_t, int16_t* logits2) {
    const uint32_t D = m.d_model;
    int16_t h1[256];
    m.zero_fc1.forward_row(H_t, h1);
    for (uint32_t i = 0; i < D; ++i) if (h1[i] < 0) h1[i] = 0;
    m.zero_fc2.forward_row(h1, logits2);
}

static inline void eval_shared_low16_gate_trunk(const IntHydraModelHost& m, const int16_t* H_t, const uint8_t* b01, int16_t* h1_out) {
    const uint32_t D = m.d_model;
    int16_t inp[1024];
    std::memcpy(inp, H_t, D * sizeof(int16_t));
    std::memcpy(inp + D, m.byte_embed_q10.data() + static_cast<size_t>(b01[0]) * D, D * sizeof(int16_t));
    std::memcpy(inp + 2 * D, m.byte_embed_q10.data() + static_cast<size_t>(b01[1]) * D, D * sizeof(int16_t));
    m.low16_gate_fc1.forward_row(inp, h1_out);
    for (uint32_t i = 0; i < D; ++i) if (h1_out[i] < 0) h1_out[i] = 0;
}

static inline void eval_low16_head(const IntHydraModelHost& m, const int16_t* H_t, const uint8_t* b01, int16_t* logits2) {
    const uint32_t D = m.d_model;
    int16_t inp[1024], h1[256];
    std::memcpy(inp, H_t, D * sizeof(int16_t));
    std::memcpy(inp + D, m.byte_embed_q10.data() + static_cast<size_t>(b01[0]) * D, D * sizeof(int16_t));
    std::memcpy(inp + 2 * D, m.byte_embed_q10.data() + static_cast<size_t>(b01[1]) * D, D * sizeof(int16_t));
    m.low16_fc1.forward_row(inp, h1);
    for (uint32_t i = 0; i < D; ++i) if (h1[i] < 0) h1[i] = 0;
    m.low16_fc2.forward_row(h1, logits2);
}

static inline int16_t eval_ent_gate(const IntHydraModelHost& m, const int16_t* H_t, const uint8_t* b01) {
    const uint32_t D = m.d_model;
    int16_t inp[1024], h1[256], score[2];
    std::memcpy(inp, H_t, D * sizeof(int16_t));
    std::memcpy(inp + D, m.byte_embed_q10.data() + static_cast<size_t>(b01[0]) * D, D * sizeof(int16_t));
    std::memcpy(inp + 2 * D, m.byte_embed_q10.data() + static_cast<size_t>(b01[1]) * D, D * sizeof(int16_t));
    m.gate_fc1.forward_row(inp, h1);
    for (uint32_t i = 0; i < D; ++i) if (h1[i] < 0) h1[i] = 0;
    m.gate_fc2.forward_row(h1, score);
    return score[0];
}

struct EncodedBlock {
    uint32_t n_words = 0;
    std::vector<uint32_t> rans_words;
    std::vector<uint8_t> raw_bytes;
    std::vector<RansEvent> trace;
    BlockStats stats;
};

static std::vector<uint32_t> rans16_encode_events_reverse(const std::vector<RansEvent>& events) {
    uint64_t state = RANS_L;
    std::vector<uint32_t> out;
    out.reserve(events.size() / 2 + 16);
    for (size_t i = events.size(); i-- > 0;) {
        uint64_t start = events[i].start;
        uint64_t freq = events[i].freq;
        uint64_t max_state = ((RANS_L >> RANS_P) << 32) * freq;
        if (state >= max_state) {
            out.push_back(static_cast<uint32_t>(state & 0xFFFFFFFFULL));
            state >>= 32;
        }
        state = ((state / freq) << RANS_P) + (state % freq) + start;
    }
    out.push_back(static_cast<uint32_t>(state & 0xFFFFFFFFULL));
    out.push_back(static_cast<uint32_t>(state >> 32));
    std::reverse(out.begin(), out.end());
    return out;
}

struct Rans16Decoder {
    const uint32_t* words = nullptr;
    size_t n_words = 0;
    size_t ridx = 0;
    uint64_t state = 0;

    bool init(const uint32_t* w, size_t nw) {
        words = w;
        n_words = nw;
        if (nw < 2) return false;
        state = (static_cast<uint64_t>(w[0]) << 32) | static_cast<uint64_t>(w[1]);
        ridx = 2;
        return true;
    }

    inline bool decode_sym(const uint32_t* cdf, int Ksym, uint32_t& sym_out, RansEvent* ev_out = nullptr) {
        uint32_t slot = static_cast<uint32_t>(state & (RANS_M - 1));
        int lo = 0, hi = Ksym;
        while (lo + 1 < hi) {
            int mid = (lo + hi) >> 1;
            if (cdf[mid] <= slot) lo = mid;
            else hi = mid;
        }
        uint32_t s = static_cast<uint32_t>(lo);
        uint32_t start = cdf[s];
        uint32_t freq = cdf[s + 1] - start;
        if (ev_out) {
            ev_out->start = static_cast<uint16_t>(start);
            ev_out->freq = static_cast<uint16_t>(freq);
        }
        state = static_cast<uint64_t>(freq) * (state >> RANS_P) + static_cast<uint64_t>(slot - start);
        if (state < RANS_L) {
            if (ridx >= n_words) return false;
            state = (state << 32) | static_cast<uint64_t>(words[ridx++]);
        }
        sym_out = s;
        return true;
    }

    inline bool decode_from_logits(const int16_t* logits_q8, int Ksym, const uint32_t* sm_lut, uint32_t& sym_out, RansEvent* ev_out = nullptr) {
        uint32_t slot = static_cast<uint32_t>(state & (RANS_M - 1));
        uint32_t s = 0, start = 0, freq = 0;
        int_cdf_decode_from_logits(logits_q8, Ksym, sm_lut, slot, s, start, freq);
        if (ev_out) {
            ev_out->start = static_cast<uint16_t>(start);
            ev_out->freq = static_cast<uint16_t>(freq);
        }
        state = static_cast<uint64_t>(freq) * (state >> RANS_P) + static_cast<uint64_t>(slot - start);
        if (state < RANS_L) {
            if (ridx >= n_words) return false;
            state = (state << 32) | static_cast<uint64_t>(words[ridx++]);
        }
        sym_out = s;
        return true;
    }

    bool verify_done() const {
        return (ridx == n_words) && (state == RANS_L);
    }
};

static EncodedBlock encode_block(const IntHydraModelHost& m, const uint8_t* raw_in, uint32_t n_words, bool use_prefill, bool record_trace) {
    EncodedBlock blk;
    blk.n_words = n_words;
    const uint32_t K = m.K;
    std::vector<uint8_t> words_m(static_cast<size_t>(n_words) * K);
    for (uint32_t t = 0; t < n_words; ++t) {
        const uint8_t* src = raw_in + static_cast<size_t>(t) * K;
        uint8_t* dst = words_m.data() + static_cast<size_t>(t) * K;
        if (m.msb_first) {
            for (uint32_t k = 0; k < K; ++k) dst[k] = src[K - 1 - k];
        } else {
            for (uint32_t k = 0; k < K; ++k) dst[k] = src[k];
        }
    }

    std::vector<int16_t> H_all;
    if (use_prefill) {
        prefill_backbone_block(m, words_m.data(), static_cast<int>(n_words), H_all);
    } else {
        H_all.resize(static_cast<size_t>(n_words) * m.d_model);
        BackboneState st;
        st.reset(m);
        for (uint32_t t = 0; t < n_words; ++t) {
            const uint8_t* prev = (t == 0) ? nullptr : (words_m.data() + static_cast<size_t>(t - 1) * K);
            step_backbone(m, prev, st, H_all.data() + static_cast<size_t>(t) * m.d_model);
        }
    }

    std::vector<RansEvent> events;
    events.reserve(static_cast<size_t>(n_words) * K);
    int16_t logits256[256], logits2[2];
    uint32_t cdf2[3];
    uint32_t ev_start = 0, ev_freq = 0;

    for (uint32_t t = 0; t < n_words; ++t) {
        const int16_t* H_t = H_all.data() + static_cast<size_t>(t) * m.d_model;
        const uint8_t* w = words_m.data() + static_cast<size_t>(t) * K;

        eval_head(m, 0, H_t, nullptr, logits256);
        blk.stats.head_exec[0]++;
        int_cdf_sym_from_logits(logits256, 256, m.sm_exp_lut.data(), w[0], ev_start, ev_freq);
        blk.stats.cdf_builds++;
        events.push_back({static_cast<uint16_t>(ev_start), static_cast<uint16_t>(ev_freq)});

        if (m.has_zero_head && w[0] == 0) {
            eval_zero_head(m, H_t, logits2);
            int_cdf2_from_logits(logits2, m.sm_exp_lut.data(), cdf2);
            blk.stats.cdf_builds++;
            uint32_t is_zero = (w[1] == 0 && w[2] == 0 && w[3] == 0) ? 1U : 0U;
            events.push_back({static_cast<uint16_t>(cdf2[is_zero]), static_cast<uint16_t>(cdf2[is_zero + 1] - cdf2[is_zero])});
            if (is_zero) {
                blk.stats.zero_hits++;
                continue;
            } else {
                blk.stats.zero_misses++;
            }
        }

        eval_head(m, 1, H_t, w, logits256);
        blk.stats.head_exec[1]++;
        int_cdf_sym_from_logits(logits256, 256, m.sm_exp_lut.data(), w[1], ev_start, ev_freq);
        blk.stats.cdf_builds++;
        events.push_back({static_cast<uint16_t>(ev_start), static_cast<uint16_t>(ev_freq)});

        int16_t shared_h1[256];
        if (m.shared_low16_gate && (m.has_low16_head || m.has_ent_gate)) {
            eval_shared_low16_gate_trunk(m, H_t, w, shared_h1);
        }

        if (m.has_low16_head) {
            if (m.shared_low16_gate) {
                m.low16_fc2.forward_row(shared_h1, logits2);
            } else {
                eval_low16_head(m, H_t, w, logits2);
            }
            int_cdf2_from_logits(logits2, m.sm_exp_lut.data(), cdf2);
            blk.stats.cdf_builds++;
            uint32_t is_l16 = (w[2] == 0 && w[3] == 0) ? 1U : 0U;
            events.push_back({static_cast<uint16_t>(cdf2[is_l16]), static_cast<uint16_t>(cdf2[is_l16 + 1] - cdf2[is_l16])});
            if (is_l16) {
                blk.stats.low16_hits++;
                continue;
            } else {
                blk.stats.low16_misses++;
            }
        }

        if (m.has_ent_gate) {
            int16_t score_q8 = 0;
            if (m.shared_low16_gate) {
                int16_t sc[2];
                m.gate_fc2.forward_row(shared_h1, sc);
                score_q8 = sc[0];
            } else {
                score_q8 = eval_ent_gate(m, H_t, w);
            }
            if (score_q8 >= m.ent_gate_thresh_q8) {
                blk.raw_bytes.push_back(w[2]);
                blk.raw_bytes.push_back(w[3]);
                blk.stats.raw_bypass_words++;
                blk.stats.raw_side_bytes += 2;
                continue;
            }
        }

        eval_head(m, 2, H_t, w, logits256);
        blk.stats.head_exec[2]++;
        int_cdf_sym_from_logits(logits256, 256, m.sm_exp_lut.data(), w[2], ev_start, ev_freq);
        blk.stats.cdf_builds++;
        events.push_back({static_cast<uint16_t>(ev_start), static_cast<uint16_t>(ev_freq)});

        eval_head(m, 3, H_t, w, logits256);
        blk.stats.head_exec[3]++;
        int_cdf_sym_from_logits(logits256, 256, m.sm_exp_lut.data(), w[3], ev_start, ev_freq);
        blk.stats.cdf_builds++;
        events.push_back({static_cast<uint16_t>(ev_start), static_cast<uint16_t>(ev_freq)});
    }

    blk.stats.rans_events = events.size();
    blk.rans_words = rans16_encode_events_reverse(events);
    if (record_trace) blk.trace = std::move(events);
    return blk;
}

static bool decode_block(
    const IntHydraModelHost& m,
    uint32_t n_words,
    const uint32_t* rans_words,
    size_t n_rans_words,
    const uint8_t* raw_bytes,
    size_t n_raw_bytes,
    uint8_t* out_raw,
    BlockStats& stats,
    std::vector<RansEvent>* trace_out = nullptr
) {
    Rans16Decoder dec;
    if (!dec.init(rans_words, n_rans_words)) return false;

    const uint32_t K = m.K;
    BackboneState st;
    st.reset(m);
    std::vector<int16_t> H_t(m.d_model);
    int16_t logits256[256], logits2[2];
    uint32_t cdf2[3];
    uint8_t prev_w[4] = {0, 0, 0, 0};
    uint8_t cur_w[4] = {0, 0, 0, 0};
    size_t raw_pos = 0;
    RansEvent ev;

    for (uint32_t t = 0; t < n_words; ++t) {
        step_backbone(m, (t == 0) ? nullptr : prev_w, st, H_t.data());

        eval_head(m, 0, H_t.data(), nullptr, logits256);
        stats.head_exec[0]++;
        stats.cdf_builds++;
        uint32_t sym = 0;
        if (!dec.decode_from_logits(logits256, 256, m.sm_exp_lut.data(), sym, trace_out ? &ev : nullptr)) return false;
        if (trace_out) trace_out->push_back(ev);
        stats.rans_events++;
        cur_w[0] = static_cast<uint8_t>(sym);

        bool done_word = false;

        if (m.has_zero_head && cur_w[0] == 0) {
            eval_zero_head(m, H_t.data(), logits2);
            int_cdf2_from_logits(logits2, m.sm_exp_lut.data(), cdf2);
            stats.cdf_builds++;
            uint32_t zf = 0;
            if (!dec.decode_sym(cdf2, 2, zf, trace_out ? &ev : nullptr)) return false;
            if (trace_out) trace_out->push_back(ev);
            stats.rans_events++;
            if (zf == 1) {
                cur_w[1] = cur_w[2] = cur_w[3] = 0;
                stats.zero_hits++;
                done_word = true;
            } else {
                stats.zero_misses++;
            }
        }

        int16_t shared_h1[256];
        if (!done_word) {
            eval_head(m, 1, H_t.data(), cur_w, logits256);
            stats.head_exec[1]++;
            stats.cdf_builds++;
            if (!dec.decode_from_logits(logits256, 256, m.sm_exp_lut.data(), sym, trace_out ? &ev : nullptr)) return false;
            if (trace_out) trace_out->push_back(ev);
            stats.rans_events++;
            cur_w[1] = static_cast<uint8_t>(sym);

            if (m.shared_low16_gate && (m.has_low16_head || m.has_ent_gate)) {
                eval_shared_low16_gate_trunk(m, H_t.data(), cur_w, shared_h1);
            }

            if (m.has_low16_head) {
                if (m.shared_low16_gate) {
                    m.low16_fc2.forward_row(shared_h1, logits2);
                } else {
                    eval_low16_head(m, H_t.data(), cur_w, logits2);
                }
                int_cdf2_from_logits(logits2, m.sm_exp_lut.data(), cdf2);
                stats.cdf_builds++;
                uint32_t l16 = 0;
                if (!dec.decode_sym(cdf2, 2, l16, trace_out ? &ev : nullptr)) return false;
                if (trace_out) trace_out->push_back(ev);
                stats.rans_events++;
                if (l16 == 1) {
                    cur_w[2] = cur_w[3] = 0;
                    stats.low16_hits++;
                    done_word = true;
                } else {
                    stats.low16_misses++;
                }
            }
        }

        if (!done_word && m.has_ent_gate) {
            int16_t score_q8 = 0;
            if (m.shared_low16_gate) {
                int16_t sc[2];
                m.gate_fc2.forward_row(shared_h1, sc);
                score_q8 = sc[0];
            } else {
                score_q8 = eval_ent_gate(m, H_t.data(), cur_w);
            }
            if (score_q8 >= m.ent_gate_thresh_q8) {
                if (raw_pos + 2 > n_raw_bytes) return false;
                cur_w[2] = raw_bytes[raw_pos++];
                cur_w[3] = raw_bytes[raw_pos++];
                stats.raw_bypass_words++;
                stats.raw_side_bytes += 2;
                done_word = true;
            }
        }

        if (!done_word) {
            eval_head(m, 2, H_t.data(), cur_w, logits256);
            stats.head_exec[2]++;
            stats.cdf_builds++;
            if (!dec.decode_from_logits(logits256, 256, m.sm_exp_lut.data(), sym, trace_out ? &ev : nullptr)) return false;
            if (trace_out) trace_out->push_back(ev);
            stats.rans_events++;
            cur_w[2] = static_cast<uint8_t>(sym);

            eval_head(m, 3, H_t.data(), cur_w, logits256);
            stats.head_exec[3]++;
            stats.cdf_builds++;
            if (!dec.decode_from_logits(logits256, 256, m.sm_exp_lut.data(), sym, trace_out ? &ev : nullptr)) return false;
            if (trace_out) trace_out->push_back(ev);
            stats.rans_events++;
            cur_w[3] = static_cast<uint8_t>(sym);
        }

        uint8_t* dst = out_raw + static_cast<size_t>(t) * K;
        if (m.msb_first) {
            for (uint32_t k = 0; k < K; ++k) dst[k] = cur_w[K - 1 - k];
        } else {
            for (uint32_t k = 0; k < K; ++k) dst[k] = cur_w[k];
        }
        std::memcpy(prev_w, cur_w, K);
    }

    if (raw_pos != n_raw_bytes) return false;
    return dec.verify_done();
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: int_hydra_cli <encode-prefill|encode-stream|decode> <model.ihm> <in> <out> [--block-bytes N] [--threads T] [--dump-trace path]\n";
        return 2;
    }
    std::string mode = argv[1];
    std::string model_path = argv[2];
    std::string in_path = argv[3];
    std::string out_path = argv[4];
    uint32_t block_bytes = 3840;
    int threads = 1;
    std::string trace_path;

    for (int i = 5; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--block-bytes" && i + 1 < argc) block_bytes = static_cast<uint32_t>(std::stoul(argv[++i]));
        else if (a == "--threads" && i + 1 < argc) threads = std::max(1, std::stoi(argv[++i]));
        else if (a == "--dump-trace" && i + 1 < argc) trace_path = argv[++i];
    }

    try {
        IntHydraModelHost m = load_ihm1_model(model_path);
        if (block_bytes == 0 || (block_bytes % m.K) != 0) {
            throw std::runtime_error("block_bytes must be positive multiple of K");
        }

        std::ifstream fin(in_path, std::ios::binary | std::ios::ate);
        if (!fin) throw std::runtime_error("Failed to open input: " + in_path);
        size_t in_sz = static_cast<size_t>(fin.tellg());
        fin.seekg(0);
        std::vector<uint8_t> in_buf(in_sz);
        if (in_sz > 0) fin.read(reinterpret_cast<char*>(in_buf.data()), in_sz);

        if (mode == "encode-prefill" || mode == "encode-stream") {
            bool use_prefill = (mode == "encode-prefill");
            uint64_t orig_len = in_sz;
            uint32_t tail_len = static_cast<uint32_t>(orig_len % m.K);
            uint64_t body_len = orig_len - tail_len;
            uint64_t n_blocks_u64 = (body_len == 0ULL) ? 0ULL : ((body_len + block_bytes - 1ULL) / block_bytes);
            if (n_blocks_u64 > static_cast<uint64_t>(UINT32_MAX)) {
                throw std::runtime_error("Input exceeds IHB2 32-bit block count limit");
            }
            uint32_t n_blocks = static_cast<uint32_t>(n_blocks_u64);

            std::vector<EncodedBlock> blocks(n_blocks);
            auto t0 = std::chrono::steady_clock::now();

            int n_thr = std::min<int>(threads, std::max<int>(1, static_cast<int>(n_blocks)));
            if (n_thr <= 1 || n_blocks <= 1) {
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    size_t off = static_cast<size_t>(b) * block_bytes;
                    size_t blen = std::min<size_t>(block_bytes, body_len - off);
                    blocks[b] = encode_block(m, in_buf.data() + off, static_cast<uint32_t>(blen / m.K), use_prefill, !trace_path.empty());
                }
            } else {
                std::vector<std::thread> pool;
                for (int tid = 0; tid < n_thr; ++tid) {
                    pool.emplace_back([&, tid]() {
                        for (uint32_t b = static_cast<uint32_t>(tid); b < n_blocks; b += static_cast<uint32_t>(n_thr)) {
                            size_t off = static_cast<size_t>(b) * block_bytes;
                            size_t blen = std::min<size_t>(block_bytes, body_len - off);
                            blocks[b] = encode_block(m, in_buf.data() + off, static_cast<uint32_t>(blen / m.K), use_prefill, !trace_path.empty());
                        }
                    });
                }
                for (auto& th : pool) th.join();
            }

            std::vector<uint8_t> out_buf;
            auto append_raw = [&](const uint8_t* p, size_t n) { out_buf.insert(out_buf.end(), p, p + n); };
            const uint8_t magic_ihb[4] = {'I', 'H', 'B', '2'};
            uint32_t orig_crc32 = crc32_ieee(in_buf.data(), in_buf.size());
            append_raw(magic_ihb, 4);
            append_le64(out_buf, m.model_hash);
            append_le64(out_buf, orig_len);
            append_le32(out_buf, orig_crc32);
            append_le32(out_buf, block_bytes);
            append_le32(out_buf, n_blocks);
            append_le32(out_buf, tail_len);
            if (tail_len > 0) append_raw(in_buf.data() + body_len, tail_len);

            BlockStats tot;
            for (uint32_t b = 0; b < n_blocks; ++b) {
                append_le32(out_buf, blocks[b].n_words);
                append_le32(out_buf, static_cast<uint32_t>(blocks[b].rans_words.size()));
                append_le32(out_buf, static_cast<uint32_t>(blocks[b].raw_bytes.size()));
                for (uint32_t w : blocks[b].rans_words) append_le32(out_buf, w);
                if (!blocks[b].raw_bytes.empty()) append_raw(blocks[b].raw_bytes.data(), blocks[b].raw_bytes.size());
                tot.add(blocks[b].stats);
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            std::ofstream fout(out_path, std::ios::binary);
            if (!fout) throw std::runtime_error("Failed to open output: " + out_path);
            fout.write(reinterpret_cast<const char*>(out_buf.data()), out_buf.size());

            if (!trace_path.empty()) {
                std::ofstream ft(trace_path, std::ios::binary);
                for (uint32_t b = 0; b < n_blocks; ++b) {
                    std::vector<uint8_t> tb;
                    tb.reserve(blocks[b].trace.size() * 4);
                    for (const auto& ev : blocks[b].trace) {
                        tb.push_back(static_cast<uint8_t>(ev.start & 0xFF));
                        tb.push_back(static_cast<uint8_t>(ev.start >> 8));
                        tb.push_back(static_cast<uint8_t>(ev.freq & 0xFF));
                        tb.push_back(static_cast<uint8_t>(ev.freq >> 8));
                    }
                    if (!tb.empty()) ft.write(reinterpret_cast<const char*>(tb.data()), tb.size());
                }
            }
            print_json_metrics(mode, orig_len, out_buf.size(), m.model_file_bytes, ms, block_bytes, n_thr, tot);
            return 0;
        } else if (mode == "decode") {
            DecodedContainerHeader h = parse_ihb_container(m, in_buf);
            std::vector<uint8_t> out_buf(h.orig_len);
            if (h.tail_len > 0) std::memcpy(out_buf.data() + (h.orig_len - h.tail_len), h.tail.data(), h.tail_len);

            std::vector<BlockStats> bstats(h.n_blocks);
            std::vector<std::vector<RansEvent>> btraces(h.n_blocks);
            std::vector<int> ok_flags(h.n_blocks, 0);

            auto t0 = std::chrono::steady_clock::now();
            int n_thr = std::min<int>(threads, std::max<int>(1, static_cast<int>(h.n_blocks)));
            if (n_thr <= 1 || h.n_blocks <= 1) {
                for (uint32_t b = 0; b < h.n_blocks; ++b) {
                    ok_flags[b] = decode_block(
                        m, h.blocks[b].n_words, h.blocks[b].rans_words.data(), h.blocks[b].rans_words.size(),
                        h.blocks[b].raw_bytes.data(), h.blocks[b].raw_bytes.size(), out_buf.data() + h.blocks[b].out_off,
                        bstats[b], trace_path.empty() ? nullptr : &btraces[b]
                    ) ? 1 : 0;
                }
            } else {
                std::vector<std::thread> pool;
                for (int tid = 0; tid < n_thr; ++tid) {
                    pool.emplace_back([&, tid]() {
                        for (uint32_t b = static_cast<uint32_t>(tid); b < h.n_blocks; b += static_cast<uint32_t>(n_thr)) {
                            ok_flags[b] = decode_block(
                                m, h.blocks[b].n_words, h.blocks[b].rans_words.data(), h.blocks[b].rans_words.size(),
                                h.blocks[b].raw_bytes.data(), h.blocks[b].raw_bytes.size(), out_buf.data() + h.blocks[b].out_off,
                                bstats[b], trace_path.empty() ? nullptr : &btraces[b]
                            ) ? 1 : 0;
                        }
                    });
                }
                for (auto& th : pool) th.join();
            }
            auto t1 = std::chrono::steady_clock::now();
            double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

            BlockStats tot;
            for (uint32_t b = 0; b < h.n_blocks; ++b) {
                if (!ok_flags[b]) throw std::runtime_error("Decode failed or state/cursor mismatch in block " + std::to_string(b));
                tot.add(bstats[b]);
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

            if (!trace_path.empty()) {
                std::ofstream ft(trace_path, std::ios::binary);
                for (uint32_t b = 0; b < h.n_blocks; ++b) {
                    std::vector<uint8_t> tb;
                    tb.reserve(btraces[b].size() * 4);
                    for (const auto& ev : btraces[b]) {
                        tb.push_back(static_cast<uint8_t>(ev.start & 0xFF));
                        tb.push_back(static_cast<uint8_t>(ev.start >> 8));
                        tb.push_back(static_cast<uint8_t>(ev.freq & 0xFF));
                        tb.push_back(static_cast<uint8_t>(ev.freq >> 8));
                    }
                    if (!tb.empty()) ft.write(reinterpret_cast<const char*>(tb.data()), tb.size());
                }
            }
            print_json_metrics("decode", h.orig_len, in_buf.size(), m.model_file_bytes, ms, h.block_bytes, n_thr, tot);
            return 0;
        } else {
            throw std::runtime_error("Unknown mode: " + mode);
        }
    } catch (const std::exception& e) {
        std::cerr << "ERROR: " << e.what() << "\n";
        return 1;
    }
}
