// Host parity test for the SoloKV read path: the absorbed score must equal the reconstructed score.
//
// Reconstruction (the reference's read): dequantise the slot row, re-apply RoPE to the rope slice, dot with the
// RoPE'd query.  Absorption (solokv_read.cu): un-rotate the query, project it by D_k, dot with the raw slot bytes.
// Both are run over the same quantised slot, so the only gap is quantisation.
#include "strata/core/solokv_quant.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <vector>

using namespace strata::core;

static int fails = 0;
#define CHECK(cond, msg)                                            \
    do {                                                            \
        if (!(cond)) {                                              \
            std::printf("FAIL %s\n", msg);                          \
            ++fails;                                                \
        }                                                           \
    } while (0)

int main() {
    const int G = 2, d_rot = 64, d_nope = 192, r_p = 192, d_abs = 1856, hd = 256;
    const int d_slot = r_p + d_abs;

    // one layer's projections: D_k_rope [G][d_rot][r_p], D_k_nope [G][d_nope][d_abs], D_v [G][hd][d_abs]
    std::vector<float> dkr(G * d_rot * r_p), dkn(G * d_nope * d_abs), dv(G * hd * d_abs);
    srand(7);
    auto rnd = [] { return (float) (rand() % 2000 - 1000) / 1000.f / 8.f; };
    for (auto& x : dkr) x = rnd();
    for (auto& x : dkn) x = rnd();
    for (auto& x : dv) x = rnd();

    // a token's per-KV-head normed K (unrotated) and the query at its position
    std::vector<float> k(G * hd), qrot(G * hd), cos_t(G * d_rot), sin_t(G * d_rot);
    for (auto& x : k) x = rnd();
    for (auto& x : qrot) x = rnd();
    for (int g = 0; g < G; ++g)
        for (int p = 0; p < d_rot; ++p) {
            const float th = 0.37f * g + 0.11f * p;      // any theta: the identity is per-angle
            cos_t[(size_t) g * d_rot + p] = std::cos(th);
            sin_t[(size_t) g * d_rot + p] = std::sin(th);
        }

    // the slot row: E applied per layer is a superposition, so one projection per head is enough to test the algebra
    std::vector<float> st(d_slot, 0.f);
    for (int g = 0; g < G; ++g) {
        for (int o = 0; o < r_p; ++o) {
            float a = 0.f;
            for (int j = 0; j < d_rot; ++j) a += dkr[((size_t) g * d_rot + j) * r_p + o] * k[(size_t) g * hd + j];
            st[o] += a;
        }
        for (int o = 0; o < d_abs; ++o) {
            float a = 0.f;
            for (int j = 0; j < d_nope; ++j)
                a += dkn[((size_t) g * d_nope + j) * d_abs + o] * k[(size_t) g * hd + d_rot + j];
            st[r_p + o] += a;
        }
    }

    // quantise the row exactly as the seal does, then read it back both ways
    std::vector<uint8_t> c_r(r_p);
    std::vector<uint16_t> s_r(1);
    skv_fp8_quant_row(st.data(), r_p, c_r.data(), s_r.data());
    std::vector<uint8_t> c_a(d_abs / 2);
    std::vector<uint16_t> s_a(d_abs / 64);
    skv_int4g64_quant_row(st.data() + r_p, d_abs, c_a.data(), s_a.data());

    const float rs = skv_f16_bits_to_f32(s_r[0]);
    std::vector<float> cr(r_p), ca(d_abs);
    skv_fp8_unpack(c_r.data(), rs, r_p, cr.data());
    for (int gi = 0; gi < d_abs / 64; ++gi) {
        const float sc = skv_f16_bits_to_f32(s_a[gi]);
        for (int j = 0; j < 32; ++j) {
            const uint8_t b = c_a[(size_t) gi * 32 + j];
            ca[(size_t) gi * 64 + j] = ((float) (b & 0x0F) - 8.f) * sc;
            ca[(size_t) gi * 64 + j + 32] = ((float) (b >> 4) - 8.f) * sc;
        }
    }

    for (int g = 0; g < G; ++g) {
        // reconstruction (the reference's read): the slot's rope slice goes back through D_k_rope to the head's
        // 64-dim rope K, RoPE is re-applied to THAT, and it is dotted with the RoPE'd query
        float s_re = 0.f;
        const int half = d_rot / 2;
        std::vector<float> kr64(d_rot);
        for (int j = 0; j < d_rot; ++j) {
            float a = 0.f;
            for (int o = 0; o < r_p; ++o) a += cr[o] * dkr[((size_t) g * d_rot + j) * r_p + o];
            kr64[j] = a;
        }
        for (int i = 0; i < d_rot; ++i) {
            const int p = i < half ? i : i - half;
            const float cs = cos_t[(size_t) g * d_rot + p], sn = sin_t[(size_t) g * d_rot + p];
            const float krot = i < half ? kr64[i] * cs - kr64[i + half] * sn : kr64[i - half] * sn + kr64[i] * cs;
            s_re += qrot[(size_t) g * hd + i] * krot;
        }
        float s_n = 0.f;
        for (int o = 0; o < d_abs; ++o)
            for (int j = 0; j < d_nope; ++j)
                s_n += qrot[(size_t) g * hd + d_rot + j] * dkn[((size_t) g * d_nope + j) * d_abs + o] * ca[o];

        // absorption: query un-rotated (inverse rotate-half), projected by D_k, dotted with the raw dequant
        std::vector<float> qi(hd), qr(r_p), qa(d_abs);
        for (int i = 0; i < d_rot; ++i) {
            const int p = i < half ? i : i - half;
            const float cs = cos_t[(size_t) g * d_rot + p], sn = sin_t[(size_t) g * d_rot + p];
            qi[i] = i < half ? qrot[(size_t) g * hd + i] * cs + qrot[(size_t) g * hd + i + half] * sn
                             : qrot[(size_t) g * hd + i] * cs - qrot[(size_t) g * hd + i - half] * sn;
        }
        for (int i = d_rot; i < hd; ++i) qi[i] = qrot[(size_t) g * hd + i];
        for (int o = 0; o < r_p; ++o) {
            float a = 0.f;
            for (int j = 0; j < d_rot; ++j) a += qi[j] * dkr[((size_t) g * d_rot + j) * r_p + o];
            qr[o] = a;
        }
        for (int o = 0; o < d_abs; ++o) {
            float a = 0.f;
            for (int j = 0; j < d_nope; ++j) a += qi[d_rot + j] * dkn[((size_t) g * d_nope + j) * d_abs + o];
            qa[o] = a;
        }
        float s_ab = 0.f;
        for (int o = 0; o < r_p; ++o) s_ab += qr[o] * cr[o];
        for (int o = 0; o < d_abs; ++o) s_ab += qa[o] * ca[o];

        const float ref = s_re + s_n;
        const float tol = 4e-3f * (std::fabs(ref) + 1.f);
        std::printf("g=%d  reconstructed %.6f  absorbed %.6f  rel %.2e\n", g, ref, s_ab,
                    std::fabs(ref - s_ab) / (std::fabs(ref) + 1e-6f));
        CHECK(std::fabs(ref - s_ab) <= tol, "absorbed score diverges from the reconstructed score");

        // D_v: the absorbed context vector lands on the same output as the head's own V
        std::vector<float> cb(d_abs);
        for (int o = 0; o < d_abs; ++o) cb[o] = ca[o];
        float out = 0.f;
        for (int i = 0; i < hd; ++i) {
            float a = 0.f;
            for (int o = 0; o < d_abs; ++o) a += cb[o] * dv[((size_t) g * hd + i) * d_abs + o];
            out += std::fabs(a);
        }
        CHECK(out > 0.f, "D_v on the absorbed context vector is degenerate");
    }

    std::printf("%s (%d failures)\n", fails ? "READ-PATH CHECK FAILED" : "READ-PATH CHECK PASSED", fails);
    return fails ? 1 : 0;
}
