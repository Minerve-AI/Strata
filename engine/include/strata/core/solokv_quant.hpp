// include/strata/core/solokv_quant.hpp - SoloKV write path: the slot's two quantizations, host and device.
//
// The shared slot stores each token as [C_rope | C_abs]:
//   C_rope: fp8_e4m3 (one byte per value) with ONE per-token f16 scale = amax / 448 (values clamped to +-448,
//           round-to-nearest-even on the way in), and
//   C_abs:  int4_g64 - per contiguous group of 64 values one f16 scale = amax / 7.0, q = clamp(round(x / scale),
//           -7, 7) + 8, packed two to a byte with the group's FIRST 32 values in the LOW nibble and its LAST 32
//           in the HIGH nibble (byte j of a group covers values j and j + 32).
// Both are the reference repo's formulas (solokv-ref/src/solokv/kernels.py quantize_pack_fp8 /
// quantize_pack_int4_g64 and codec.py f32_to_fp8e4m3_u8_torch), ported bit-exactly so a host build can test
// them (solokv-check/test_skv_math.cpp) and the device kernels can use the same code.
//
// Plain C++17 on the host; under nvcc every function is also a __device__ function.
#pragma once

#include <cmath>
#include <cstdint>
#include <cstring>

#if defined(__CUDACC__)
#define SKV_HD __device__ __host__
#else
#define SKV_HD
#endif

namespace strata::core {

/// f32 -> IEEE binary16 bits, round-to-nearest-even (the slot's scales are stored f16).
SKV_HD static inline uint16_t skv_f32_to_f16_bits(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u;
    const int32_t exp = (int32_t) ((x >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp >= 0x1F) return (uint16_t) (sign | 0x7C00u | (mant ? 0x200u : 0u));   // inf / nan
    if (exp <= 0) {
        if (exp < -10) return (uint16_t) sign;                                    // underflow to zero
        mant |= 0x800000u;                                                        // the implicit bit
        const int shift = 14 - exp;                                               // keep 10 bits, RNE
        uint32_t half = mant >> shift;
        const uint32_t rem = mant & ((1u << shift) - 1u);
        const uint32_t hb = 1u << (shift - 1);
        if (rem > hb || (rem == hb && (half & 1u))) half += 1;
        return (uint16_t) (sign | half);
    }
    uint32_t h = (uint32_t) (exp << 10) | (mant >> 13);
    const uint32_t rem = mant & 0x1FFFu;
    if (rem > 0x1000u || (rem == 0x1000u && (h & 1u))) h += 1;
    return (uint16_t) (sign | h);
}

/// IEEE binary16 bits -> f32.
SKV_HD static inline float skv_f16_bits_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t) (h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu, mant = h & 0x3FFu, bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int k = 0;                                    // normalize the subnormal
            while ((mant & 0x400u) == 0) { mant <<= 1; ++k; }
            mant &= 0x3FFu;
            bits = sign | ((uint32_t) (113 - k) << 23) | (mant << 13);
        }
    } else if (exp == 0x1F) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

/// f32 -> fp8_e4m3fn byte (RNE, subnormals, clamp +-448): codec.py f32_to_fp8e4m3_u8_torch.
SKV_HD static inline uint8_t skv_f32_to_fp8e4m3(float xf) {
    const float x = xf < -448.f ? -448.f : (xf > 448.f ? 448.f : xf);
    uint32_t bits;
    std::memcpy(&bits, &x, 4);
    const uint32_t sign = ((bits >> 31) & 1u) << 7;
    const float ax = x < 0.f ? -x : x;
    uint32_t abits;
    std::memcpy(&abits, &ax, 4);
    const uint32_t f_exp = (abits >> 23) & 0xFFu;
    const uint32_t f_mant = abits & 0x7FFFFFu;
    const int32_t sub_q = (int32_t) lrintf(ax * 512.f);          // lrintf: the rounding mode, RNE by default
    const uint32_t odd = (f_mant >> 20) & 1u;
    const uint32_t m_rounded = f_mant + 0x7FFFFu + odd;
    const int32_t carry = (int32_t) (m_rounded >> 23);
    int32_t e_fp8 = (int32_t) f_exp - 120 + carry;
    const uint32_t m_fp8 = (m_rounded >> 20) & 7u;
    int32_t norm_byte = (e_fp8 << 3) | (int32_t) m_fp8;
    if (norm_byte < 0) norm_byte = 0;
    if (norm_byte > 0x7E) norm_byte = 0x7E;
    const int32_t mag = ax < 0.015625f ? sub_q : norm_byte;
    return (uint8_t) (sign | (uint32_t) mag);
}

/// fp8_e4m3fn byte -> f32: kernels.py fp8e4m3_u8_to_f32_torch.
SKV_HD static inline float skv_fp8e4m3_to_f32(uint8_t u8) {
    const uint32_t u = u8 & 0xFFu;
    const uint32_t sign = (u & 0x80u) << 24;
    const uint32_t exp = (u >> 3) & 0x0Fu;
    const uint32_t mant = u & 0x07u;
    const uint32_t bits = sign | ((exp + 120u) << 23) | (mant << 20);
    float norm_f;
    std::memcpy(&norm_f, &bits, 4);
    float sub_f = (float) mant * (1.0f / 512.0f);
    if (u & 0x80u) sub_f = -sub_f;
    return exp == 0 ? sub_f : norm_f;
}

/// One row -> fp8_e4m3 bytes + one f16 scale (amax / 448, amax clamped to 1e-8).  Returns the scale as the
/// f32 value of those f16 bits (the value the dequant side sees).
SKV_HD static inline float skv_fp8_quant_row(const float* x, int n, uint8_t* q, uint16_t* scale_bits) {
    float amax = 0.f;
    for (int j = 0; j < n; ++j) {
        const float a = x[j] < 0.f ? -x[j] : x[j];
        if (a > amax) amax = a;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    const uint16_t sb = skv_f32_to_f16_bits(amax / 448.f);
    const float scale = skv_f16_bits_to_f32(sb);
    const float inv = 1.f / (scale > 1e-12f ? scale : 1e-12f);
    for (int j = 0; j < n; ++j) {
        float v = x[j] * inv;
        v = v < -448.f ? -448.f : (v > 448.f ? 448.f : v);
        q[j] = skv_f32_to_fp8e4m3(v);
    }
    *scale_bits = sb;
    return scale;
}

/// fp8 row -> f32 (the read side's dequant, here for the round-trip test).
SKV_HD static inline void skv_fp8_unpack(const uint8_t* q, float scale, int n, float* out) {
    for (int j = 0; j < n; ++j) out[j] = skv_fp8e4m3_to_f32(q[j]) * scale;
}

/// One 64-value group -> 32 packed bytes: byte j = q[j] | (q[j + 32] << 4) with q = clamp(round(x / scale),
/// -7, 7) + 8 and the group's f16 scale = amax / 7 (amax clamped to 1e-8).  Returns the scale as f32.
SKV_HD static inline float skv_int4g64_quant_group(const float* g64, uint8_t* packed32, uint16_t* scale_bits) {
    float amax = 0.f;
    for (int j = 0; j < 64; ++j) {
        const float a = g64[j] < 0.f ? -g64[j] : g64[j];
        if (a > amax) amax = a;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    const uint16_t sb = skv_f32_to_f16_bits(amax / 7.f);
    const float scale = skv_f16_bits_to_f32(sb);
    const float inv = 1.f / (scale > 1e-12f ? scale : 1e-12f);
    int q[64];
    for (int j = 0; j < 64; ++j) {
        int v = (int) lrintf(g64[j] * inv);
        if (v < -7) v = -7;
        if (v > 7) v = 7;
        q[j] = v + 8;
    }
    for (int j = 0; j < 32; ++j) packed32[j] = (uint8_t) ((q[j] & 0xF) | ((q[j + 32] & 0xF) << 4));
    *scale_bits = sb;
    return scale;
}

/// A row of n = n_grp * 64 values -> packed bytes (n / 2) + one f16 scale per group.
SKV_HD static inline void skv_int4g64_quant_row(const float* x, int n, uint8_t* packed, uint16_t* scale_bits) {
    const int n_grp = n / 64;
    for (int gi = 0; gi < n_grp; ++gi)
        skv_int4g64_quant_group(x + (size_t) gi * 64, packed + (size_t) gi * 32, scale_bits + gi);
}

/// Packed int4_g64 row -> f32 (the read side's dequant, here for the round-trip test).
SKV_HD static inline void skv_int4g64_unpack(const uint8_t* packed, const float* scales, int n, float* out) {
    const int n_grp = n / 64;
    for (int gi = 0; gi < n_grp; ++gi)
        for (int j = 0; j < 32; ++j) {
            const uint8_t p = packed[(size_t) gi * 32 + j];
            out[(size_t) gi * 64 + j] = ((float) (p & 0x0F) - 8.f) * scales[gi];
            out[(size_t) gi * 64 + j + 32] = ((float) (p >> 4) - 8.f) * scales[gi];
        }
}

/// Symmetric INT8: one row -> one byte per value with ONE f16 scale = amax / 127 (amax clamped to 1e-8),
/// q = clamp(round(x / scale), -127, 127).  The user's KV format: plain int8 in both slices, no fp8, no
/// sub-byte packing, so the slot's rows use the same dequant path as the engine's --kv int8 cache.
SKV_HD static inline float skv_int8_quant_row(const float* x, int n, int8_t* q, uint16_t* scale_bits) {
    float amax = 0.f;
    for (int j = 0; j < n; ++j) {
        const float a = x[j] < 0.f ? -x[j] : x[j];
        if (a > amax) amax = a;
    }
    if (amax < 1e-8f) amax = 1e-8f;
    const uint16_t sb = skv_f32_to_f16_bits(amax / 127.f);
    const float scale = skv_f16_bits_to_f32(sb);
    const float inv = 1.f / (scale > 1e-12f ? scale : 1e-12f);
    for (int j = 0; j < n; ++j) {
        int v = (int) lrintf(x[j] * inv);
        if (v < -127) v = -127;
        if (v > 127) v = 127;
        q[j] = (int8_t) v;
    }
    *scale_bits = sb;
    return scale;
}

/// INT8 row -> f32.
SKV_HD static inline void skv_int8_unpack(const int8_t* q, float scale, int n, float* out) {
    for (int j = 0; j < n; ++j) out[j] = (float) q[j] * scale;
}

}  // namespace strata::core

#undef SKV_HD