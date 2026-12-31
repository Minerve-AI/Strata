// src/core/solokv_read.cu - SoloKV read path: the absorbed query.
//
// A slot row scores as dot(q_r, C_rope[t]) + dot(q_a, C_abs[t]) and the context vectors are never rebuilt:
// RoPE is applied to the query's rope slice (the same rotate-half arithmetic k_attn_prep applies, on the cos / sin
// the seal stored for the token), and the rope-rotated query and the query's non-rotated slice are then projected
// by D_k_rope and D_k_nope, k_sc already folded into them at upload.  This is the query side of the reference's
// matrix absorption (engine.py _prepack_weights, kernels.py the matrix-absorbed path); the D_v side comes with the
// attention output.
#include "strata/core/solokv_write.hpp"

#include <cstdio>

namespace strata::core {
namespace {

/// One (head, row): the absorbed query.  q's row is the post-RoPE query k_attn_prep wrote, [n_rows][H][hd].
__global__ void k_skv_qtilde(const float* __restrict__ q, const float* __restrict__ cos_t,
                             const float* __restrict__ sin_t, const float* __restrict__ d_kr,
                             const float* __restrict__ d_kn, const int32_t* __restrict__ pos0,
                             float* __restrict__ q_r, float* __restrict__ q_a, int H, int G, int HD, int d_rot,
                             int d_nope, int g_drot, int r_p, int d_abs, float scale) {
    __shared__ float qr[640], qn[992];
    const int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    const int tok = *pos0 + t, g = h / (H / G);
    const int half = d_rot / 2;
    const float* src = q + ((size_t) t * H + h) * HD;
    if (i < d_rot) {
        const float c = cos_t[(size_t) tok * g_drot + (size_t) g * d_rot + i];
        const float s = sin_t[(size_t) tok * g_drot + (size_t) g * d_rot + i];
        qr[i] = i < half ? src[i] * c - src[i + half] * s : src[i - half] * s + src[i] * c;
    }
    if (i < d_nope) qn[i] = src[d_rot + i];
    __syncthreads();
    const float* kr = d_kr + ((size_t) blockIdx.z * G + g) * (size_t) d_rot * r_p;
    const float* kn = d_kn + ((size_t) blockIdx.z * G + g) * (size_t) d_nope * d_abs;
    float* out_r = q_r + ((size_t) t * H + h) * r_p;
    float* out_a = q_a + ((size_t) t * H + h) * d_abs;
    for (int r = i; r < r_p; r += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < d_rot; ++j) acc += kr[(size_t) j * r_p + r] * qr[j];
        out_r[r] = acc * scale;
    }
    for (int a = i; a < d_abs; a += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < d_nope; ++j) acc += kn[(size_t) j * d_abs + a] * qn[j];
        out_a[a] = acc * scale;
    }
}

}  // namespace

void solokv_qtilde(const SolokvDev& d, int li, int H, const float* q, const int32_t* pos0, int n_rows, float scale,
                   cudaStream_t st) {
    const dim3 grid((unsigned) H, (unsigned) n_rows, (unsigned) li);
    k_skv_qtilde<<<grid, 256, 0, st>>>(q, (const float*) d.cos_t, (const float*) d.sin_t, (const float*) d.d_kr,
                                       (const float*) d.d_kn, pos0, (float*) d.q_r, (float*) d.q_a, H, d.m.G,
                                       d.m.hd, d.m.d_rot, d.m.d_nope, d.g_drot, d.r_p, d.d_abs, scale);
}

}  // namespace strata::core
