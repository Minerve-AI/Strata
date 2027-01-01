// src/core/solokv_read.cu - SoloKV read path: the absorbed query, and the attention over the shared slot.
//
// A slot row scores as dot(q_r, C_rope[t]) + dot(q_a, C_abs[t]) (solokv_qtilde: the query is un-rotated at its own
// position, then multiplied by the layer's D_k with the attention scale folded in, k_sc already folded at upload),
// so a K is never rebuilt to be scored.  The context vectors are absorbed the same way: a block keeps
// c_bar = sum_t p_t C_abs[t] and applies D_v once at the end - the reference's split (kernels.py solokv_decode_attn:
// c_bar = p_far @ Ca, then the value projection).
//
// The token being generated has no sealed row yet (it seals after the layer loop), so its own K / V enter as the
// reference's self token: scored against the layer's own normed K, its V added to the same accumulator.
#include "strata/core/solokv_write.hpp"

#include "strata/core/solokv_quant.hpp"

namespace strata::core {
namespace {

#define SKV_DMAX 2048    // the widest absorbed slice a tier can declare (d_abs)
#define SKV_RMAX 512     // the widest rope slice (r_p)
#define SKV_QCAP 64      // the read path's head cap (q_r / q_a are allocated with it)
#define SKV_TILE 3
#define SKV_TILE8 8       // positions of the near part read per step

/// Block reductions, the shape of k_attn_part's block_max / block_sum.
__device__ float skv_block_max(float v, float* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] = fmaxf(sh[tid], sh[tid + s]);
        __syncthreads();
    }
    const float o = sh[0];
    __syncthreads();
    return o;
}

__device__ float skv_block_sum(float v, float* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float o = sh[0];
    __syncthreads();
    return o;
}

/// One (head, row): the query un-rotated at its own position - the inverse of k_attn_prep's rotate-half (its
/// v[i] = x[i] cos - x[i+half] sin and v[i+half] = x[i] sin + x[i+half] cos read back for x) - absorbed by the
/// layer's D_k.  Un-rotating the query is the same dot product as re-rotating the reconstructed K at read time.
__global__ void k_skv_qtilde(const float* __restrict__ q, const float* __restrict__ cos_t,
                             const float* __restrict__ sin_t, const float* __restrict__ d_kr,
                             const float* __restrict__ d_kn, const int32_t* __restrict__ pos0, float* __restrict__ q_r,
                             float* __restrict__ q_a, int li, int H, int G, int hd, int d_rot, int g_drot, int r_p,
                             int d_abs, float scale) {
    const int h = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const int g = h / (H / G), tok = *pos0 + row, half = d_rot / 2;
    const float* src = q + ((size_t) row * H + h) * hd;
    __shared__ float qi[1024];
    if (i < hd) {
        const float v = src[i];
        if (i < d_rot) {
            const int p = i < half ? i : i - half;
            const int ci = (size_t) tok * g_drot + (size_t) g * d_rot + p;
            const float cs = cos_t[ci], sn = sin_t[ci];
            qi[i] = i < half ? v * cs + src[i + half] * sn : v * cs - src[i - half] * sn;
        } else {
            qi[i] = v;
        }
    }
    __syncthreads();

    const float* kr = d_kr + ((size_t) li * G + g) * (size_t) d_rot * r_p;
    float* out_r = q_r + ((size_t) row * SKV_QCAP + h) * r_p;
    for (int o = i; o < r_p; o += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < d_rot; ++j) acc += qi[j] * kr[(size_t) j * r_p + o];
        out_r[o] = acc * scale;
    }
    const float* kn = d_kn + ((size_t) li * G + g) * (size_t) (hd - d_rot) * d_abs;
    float* out_a = q_a + ((size_t) row * SKV_QCAP + h) * d_abs;
    for (int o = i; o < d_abs; o += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < hd - d_rot; ++j) acc += qi[d_rot + j] * kn[(size_t) j * d_abs + o];
        out_a[o] = acc * scale;
    }
}

/// One (chunk, head, row): the chunk's scores against the slot, the online softmax, c_bar, and D_v on it.  pacc /
/// pm / pl are written exactly as k_attn_part writes them, so k_attn_merge combines the chunks unchanged.  The
/// row's own token is the self term (the reference's s_self_bh / p_self): it is not a slot row, it is scored
/// against the layer's own normed K and its own V goes straight into the output's dimensions.
__global__ void k_skv_part(const uint8_t* __restrict__ c_r, const uint16_t* __restrict__ c_r_scale,
                           const uint8_t* __restrict__ c_a, const uint16_t* __restrict__ c_a_scale,
                           const float* __restrict__ q_r, const float* __restrict__ q_a,
                           const float* __restrict__ d_v, const void* __restrict__ kc, const void* __restrict__ vc,
                           const float* __restrict__ ksc, const float* __restrict__ vsc,
                           const float* __restrict__ q, const int32_t* __restrict__ pos0, int t0, int H, int G,
                           int ctx, int n_chunk, float* pacc, float* pm, float* pl, int li, int hd, int r_p,
                           int d_abs, int chunk, int far, int q8, int kv8, float scale) {
    const int c = blockIdx.x, row = blockIdx.y, i = threadIdx.x;
    const int t = t0 + row / H, h = row % H, g = h / (H / G);
    const int npos = *pos0 + t + 1;                 // the row sees positions [0, npos)
    const int p0 = c * chunk;
    if (p0 >= npos) return;
    const int n_past = min(chunk, npos - 1 - p0);   // its own token is the self term, not a slot row
    const int n_far = min(n_past, max(0, far - p0));         // rows the slot covers
    const int p0n = max(p0, far);                            // the layer's own store covers the rest
    const int n_near = max(0, (p0 + n_past) - p0n);              // the layer's store is a ring of ctx cells
    __shared__ float ca[SKV_TILE][SKV_DMAX], cr[SKV_TILE][SKV_RMAX], cb[SKV_DMAX], qr[SKV_RMAX], sv[1024],
        sc[SKV_TILE], sn[SKV_TILE8], sh[256];

    for (int o = i; o < r_p; o += blockDim.x) qr[o] = q_r[((size_t) t * SKV_QCAP + h) * r_p + o];
    for (int o = i; o < d_abs; o += blockDim.x) cb[o] = 0.f;
    for (int o = i; o < hd; o += blockDim.x) sv[o] = 0.f;   // the self term's V, in the output's own dimensions
    __syncthreads();
    const float* qa = q_a + ((size_t) t * SKV_QCAP + h) * d_abs;

    float m = -INFINITY, l = 0.f;
    for (int s0 = 0; s0 < n_far; s0 += SKV_TILE) {
        const int ns = min(SKV_TILE, n_far - s0);
        __syncthreads();
        for (int k = 0; k < ns; ++k) {                       // dequantise the tile's rows: int4_g64 and fp8
            const int tok = p0 + s0 + k;
            const int n_grp = d_abs / 64;
            const uint8_t* pa = c_a + (size_t) tok * (q8 ? d_abs : d_abs / 2);
            const uint16_t* sa = c_a_scale + (size_t) tok * n_grp;
            for (int gi = i; gi < n_grp; gi += blockDim.x) {
                const float s = skv_f16_bits_to_f32(sa[gi]);
                if (q8) {
                    const int8_t* p = (const int8_t*) (pa + (size_t) gi * 64);
                    for (int j = 0; j < 64; ++j) ca[k][(size_t) gi * 64 + j] = (float) p[j] * s;
                } else {
                    const uint8_t* p = pa + (size_t) gi * 32;
                    for (int j = 0; j < 32; ++j) {
                        const uint8_t b = p[j];
                        ca[k][(size_t) gi * 64 + j] = ((float) (b & 0x0F) - 8.f) * s;
                        ca[k][(size_t) gi * 64 + j + 32] = ((float) (b >> 4) - 8.f) * s;
                    }
                }
            }
            const float rs = skv_f16_bits_to_f32(c_r_scale[tok]);
            const uint8_t* pr = c_r + (size_t) tok * r_p;
            if (q8) for (int o = i; o < r_p; o += blockDim.x) cr[k][o] = (float) ((const int8_t*) pr)[o] * rs;
            else for (int o = i; o < r_p; o += blockDim.x) cr[k][o] = skv_fp8e4m3_to_f32(pr[o]) * rs;
        }
        __syncthreads();
        float s = -INFINITY;
        if (i < ns) {
            s = 0.f;
            for (int o = 0; o < r_p; ++o) s += qr[o] * cr[i][o];
            for (int o = 0; o < d_abs; ++o) s += qa[o] * ca[i][o];
        }
        const float mb = skv_block_max(s, sh);
        if (mb == -INFINITY) continue;
        const float mn = fmaxf(m, mb);
        const float e = i < ns ? expf(s - mn) : 0.f;
        l = (m == -INFINITY ? 0.f : l * expf(m - mn)) + skv_block_sum(e, sh);
        if (i < ns) sc[i] = e;
        const float resc = m == -INFINITY ? 0.f : expf(m - mn);
        m = mn;
        for (int o = i; o < d_abs; o += blockDim.x) {
            float acc = 0.f;
            for (int k = 0; k < ns; ++k) acc += sc[k] * ca[k][o];
            cb[o] = cb[o] * resc + acc;
        }
    }

    // The near part is read from the layer's own store, exactly as k_attn_part reads it: the scores need no
    // projection and the values land straight in the output's dimensions, so the tile only has to keep the
    // running softmax and the accumulator in sync with the slot's tiles.
    const float* qs = q + ((size_t) t * H + h) * hd;
    for (int s0 = 0; s0 < n_near; s0 += SKV_TILE8) {
        const int ns = min(SKV_TILE8, n_near - s0);
        __syncthreads();
        float s = -INFINITY;
        if (i < ns) {
            const size_t idx = (size_t) g * ctx + (p0n + s0 + i) % ctx;
            s = 0.f;
            if (kv8) {
                const int8_t* kp = (const int8_t*) kc + idx * hd;
                for (int o = 0; o < hd; ++o) s += qs[o] * (float) kp[o];
                s *= ksc[idx] * scale;
            } else {
                const float* kp = (const float*) kc + idx * hd;
                for (int o = 0; o < hd; ++o) s += qs[o] * kp[o];
                s *= scale;
            }
        }
        const float mb = skv_block_max(s, sh);
        if (mb == -INFINITY) continue;
        const float mn = fmaxf(m, mb);
        const float e = i < ns ? expf(s - mn) : 0.f;
        l = (m == -INFINITY ? 0.f : l * expf(m - mn)) + skv_block_sum(e, sh);
        if (i < ns) sn[i] = e;
        const float resc = m == -INFINITY ? 0.f : expf(m - mn);
        m = mn;
        __syncthreads();
        for (int o = i; o < hd; o += blockDim.x) {
            float acc = 0.f;
            for (int k = 0; k < ns; ++k) {
                const size_t idx = (size_t) g * ctx + (p0n + s0 + k) % ctx;
                acc += kv8 ? sn[k] * vsc[idx] * (float) ((const int8_t*) vc)[idx * hd + o]
                           : sn[k] * ((const float*) vc)[idx * hd + o];
            }
            sv[o] = sv[o] * resc + acc;
        }
        for (int o = i; o < d_abs; o += blockDim.x) cb[o] *= resc;
    }

    {   // the self term: the token's own normed K and V, at position npos - 1 in the layer's store
        const int self = npos - 1;
        const size_t si = (size_t) g * ctx + self % ctx;   // the self term's cell in the ring
        float s = -INFINITY;
        if (self >= p0 && self < p0 + chunk) {
            s = 0.f;
            if (kv8) {
                const int8_t* kp = (const int8_t*) kc + si * hd;
                for (int o = 0; o < hd; ++o) s += q[((size_t) t * H + h) * hd + o] * (float) kp[o];
                s *= ksc[si] * scale;
            } else {
                const float* kp = (const float*) kc + si * hd;
                for (int o = 0; o < hd; ++o) s += q[((size_t) t * H + h) * hd + o] * kp[o];
                s *= scale;
            }
        }
        const float mb = skv_block_max(s, sh);
        if (mb != -INFINITY) {
            const float mn = fmaxf(m, mb);
            const float e = expf(mb - mn);
            l = (m == -INFINITY ? 0.f : l * expf(m - mn)) + e;
            const float resc = m == -INFINITY ? 0.f : expf(m - mn);
            m = mn;
            __syncthreads();
            for (int o = i; o < d_abs; o += blockDim.x) cb[o] *= resc;
            if (i < hd) sv[i] = sv[i] * resc +
                e * (kv8 ? vsc[si] * (float) ((const int8_t*) vc)[si * hd + i]
                         : ((const float*) vc)[si * hd + i]);
        }
    }
    __syncthreads();

    const size_t o = (size_t) row * n_chunk + c;
    const float* dv = d_v + ((size_t) li * G + g) * (size_t) hd * d_abs;
    for (int k = i; k < hd; k += blockDim.x) {
        float acc = sv[k];
        for (int z = 0; z < d_abs; ++z) acc += cb[z] * dv[(size_t) k * d_abs + z];
        pacc[o * hd + k] = acc;
    }
    if (i == 0) { pm[o] = m; pl[o] = l; }
}

}  // namespace

void solokv_qtilde(const SolokvDev& d, int li, int H, const float* q, const int32_t* pos0, int n_rows, float scale,
                   cudaStream_t st) {
    k_skv_qtilde<<<dim3((unsigned) H, (unsigned) n_rows), 256, 0, st>>>(
        q, (const float*) d.cos_t, (const float*) d.sin_t, (const float*) d.d_kr, (const float*) d.d_kn, pos0,
        (float*) d.q_r, (float*) d.q_a, li, H, d.m.G, d.m.hd, d.m.d_rot, d.g_drot, d.r_p, d.d_abs, scale);
}

void solokv_part(const SolokvDev& d, int li, int H, int HKV, int t0, int n_rows, const void* kc, const void* vc,
                 const float* ksc, const float* vsc, int kv8, float scale, const float* q, const int32_t* pos0,
                 int ctx, int n_chunk, float* pacc, float* pm, float* pl, cudaStream_t st) {
    const int far = d.n_tok > d.near_win ? d.n_tok - d.near_win : 0;   // the slot's rows, the window is the layer's
    k_skv_part<<<dim3((unsigned) n_chunk, (unsigned) (n_rows * H)), 256, 0, st>>>(
        (const uint8_t*) d.c_r, (const uint16_t*) d.c_r_scale, (const uint8_t*) d.c_a, (const uint16_t*) d.c_a_scale,
        (const float*) d.q_r, (const float*) d.q_a, (const float*) d.d_v, kc, vc, ksc, vsc, q, pos0, t0, H, HKV, ctx,
        n_chunk, pacc, pm, pl, li, d.m.hd, d.r_p, d.d_abs, kSkvChunk, far, d.q8, kv8, scale);
}

}  // namespace strata::core
