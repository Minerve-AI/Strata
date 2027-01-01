// src/core/solokv_write.cu - SoloKV write path: upload the tier's E projections, add each full-attention layer's
// K / V to the token's shared staging row, seal the row into the slot (fp8 rope + int4_g64 abs).
//
// The geometry comes from the manifest, never hardcoded.  Formulas as in the reference (solokv codec.py
// encode_layer / engine.py the per-token accumulation), quantization from solokv_quant.hpp, the per-head k RMS norm
// as k_attn_prep applies it.
#include "strata/core/solokv_write.hpp"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "strata/core/solokv_quant.hpp"

namespace strata::core {
namespace {

#define SKV_CK(x)                                                                                                    \
    do {                                                                                                             \
        cudaError_t _e = (x);                                                                                        \
        if (_e != cudaSuccess) {                                                                                     \
            err = std::string("cuda: ") + cudaGetErrorString(_e);                                                    \
            return 1;                                                                                                \
        }                                                                                                            \
    } while (0)

/// Blocks of 256 threads covering n items.
static inline int grid_rows(size_t n) { return (int) ((n + 255) / 256); }

/// bf16 bits -> f32 (the upper 16 bits of the f32, the trailing 16 are zero).
__global__ void k_bf16_to_f32(const uint16_t* in, float* out, size_t n) {
    const size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t b = (uint32_t) in[i] << 16;
    float f;
    std::memcpy(&f, &b, 4);
    out[i] = f;
}

/// Reduction of the squared row (the k_norm's RMS), the same shape as k_attn_prep's block_sum.
__device__ __forceinline__ float skv_block_sum(float v, float* sh) {
    const int tid = threadIdx.x;
    sh[tid] = v;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if (tid < s) sh[tid] += sh[tid + s];
        __syncthreads();
    }
    const float out = sh[0];
    __syncthreads();
    return out;
}

/// One (KV head, row): add this layer's K and V to the staging row.  The K is RMS-normed per head exactly as
/// k_attn_prep norms it (rsqrt(mean + eps) times the k_norm weights) and kept UNROTATED; the rope inputs are the
/// first d_rot of that normed K, the abs inputs its remaining d_nope followed by the hd of V (the order the E_a row
/// is built in).
__global__ void k_skv_accum(const float* __restrict__ k_raw, const float* __restrict__ v_raw,
                            const float* __restrict__ kw, float eps, const int32_t* __restrict__ pos0,
                            const float* __restrict__ e_r, const float* __restrict__ e_a, float* __restrict__ st_r,
                            float* __restrict__ st_a, int li, int hd, int d_rot, int g_drot, int r_p, int d_abs,
                            int n_in) {
    const int g = blockIdx.x, row = blockIdx.y;
    const int st = row;
    const int tok = *pos0 + row;
    const int i = threadIdx.x;
    __shared__ float sh[256], in_r[640], in_a[1024];
    const float* kh = k_raw + ((size_t) row * gridDim.x + g) * hd;
    const float* vh = v_raw + ((size_t) row * gridDim.x + g) * hd;
    const float kv = i < hd ? kh[i] : 0.f;
    const float r = rsqrtf(skv_block_sum(kv * kv, sh) / (float) hd + eps);
    if (i < d_rot) in_r[i] = kv * r * kw[i];
    if (i < hd - d_rot) in_a[i] = kh[d_rot + i] * r * kw[d_rot + i];
    if (i >= 32 && i < 32 + hd) in_a[i] = vh[i - 32];
    __syncthreads();

    const float* er = e_r + ((size_t) li * r_p) * g_drot + (size_t) g * d_rot;
    for (int o = i; o < r_p; o += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < d_rot; ++j) acc += in_r[j] * er[(size_t) o * g_drot + j];
        atomicAdd(st_r + (size_t) st * r_p + o, acc);
    }
    const float* ea = e_a + ((size_t) li * d_abs) * n_in;
    for (int o = i; o < d_abs; o += blockDim.x) {
        float acc = 0.f;
        for (int j = 0; j < hd - d_rot; ++j) acc += in_a[j] * ea[(size_t) o * n_in + j];
        for (int j = 0; j < hd; ++j) acc += in_a[32 + j] * ea[(size_t) o * n_in + (hd - d_rot) + j];
        atomicAdd(st_a + (size_t) st * d_abs + o, acc);
    }
    (void) tok;
}

/// The rope slice: fp8_e4m3 with one per-token scale, plus the token's cos / sin (the rotate-half convention of
/// k_attn_prep: theta(i) = pos * base^(-2 * (i % half) / d_rot)).
__global__ void k_skv_seal_rope(const float* __restrict__ st_r, const int32_t* __restrict__ pos0,
                                const int32_t* __restrict__ cells, const int32_t* __restrict__ deltas,
                                const int32_t* __restrict__ rdelta, const int32_t* __restrict__ mtab,
                                uint8_t* __restrict__ c_r, uint16_t* __restrict__ c_r_scale, float* __restrict__ cos_t, int q8,
                                float* __restrict__ sin_t, float rope_base, int d_rot, int g_drot, int r_p) {
    const int row = blockIdx.x, i = threadIdx.x;
    // the cell and the rotary offset k_attn_prep uses (M-RoPE: pair p takes stream p % 3)
    const int tok = cells ? cells[row] : *pos0 + row;
    const int dl = deltas ? deltas[row] : (rdelta ? *rdelta : 0);
    if (i == 0) {
        uint16_t sb = 0;
        if (q8) skv_int8_quant_row(st_r + (size_t) row * r_p, r_p, (int8_t*) (c_r + (size_t) tok * r_p), &sb);
        else skv_fp8_quant_row(st_r + (size_t) row * r_p, r_p, c_r + (size_t) tok * r_p, &sb);
        c_r_scale[tok] = sb;
    }
    const int half = d_rot / 2;
    for (int j = i; j < g_drot; j += blockDim.x) {
        const int p = j % half;
        const int rp = mtab ? __ldg(mtab + (size_t) tok * 3 + p % 3) : tok + dl;
        const float th = (float) rp * powf(rope_base, -2.0f * (float) p / (float) d_rot);
        float s, c;
        sincosf(th, &s, &c);
        cos_t[(size_t) tok * g_drot + j] = c;
        sin_t[(size_t) tok * g_drot + j] = s;
    }
}

/// The absorbed slice: int4_g64 (two values per byte), or symmetric INT8 (one byte per value) when q8.
/// Either way one f16 scale per group of 64 (d_abs is a multiple of 64).
__global__ void k_skv_seal_abs(const float* __restrict__ st_a, const int32_t* __restrict__ pos0,
                               const int32_t* __restrict__ cells, uint8_t* __restrict__ c_a,
                               uint16_t* __restrict__ c_a_scale, int d_abs, int q8) {
    const int row = blockIdx.x, tok = cells ? cells[row] : *pos0 + row, i = threadIdx.x;
    const int n_grp = d_abs / 64;
    for (int g = i; g < n_grp; g += blockDim.x) {
        uint16_t sb = 0;
        if (q8) skv_int8_quant_row(st_a + (size_t) row * d_abs + (size_t) g * 64, 64,
                                   (int8_t*) (c_a + (size_t) tok * d_abs + (size_t) g * 64), &sb);
        else skv_int4g64_quant_group(st_a + (size_t) row * d_abs + (size_t) g * 64,
                                     c_a + (size_t) tok * (d_abs / 2) + (size_t) g * 32, &sb);
        c_a_scale[(size_t) tok * n_grp + g] = sb;
    }
}

/// bf16 -> f32 with the row's k_sc folded in: row i / per_row (the D matrices are [G][rows][cols]).
__global__ void k_bf16_to_f32_sc(const uint16_t* in, const float* ksc, int G, size_t per_row, float* out, size_t n) {
    const size_t i = blockIdx.x * (size_t) blockDim.x + threadIdx.x;
    if (i >= n) return;
    uint32_t b = (uint32_t) in[i] << 16;
    float f;
    std::memcpy(&f, &b, 4);
    const int g = (int) ((i / per_row) % (size_t) G);
    out[i] = f * expf(fmaxf(fminf(ksc[g], 1.5f), -1.5f));   // engine.py: exp(far_k_log_scale.clamp(-1.5, 1.5))
}

const uint16_t* tensor_u16(const SolokvBundle& b, const char* name, size_t& n, std::string& err) {
    for (const SolokvTensor& t : b.tensors) {
        if (t.name == name) {
            n = t.len / 2;
            return (const uint16_t*) (b.blob.data() + t.off);
        }
    }
    err = std::string("solokv: the tier file has no ") + name;
    return nullptr;
}

}  // namespace

int solokv_dev_init(const SolokvBundle& bundle, int n_tok, int n_chunk, SolokvDev& d, std::string& err) {
    d.m = bundle.m;
    d.L = bundle.m.n_full_attn_layers;
    d.r_p = bundle.m.d_rot_slice;
    d.d_abs = bundle.m.d_abs_slice;
    d.g_hd = bundle.m.G * bundle.m.hd;
    d.g_drot = bundle.m.G * bundle.m.d_rot;
    d.g_dnope = bundle.m.G * bundle.m.d_nope;
    d.n_tok = n_tok;
    d.n_chunk = n_chunk;
    {   // STRATA_SOLOKV_QUANT=int8 forces the symmetric int8 slot; the manifest's own quant modes ask for it
        const char* q = std::getenv("STRATA_SOLOKV_QUANT");
        d.q8 = (q && std::string(q) == "int8") || (bundle.m.quant_rope == "int8" && bundle.m.quant_abs == "int8");
    }
    {
        const char* w = std::getenv("STRATA_SOLOKV_WINDOW");   // 0 -> the slot answers every past token
        d.near_win = w ? std::max(0, std::atoi(w)) : 4096;
    }
    if (d.L <= 0 || d.r_p <= 0 || d.d_abs <= 0 || d.d_abs % 64 != 0 || bundle.m.d_rot > 640 ||
        bundle.m.hd > 992) {
        err = "solokv: the tier's geometry is unusable (r_p / d_abs / d_rot / hd)";
        return 1;
    }
    size_t n_er = 0, n_ea = 0;
    const uint16_t* er = tensor_u16(bundle, "E_k_rope", n_er, err);
    if (!er) return 1;
    const uint16_t* ekn = tensor_u16(bundle, "E_k_nope", n_ea, err);
    if (!ekn) return 1;
    const uint16_t* ev = tensor_u16(bundle, "E_v", n_ea, err);
    if (!ev) return 1;
    const size_t per_er = (size_t) d.r_p * d.g_drot;
    const size_t per_ea = (size_t) d.d_abs * (d.g_dnope + d.g_hd);
    const size_t per_kn = (size_t) d.d_abs * d.g_dnope, per_v = (size_t) d.d_abs * d.g_hd;
    if (n_er < (size_t) d.L * per_er || n_ea < per_kn || n_ea < per_v) {
        err = "solokv: the tier's E matrices are smaller than the manifest's geometry";
        return 1;
    }

    SKV_CK(cudaMalloc(&d.e_r, (size_t) d.L * per_er * sizeof(float)));
    SKV_CK(cudaMalloc(&d.e_a, (size_t) d.L * per_ea * sizeof(float)));
    SKV_CK(cudaMalloc(&d.st_r, (size_t) n_chunk * d.r_p * sizeof(float)));
    SKV_CK(cudaMalloc(&d.st_a, (size_t) n_chunk * d.d_abs * sizeof(float)));
    SKV_CK(cudaMalloc(&d.c_r, (size_t) n_tok * d.r_p));
    SKV_CK(cudaMalloc(&d.c_r_scale, (size_t) n_tok * sizeof(uint16_t)));
    SKV_CK(cudaMalloc(&d.c_a, (size_t) n_tok * (d.q8 ? d.d_abs : d.d_abs / 2)));
    SKV_CK(cudaMalloc(&d.c_a_scale, (size_t) n_tok * (d.d_abs / 64) * sizeof(uint16_t)));
    SKV_CK(cudaMalloc(&d.cos_t, (size_t) n_tok * d.g_drot * sizeof(float)));
    SKV_CK(cudaMalloc(&d.sin_t, (size_t) n_tok * d.g_drot * sizeof(float)));
    // per_v above is [G*hd][d_abs] for E_v and the same shape for D_v; per_kr is D_k_rope's [G*d_rot][r_p]
    const size_t per_kr = (size_t) bundle.m.d_rot * d.r_p;
    const size_t n_kr = (size_t) d.L * bundle.m.G * per_kr, n_kn = (size_t) d.L * per_kn, n_v = (size_t) d.L * per_v;
    SKV_CK(cudaMalloc(&d.k_sc, (size_t) d.L * bundle.m.G * sizeof(float)));
    SKV_CK(cudaMalloc(&d.d_kr, n_kr * sizeof(float)));
    SKV_CK(cudaMalloc(&d.d_kn, n_kn * sizeof(float)));
    SKV_CK(cudaMalloc(&d.d_v, n_v * sizeof(float)));
    SKV_CK(cudaMalloc(&d.q_r, (size_t) n_chunk * 64 * d.r_p * sizeof(float)));   // 64: the read path's head cap
    SKV_CK(cudaMalloc(&d.q_a, (size_t) n_chunk * 64 * d.d_abs * sizeof(float)));
    const float* ksc_h = nullptr;
    for (const SolokvTensor& t : bundle.tensors)
        if (t.name == "far_k_log_scale" && t.dtype == "F32") ksc_h = (const float*) (bundle.blob.data() + t.off);
    if (!ksc_h) {
        err = "solokv: the tier file has no far_k_log_scale";
        return 1;
    }
    SKV_CK(cudaMemcpy(d.k_sc, ksc_h, (size_t) d.L * bundle.m.G * sizeof(float), cudaMemcpyHostToDevice));

    k_bf16_to_f32<<<grid_rows(n_er), 256>>>(er, (float*) d.e_r, n_er);
    // E_k_nope and E_v are separate matrices with the same row count; the runtime wants them side by side
    // ([d_abs][G*d_nope] then [d_abs][G*hd]), so the copies fill the one row block in that order.
    for (int l = 0; l < d.L; ++l) {
        const uint16_t* kn = ekn + (size_t) l * per_kn;
        const uint16_t* vv = ev + (size_t) l * per_v;
        float* dst = (float*) d.e_a + (size_t) l * per_ea;
        k_bf16_to_f32<<<grid_rows(per_kn), 256>>>(kn, dst, per_kn);
        k_bf16_to_f32<<<grid_rows(per_v), 256>>>(vv, dst + per_kn, per_v);
    }
    // the read side: D_k_rope and D_k_nope with the layer's k_sc folded in, D_v as it is
    size_t n_dkr = 0, n_dkn = 0, n_dv = 0;
    const uint16_t* dkr = tensor_u16(bundle, "D_k_rope", n_dkr, err);
    if (!dkr) return 1;
    const uint16_t* dkn = tensor_u16(bundle, "D_k_nope", n_dkn, err);
    if (!dkn) return 1;
    const uint16_t* dv = tensor_u16(bundle, "D_v", n_dv, err);
    if (!dv) return 1;
    if (n_dkr < n_kr || n_dkn < n_kn || n_dv < n_v) {
        err = "solokv: the tier's D matrices are smaller than the manifest's geometry";
        return 1;
    }
    for (int l = 0; l < d.L; ++l) {
        const float* sc = (const float*) d.k_sc + (size_t) l * bundle.m.G;
        k_bf16_to_f32_sc<<<grid_rows((size_t) bundle.m.G * per_kr), 256>>>(
            dkr + (size_t) l * bundle.m.G * per_kr, sc, bundle.m.G, per_kr, (float*) d.d_kr + (size_t) l * bundle.m.G * per_kr, (size_t) bundle.m.G * per_kr);
        k_bf16_to_f32_sc<<<grid_rows(per_kn), 256>>>(dkn + (size_t) l * per_kn, sc, bundle.m.G, bundle.m.d_nope * d.d_abs,
                                                     (float*) d.d_kn + (size_t) l * per_kn, per_kn);
        k_bf16_to_f32<<<grid_rows((size_t) bundle.m.G * per_v), 256>>>(dv + (size_t) l * per_v,
                                                                       (float*) d.d_v + (size_t) l * per_v, (size_t) bundle.m.G * per_v);
    }
    SKV_CK(cudaMemsetAsync(d.st_r, 0, (size_t) n_chunk * d.r_p * sizeof(float)));
    SKV_CK(cudaMemsetAsync(d.st_a, 0, (size_t) n_chunk * d.d_abs * sizeof(float)));
    SKV_CK(cudaDeviceSynchronize());
    std::fprintf(stderr, "[solokv] write path: slot=%d (rope %d fp8 + abs %d int4_g64), %lld B/tok, %d layers\n",
                 d.m.d_slot, d.r_p, d.d_abs, (long long) d.m.bytes_per_token, d.L);
    return 0;
}

void solokv_dev_free(SolokvDev& d) {
    for (void** p : {(void**) &d.e_r, &d.e_a, &d.st_r, &d.st_a, &d.c_r, &d.c_r_scale, &d.c_a, &d.c_a_scale,
                     &d.cos_t, &d.sin_t, &d.d_kr, &d.d_kn, &d.d_v, &d.k_sc, &d.q_r, &d.q_a})
        if (*p) cudaFree(*p);
    d = SolokvDev{};
}

void solokv_staging_zero(SolokvDev& d, int n) {
    const int rows = n < d.n_chunk ? n : d.n_chunk;
    cudaMemsetAsync(d.st_r, 0, (size_t) rows * d.r_p * sizeof(float));
    cudaMemsetAsync(d.st_a, 0, (size_t) rows * d.d_abs * sizeof(float));
}

void solokv_accum(const SolokvDev& d, int li, const float* k_raw, const float* v_raw, const float* kw, float eps,
                  const int32_t* pos0, int n_rows, cudaStream_t st) {
    const int n_in = d.g_dnope + d.g_hd;
    k_skv_accum<<<dim3((unsigned) d.m.G, (unsigned) n_rows), 256, 0, st>>>(
        k_raw, v_raw, kw, eps, pos0, (const float*) d.e_r, (const float*) d.e_a, (float*) d.st_r, (float*) d.st_a, li,
        d.m.hd, d.m.d_rot, d.g_drot, d.r_p, d.d_abs, n_in);
}

void solokv_seal(const SolokvDev& d, const int32_t* pos0, int n_rows, float rope_base, const int32_t* cells,
                 const int32_t* deltas, const int32_t* rdelta, const int32_t* mtab, cudaStream_t st) {
    k_skv_seal_rope<<<n_rows, 256, 0, st>>>((const float*) d.st_r, pos0, cells, deltas, rdelta, mtab,
                                            (uint8_t*) d.c_r, (uint16_t*) d.c_r_scale, (float*) d.cos_t,
                                            d.q8, (float*) d.sin_t, rope_base, d.m.d_rot, d.g_drot, d.r_p);
    k_skv_seal_abs<<<n_rows, 256, 0, st>>>((const float*) d.st_a, pos0, cells, (uint8_t*) d.c_a,
                                           (uint16_t*) d.c_a_scale, d.d_abs, d.q8);
}

}  // namespace strata::core
