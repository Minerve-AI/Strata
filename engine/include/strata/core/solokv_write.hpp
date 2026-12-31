// include/strata/core/solokv_write.hpp - SoloKV write path: staging, projections, sealed slot.
//
// One shared slot per token, written by every full-attention layer and read by all of them.  A layer adds its
// projected K / V to the token's fp32 staging row (solokv_accum); after the last full-attention layer of a
// chunk the row is quantised once into the slot (solokv_seal): the rope slice as fp8_e4m3 with one per-token
// scale, the absorbed slice as int4_g64 with one scale per 64 values (solokv_quant.hpp).
//
// Staging is sized by the CHUNK (it lives only for the tokens of a chunk), the slot by the context: the slot is
// what the compression buys, and the staging never outlives the chunk that fills it.
#pragma once

#include <cuda_runtime.h>

#include <cstdint>
#include <string>
#include <vector>

#include "strata/core/solokv.hpp"

namespace strata::core {

struct SolokvDev {           // device buffers; empty when SoloKV is off
    SolokvManifest m;
    int L = 0, r_p = 0, d_abs = 0, g_hd = 0, g_drot = 0, g_dnope = 0, n_tok = 0, n_chunk = 0;
    // projections, f32, one row-major matrix per full-attention layer
    void* e_r = nullptr;     // [L][r_p][g_drot]
    void* e_a = nullptr;     // [L][d_abs][g_dnope + g_hd]
    // staging, f32, the chunk's rows
    void* st_r = nullptr;    // [n_chunk][r_p]
    void* st_a = nullptr;    // [n_chunk][d_abs]
    // the sealed slot
    void* c_r = nullptr;     // [n_tok][r_p]              fp8_e4m3
    void* c_r_scale = nullptr;   // [n_tok]               f16
    void* c_a = nullptr;     // [n_tok][d_abs / 2]        int4_g64
    void* c_a_scale = nullptr;   // [n_tok][d_abs / 64]   f16
    void* cos_t = nullptr;   // [n_tok][g_drot]  f32
    void* sin_t = nullptr;   // [n_tok][g_drot]  f32
};

/// Upload the tier's E projections and reserve the staging and the slot.  0 on success, 1 with a one-line `err`.
/// `li` is the model layer index of each manifest full-attention layer (li[k] = full_attn_idxs[k]).
int solokv_dev_init(const SolokvBundle& bundle, const std::vector<int>& li, int n_tok, int n_chunk, SolokvDev& d,
                    std::string& err);

/// Free every buffer of `d`.
void solokv_dev_free(SolokvDev& d);

/// Zero the chunk's staging rows [row0, row0 + n) (call it before the chunk's first full-attention layer).
void solokv_staging_zero(SolokvDev& d, int row0, int n);

/// Add layer `li`'s contribution to the chunk's staging rows: one block per (KV head, row), block 256.
/// `k_pre` is the post-k-norm PRE-RoPE K [n_rows][G][hd] and `v_raw` [n_rows][G][hd] (RoPE is re-applied at
/// read time, so the projected K is the unrotated one); `rows` is each row's staging row, `pos` its position.
void solokv_accum(const SolokvDev& d, int li, const float* k_pre, const float* v_raw, const int32_t* rows,
                  const int32_t* pos, int n_rows, float rope_base, cudaStream_t st);

/// Quantise the chunk's staged rows into the slot: call it after the chunk's LAST full-attention layer.
void solokv_seal(const SolokvDev& d, const int32_t* rows, const int32_t* pos, int n_rows, float rope_base,
                 cudaStream_t st);

}  // namespace strata::core
