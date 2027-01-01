// include/strata/core/solokv_write.hpp - SoloKV write path: staging, projections, sealed slot.
//
// One shared slot per token, written by every full-attention layer and read by all of them.  A layer adds its
// projected K / V to the token's fp32 staging row (solokv_accum, which applies the layer's k_norm on the way in:
// the projected K is the normed, UNROTATED one, RoPE being re-applied at read time); after the chunk's last
// full-attention layer the row is quantised once into the slot (solokv_seal): the rope slice as fp8_e4m3 with one
// per-token scale, the absorbed slice as int4_g64 with one scale per 64 values (solokv_quant.hpp).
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

inline constexpr int kSkvChunk = 256;   // the read path's split-K chunk, kChunkCells' counterpart

struct SolokvDev {           // device buffers; empty when SoloKV is off
    SolokvManifest m;
    int L = 0, r_p = 0, d_abs = 0, g_hd = 0, g_drot = 0, g_dnope = 0, n_tok = 0, n_chunk = 0;
    int near_win = 0;            // STRATA_SOLOKV_WINDOW: the tokens the layer's own KV answers, the rest is the slot
    int q8 = 0;                  // 1: the slot's two slices in symmetric INT8 (one f16 scale per token / per group of 64)
    // projections, f32, one row-major matrix per full-attention layer
    void* e_r = nullptr;     // [L][r_p][g_drot]
    void* e_a = nullptr;     // [L][d_abs][g_dnope + g_hd]
    // staging, f32, the chunk's rows
    void* st_r = nullptr;    // [n_chunk][r_p]
    void* st_a = nullptr;    // [n_chunk][d_abs]
    // the sealed slot
    void* c_r = nullptr;     // [n_tok][r_p]              fp8_e4m3, or int8 when q8
    void* c_r_scale = nullptr;   // [n_tok]               f16
    void* c_a = nullptr;     // [n_tok][d_abs / 2]        int4_g64, or [n_tok][d_abs] int8 when q8
    void* c_a_scale = nullptr;   // [n_tok][d_abs / 64]   f16
    void* cos_t = nullptr;   // [n_tok][g_drot]  f32
    void* sin_t = nullptr;   // [n_tok][g_drot]  f32
    // read side: the D projections, f32, k_sc (exp of the manifest's far_k_log_scale) folded into the K ones
    void* d_kr = nullptr;    // [L][G][d_rot][r_p]
    void* d_kn = nullptr;    // [L][G][d_nope][d_abs]
    void* d_v = nullptr;     // [L][G][hd][d_abs]
    void* k_sc = nullptr;    // [L][G]  f32
    void* q_r = nullptr;     // [n_chunk][H][r_p]     the read path's absorbed query, rope slice
    void* q_a = nullptr;     // [n_chunk][H][d_abs]   the read path's absorbed query, absorbed slice
};

/// Upload the tier's E projections and reserve the staging and the slot.  0 on success, 1 with a one-line `err`.
int solokv_dev_init(const SolokvBundle& bundle, int n_tok, int n_chunk, SolokvDev& d, std::string& err);

/// Free every buffer of `d`.
void solokv_dev_free(SolokvDev& d);

/// Zero the chunk's staging rows [0, n).  Call it before the chunk's first full-attention layer.
void solokv_staging_zero(SolokvDev& d, int n);

/// Add layer `li`'s (the manifest's layer index) contribution to the chunk's staging rows.  `k_raw` [n_rows][G][hd]
/// and `v_raw` [n_rows][G][hd] are the post-qkv_proj rows, `kw` the layer's k_norm weights: the kernel applies the
/// same per-head RMS norm k_attn_prep applies, then the tier's projections.  Row t holds the token *pos0 + t, and
/// that token's slot is where the sealed row lands.  One block per (KV head, row), block 256.
void solokv_accum(const SolokvDev& d, int li, const float* k_raw, const float* v_raw, const float* kw, float eps,
                  const int32_t* pos0, int n_rows, cudaStream_t st);

/// Quantise the chunk's staged rows into their slots: call it after the chunk's LAST full-attention layer.
/// Row t seals the token *pos0 + t, and writes that token's cos / sin (the rotate-half convention).
void solokv_seal(const SolokvDev& d, const int32_t* pos0, int n_rows, float rope_base, const int32_t* cells,
                 const int32_t* deltas, const int32_t* rdelta, const int32_t* mtab, cudaStream_t st);

/// The read path's absorbed query (solokv_read.cu): RoPE applied to q's rope slice, then q . D_k^T with k_sc and
/// the attention scale folded in, so a slot row t scores as dot(q_r, C_rope[t]) + dot(q_a, C_abs[t]) and the
/// context vectors never have to be reconstructed.  One block per (head, row), block 256.
void solokv_qtilde(const SolokvDev& d, int li, int H, const float* q, const int32_t* pos0, int n_rows, float scale,
                   cudaStream_t st);

/// The read path's attention over the slot (solokv_read.cu): scores a chunk's positions with
/// dot(q_r, C_rope[t]) + dot(q_a, C_abs[t]), runs the online softmax, keeps c_bar = sum_t p_t C_abs[t] and applies
/// D_v to it once.  The row's own token is the self term, scored against the layer's own K (`kc` / `vc`, the fp32
/// store) with its own V added to the accumulator.  pacc / pm / pl are written as k_attn_part writes them, so
/// k_attn_merge combines the chunks unchanged.  One block per (chunk, head, row), block 256.
void solokv_part(const SolokvDev& d, int li, int H, int HKV, int t0, int n_rows, const void* kc, const void* vc,
                 const float* ksc, const float* vsc, int kv8, float scale, const float* q, const int32_t* pos0,
                 int ctx, int n_chunk, float* pacc, float* pm, float* pl, cudaStream_t st);

}  // namespace strata::core
