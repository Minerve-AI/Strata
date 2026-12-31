// include/strata/core/solokv.hpp - SoloKV: cross-layer SHARED KV cache (DELOS, DOI 10.5281/zenodo.25782297).
//
// SoloKV projects the post-qkv_proj/RoPE K/V activations into ONE shared low-rank cache reused by every
// layer (int4 ~17x, extreme ~36x).  The calibrated projections ship as a small safetensors (~64 Mo) plus
// solokv_manifest.json, published for Qwen4-35B-A3B at huggingface.co/solokv/Qwen4-35B-A3B-SoloKV-Caches.
// This header is the config + the host-side loader: with STRATA_SOLOKV unset/off the KV path is
// byte-identical to today, and a load failure falls back to today's per-layer KV.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace strata::core {

enum class SolokvMode { Off = 0, Int4 = 1, Extreme = 2 };

struct SolokvConfig {
    SolokvMode mode = SolokvMode::Off;
    std::string path;    // the projection file, or the folder holding it (empty = beside the model)
    std::string model;   // the model file, so the manifest is found beside it
};

struct SolokvManifest {   // the tier's geometry, read from solokv_manifest.json
    int n_total_layers = 0, n_full_attn_layers = 0, hidden_size = 0, H = 0, G = 0, hd = 0;
    int d_rot = 0, d_nope = 0, d_slot = 0, d_rot_slice = 0, d_abs_slice = 0;
    long long bytes_per_token = 0;
    double effective_compression = 0.0;
    std::vector<int> full_attn_idxs;
    std::string tier, file, quant_rope, quant_abs;
};

struct SolokvTensor {     // one tensor of the safetensors, its bytes are in the bundle's blob
    std::string name, dtype;
    std::vector<int64_t> shape;
    size_t off = 0, len = 0;
};

struct SolokvBundle {
    SolokvManifest m;
    std::vector<char> blob;
    std::vector<SolokvTensor> tensors;
};

/// STRATA_SOLOKV (off/0 -> Off, int4 -> Int4, extreme -> Extreme; unset/garbage -> Off) and STRATA_SOLOKV_PATH.
SolokvConfig solokv_from_env();

/// True when the mode is not Off.
bool solokv_enabled(SolokvMode m);

/// Read the manifest and the tier's safetensors.  0 and a filled `out` on success, 1 with a one-line `err`.
int solokv_load(const SolokvConfig& cfg, SolokvBundle& out, std::string& err);

/// Startup hook: when enabled, load the bundle and print the geometry once; a load failure says it and
/// keeps today's per-layer KV.  Silent no-op when off.  Always returns 0.
int solokv_attach(const SolokvConfig& cfg);

/// The bundle solokv_attach loaded, or nullptr when it is off or the load failed (the engine's write path uses it).
const SolokvBundle* solokv_bundle();

}  // namespace strata::core
