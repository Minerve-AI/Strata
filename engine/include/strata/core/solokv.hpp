// include/strata/core/solokv.hpp - SoloKV: cross-layer SHARED INT4 KV cache (skeleton).
//
// SoloKV projects post-qkv_proj/RoPE K/V activations into a single shared low-rank INT4 cache reused
// across all layers (~20x compression; 40x in the extreme mode).  This header declares the config and
// env gate only: the projection kernels are TODO (later work).  With STRATA_SOLOKV unset/off the KV
// path is byte-identical to today.
#pragma once

#include <string>

namespace strata::core {

enum class SolokvMode { Off = 0, Int4 = 1, Extreme = 2 };

struct SolokvConfig {
    SolokvMode mode = SolokvMode::Off;
    std::string path;   // STRATA_SOLOKV_PATH (cache location; empty = default)
};

/// Reads STRATA_SOLOKV (off/0 -> Off, int4 -> Int4, extreme -> Extreme; unset/garbage -> Off) and
/// STRATA_SOLOKV_PATH.
SolokvConfig solokv_from_env();

/// True when the mode is not Off.
bool solokv_enabled(SolokvMode m);

/// Skeleton startup hook: logs once when enabled, silent no-op when off.  Always returns 0.
int solokv_attach(const SolokvConfig& cfg);

}  // namespace strata::core