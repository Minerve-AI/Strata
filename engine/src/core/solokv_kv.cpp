// src/core/solokv_kv.cpp - SoloKV shared INT4 KV cache (SKELETON).
//
// SKELETON ONLY: config parsing + env gate + a one-line startup log.  The real work - the CUDA
// projection kernels (post qkv_proj/RoPE K/V activations -> shared low-rank INT4 cache, int4 20x /
// extreme 40x) and the decode-side deproject - is TODO.  No KV allocation here changes behavior:
// with STRATA_SOLOKV unset/off this is a silent no-op and KV is byte-identical to today.
#include "strata/core/solokv.hpp"

#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::core {
namespace {

const char* solokv_mode_name(SolokvMode m) {
    switch (m) {
        case SolokvMode::Int4: return "int4";
        case SolokvMode::Extreme: return "extreme";
        default: return "off";
    }
}

}  // namespace

SolokvConfig solokv_from_env() {
    SolokvConfig cfg;
    const char* e = std::getenv("STRATA_SOLOKV");
    if (e != nullptr && e[0] != '\0') {
        if (std::strcmp(e, "int4") == 0) {
            cfg.mode = SolokvMode::Int4;
        } else if (std::strcmp(e, "extreme") == 0) {
            cfg.mode = SolokvMode::Extreme;
        }
        // "off"/anything else stay Off (default)
    }
    const char* p = std::getenv("STRATA_SOLOKV_PATH");
    if (p != nullptr && p[0] != '\0') cfg.path = p;
    return cfg;
}

bool solokv_enabled(SolokvMode m) { return m != SolokvMode::Off; }

int solokv_attach(const SolokvConfig& cfg) {
    if (!solokv_enabled(cfg.mode)) return 0;
    // one line, once: activation is visible in logs, nothing else changes
    std::fprintf(stderr, "[solokv] mode=%s path=%s (skeleton: KV path unchanged, kernels pending)\n",
                 solokv_mode_name(cfg.mode), cfg.path.empty() ? "(default)" : cfg.path.c_str());
    return 0;
}

}  // namespace strata::core