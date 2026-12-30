# SoloKV — cross-layer shared INT4 KV cache

Branch: `feature/solokv-shared-kv`. Status: **skeleton** (config plumbing done, CUDA kernels pending).

## Overview

SoloKV compresses the KV cache by projecting the K/V activations of **all** layers into a **single shared
low-rank cache** that is reused across layers, instead of a per-layer cache:

- `int4` — 20× KV-cache compression (INT4 shared cache)
- `extreme` — 40× KV-cache compression

This is **orthogonal to and cumulative with** the existing inter-session pool (`STRATA_SHARED_KV_POOL`,
`engine/src/core/shared_kv_pool.cpp`), which shares KV *between sessions/chats*. SoloKV shares KV *across
layers within a session* and shrinks it; both mechanisms compose.

Target: RTX 3090 24 GB, Qwen4-35B-A3B GGUF Q4_K_S. Goal: 128k–256k context with several parallel agents,
where the per-layer KV cache would otherwise dominate VRAM.

## Config → env → engine

| Layer | Where | What |
| --- | --- | --- |
| Config keys | `terminal/serve/runconfig.py` | `solokv` (enum: `off` / `int4` / `extreme`, default `off`), `solokv_path` (string; default: `solokv_int4.safetensors` beside the model file) |
| UI → env | `terminal/serve/qwen4_kind.py`, `with_solokv_env()` | `solokv` → `STRATA_SOLOKV` (`off` → `0`, else the mode name); `solokv_path` → `STRATA_SOLOKV_PATH`. A value already set in the environment wins. Announces the mode on Qwen4 starts. |
| Engine | `engine/src/core/solokv_kv.cpp` | `solokv_from_env()` parses `STRATA_SOLOKV` / `STRATA_SOLOKV_PATH`; `solokv_attach()` logs once when enabled. Called from `engine/src/qwen35/q36_engine.cu` at startup. |

With `STRATA_SOLOKV` unset or `0` the engine is a silent no-op and KV is byte-identical to today.

## GGUF compatibility

The projections act on **activations** (the post-`qkv_proj`/RoPE K/V), not on weights — so GGUF quantization
of the weights (e.g. Q4_K_S) is unaffected and SoloKV works with any weight quant.

## Calibration prerequisite

The shared-cache projections need a calibration file, fitted from the model's BF16 safetensors:

```
solokv fit   # BF16 safetensors -> solokv_int4.safetensors (~65 MB)
```

Place `solokv_int4.safetensors` beside the model, or point `solokv_path` / `STRATA_SOLOKV_PATH` at it.

## Engine integration points (where the kernels will land)

All in `engine/src/qwen35/q36_engine.cu`:

- **KV write**: `k_attn_prep` (and its `_h` fp16 / `_q8` int8 / `_q4` fp4 variants, lines ~319–530, launched
  ~2777) — after qkv projection and RoPE, per token. SoloKV replaces the per-layer store with a projection
  write into the shared INT4 cache.
- **Decode read**: `k_attn_part` (and `k_attn_part16` / `part8` / `part4`, lines ~533–710) — attention over the
  cache; SoloKV adds the deproject step before the dot products.
- **Compaction read**: `k_kv_f16` (line ~813, with int8/fp4 sources) — compact `[kvh][P][HD]` KV for the
  program/prefill path; must read from the shared cache in the same layout the write used.

## Current status

`engine/src/core/solokv_kv.cpp` is a skeleton: env parsing, an enable gate and a one-line startup log.
The CUDA projection kernels (write-side project → shared INT4 cache, decode-side deproject) are TODO.
No KV allocation changes behavior today.

## Expected gains (RTX 3090 24 GB)

With Qwen4-35B-A3B at GGUF Q4_K_S, KV cache is the scaling constraint for long context. 20× (`int4`) /
40× (`extreme`) KV compression makes 128k–256k context plus several parallel agents feasible inside 24 GB,
where per-layer KV would otherwise force much shorter contexts or fewer concurrent sessions.

## Windows build

`.github/workflows/solokv-windows-build.yml` — **SoloKV Windows Build** (`workflow_dispatch` with a CUDA
variant input, plus push-to-branch for `engine/**`, `terminal/**`, `tools/packaging/**` and the workflow
itself). Builds the CUDA engine (`tools/packaging/build_cuda_windows.py`, variant `cuda12` covers sm_86 /
RTX 3090) and the self-contained Windows terminal archive (`tools/packaging/package_terminal.py --target
windows-x86_64`), and uploads both as artifacts.
