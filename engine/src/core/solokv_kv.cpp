// src/core/solokv_kv.cpp - SoloKV shared KV cache: the projection file's loader (host side, no CUDA).
//
// Reads solokv_manifest.json (the tier's geometry) and the tier's safetensors (the calibrated projections)
// into host memory.  Plain C++17: no CUDA here, no JSON library (a small scanner for the dozen keys needed).
// With STRATA_SOLOKV unset/off this is a silent no-op; a load failure is reported and today's per-layer KV
// path is kept.  The kernels that apply the projections to K/V are separate work.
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

// --- the handful of JSON reads the manifest needs (no dependency, the manifest is a plain flat object) ---

/// The value of "key" in `j` starting at `from`, as a string; "" when absent.
std::string json_str(const std::string& j, const std::string& key, size_t from = 0) {
    const size_t k = j.find("\"" + key + "\"", from);
    if (k == std::string::npos) return "";
    size_t p = j.find(':', k + key.size() + 2);
    if (p == std::string::npos) return "";
    p = j.find('"', p);
    if (p == std::string::npos) return "";
    const size_t e = j.find('"', p + 1);
    if (e == std::string::npos) return "";
    return j.substr(p + 1, e - p - 1);
}

/// The value of "key" as a number (long long); `dflt` when absent.
long long json_num(const std::string& j, const std::string& key, long long dflt, size_t from = 0) {
    const size_t k = j.find("\"" + key + "\"", from);
    if (k == std::string::npos) return dflt;
    size_t p = j.find(':', k + key.size() + 2);
    if (p == std::string::npos) return dflt;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) ++p;
    const char* b = j.c_str() + p;
    char* end = nullptr;
    const long long v = std::strtoll(b, &end, 10);
    return (end == b) ? dflt : v;
}

/// The value of "key" as a double; `dflt` when absent.  A quoted number ("17.36x") parses its leading digits.
double json_dbl(const std::string& j, const std::string& key, double dflt, size_t from = 0) {
    const size_t k = j.find("\"" + key + "\"", from);
    if (k == std::string::npos) return dflt;
    size_t p = j.find(':', k + key.size() + 2);
    if (p == std::string::npos) return dflt;
    ++p;
    while (p < j.size() && (j[p] == ' ' || j[p] == '\t' || j[p] == '\n' || j[p] == '\r')) ++p;
    if (p < j.size() && j[p] == '"') ++p;
    const char* b = j.c_str() + p;
    char* end = nullptr;
    const double v = std::strtod(b, &end);
    return (end == b) ? dflt : v;
}

/// The int array "key":[...]; empty when absent.
std::vector<int> json_ints(const std::string& j, const std::string& key) {
    std::vector<int> out;
    const size_t k = j.find("\"" + key + "\"");
    if (k == std::string::npos) return out;
    const size_t s = j.find('[', k);
    const size_t e = j.find(']', s);
    if (s == std::string::npos || e == std::string::npos) return out;
    size_t p = s + 1;
    while (p < e) {
        while (p < e && (j[p] < '0' || j[p] > '9') && j[p] != '-') ++p;
        if (p >= e) break;
        const char* b = j.c_str() + p;
        char* end = nullptr;
        const long v = std::strtol(b, &end, 10);
        if (end == b) break;
        out.push_back(static_cast<int>(v));
        p = static_cast<size_t>(end - j.c_str());
    }
    return out;
}

/// The `{...}` object that follows "key":, as a substring (brace-matched, strings respected); "" when absent.
std::string json_obj(const std::string& j, const std::string& key) {
    const size_t k = j.find("\"" + key + "\"");
    if (k == std::string::npos) return "";
    size_t p = j.find('{', k);
    if (p == std::string::npos) return "";
    int depth = 0;
    bool in = false;   // inside a string
    for (size_t i = p; i < j.size(); ++i) {
        const char c = j[i];
        if (in) { if (c == '"' && j[i - 1] != '\\') in = false; continue; }
        if (c == '"') { in = true; continue; }
        if (c == '{') ++depth;
        else if (c == '}') { if (--depth == 0) return j.substr(p, i - p + 1); }
    }
    return "";
}

std::string dir_of(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return (s == std::string::npos) ? std::string() : p.substr(0, s);
}

std::string join(const std::string& a, const std::string& b) {
    if (a.empty()) return b;
    const char last = a.back();
    return (last == '/' || last == '\\') ? a + b : a + "/" + b;
}

/// Read a whole file; false when it cannot be read.
bool read_file(const std::string& path, std::vector<char>& out) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (f == nullptr) return false;
    std::fseek(f, 0, SEEK_END);
    const long long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    if (n < 0) { std::fclose(f); return false; }
    out.resize(static_cast<size_t>(n));
    const size_t got = out.empty() ? 0 : std::fread(out.data(), 1, out.size(), f);
    std::fclose(f);
    if (got != out.size()) { out.clear(); return false; }
    return true;
}

const long long kMaxHeader = 64LL * 1024 * 1024;   // a safetensors header is a JSON file: over this it is not one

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

int solokv_load(const SolokvConfig& cfg, SolokvBundle& out, std::string& err) {
    if (!solokv_enabled(cfg.mode)) return 0;
    const char* tier_key = (cfg.mode == SolokvMode::Extreme) ? "extreme" : "int4";

    // the manifest: beside the given path when it is a file, in the given folder when it is one, else beside the model
    std::string base, given;
    if (!cfg.path.empty()) {
        const char last = cfg.path.back();
        const bool looks_dir = (last == '/' || last == '\\');
        if (looks_dir) { base = cfg.path; }
        else {
            const std::string d = dir_of(cfg.path);
            const bool has_ext = cfg.path.find(".safetensors") != std::string::npos;
            base = d;
            if (has_ext) given = cfg.path;
            else base = cfg.path;   // a folder given without its trailing slash
        }
    }
    if (base.empty() && !cfg.model.empty()) base = dir_of(cfg.model);
    if (base.empty()) { err = "no projection path and no model file to look beside"; return 1; }

    std::vector<char> raw;
    const std::string manifest_path = join(base, "solokv_manifest.json");
    if (!read_file(manifest_path, raw)) {
        err = "solokv_manifest.json not found in " + base;
        return 1;
    }
    const std::string mj(raw.data(), raw.size());

    SolokvManifest& m = out.m;
    m.n_total_layers     = static_cast<int>(json_num(mj, "n_total_layers", 0));
    m.n_full_attn_layers = static_cast<int>(json_num(mj, "n_full_attn_layers", 0));
    m.hidden_size        = static_cast<int>(json_num(mj, "hidden_size", 0));
    m.H                  = static_cast<int>(json_num(mj, "H", 0));
    m.G                  = static_cast<int>(json_num(mj, "G", 0));
    m.hd                 = static_cast<int>(json_num(mj, "hd", 0));
    m.d_rot              = static_cast<int>(json_num(mj, "d_rot", 0));
    m.d_nope             = static_cast<int>(json_num(mj, "d_nope", 0));
    m.full_attn_idxs     = json_ints(mj, "full_attn_idxs");

    const std::string tier = json_obj(mj, tier_key);
    if (tier.empty()) { err = std::string("the manifest has no \"") + tier_key + "\" tier"; return 1; }
    m.tier                 = json_str(tier, "tier");
    m.file                 = json_str(tier, "file");
    m.quant_rope           = json_str(tier, "quant_rope");
    m.quant_abs            = json_str(tier, "quant_abs");
    m.d_slot               = static_cast<int>(json_num(tier, "d_slot", 0));
    m.d_rot_slice          = static_cast<int>(json_num(tier, "d_rot_slice", 0));
    m.d_abs_slice          = static_cast<int>(json_num(tier, "d_abs_slice", 0));
    m.bytes_per_token      = json_num(tier, "bytes_per_token", 0);
    m.effective_compression = json_dbl(tier, "effective_compression", 0.0);
    if (m.d_slot <= 0) { err = std::string("the ") + tier_key + " tier has no d_slot"; return 1; }

    // the tier's safetensors: the given file when one was named, else the manifest's name in the same folder
    std::string st_path = given;
    if (st_path.empty()) {
        if (m.file.empty()) { err = "the manifest names no file for the tier"; return 1; }
        st_path = join(base, m.file);
    }
    std::vector<char> st;
    if (!read_file(st_path, st)) { err = "cannot read " + st_path; return 1; }
    if (st.size() < 8) { err = st_path + ": too small to be a safetensors"; return 1; }

    unsigned long long hl = 0;
    for (int b = 0; b < 8; ++b) hl |= static_cast<unsigned long long>(static_cast<unsigned char>(st[b])) << (8 * b);
    if (hl == 0 || hl > static_cast<unsigned long long>(kMaxHeader)) { err = st_path + ": bad header length"; return 1; }
    if (8 + hl > st.size()) { err = st_path + ": truncated header"; return 1; }
    std::string hj(st.data() + 8, static_cast<size_t>(hl));
    while (!hj.empty() && (hj.back() == ' ' || hj.back() == '\n' || hj.back() == '\r' || hj.back() == '\t')) hj.pop_back();
    if (hj.empty() || hj.front() != '{' || hj.back() != '}') { err = st_path + ": the header is not a JSON object"; return 1; }

    // every tensor: "name":{ ... "data_offsets":[a,b] ... }
    size_t p = 0;
    size_t hi = 0;
    p = 1;   // skip the object's opening brace
    while ((p = hj.find("\":", p)) != std::string::npos) {
        const size_t ns = (p == 0) ? std::string::npos : hj.rfind('"', p - 1);   // the name's opening quote
        if (ns == std::string::npos) break;
        size_t o = p + 2;   // the entry's '{' (a value that is not an object is not a tensor)
        while (o < hj.size() && (hj[o] == ' ' || hj[o] == '\t' || hj[o] == '\n' || hj[o] == '\r')) ++o;
        if (o >= hj.size() || hj[o] != '{') { p += 2; continue; }
        SolokvTensor t;
        t.name = hj.substr(ns + 1, p - ns - 1);
        const size_t e = hj.find('}', o + 1);
        if (e == std::string::npos) break;
        const std::string body = hj.substr(o + 1, e - o - 1);
        t.dtype = json_str(body, "dtype");
        const size_t ss = body.find("\"shape\"");
        if (ss != std::string::npos) {
            const size_t lb = body.find('[', ss), rb = body.find(']', lb);
            size_t q = lb + 1;
            while (q < rb) {
                while (q < rb && (body[q] < '0' || body[q] > '9')) ++q;
                if (q >= rb) break;
                const char* b = body.c_str() + q;
                char* end = nullptr;
                const long long v = std::strtoll(b, &end, 10);
                if (end == b) break;
                t.shape.push_back(v);
                q = static_cast<size_t>(end - body.c_str());
            }
        }
        const size_t od = body.find("\"data_offsets\"");
        if (od == std::string::npos) { p = e + 1; continue; }
        const size_t lb = body.find('[', od), rb = body.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) { p = e + 1; continue; }
        size_t q = lb + 1;
        long long vals[2] = {-1, -1};
        for (int n = 0; n < 2 && q < rb; ++n) {
            while (q < rb && (body[q] < '0' || body[q] > '9')) ++q;
            if (q >= rb) break;
            const char* b = body.c_str() + q;
            char* end = nullptr;
            vals[n] = std::strtoll(b, &end, 10);
            if (end == b) break;
            q = static_cast<size_t>(end - body.c_str());
        }
        if (vals[0] < 0 || vals[1] < vals[0]) { p = e + 1; continue; }
        t.off = static_cast<size_t>(vals[0]);
        t.len = static_cast<size_t>(vals[1] - vals[0]);
        if (8 + hl + t.off + t.len > st.size()) { err = st_path + ": a tensor runs past the file"; return 1; }
        if (t.name != "__metadata__") { if (t.len > hi) hi = t.off + t.len; out.tensors.push_back(t); }
        p = e + 1;
    }
    if (out.tensors.empty()) { err = st_path + ": no tensor in the header"; return 1; }
    out.blob.assign(st.begin() + 8 + static_cast<long>(hl), st.begin() + 8 + static_cast<long>(hl) + static_cast<long>(hi));
    if (out.blob.size() < hi) { err = st_path + ": the tensor data is short"; return 1; }
    return 0;
}

namespace {
SolokvBundle g_solokv_bundle;   // what solokv_attach loaded; empty when off or on a load failure
}  // namespace

const SolokvBundle* solokv_bundle() { return g_solokv_bundle.tensors.empty() ? nullptr : &g_solokv_bundle; }

int solokv_attach(const SolokvConfig& cfg) {
    if (!solokv_enabled(cfg.mode)) return 0;
    SolokvBundle b;
    std::string err;
    if (solokv_load(cfg, b, err) != 0) {
        std::fprintf(stderr, "[solokv] mode=%s: %s (falling back to per-layer KV)\n",
                     solokv_mode_name(cfg.mode), err.c_str());
        return 0;
    }
    g_solokv_bundle = std::move(b);
    const SolokvManifest& m = g_solokv_bundle.m;
    std::fprintf(stderr,
                 "[solokv] mode=%s tier=%s file=%s slot=%d B/tok=%lld layers=%d %.2fx tensors=%zu\n",
                 solokv_mode_name(cfg.mode), m.tier.c_str(), m.file.c_str(), m.d_slot, m.bytes_per_token,
                 m.n_full_attn_layers, m.effective_compression, g_solokv_bundle.tensors.size());
    for (int ctx : {131072, 262144, 1048576}) {
        const double gib = static_cast<double>(m.bytes_per_token) * ctx / (1024.0 * 1024.0 * 1024.0);
        std::fprintf(stderr, "[solokv]   %dk tokens: %.3f GiB of shared KV\n", ctx / 1024, gib);
    }
    return 0;
}

}  // namespace strata::core
