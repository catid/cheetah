/*
    Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.

    Redistribution and use in source and binary forms, with or without
    modification, are permitted provided that the following conditions are met:

    * Redistributions of source code must retain the above copyright notice,
      this list of conditions and the following disclaimer.
    * Redistributions in binary form must reproduce the above copyright notice,
      this list of conditions and the following disclaimer in the documentation
      and/or other materials provided with the distribution.
    * Neither the name of Cheetah-RS nor the names of its contributors may be
      used to endorse or promote products derived from this software without
      specific prior written permission.

    THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
    AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
    IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
    ARE DISCLAIMED.  IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
    LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
    CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
    SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
    INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
    CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
    ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
    POSSIBILITY OF SUCH DAMAGE.
*/

// Cheetah-RS Reference & Research CLI (`cheetah`)
// Compiled strictly at baseline x86-64 / ARM64 ISA (zero SIGILL on any CPU).

#include "cheetah.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <vector>

#if defined(_WIN32)
# ifndef NOMINMAX
#  define NOMINMAX
# endif
# include <process.h>
# include <windows.h>
#else
# include <fcntl.h>
# include <sys/stat.h>
# include <sys/types.h>
# include <time.h>
# include <unistd.h>
#endif

namespace {

namespace fs = std::filesystem;

constexpr uint32_t kCliFileMaxShards = 65536u;
constexpr size_t kCliManifestMaxBytes = size_t{1u} << 20u;         // 1 MiB
constexpr uint64_t kCliDefaultMaxMemBytes = uint64_t{4u} << 30u;  // 4 GiB
constexpr const char* kManifestName = "cheetah_stripe.json";
constexpr const char* kManifestFormat = "cheetah-stripe-v1";

#if !defined(_WIN32)
mode_t g_saved_umask = 0022;
#endif

// ============================================================================
// Portable High-Resolution Monotonic Timer
// ============================================================================

inline uint64_t monotonic_ns() noexcept {
#if defined(__linux__) && defined(CLOCK_MONOTONIC_RAW)
    struct timespec ts {};
    if (::clock_gettime(CLOCK_MONOTONIC_RAW, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
               static_cast<uint64_t>(ts.tv_nsec);
    }
#elif !defined(_WIN32)
    struct timespec ts {};
    if (::clock_gettime(CLOCK_MONOTONIC, &ts) == 0) {
        return static_cast<uint64_t>(ts.tv_sec) * UINT64_C(1000000000) +
               static_cast<uint64_t>(ts.tv_nsec);
    }
#endif
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

// ============================================================================
// Overflow-Safe Arithmetic, Pure Digit Parsing (0 GLIBC_2.38), FNV-1a64, PRNG
// ============================================================================

inline bool checked_mul_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) {
        return false;
    }
    out = a * b;
    return true;
}

inline bool checked_add_u64(uint64_t a, uint64_t b, uint64_t& out) noexcept {
    if (a > std::numeric_limits<uint64_t>::max() - b) {
        return false;
    }
    out = a + b;
    return true;
}

inline bool u64_to_size(uint64_t v, size_t& out) noexcept {
    if (v > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out = static_cast<size_t>(v);
    return true;
}

bool parse_u64_strict(const char* s, uint64_t& out) noexcept {
    if (!s || s[0] < '0' || s[0] > '9') return false;
    uint64_t acc = 0u;
    for (const char* p = s; *p != '\0'; ++p) {
        if (*p < '0' || *p > '9') return false;
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (std::numeric_limits<uint64_t>::max() - d) / UINT64_C(10)) {
            return false;
        }
        acc = acc * UINT64_C(10) + d;
    }
    out = acc;
    return true;
}

bool parse_u32_strict(const char* s, uint32_t& out) noexcept {
    uint64_t v = 0u;
    if (!parse_u64_strict(s, v) || v > std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_byte_size_strict(const char* s, uint64_t& out) noexcept {
    if (!s || s[0] < '0' || s[0] > '9') return false;
    uint64_t base = 0u;
    const char* p = s;
    while (*p >= '0' && *p <= '9') {
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (base > (std::numeric_limits<uint64_t>::max() - d) / UINT64_C(10)) {
            return false;
        }
        base = base * UINT64_C(10) + d;
        ++p;
    }
    std::string suf;
    for (; *p != '\0'; ++p) {
        suf.push_back(static_cast<char>(std::tolower(static_cast<unsigned char>(*p))));
    }
    uint64_t mult = 1u;
    if (suf.empty() || suf == "b") {
        mult = 1u;
    } else if (suf == "k" || suf == "kb" || suf == "kib") {
        mult = UINT64_C(1024);
    } else if (suf == "m" || suf == "mb" || suf == "mib") {
        mult = UINT64_C(1024) * UINT64_C(1024);
    } else if (suf == "g" || suf == "gb" || suf == "gib") {
        mult = UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
    } else {
        return false;
    }
    return checked_mul_u64(base, mult, out);
}

constexpr uint64_t kFnv1aOffset = UINT64_C(14695981039346656037);
constexpr uint64_t kFnv1aPrime = UINT64_C(1099511628211);

inline uint64_t fnv1a64_update(uint64_t h, const uint8_t* data, size_t n) noexcept {
    for (size_t i = 0u; i < n; ++i) {
        h ^= static_cast<uint64_t>(data[i]);
        h *= kFnv1aPrime;
    }
    return h;
}

inline std::string hex_u64(uint64_t v) {
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%016" PRIx64, v);
    return std::string(buf);
}

bool parse_hex_u64_16(std::string_view sv, uint64_t& out) noexcept {
    if (sv.size() != 16u) return false;
    uint64_t v = 0u;
    for (char c : sv) {
        uint64_t nib = 0u;
        if (c >= '0' && c <= '9') nib = static_cast<uint64_t>(c - '0');
        else if (c >= 'a' && c <= 'f') nib = static_cast<uint64_t>(10 + (c - 'a'));
        else if (c >= 'A' && c <= 'F') nib = static_cast<uint64_t>(10 + (c - 'A'));
        else return false;
        v = (v << 4u) | nib;
    }
    out = v;
    return true;
}

void fill_deterministic(uint8_t* dst, size_t n, uint64_t seed) noexcept {
    uint64_t x = seed ^ UINT64_C(0x9e3779b97f4a7c15);
    size_t i = 0u;
    while (i + 8u <= n) {
        x += UINT64_C(0x9e3779b97f4a7c15);
        uint64_t z = x;
        z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
        z ^= (z >> 31u);
        std::memcpy(dst + i, &z, 8u);
        i += 8u;
    }
    if (i < n) {
        x += UINT64_C(0x9e3779b97f4a7c15);
        uint64_t z = x;
        z = (z ^ (z >> 30u)) * UINT64_C(0xbf58476d1ce4e5b9);
        z = (z ^ (z >> 27u)) * UINT64_C(0x94d049bb133111eb);
        z ^= (z >> 31u);
        std::memcpy(dst + i, &z, n - i);
    }
}

// Validate one UTF-8 codepoint starting at sv[pos]; returns sequence length (1..4) or 0 if ill-formed.
size_t utf8_valid_seq_len(std::string_view sv, size_t pos) noexcept {
    const size_t rem = sv.size() - pos;
    if (rem == 0u) return 0u;
    const uint8_t b0 = static_cast<uint8_t>(sv[pos]);
    if (b0 < 0x80u) return 1u;
    if (b0 >= 0xC2u && b0 <= 0xDFu) {
        if (rem < 2u) return 0u;
        const uint8_t b1 = static_cast<uint8_t>(sv[pos + 1u]);
        return ((b1 & 0xC0u) == 0x80u) ? 2u : 0u;
    }
    if (b0 >= 0xE0u && b0 <= 0xEFu) {
        if (rem < 3u) return 0u;
        const uint8_t b1 = static_cast<uint8_t>(sv[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(sv[pos + 2u]);
        if ((b2 & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xE0u) return (b1 >= 0xA0u && b1 <= 0xBFu) ? 3u : 0u;
        if (b0 == 0xEDu) return (b1 >= 0x80u && b1 <= 0x9Fu) ? 3u : 0u;  // reject surrogates
        return ((b1 & 0xC0u) == 0x80u) ? 3u : 0u;
    }
    if (b0 >= 0xF0u && b0 <= 0xF4u) {
        if (rem < 4u) return 0u;
        const uint8_t b1 = static_cast<uint8_t>(sv[pos + 1u]);
        const uint8_t b2 = static_cast<uint8_t>(sv[pos + 2u]);
        const uint8_t b3 = static_cast<uint8_t>(sv[pos + 3u]);
        if ((b2 & 0xC0u) != 0x80u || (b3 & 0xC0u) != 0x80u) return 0u;
        if (b0 == 0xF0u) return (b1 >= 0x90u && b1 <= 0xBFu) ? 4u : 0u;
        if (b0 == 0xF4u) return (b1 >= 0x80u && b1 <= 0x8Fu) ? 4u : 0u;  // <= U+10FFFF
        return ((b1 & 0xC0u) == 0x80u) ? 4u : 0u;
    }
    return 0u;
}

void append_utf8_codepoint(std::string& out, uint32_t cp) {
    if (cp <= 0x7Fu) {
        out.push_back(static_cast<char>(cp));
    } else if (cp <= 0x7FFu) {
        out.push_back(static_cast<char>(0xC0u | (cp >> 6u)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else if (cp <= 0xFFFFu) {
        out.push_back(static_cast<char>(0xE0u | (cp >> 12u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    } else {
        out.push_back(static_cast<char>(0xF0u | (cp >> 18u)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 12u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | ((cp >> 6u) & 0x3Fu)));
        out.push_back(static_cast<char>(0x80u | (cp & 0x3Fu)));
    }
}

// RFC 8259 compliant UTF-8 JSON string escaper: escapes controls/0x7F, passes valid UTF-8,
// and maps ill-formed raw bytes >= 0x80 to \ufffd.
std::string json_escape(std::string_view sv) {
    std::string out;
    out.reserve(sv.size() + 8u);
    size_t i = 0u;
    while (i < sv.size()) {
        const uint8_t c = static_cast<uint8_t>(sv[i]);
        if (c < 0x80u) {
            ++i;
            switch (c) {
                case '"': out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20u || c == 0x7Fu) {
                        char buf[8];
                        std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(c));
                        out += buf;
                    } else {
                        out.push_back(static_cast<char>(c));
                    }
                    break;
            }
        } else {
            const size_t seq = utf8_valid_seq_len(sv, i);
            if (seq >= 2u) {
                out.append(sv.data() + i, seq);
                i += seq;
            } else {
                out += "\\ufffd";
                ++i;
            }
        }
    }
    return out;
}

std::string to_lower_ascii(std::string_view sv) {
    std::string s(sv);
    for (char& c : s) {
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    }
    return s;
}

constexpr CheetahEngine kCliEngineTowerAlias = static_cast<CheetahEngine>(0x7Fu);

inline CheetahEngine normalize_cli_engine(CheetahEngine eng, uint32_t k, uint32_t r) noexcept {
    if (eng == kCliEngineTowerAlias) {
        const uint64_t n = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
        return (n > UINT64_C(65536)) ? CHEETAH_ENGINE_PHILCH32 : CHEETAH_ENGINE_PHILCH16;
    }
    return eng;
}

bool parse_engine_name(std::string_view raw, CheetahEngine& out) {
    if (raw.empty() || raw.find('\0') != std::string_view::npos) return false;
    const std::string s = to_lower_ascii(raw);
    if (s == "auto") { out = CHEETAH_ENGINE_AUTO; return true; }
    if (s == "direct") { out = CHEETAH_ENGINE_DIRECT; return true; }
    if (s == "gf256_lch" || s == "gf256-lch" || s == "lch8") { out = CHEETAH_ENGINE_GF256_LCH; return true; }
    if (s == "philch16" || s == "tower_lch_gf65536") { out = CHEETAH_ENGINE_PHILCH16; return true; }
    if (s == "philch32") { out = CHEETAH_ENGINE_PHILCH32; return true; }
    if (s == "tower_lch" || s == "tower-lch" || s == "philch") { out = kCliEngineTowerAlias; return true; }
    return false;
}

bool parse_engine_name(const char* raw, CheetahEngine& out) {
    if (!raw) return false;
    return parse_engine_name(std::string_view(raw), out);
}

const char* canonical_engine_cli_name(CheetahEngine e) noexcept {
    switch (e) {
        case CHEETAH_ENGINE_AUTO: return "auto";
        case CHEETAH_ENGINE_DIRECT: return "direct";
        case CHEETAH_ENGINE_GF256_LCH: return "gf256_lch";
        case CHEETAH_ENGINE_PHILCH16: return "philch16";
        case CHEETAH_ENGINE_PHILCH32: return "philch32";
        default:
            return (e == kCliEngineTowerAlias) ? "tower_lch" : "unknown";
    }
}

bool parse_isa_name(const char* raw, CheetahCpuIsa& out) {
    if (!raw) return false;
    const std::string s = to_lower_ascii(raw);
    if (s == "auto") { out = CHEETAH_ISA_AUTO; return true; }
    if (s == "scalar") { out = CHEETAH_ISA_SCALAR; return true; }
    if (s == "ssse3") { out = CHEETAH_ISA_SSSE3; return true; }
    if (s == "avx2") { out = CHEETAH_ISA_AVX2; return true; }
    if (s == "avx2_gfni" || s == "avx2-gfni" || s == "gfni") { out = CHEETAH_ISA_AVX2_GFNI; return true; }
    if (s == "avx512_gfni" || s == "avx512-gfni") { out = CHEETAH_ISA_AVX512_GFNI; return true; }
    if (s == "avx512" || s == "avx512_nogfni" || s == "avx512-nogfni") { out = CHEETAH_ISA_AVX512; return true; }
    if (s == "sve2") { out = CHEETAH_ISA_SVE2; return true; }
    if (s == "neon_sha3" || s == "neon-sha3") { out = CHEETAH_ISA_NEON_SHA3; return true; }
    if (s == "neon") { out = CHEETAH_ISA_NEON; return true; }
    return false;
}

std::vector<CheetahCpuIsa> probe_supported_isas() {
    static constexpr CheetahCpuIsa kCandidates[] = {
        CHEETAH_ISA_AVX512_GFNI,
        CHEETAH_ISA_AVX2_GFNI,
        CHEETAH_ISA_AVX512,
        CHEETAH_ISA_AVX2,
        CHEETAH_ISA_SSSE3,
        CHEETAH_ISA_SVE2,
        CHEETAH_ISA_NEON_SHA3,
        CHEETAH_ISA_NEON,
        CHEETAH_ISA_SCALAR,
    };
    std::vector<CheetahCpuIsa> out;
    for (CheetahCpuIsa isa : kCandidates) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = isa;
        opts.num_threads = 1u;
        CheetahPlan* plan = nullptr;
        if (cheetah_plan_create(2u, 1u, &opts, &plan) == CHEETAH_SUCCESS && plan) {
            out.push_back(isa);
            cheetah_plan_destroy(plan);
        }
    }
    return out;
}

bool is_valid_shard_bytes(uint64_t sb, size_t gran = 1u) noexcept {
    constexpr uint64_t kMaxBuf =
        static_cast<uint64_t>(std::numeric_limits<size_t>::max() / size_t{4u});
    const uint64_t g = (gran > 0u) ? static_cast<uint64_t>(gran) : UINT64_C(1);
    return sb > 0u && sb <= kMaxBuf && (sb % g) == 0u;
}

inline CheetahResult cli_plan_create(uint32_t k,
                                     uint32_t r,
                                     size_t sb_sz,
                                     CheetahOptions opts,
                                     CheetahPlan** out_plan) noexcept {
    opts.engine = normalize_cli_engine(opts.engine, k, r);
    opts.hint_shard_bytes =
        (sb_sz <= static_cast<size_t>(std::numeric_limits<uint32_t>::max()))
            ? static_cast<uint32_t>(sb_sz)
            : 0u;
    const CheetahResult cr = cheetah_plan_create(k, r, &opts, out_plan);
    if (cr != CHEETAH_SUCCESS || !*out_plan) return cr;
    if (!is_valid_shard_bytes(sb_sz, cheetah_plan_granularity(*out_plan))) {
        cheetah_plan_destroy(*out_plan);
        *out_plan = nullptr;
        return CHEETAH_INVALID_SIZE;
    }
    return CHEETAH_SUCCESS;
}

inline size_t cli_scratch_or_zero(const CheetahPlan* plan, size_t sb, uint32_t op_mask) noexcept {
    size_t out = 0u;
    return (cheetah_plan_scratch_bytes(plan, sb, op_mask, 0u, &out) == CHEETAH_SUCCESS) ? out : 0u;
}

struct CliStageBuffers {
    std::vector<void*> shards_mut;
    std::vector<const void*> shards_ro;
    std::vector<uint8_t> erased;

    explicit CliStageBuffers(size_t n)
        : shards_mut(n, nullptr), shards_ro(n, nullptr), erased(n, 0u) {}
};

inline CheetahResult cli_plan_verify(const CheetahPlan* plan,
                                     size_t sb,
                                     const void* const* orig,
                                     const void* const* rec,
                                     void* ws,
                                     size_t ws_bytes,
                                     bool& out_valid) noexcept {
    uint8_t valid = 0u;
    const CheetahResult rc = cheetah_plan_verify(plan, sb, orig, rec, &valid, ws, ws_bytes);
    out_valid = (rc == CHEETAH_SUCCESS) && (valid != 0u);
    return rc;
}

inline CheetahResult cli_plan_decode_staged(const CheetahPlan* plan,
                                            size_t sb,
                                            const void* const* orig,
                                            const void* const* rec,
                                            void* const* out_orig,
                                            void* const* out_rec,
                                            uint32_t flags,
                                            void* ws,
                                            size_t ws_bytes,
                                            CliStageBuffers& stg) noexcept {
    const uint32_t k = cheetah_plan_original_count(plan);
    const uint32_t r = cheetah_plan_recovery_count(plan);
    for (uint32_t i = 0u; i < k; ++i) {
        if (orig && orig[i]) {
            stg.shards_mut[i] = const_cast<void*>(orig[i]);
            stg.erased[i] = 0u;
        } else {
            stg.erased[i] = 1u;
            stg.shards_mut[i] = out_orig ? out_orig[i] : nullptr;
        }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        const size_t idx = static_cast<size_t>(k) + j;
        if (rec && rec[j]) {
            stg.shards_mut[idx] = const_cast<void*>(rec[j]);
            stg.erased[idx] = 0u;
        } else {
            stg.erased[idx] = 1u;
            stg.shards_mut[idx] = ((flags & CHEETAH_RECOVER_ALL) != 0u && out_rec) ? out_rec[j] : nullptr;
        }
    }
    return cheetah_plan_recover(plan, sb, stg.shards_mut.data(), stg.erased.data(), flags, ws, ws_bytes);
}

inline CheetahResult cli_plan_decode_ex(const CheetahPlan* plan,
                                        size_t sb,
                                        const void* const* orig,
                                        const void* const* rec,
                                        void* const* out_orig,
                                        void* const* out_rec,
                                        uint32_t flags,
                                        void* ws,
                                        size_t ws_bytes) {
    CliStageBuffers stg(static_cast<size_t>(cheetah_plan_original_count(plan)) +
                        cheetah_plan_recovery_count(plan));
    return cli_plan_decode_staged(plan, sb, orig, rec, out_orig, out_rec, flags, ws, ws_bytes, stg);
}

inline CheetahResult cli_plan_locate_staged(const CheetahPlan* plan,
                                            size_t sb,
                                            const void* const* orig,
                                            const void* const* rec,
                                            CheetahErrorReport* rep,
                                            void* ws,
                                            size_t ws_bytes,
                                            CliStageBuffers& stg) noexcept {
    const uint32_t k = cheetah_plan_original_count(plan);
    const uint32_t r = cheetah_plan_recovery_count(plan);
    bool any_erased = false;
    for (uint32_t i = 0u; i < k; ++i) {
        if (orig && orig[i]) {
            stg.shards_ro[i] = orig[i];
            stg.erased[i] = 0u;
        } else {
            stg.shards_ro[i] = nullptr;
            stg.erased[i] = 1u;
            any_erased = true;
        }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        const size_t idx = static_cast<size_t>(k) + j;
        if (rec && rec[j]) {
            stg.shards_ro[idx] = rec[j];
            stg.erased[idx] = 0u;
        } else {
            stg.shards_ro[idx] = nullptr;
            stg.erased[idx] = 1u;
            any_erased = true;
        }
    }
    return cheetah_plan_locate(plan, sb, stg.shards_ro.data(), any_erased ? stg.erased.data() : nullptr,
                               rep, ws, ws_bytes);
}

inline CheetahResult cli_plan_locate_4arr(const CheetahPlan* plan,
                                          size_t sb,
                                          const void* const* orig,
                                          const void* const* rec,
                                          CheetahErrorReport* rep,
                                          void* ws,
                                          size_t ws_bytes) {
    CliStageBuffers stg(static_cast<size_t>(cheetah_plan_original_count(plan)) +
                        cheetah_plan_recovery_count(plan));
    return cli_plan_locate_staged(plan, sb, orig, rec, rep, ws, ws_bytes, stg);
}

inline CheetahResult cli_plan_correct_staged(const CheetahPlan* plan,
                                             size_t sb,
                                             void* const* orig,
                                             void* const* rec,
                                             void* const* out_orig,
                                             void* const* out_rec,
                                             uint32_t cflags,
                                             CheetahErrorReport* rep,
                                             void* ws,
                                             size_t ws_bytes,
                                             CliStageBuffers& stg) noexcept {
    const uint32_t k = cheetah_plan_original_count(plan);
    const uint32_t r = cheetah_plan_recovery_count(plan);
    bool any_erased = false;
    for (uint32_t i = 0u; i < k; ++i) {
        if (orig && orig[i]) {
            stg.shards_mut[i] = orig[i];
            stg.erased[i] = 0u;
        } else {
            stg.erased[i] = 1u;
            any_erased = true;
            stg.shards_mut[i] = out_orig ? out_orig[i] : nullptr;
        }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        const size_t idx = static_cast<size_t>(k) + j;
        if (rec && rec[j]) {
            stg.shards_mut[idx] = rec[j];
            stg.erased[idx] = 0u;
        } else {
            stg.erased[idx] = 1u;
            any_erased = true;
            stg.shards_mut[idx] = ((cflags & CHEETAH_CORRECT_ALL) != 0u && out_rec) ? out_rec[j] : nullptr;
        }
    }
    return cheetah_plan_correct(plan, sb, stg.shards_mut.data(), any_erased ? stg.erased.data() : nullptr,
                                cflags, rep, ws, ws_bytes);
}

inline CheetahResult cli_plan_correct_4arr(const CheetahPlan* plan,
                                           size_t sb,
                                           void* const* orig,
                                           void* const* rec,
                                           void* const* out_orig,
                                           void* const* out_rec,
                                           uint32_t cflags,
                                           CheetahErrorReport* rep,
                                           void* ws,
                                           size_t ws_bytes) {
    CliStageBuffers stg(static_cast<size_t>(cheetah_plan_original_count(plan)) +
                        cheetah_plan_recovery_count(plan));
    return cli_plan_correct_staged(plan, sb, orig, rec, out_orig, out_rec, cflags, rep, ws, ws_bytes, stg);
}

// Convert fs::path to UTF-8 string cleanly on both POSIX and Windows.
std::string path_to_utf8(const fs::path& p) {
    const auto u8 = p.u8string();
    return std::string(reinterpret_cast<const char*>(u8.data()), u8.size());
}

// Construct fs::path from CLI argument bytes cleanly on POSIX, MSVC (UTF-8 from wmain),
// and MinGW (native process codepage from main).
fs::path path_from_utf8(std::string_view sv) {
#if defined(_MSC_VER)
    if (sv.empty()) return fs::path();
    const int wlen = MultiByteToWideChar(
        CP_UTF8, MB_ERR_INVALID_CHARS, sv.data(), static_cast<int>(sv.size()), nullptr, 0);
    if (wlen > 0) {
        std::wstring ws(static_cast<size_t>(wlen), L'\0');
        if (MultiByteToWideChar(CP_UTF8, MB_ERR_INVALID_CHARS, sv.data(),
                                static_cast<int>(sv.size()), ws.data(), wlen) == wlen) {
            return fs::path(std::move(ws));
        }
    }
    return fs::path(sv);
#else
    return fs::path(sv);
#endif
}

// Conservative pre-plan RAM estimate for codec tables (Direct Cauchy matrices + portable twiddles,
// FFT twiddles) AND CLI per-shard pointer/state vectors (even at r == 0), so --max-mem-mb caps
// plan and CLI allocations BEFORE cheetah_plan_create allocates.
bool estimate_plan_mem_bytes(uint32_t k, uint32_t r, CheetahEngine engine, uint64_t& out_bytes) noexcept {
    const uint64_t n = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
    // CLI vectors + CliStageBuffers (shards_mut, shards_ro, erased + orig/rec/out ptrs & flags, >= 49N B on LP64).
    uint64_t cli_overhead = 0u;
    if (!checked_mul_u64(n, static_cast<uint64_t>(7u * sizeof(void*) + 16u), cli_overhead)) {
        return false;
    }
    uint64_t tables = 0u;
    if (r > 0u) {
        CheetahEngine eff = normalize_cli_engine(engine, k, r);
        if (eff == CHEETAH_ENGINE_AUTO) {
            if (n <= UINT64_C(256)) {
                eff = (r <= 4u || k <= 4u) ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_GF256_LCH;
            } else if (n <= UINT64_C(65536)) {
                eff = (r <= 2u) ? CHEETAH_ENGINE_DIRECT : CHEETAH_ENGINE_PHILCH16;
            } else {
                eff = CHEETAH_ENGINE_PHILCH32;
            }
        }
        if (eff == CHEETAH_ENGINE_DIRECT) {
            uint64_t kr = 0u;
            if (!checked_mul_u64(k, r, kr)) return false;
            // GF8 DIRECT <= 32 B/entry; GF16 PortableDirectGF65536 stores parity_mat_(2B) + parity_tw_(4B) = 6 B/entry.
            const uint64_t elem_bytes = (n <= UINT64_C(256)) ? UINT64_C(32) : UINT64_C(6);
            if (!checked_mul_u64(kr, elem_bytes, tables)) return false;
        } else {
            uint64_t p2 = 1u;
            while (p2 < n && p2 < (UINT64_C(1) << 30u)) p2 <<= 1u;
            const uint64_t per_slot = (n > UINT64_C(65536)) ? UINT64_C(32) : UINT64_C(16);
            if (!checked_mul_u64(p2, per_slot, tables)) return false;
        }
    }
    uint64_t sum = 0u;
    if (!checked_add_u64(tables, cli_overhead, sum) || !checked_add_u64(sum, UINT64_C(4096), out_bytes)) {
        return false;
    }
    return true;
}

// ============================================================================
// Hardened Regular-File I/O (Non-Blocking FIFO Rejection, Handle-Based Win32,
// Permission-Preserving Atomic Staging, and Parent-Dir fsync)
// ============================================================================

enum class ReadFileStatus {
    Ok,
    NotFound,
    NotRegular,
    SizeMismatch,
    TooLarge,
    IoError
};

#if !defined(_WIN32)
struct ScopedFd {
    int fd = -1;
    ScopedFd() = default;
    explicit ScopedFd(int f) : fd(f) {}
    ~ScopedFd() { reset(); }
    ScopedFd(const ScopedFd&) = delete;
    ScopedFd& operator=(const ScopedFd&) = delete;
    void reset(int f = -1) noexcept {
        if (fd >= 0) {
            int cr = 0;
            do { cr = ::close(fd); } while (cr < 0 && errno == EINTR);
        }
        fd = f;
    }
};

ReadFileStatus open_regular_readonly_posix(const fs::path& path,
                                           ScopedFd& out_fd,
                                           uint64_t& out_size,
                                           std::string& err) {
    out_fd.reset();
    out_size = 0u;
    // O_NONBLOCK ensures opening a FIFO never blocks before fstat checks S_ISREG.
    int flags = O_RDONLY | O_NONBLOCK;
# if defined(O_NOFOLLOW)
    flags |= O_NOFOLLOW;
# endif
# if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
# endif
    int fd = -1;
    do {
        fd = ::open(path.c_str(), flags);
    } while (fd < 0 && errno == EINTR);
    if (fd < 0) {
        if (errno == ENOENT) return ReadFileStatus::NotFound;
        if (errno == ELOOP || errno == ENXIO) {
            err = "refusing non-regular file or symlink: " + path_to_utf8(path);
            return ReadFileStatus::NotRegular;
        }
        err = "open failed for " + path_to_utf8(path) + ": " + std::strerror(errno);
        return ReadFileStatus::IoError;
    }
    ScopedFd guard(fd);
    struct stat st {};
    if (::fstat(guard.fd, &st) != 0) {
        err = "fstat failed for " + path_to_utf8(path) + ": " + std::strerror(errno);
        return ReadFileStatus::IoError;
    }
    if (!S_ISREG(st.st_mode)) {
        err = "not a regular file: " + path_to_utf8(path);
        return ReadFileStatus::NotRegular;
    }
    if (st.st_size < 0) {
        err = "negative file size: " + path_to_utf8(path);
        return ReadFileStatus::IoError;
    }
    out_size = static_cast<uint64_t>(st.st_size);
    out_fd.fd = guard.fd;
    guard.fd = -1;
    return ReadFileStatus::Ok;
}

ReadFileStatus read_exact_from_fd_posix(int fd,
                                        const fs::path& path,
                                        uint8_t* dst,
                                        size_t expected_bytes,
                                        std::string& err) {
    size_t off = 0u;
    while (off < expected_bytes) {
        const ssize_t r = ::read(fd, dst + off, expected_bytes - off);
        if (r < 0) {
            if (errno == EINTR) continue;
            err = "read failed for " + path_to_utf8(path) + ": " + std::strerror(errno);
            return ReadFileStatus::IoError;
        }
        if (r == 0) {
            err = "file shrank concurrently during read: " + path_to_utf8(path);
            return ReadFileStatus::SizeMismatch;
        }
        off += static_cast<size_t>(r);
    }
    uint8_t extra = 0u;
    ssize_t tail = -1;
    do {
        tail = ::read(fd, &extra, 1u);
    } while (tail < 0 && errno == EINTR);
    if (tail > 0) {
        err = "file grew concurrently during read: " + path_to_utf8(path);
        return ReadFileStatus::SizeMismatch;
    }
    if (tail < 0) {
        err = "read EOF verification failed for " + path_to_utf8(path) + ": " + std::strerror(errno);
        return ReadFileStatus::IoError;
    }
    return ReadFileStatus::Ok;
}

bool fsync_directory_posix(const fs::path& dir, std::string& err) {
    int flags = O_RDONLY;
# if defined(O_DIRECTORY)
    flags |= O_DIRECTORY;
# endif
# if defined(O_CLOEXEC)
    flags |= O_CLOEXEC;
# endif
    int dfd = -1;
    do {
        dfd = ::open(dir.c_str(), flags);
    } while (dfd < 0 && errno == EINTR);
    if (dfd < 0) {
        err = "failed to open parent directory for fsync " + path_to_utf8(dir) +
              ": " + std::strerror(errno);
        return false;
    }
    ScopedFd guard(dfd);
    if (::fsync(guard.fd) != 0 && errno != EINVAL && errno != ENOSYS
# if defined(EOPNOTSUPP)
        && errno != EOPNOTSUPP
# endif
    ) {
        err = "fsync failed on directory " + path_to_utf8(dir) + ": " + std::strerror(errno);
        return false;
    }
    return true;
}
#else
struct ScopedWinHandle {
    HANDLE h = INVALID_HANDLE_VALUE;
    ScopedWinHandle() = default;
    explicit ScopedWinHandle(HANDLE handle) : h(handle) {}
    ~ScopedWinHandle() { reset(); }
    ScopedWinHandle(const ScopedWinHandle&) = delete;
    ScopedWinHandle& operator=(const ScopedWinHandle&) = delete;
    void reset(HANDLE nh = INVALID_HANDLE_VALUE) noexcept {
        if (h != INVALID_HANDLE_VALUE) {
            CloseHandle(h);
        }
        h = nh;
    }
};

ReadFileStatus open_regular_readonly_win32(const fs::path& path,
                                           ScopedWinHandle& out_h,
                                           uint64_t& out_size,
                                           std::string& err) {
    out_h.reset();
    out_size = 0u;
    HANDLE h = CreateFileW(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                           OPEN_EXISTING, FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
    if (h == INVALID_HANDLE_VALUE) {
        const DWORD e = GetLastError();
        if (e == ERROR_FILE_NOT_FOUND || e == ERROR_PATH_NOT_FOUND) {
            return ReadFileStatus::NotFound;
        }
        err = "CreateFileW failed for " + path_to_utf8(path) + " (err=" + std::to_string(e) + ")";
        return ReadFileStatus::IoError;
    }
    ScopedWinHandle guard(h);
    if (GetFileType(guard.h) != FILE_TYPE_DISK) {
        err = "not a regular disk file: " + path_to_utf8(path);
        return ReadFileStatus::NotRegular;
    }
    BY_HANDLE_FILE_INFORMATION info {};
    if (!GetFileInformationByHandle(guard.h, &info)) {
        err = "GetFileInformationByHandle failed for " + path_to_utf8(path);
        return ReadFileStatus::IoError;
    }
    if ((info.dwFileAttributes & (FILE_ATTRIBUTE_DIRECTORY | FILE_ATTRIBUTE_REPARSE_POINT |
                                  FILE_ATTRIBUTE_DEVICE)) != 0u) {
        err = "refusing symlink or non-regular file: " + path_to_utf8(path);
        return ReadFileStatus::NotRegular;
    }
    out_size = (static_cast<uint64_t>(info.nFileSizeHigh) << 32u) |
               static_cast<uint64_t>(info.nFileSizeLow);
    out_h.h = guard.h;
    guard.h = INVALID_HANDLE_VALUE;
    return ReadFileStatus::Ok;
}

ReadFileStatus read_exact_from_handle_win32(HANDLE h,
                                            const fs::path& path,
                                            uint8_t* dst,
                                            size_t expected_bytes,
                                            std::string& err) {
    size_t off = 0u;
    while (off < expected_bytes) {
        const DWORD chunk = static_cast<DWORD>(
            std::min<size_t>(expected_bytes - off, size_t{64u} << 20u));
        DWORD got = 0u;
        if (!ReadFile(h, dst + off, chunk, &got, nullptr)) {
            err = "ReadFile failed for " + path_to_utf8(path);
            return ReadFileStatus::IoError;
        }
        if (got == 0u) {
            err = "file shrank concurrently during read: " + path_to_utf8(path);
            return ReadFileStatus::SizeMismatch;
        }
        off += static_cast<size_t>(got);
    }
    uint8_t extra = 0u;
    DWORD tail = 0u;
    if (!ReadFile(h, &extra, 1u, &tail, nullptr)) {
        err = "ReadFile tail check failed for " + path_to_utf8(path);
        return ReadFileStatus::IoError;
    }
    if (tail != 0u) {
        err = "file grew concurrently during read: " + path_to_utf8(path);
        return ReadFileStatus::SizeMismatch;
    }
    return ReadFileStatus::Ok;
}
#endif

ReadFileStatus read_regular_file_exact(const fs::path& path,
                                       uint8_t* dst,
                                       size_t expected_bytes,
                                       uint64_t* out_actual_size,
                                       std::string& err) {
    uint64_t actual = 0u;
#if !defined(_WIN32)
    ScopedFd fd;
    const ReadFileStatus ost = open_regular_readonly_posix(path, fd, actual, err);
    if (ost != ReadFileStatus::Ok) return ost;
    if (out_actual_size) *out_actual_size = actual;
    if (actual != static_cast<uint64_t>(expected_bytes)) return ReadFileStatus::SizeMismatch;
    return read_exact_from_fd_posix(fd.fd, path, dst, expected_bytes, err);
#else
    ScopedWinHandle h;
    const ReadFileStatus ost = open_regular_readonly_win32(path, h, actual, err);
    if (ost != ReadFileStatus::Ok) return ost;
    if (out_actual_size) *out_actual_size = actual;
    if (actual != static_cast<uint64_t>(expected_bytes)) return ReadFileStatus::SizeMismatch;
    return read_exact_from_handle_win32(h.h, path, dst, expected_bytes, err);
#endif
}

ReadFileStatus read_regular_file_bounded(const fs::path& path,
                                         size_t max_bytes,
                                         std::vector<uint8_t>& out,
                                         std::string& err) {
    out.clear();
    uint64_t actual = 0u;
#if !defined(_WIN32)
    ScopedFd fd;
    const ReadFileStatus ost = open_regular_readonly_posix(path, fd, actual, err);
    if (ost != ReadFileStatus::Ok) return ost;
    if (actual > static_cast<uint64_t>(max_bytes)) {
        err = "file exceeds size limit (" + std::to_string(max_bytes) + " B): " + path_to_utf8(path);
        return ReadFileStatus::TooLarge;
    }
    out.resize(static_cast<size_t>(actual));
    const ReadFileStatus rst = read_exact_from_fd_posix(fd.fd, path, out.data(), out.size(), err);
    if (rst != ReadFileStatus::Ok) {
        out.clear();
        return rst;
    }
    return ReadFileStatus::Ok;
#else
    ScopedWinHandle h;
    const ReadFileStatus ost = open_regular_readonly_win32(path, h, actual, err);
    if (ost != ReadFileStatus::Ok) return ost;
    if (actual > static_cast<uint64_t>(max_bytes)) {
        err = "file exceeds size limit (" + std::to_string(max_bytes) + " B): " + path_to_utf8(path);
        return ReadFileStatus::TooLarge;
    }
    out.resize(static_cast<size_t>(actual));
    const ReadFileStatus rst = read_exact_from_handle_win32(h.h, path, out.data(), out.size(), err);
    if (rst != ReadFileStatus::Ok) {
        out.clear();
        return rst;
    }
    return ReadFileStatus::Ok;
#endif
}

// Staged per-file atomic replacement: writes & fsyncs all temp files first (with mode preservation
// on POSIX and exclusive CREATE_NEW on Win32), cleans up uncommitted temp files on error, and
// commits each file via rename + parent-dir fsync.
class StagedCommit {
public:
    struct Entry {
        fs::path tmp;
        fs::path target;
        bool committed = false;
    };

    ~StagedCommit() { rollback(); }

    void rollback() noexcept {
        for (auto& e : entries_) {
            if (!e.committed && !e.tmp.empty()) {
#if !defined(_WIN32)
                ::unlink(e.tmp.c_str());
#else
                DeleteFileW(e.tmp.c_str());
#endif
                e.tmp.clear();
            }
        }
    }

    bool stage(const fs::path& target, const uint8_t* data, size_t bytes, std::string& err) {
        static uint64_t s_counter = 0u;
        ++s_counter;
#if defined(_WIN32)
        const unsigned long pid = static_cast<unsigned long>(_getpid());
#else
        const unsigned long pid = static_cast<unsigned long>(::getpid());
#endif
        const fs::path parent = target.has_parent_path() ? target.parent_path() : fs::path(".");
        fs::path tmp_name(".");
        tmp_name += target.filename();
        tmp_name += ".tmp." + std::to_string(pid) + "." + std::to_string(s_counter);
        const fs::path tmp = parent / tmp_name;

#if !defined(_WIN32)
        // Inspect existing target before creating temp: reject symlinks/dirs & capture mode.
        mode_t target_mode = static_cast<mode_t>(0644u & ~g_saved_umask);
        struct stat lst {};
        if (::lstat(target.c_str(), &lst) == 0) {
            if (!S_ISREG(lst.st_mode)) {
                err = "refusing to overwrite non-regular target: " + path_to_utf8(target);
                return false;
            }
            target_mode = static_cast<mode_t>(lst.st_mode & 0777u);
        }

        int flags = O_WRONLY | O_CREAT | O_EXCL;
# if defined(O_NOFOLLOW)
        flags |= O_NOFOLLOW;
# endif
# if defined(O_CLOEXEC)
        flags |= O_CLOEXEC;
# endif
        int fd = -1;
        do {
            fd = ::open(tmp.c_str(), flags, 0600);
        } while (fd < 0 && errno == EINTR);
        if (fd < 0) {
            err = "failed to create temp file " + path_to_utf8(tmp) + ": " + std::strerror(errno);
            return false;
        }
        Entry ent{tmp, target, false};
        entries_.push_back(ent);

        size_t off = 0u;
        while (off < bytes) {
            const ssize_t w = ::write(fd, data + off, bytes - off);
            if (w < 0) {
                if (errno == EINTR) continue;
                err = "write failed for " + path_to_utf8(tmp) + ": " + std::strerror(errno);
                ::close(fd);
                return false;
            }
            off += static_cast<size_t>(w);
        }
        if (::fchmod(fd, target_mode) != 0) {
            err = "fchmod failed for " + path_to_utf8(tmp) + ": " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        if (::fsync(fd) != 0 && errno != EINVAL) {
            err = "fsync failed for " + path_to_utf8(tmp) + ": " + std::strerror(errno);
            ::close(fd);
            return false;
        }
        int cr = 0;
        do { cr = ::close(fd); } while (cr < 0 && errno == EINTR);
        if (cr != 0) {
            err = "close failed for " + path_to_utf8(tmp) + ": " + std::strerror(errno);
            return false;
        }
        return true;
#else
        std::error_code ec;
        const fs::file_status st = fs::symlink_status(target, ec);
        if (!ec && fs::exists(st) && (fs::is_symlink(st) || !fs::is_regular_file(st))) {
            err = "refusing to overwrite non-regular target: " + path_to_utf8(target);
            return false;
        }
        HANDLE h = CreateFileW(tmp.c_str(), GENERIC_WRITE, 0, nullptr, CREATE_NEW,
                               FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT, nullptr);
        if (h == INVALID_HANDLE_VALUE) {
            err = "CreateFileW(CREATE_NEW) failed for " + path_to_utf8(tmp);
            return false;
        }
        ScopedWinHandle guard(h);
        entries_.push_back(Entry{tmp, target, false});
        size_t off = 0u;
        while (off < bytes) {
            const DWORD chunk = static_cast<DWORD>(
                std::min<size_t>(bytes - off, size_t{64u} << 20u));
            DWORD wrote = 0u;
            if (!WriteFile(guard.h, data + off, chunk, &wrote, nullptr) || wrote == 0u) {
                err = "WriteFile failed for " + path_to_utf8(tmp);
                return false;
            }
            off += static_cast<size_t>(wrote);
        }
        if (!FlushFileBuffers(guard.h)) {
            err = "FlushFileBuffers failed for " + path_to_utf8(tmp);
            return false;
        }
        guard.reset();
        return true;
#endif
    }

    bool commit_all(std::string& err, bool allow_overwrite = true) {
        std::vector<fs::path> synced_dirs;
        for (auto& e : entries_) {
            if (e.committed) continue;
#if !defined(_WIN32)
            if (!allow_overwrite) {
                // Atomic no-clobber publication on POSIX via link()+unlink(); fall back to strict
                // lstat()+rename() only on filesystems without hard-link support.
                if (::link(e.tmp.c_str(), e.target.c_str()) == 0) {
                    const int ur = ::unlink(e.tmp.c_str());
                    const int uerr = errno;
                    e.committed = true;
                    e.tmp.clear();
                    if (ur != 0 && uerr != ENOENT) {
                        err = "failed to unlink temp file after link " + path_to_utf8(e.target) +
                              ": " + std::strerror(uerr);
                        return false;
                    }
                } else {
                    const int le = errno;
                    if (le == EEXIST) {
                        err = "refusing to overwrite existing file without --force: " + path_to_utf8(e.target);
                        return false;
                    }
                    if (le == EPERM || le == ENOSYS
# if defined(EOPNOTSUPP)
                        || le == EOPNOTSUPP
# endif
# if defined(ENOTSUP) && (!defined(EOPNOTSUPP) || ENOTSUP != EOPNOTSUPP)
                        || le == ENOTSUP
# endif
                    ) {
                        struct stat lst {};
                        if (::lstat(e.target.c_str(), &lst) == 0) {
                            err = "refusing to overwrite existing file without --force: " + path_to_utf8(e.target);
                            return false;
                        }
                        if (errno != ENOENT) {
                            err = "lstat failed for " + path_to_utf8(e.target) + ": " + std::strerror(errno);
                            return false;
                        }
                        if (::rename(e.tmp.c_str(), e.target.c_str()) != 0) {
                            err = "rename failed " + path_to_utf8(e.tmp) + " -> " + path_to_utf8(e.target) +
                                  ": " + std::strerror(errno);
                            return false;
                        }
                        e.committed = true;
                        e.tmp.clear();
                    } else {
                        err = "link failed " + path_to_utf8(e.tmp) + " -> " + path_to_utf8(e.target) +
                              ": " + std::strerror(le);
                        return false;
                    }
                }
            } else {
                struct stat lst {};
                if (::lstat(e.target.c_str(), &lst) == 0) {
                    if (!S_ISREG(lst.st_mode)) {
                        err = "refusing to overwrite non-regular target: " + path_to_utf8(e.target);
                        return false;
                    }
                } else if (errno != ENOENT) {
                    err = "lstat failed for " + path_to_utf8(e.target) + ": " + std::strerror(errno);
                    return false;
                }
                if (::rename(e.tmp.c_str(), e.target.c_str()) != 0) {
                    err = "rename failed " + path_to_utf8(e.tmp) + " -> " + path_to_utf8(e.target) +
                          ": " + std::strerror(errno);
                    return false;
                }
                e.committed = true;
                e.tmp.clear();
            }
#else
            std::error_code ec;
            const fs::file_status st = fs::symlink_status(e.target, ec);
            if (ec && ec != std::errc::no_such_file_or_directory) {
                err = "failed to inspect target " + path_to_utf8(e.target) + ": " + ec.message();
                return false;
            }
            if (!ec && fs::exists(st)) {
                if (!allow_overwrite) {
                    err = "refusing to overwrite existing file without --force: " + path_to_utf8(e.target);
                    return false;
                }
                if (fs::is_symlink(st) || !fs::is_regular_file(st)) {
                    err = "refusing to overwrite non-regular target: " + path_to_utf8(e.target);
                    return false;
                }
            }
            const DWORD move_flags = allow_overwrite
                ? (MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)
                : MOVEFILE_WRITE_THROUGH;
            if (!MoveFileExW(e.tmp.c_str(), e.target.c_str(), move_flags)) {
                err = "MoveFileExW failed for " + path_to_utf8(e.target);
                return false;
            }
            e.committed = true;
            e.tmp.clear();
#endif
            const fs::path parent = e.target.has_parent_path() ? e.target.parent_path() : fs::path(".");
            if (std::find(synced_dirs.begin(), synced_dirs.end(), parent) == synced_dirs.end()) {
                synced_dirs.push_back(parent);
            }
        }
#if !defined(_WIN32)
        for (const auto& d : synced_dirs) {
            if (!fsync_directory_posix(d, err)) return false;
        }
#endif
        return true;
    }

private:
    std::vector<Entry> entries_;
};

// Reject output path resolving inside `stripe_dir` (prevents decode/correct -o from overwriting
// its own manifest or shard files — covers GCC 12 relative nonexistent basenames, trailing slashes,
// symlinks, AND Linux bind-mount / filesystem-identity directory aliases via fs::equivalent!).
bool output_path_collides_with_stripe_dir(const fs::path& out_file,
                                          const fs::path& stripe_dir) {
    std::error_code ec1, ec2, ec3, ec4;
    const fs::path abs_dir = fs::absolute(stripe_dir, ec1);
    const fs::path abs_out = fs::absolute(out_file, ec2);
    if (ec1 || ec2) return true;
    const fs::path canon_dir = fs::weakly_canonical(abs_dir, ec3).lexically_normal();
    const fs::path canon_out = fs::weakly_canonical(abs_out, ec4).lexically_normal();
    if (ec3 || ec4) return true;

    // 1. Canonical path-component prefix check.
    bool prefix_match = true;
    auto it_d = canon_dir.begin();
    auto it_o = canon_out.begin();
    while (it_d != canon_dir.end()) {
        if (it_d->empty() || *it_d == ".") { ++it_d; continue; }
        while (it_o != canon_out.end() && (it_o->empty() || *it_o == ".")) ++it_o;
        if (it_o == canon_out.end() || *it_d != *it_o) {
            prefix_match = false;
            break;
        }
        ++it_d;
        ++it_o;
    }
    if (prefix_match) return true;

    // 2. Filesystem-identity (dev/ino or volume/file-id) ancestor check for bind-mount aliases.
    std::error_code dir_ec;
    if (fs::exists(canon_dir, dir_ec) && !dir_ec) {
        fs::path cur = canon_out;
        for (;;) {
            std::error_code ex_ec;
            const bool cur_exists = fs::exists(cur, ex_ec);
            if (ex_ec) return true;  // fail closed on stat/permission errors
            if (cur_exists) {
                std::error_code eq_ec;
                const bool eq = fs::equivalent(canon_dir, cur, eq_ec);
                if (eq_ec || eq) return true;
            }
            const fs::path parent = cur.parent_path();
            if (parent.empty() || parent == cur) break;
            cur = parent;
        }
    }
    return false;
}

// ============================================================================
// Stripe Manifest (`cheetah_stripe.json`) Serializer & Strict Flat-JSON Parser
// ============================================================================

struct StripeManifest {
    uint32_t k = 0u;
    uint32_t r = 0u;
    uint64_t shard_bytes = 0u;
    uint64_t original_file_bytes = 0u;
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    std::string resolved_engine;
    uint64_t fnv1a64 = 0u;
};

fs::path shard_file_path(const fs::path& dir, bool is_parity, uint32_t idx) {
    char name[48];
    std::snprintf(name, sizeof(name), "%s_%06u.bin", is_parity ? "parity" : "data", idx);
    return dir / name;
}

bool is_stripe_shard_filename(std::string_view name) noexcept {
    if (name == kManifestName) return true;
    const bool is_data = name.size() > 9u && name.substr(0u, 5u) == "data_";
    const bool is_par = name.size() > 11u && name.substr(0u, 7u) == "parity_";
    if (!is_data && !is_par) return false;
    if (name.size() < 4u || name.substr(name.size() - 4u) != ".bin") return false;
    const size_t start = is_data ? 5u : 7u;
    const size_t end = name.size() - 4u;
    if (end <= start) return false;
    for (size_t i = start; i < end; ++i) {
        if (name[i] < '0' || name[i] > '9') return false;
    }
    return true;
}

std::string serialize_manifest(const StripeManifest& m) {
    std::string out;
    out.reserve(512u);
    out += "{\n";
    out += "  \"format\": \"" + std::string(kManifestFormat) + "\",\n";
    out += "  \"cheetah_version\": \"" +
           std::to_string(CHEETAH_VERSION_MAJOR) + "." +
           std::to_string(CHEETAH_VERSION_MINOR) + "." +
           std::to_string(CHEETAH_VERSION_PATCH) + "\",\n";
    out += "  \"k\": " + std::to_string(m.k) + ",\n";
    out += "  \"r\": " + std::to_string(m.r) + ",\n";
    out += "  \"shard_bytes\": " + std::to_string(m.shard_bytes) + ",\n";
    out += "  \"original_file_bytes\": " + std::to_string(m.original_file_bytes) + ",\n";
    out += "  \"engine\": \"" + json_escape(canonical_engine_cli_name(m.engine)) + "\",\n";
    out += "  \"resolved_engine\": \"" + json_escape(m.resolved_engine) + "\",\n";
    out += "  \"fnv1a64\": \"" + hex_u64(m.fnv1a64) + "\"\n";
    out += "}\n";
    return out;
}

struct StrictJsonCursor {
    std::string_view src;
    size_t pos = 0u;

    void skip_ws() noexcept {
        while (pos < src.size() &&
               (src[pos] == ' ' || src[pos] == '\t' || src[pos] == '\r' || src[pos] == '\n')) {
            ++pos;
        }
    }

    bool consume(char ch) noexcept {
        skip_ws();
        if (pos < src.size() && src[pos] == ch) {
            ++pos;
            return true;
        }
        return false;
    }

    bool parse_hex4(uint32_t& out) noexcept {
        if (pos + 4u > src.size()) return false;
        uint32_t v = 0u;
        for (size_t i = 0u; i < 4u; ++i) {
            const char c = src[pos++];
            uint32_t nib = 0u;
            if (c >= '0' && c <= '9') nib = static_cast<uint32_t>(c - '0');
            else if (c >= 'a' && c <= 'f') nib = static_cast<uint32_t>(10 + (c - 'a'));
            else if (c >= 'A' && c <= 'F') nib = static_cast<uint32_t>(10 + (c - 'A'));
            else return false;
            v = (v << 4u) | nib;
        }
        out = v;
        return true;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= src.size() || src[pos] != '"') return false;
        ++pos;
        out.clear();
        while (pos < src.size()) {
            const uint8_t c = static_cast<uint8_t>(src[pos]);
            if (c == '"') {
                ++pos;
                return true;
            }
            if (c < 0x20u) return false;  // unescaped control char
            if (c == '\\') {
                ++pos;
                if (pos >= src.size()) return false;
                const char esc = src[pos++];
                switch (esc) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        uint32_t cp = 0u;
                        if (!parse_hex4(cp)) return false;
                        if (cp >= 0xDC00u && cp <= 0xDFFFu) return false;  // lone low surrogate
                        if (cp >= 0xD800u && cp <= 0xDBFFu) {
                            if (pos + 2u > src.size() || src[pos] != '\\' || src[pos + 1u] != 'u') {
                                return false;
                            }
                            pos += 2u;
                            uint32_t lo = 0u;
                            if (!parse_hex4(lo) || lo < 0xDC00u || lo > 0xDFFFu) return false;
                            cp = 0x10000u + (((cp - 0xD800u) << 10u) | (lo - 0xDC00u));
                        }
                        append_utf8_codepoint(out, cp);
                        break;
                    }
                    default: return false;
                }
            } else if (c < 0x80u) {
                out.push_back(static_cast<char>(c));
                ++pos;
            } else {
                const size_t seq = utf8_valid_seq_len(src, pos);
                if (seq < 2u) return false;  // reject malformed UTF-8
                out.append(src.data() + pos, seq);
                pos += seq;
            }
            if (out.size() > 1024u) return false;
        }
        return false;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos >= src.size() || src[pos] < '0' || src[pos] > '9') return false;
        const size_t start = pos;
        if (src[pos] == '0' && pos + 1u < src.size() &&
            src[pos + 1u] >= '0' && src[pos + 1u] <= '9') {
            return false;
        }
        while (pos < src.size() && src[pos] >= '0' && src[pos] <= '9') {
            ++pos;
        }
        if (pos < src.size() && (src[pos] == '.' || src[pos] == 'e' || src[pos] == 'E')) {
            return false;
        }
        const std::string tok(src.substr(start, pos - start));
        return parse_u64_strict(tok.c_str(), out);
    }
};

bool load_and_validate_manifest(const fs::path& stripe_dir,
                                uint64_t max_mem_bytes,
                                StripeManifest& out,
                                std::string& err) {
    const fs::path mpath = stripe_dir / kManifestName;
    std::vector<uint8_t> raw;
    const ReadFileStatus rst = read_regular_file_bounded(mpath, kCliManifestMaxBytes, raw, err);
    if (rst != ReadFileStatus::Ok) {
        if (rst == ReadFileStatus::NotFound) {
            err = "manifest not found: " + path_to_utf8(mpath);
        }
        return false;
    }

    const std::string_view sv(reinterpret_cast<const char*>(raw.data()), raw.size());
    StrictJsonCursor cur{sv, 0u};
    if (!cur.consume('{')) {
        err = "malformed manifest JSON: expected '{'";
        return false;
    }

    bool seen_format = false, seen_ver = false, seen_k = false, seen_r = false;
    bool seen_sb = false, seen_orig = false, seen_eng = false, seen_res = false, seen_fnv = false;
    StripeManifest m{};

    cur.skip_ws();
    if (cur.pos < sv.size() && sv[cur.pos] == '}') {
        err = "empty manifest JSON";
        return false;
    }

    while (true) {
        std::string key;
        if (!cur.parse_string(key) || key.find('\0') != std::string::npos || !cur.consume(':')) {
            err = "malformed manifest JSON key/colon";
            return false;
        }
        if (key == "format") {
            if (seen_format) { err = "duplicate manifest key: format"; return false; }
            std::string val;
            if (!cur.parse_string(val) || val.find('\0') != std::string::npos || val != kManifestFormat) {
                err = "unsupported or invalid manifest format";
                return false;
            }
            seen_format = true;
        } else if (key == "cheetah_version") {
            if (seen_ver) { err = "duplicate manifest key: cheetah_version"; return false; }
            std::string val;
            if (!cur.parse_string(val) || val.empty() || val.find('\0') != std::string::npos) {
                err = "invalid cheetah_version in manifest";
                return false;
            }
            seen_ver = true;
        } else if (key == "k") {
            if (seen_k) { err = "duplicate manifest key: k"; return false; }
            uint64_t v = 0u;
            if (!cur.parse_u64(v) || v == 0u || v > kCliFileMaxShards) {
                err = "invalid k in manifest";
                return false;
            }
            m.k = static_cast<uint32_t>(v);
            seen_k = true;
        } else if (key == "r") {
            if (seen_r) { err = "duplicate manifest key: r"; return false; }
            uint64_t v = 0u;
            if (!cur.parse_u64(v) || v > kCliFileMaxShards) {
                err = "invalid r in manifest";
                return false;
            }
            m.r = static_cast<uint32_t>(v);
            seen_r = true;
        } else if (key == "shard_bytes") {
            if (seen_sb) { err = "duplicate manifest key: shard_bytes"; return false; }
            uint64_t v = 0u;
            if (!cur.parse_u64(v) || !is_valid_shard_bytes(v)) {
                err = "invalid shard_bytes in manifest (must be > 0 and <= SIZE_MAX/4)";
                return false;
            }
            m.shard_bytes = v;
            seen_sb = true;
        } else if (key == "original_file_bytes") {
            if (seen_orig) { err = "duplicate manifest key: original_file_bytes"; return false; }
            uint64_t v = 0u;
            if (!cur.parse_u64(v)) {
                err = "invalid original_file_bytes in manifest";
                return false;
            }
            m.original_file_bytes = v;
            seen_orig = true;
        } else if (key == "engine") {
            if (seen_eng) { err = "duplicate manifest key: engine"; return false; }
            std::string val;
            if (!cur.parse_string(val) || !parse_engine_name(std::string_view(val), m.engine)) {
                err = "invalid engine in manifest";
                return false;
            }
            seen_eng = true;
        } else if (key == "resolved_engine") {
            if (seen_res) { err = "duplicate manifest key: resolved_engine"; return false; }
            if (!cur.parse_string(m.resolved_engine) ||
                m.resolved_engine.find('\0') != std::string::npos) {
                err = "invalid resolved_engine in manifest";
                return false;
            }
            seen_res = true;
        } else if (key == "fnv1a64") {
            if (seen_fnv) { err = "duplicate manifest key: fnv1a64"; return false; }
            std::string val;
            if (!cur.parse_string(val) || !parse_hex_u64_16(val, m.fnv1a64)) {
                err = "invalid fnv1a64 digest in manifest";
                return false;
            }
            seen_fnv = true;
        } else {
            err = "unknown manifest key: " + key;
            return false;
        }

        cur.skip_ws();
        if (cur.consume(',')) continue;
        if (cur.consume('}')) break;
        err = "malformed manifest JSON: expected ',' or '}'";
        return false;
    }

    cur.skip_ws();
    if (cur.pos != sv.size()) {
        err = "trailing garbage after manifest JSON object";
        return false;
    }
    if (!seen_format || !seen_k || !seen_r || !seen_sb || !seen_orig || !seen_eng || !seen_fnv) {
        err = "manifest missing required fields";
        return false;
    }
    const uint64_t total_shards = static_cast<uint64_t>(m.k) + static_cast<uint64_t>(m.r);
    if (total_shards > kCliFileMaxShards || total_shards > CHEETAH_MAX_SHARDS) {
        err = "manifest shard count exceeds CLI file-mode limit (" +
              std::to_string(kCliFileMaxShards) + ")";
        return false;
    }
    uint64_t data_capacity = 0u, total_stripe_bytes = 0u;
    if (!checked_mul_u64(m.k, m.shard_bytes, data_capacity) ||
        !checked_mul_u64(total_shards, m.shard_bytes, total_stripe_bytes)) {
        err = "manifest stripe size overflows 64-bit arithmetic";
        return false;
    }
    if (m.original_file_bytes > data_capacity) {
        err = "manifest original_file_bytes exceeds k * shard_bytes";
        return false;
    }
    if (total_stripe_bytes > max_mem_bytes) {
        err = "manifest stripe bytes (" + std::to_string(total_stripe_bytes) +
              " B) exceeds --max-mem-mb cap (" + std::to_string(max_mem_bytes) + " B)";
        return false;
    }

    out = std::move(m);
    return true;
}

// ============================================================================
// Usage & Version
// ============================================================================

void print_usage() {
    std::printf(
        "Cheetah-RS Reference & Research CLI v%u.%u.%u (API v%u, Shard-EC=%u)\n"
        "\n"
        "Usage:\n"
        "  cheetah <command> [options]\n"
        "  cheetah --version | --help\n"
        "\n"
        "Commands:\n"
        "  info      Inspect CPU ISA capabilities and resolved plan/workspace geometry\n"
        "  bench     Reproducible multi-mode throughput & latency benchmark harness\n"
        "  encode    Split and Reed-Solomon encode a file into a stripe directory\n"
        "  verify    Fused intact-stripe parity + digest/tail verification (0=ok, 2=corrupt, 1=err)\n"
        "  locate    Read-only errors-and-erasures locator (0=clean, 2=found, 3=uncorr, 1=err)\n"
        "  correct   Staged verify-before-write errors-and-erasures self-healing (0=ok/healed, 3=uncorr, 1=err)\n"
        "  decode    Erasure decode and reassemble file (0=ok, 3=uncorr/digest, 1=err)\n"
        "  selftest  Cross-ISA wire-parity & Shard-EC self-healing certification\n"
        "\n"
        "Run `cheetah <command> --help` for command-specific flags.\n",
        CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH,
        CHEETAH_API_VERSION, CHEETAH_HAS_SHARD_EC);
}

void print_info_usage() {
    std::printf(
        "Usage: cheetah info [-k K] [-r R] [-s|--shard-bytes S] [--engine E] [--isa I] [-t T] [--json]\n"
        "  Engines: auto, direct, gf256_lch, philch16, philch32, tower_lch\n"
        "  ISAs:    auto, avx512_gfni, avx2_gfni, avx512, avx2, ssse3, sve2, neon_sha3, neon, scalar\n");
}

void print_bench_usage() {
    std::printf(
        "Usage: cheetah bench -k K -r R [-s|--shard-bytes S] [-t|--threads T]\n"
        "                     [--engine E] [--isa I]\n"
        "                     [--mode all|encode|decode|verify|locate|correct]\n"
        "                     [-e|--errors E_CNT] [--erasures S_CNT]\n"
        "                     [--iters N] [--warmup N] [--max-mem-mb MB] [--json|--csv]\n");
}

void print_encode_usage() {
    std::printf(
        "Usage: cheetah encode -k K -r R [-s|--shard-bytes S] [-t|--threads T]\n"
        "                      [--engine E] [--isa I] [-f|--force] [--max-mem-mb MB] [--json]\n"
        "                      [--] <input_file> -o <out_dir>\n");
}

void print_verify_usage() {
    std::printf("Usage: cheetah verify [-t|--threads T] [--isa I] [--max-mem-mb MB] [--json] [--] <stripe_dir>\n");
}

void print_locate_usage() {
    std::printf("Usage: cheetah locate [-t|--threads T] [--isa I] [--max-mem-mb MB] [--json] [--] <stripe_dir>\n");
}

void print_correct_usage() {
    std::printf(
        "Usage: cheetah correct [-t|--threads T] [--isa I] [--data-only]\n"
        "                       [-o <reassembled_file>] [--max-mem-mb MB] [--json] [--] <stripe_dir>\n");
}

void print_decode_usage() {
    std::printf(
        "Usage: cheetah decode [-t|--threads T] [--isa I] [--max-mem-mb MB] [--json]\n"
        "                      -o <out_file> [--] <stripe_dir>\n");
}

void print_selftest_usage() {
    std::printf("Usage: cheetah selftest [--full] [--json]\n");
}

// ============================================================================
// Subcommand 1: `cheetah info`
// ============================================================================

int cmd_info(int argc, char** argv) {
    bool has_k = false, has_r = false;
    uint32_t k = 0u, r = 0u, threads = 1u;
    uint64_t shard_bytes = 4096u;
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    bool json = false;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") {
            print_info_usage();
            return 0;
        } else if (arg == "--json") {
            json = true;
        } else if ((arg == "-k" || arg == "--k") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], k)) { std::fprintf(stderr, "error: invalid -k value\n"); return 1; }
            has_k = true;
        } else if ((arg == "-r" || arg == "--r") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], r)) { std::fprintf(stderr, "error: invalid -r value\n"); return 1; }
            has_r = true;
        } else if ((arg == "-s" || arg == "--shard-bytes") && i + 1 < argc) {
            if (!parse_byte_size_strict(argv[++i], shard_bytes) || !is_valid_shard_bytes(shard_bytes)) {
                std::fprintf(stderr, "error: invalid --shard-bytes (must be > 0, <= SIZE_MAX/4, and divisible by plan granularity)\n");
                return 1;
            }
        } else if (arg == "--engine" && i + 1 < argc) {
            if (!parse_engine_name(argv[++i], engine)) { std::fprintf(stderr, "error: unknown --engine value\n"); return 1; }
        } else if (arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa value\n"); return 1; }
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid --threads value\n"); return 1; }
        } else {
            std::fprintf(stderr, "error: unknown or incomplete option '%s'\n", argv[i]);
            return 1;
        }
    }

    const CheetahCpuIsa detected = cheetah_detected_isa();
    const std::vector<CheetahCpuIsa> supported = probe_supported_isas();
    const unsigned logical_cpus = std::thread::hardware_concurrency();

    const bool have_plan_query = has_k || has_r;
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(nullptr, &cheetah_plan_destroy);
    size_t enc_ws = 0u, ver_ws = 0u, cor_ws = 0u;
    bool ver_supported = false, cor_supported = false;
    if (have_plan_query) {
        if (!has_k || k == 0u || static_cast<uint64_t>(k) + static_cast<uint64_t>(r) > CHEETAH_MAX_SHARDS) {
            std::fprintf(stderr, "error: valid -k (> 0) and -r with k + r <= %u required\n", CHEETAH_MAX_SHARDS);
            return 1;
        }
        size_t sb_sz = 0u;
        if (!u64_to_size(shard_bytes, sb_sz)) {
            std::fprintf(stderr, "error: shard_bytes exceeds size_t\n");
            return 1;
        }
        CheetahOptions opts = cheetah_options_default();
        opts.engine = engine;
        opts.cpu_isa = isa;
        opts.num_threads = threads;
        CheetahPlan* raw_plan = nullptr;
        const CheetahResult cr = cli_plan_create(k, r, sb_sz, opts, &raw_plan);
        if (cr != CHEETAH_SUCCESS || !raw_plan) {
            std::fprintf(stderr, "error: cheetah_plan_create failed: %s (%d)\n",
                         cheetah_result_string(cr), static_cast<int>(cr));
            return 1;
        }
        plan.reset(raw_plan);
        (void)cheetah_plan_scratch_bytes(
            plan.get(), sb_sz, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &enc_ws);
        const CheetahResult v_rc =
            cheetah_plan_scratch_bytes(plan.get(), sb_sz, CHEETAH_OP_VERIFY, 0u, &ver_ws);
        const CheetahResult c_rc =
            cheetah_plan_scratch_bytes(plan.get(), sb_sz, CHEETAH_OP_CORRECT, 0u, &cor_ws);
        const CheetahEngine res_eng = cheetah_plan_engine(plan.get());
        const CheetahCpuIsa res_isa = cheetah_plan_isa(plan.get());
        const bool is_native_gfni =
            (res_isa == CHEETAH_ISA_AVX2_GFNI || res_isa == CHEETAH_ISA_AVX512_GFNI);
        const bool is_valid_zero_ws_verify =
            (r == 1u) ||
            (res_eng == CHEETAH_ENGINE_DIRECT &&
             (!is_native_gfni || (static_cast<uint64_t>(k) + r <= UINT64_C(256) || k <= 1024u)));
        ver_supported = (r > 0u) && (v_rc == CHEETAH_SUCCESS) && (ver_ws > 0u || is_valid_zero_ws_verify);
        cor_supported = (r > 0u) && (c_rc == CHEETAH_SUCCESS) && cor_ws > 0u;
    }

    if (json) {
        std::printf("{\n");
        std::printf("  \"version\": \"%u.%u.%u\",\n",
                    CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH);
        std::printf("  \"api_version\": %u,\n", CHEETAH_API_VERSION);
        std::printf("  \"has_shard_ec\": %s,\n", CHEETAH_HAS_SHARD_EC ? "true" : "false");
        std::printf("  \"detected_isa\": \"%s\",\n", json_escape(cheetah_isa_name(detected)).c_str());
        std::printf("  \"supported_isas\": [");
        for (size_t i = 0u; i < supported.size(); ++i) {
            std::printf("%s\"%s\"", i ? ", " : "", json_escape(cheetah_isa_name(supported[i])).c_str());
        }
        std::printf("],\n");
        std::printf("  \"logical_cpus\": %u,\n", logical_cpus);
        std::printf("  \"max_shards\": %u,\n", CHEETAH_MAX_SHARDS);
        std::printf("  \"alignment_bytes\": %zu,\n", cheetah_alignment());
        std::printf("  \"granularity_bytes\": %zu", (plan ? cheetah_plan_granularity(plan.get()) : size_t{1u}));
        if (plan) {
            std::printf(",\n  \"plan\": {\n");
            std::printf("    \"k\": %u,\n", cheetah_plan_original_count(plan.get()));
            std::printf("    \"r\": %u,\n", cheetah_plan_recovery_count(plan.get()));
            std::printf("    \"shard_bytes\": %" PRIu64 ",\n", shard_bytes);
            std::printf("    \"requested_engine\": \"%s\",\n", canonical_engine_cli_name(engine));
            std::printf("    \"resolved_engine\": \"%s\",\n",
                        json_escape(cheetah_engine_name(cheetah_plan_engine(plan.get()))).c_str());
            std::printf("    \"engine_detail\": \"%s\",\n",
                        json_escape(cheetah_plan_engine_detail(plan.get())).c_str());
            std::printf("    \"resolved_isa\": \"%s\",\n",
                        json_escape(cheetah_isa_name(cheetah_plan_isa(plan.get()))).c_str());
            std::printf("    \"threads\": %u,\n", cheetah_plan_num_threads(plan.get()));
            std::printf("    \"encode_decode_workspace_bytes\": %zu,\n", enc_ws);
            std::printf("    \"verify_supported\": %s,\n", ver_supported ? "true" : "false");
            std::printf("    \"verify_workspace_bytes\": %zu,\n", ver_ws);
            std::printf("    \"correct_supported\": %s,\n", cor_supported ? "true" : "false");
            std::printf("    \"correct_workspace_bytes\": %zu,\n", cor_ws);
            std::printf("    \"max_unknown_errors\": %u\n", cor_supported ? (r / 2u) : 0u);
            std::printf("  }\n");
        } else {
            std::printf("\n");
        }
        std::printf("}\n");
    } else {
        std::printf("Cheetah-RS v%u.%u.%u (API v%u, Shard-EC=%u)\n",
                    CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH,
                    CHEETAH_API_VERSION, CHEETAH_HAS_SHARD_EC);
        std::printf("  Detected ISA   : %s\n", cheetah_isa_name(detected));
        std::printf("  Supported ISAs :");
        for (CheetahCpuIsa s_isa : supported) {
            std::printf(" %s", cheetah_isa_name(s_isa));
        }
        std::printf("\n");
        std::printf("  Logical CPUs   : %u\n", logical_cpus);
        std::printf("  Max Shards     : %u (alignment=%zu B, granularity=%zu B)\n",
                    CHEETAH_MAX_SHARDS, cheetah_alignment(), (plan ? cheetah_plan_granularity(plan.get()) : size_t{1u}));
        if (plan) {
            std::printf("\nPlan (%u + %u, shard_bytes=%" PRIu64 "):\n", k, r, shard_bytes);
            std::printf("  Resolved Engine: %s (%s)\n",
                        cheetah_engine_name(cheetah_plan_engine(plan.get())),
                        cheetah_plan_engine_detail(plan.get()));
            std::printf("  Resolved ISA   : %s\n", cheetah_isa_name(cheetah_plan_isa(plan.get())));
            std::printf("  Threads        : %u\n", cheetah_plan_num_threads(plan.get()));
            std::printf("  Encode/Dec WS  : %zu bytes\n", enc_ws);
            std::printf("  Verify WS      : %s (%zu bytes)\n",
                        ver_supported ? "supported" : "unsupported", ver_ws);
            std::printf("  Locate/Corr WS : %s (%zu bytes, max unknown errors e <= %u)\n",
                        cor_supported ? "supported" : "unsupported",
                        cor_ws, cor_supported ? (r / 2u) : 0u);
        }
    }
    return 0;
}

// ============================================================================
// Subcommand 2: `cheetah bench`
// ============================================================================

struct BenchRow {
    std::string op;
    double median_ms = 0.0;
    double min_ms = 0.0;
    double gb_s = 0.0;
    double ratio_vs_enc = 0.0;
    size_t workspace_bytes = 0u;
    uint32_t errors = 0u;
    uint32_t erasures = 0u;
};

double compute_median_ms(std::vector<uint64_t>& ns_samples) {
    std::sort(ns_samples.begin(), ns_samples.end());
    const size_t n = ns_samples.size();
    if (n == 0u) return 0.0;
    const double ns = (n & 1u)
        ? static_cast<double>(ns_samples[n / 2u])
        : 0.5 * (static_cast<double>(ns_samples[n / 2u - 1u]) +
                 static_cast<double>(ns_samples[n / 2u]));
    return ns * 1e-6;
}

int cmd_bench(int argc, char** argv) {
    bool has_k = false, has_r = false, has_err = false, has_eras = false;
    uint32_t k = 0u, r = 0u, threads = 1u;
    uint64_t shard_bytes = 65536u;
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    std::string mode = "all";
    uint32_t err_cnt = 0u;
    uint32_t eras_cnt = 0u;
    uint32_t iters = 11u;
    uint32_t warmup = 3u;
    uint64_t max_mem_bytes = kCliDefaultMaxMemBytes;
    bool json = false, csv = false;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") { print_bench_usage(); return 0; }
        else if (arg == "--json") { json = true; }
        else if (arg == "--csv") { csv = true; }
        else if ((arg == "-k" || arg == "--k") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], k)) { std::fprintf(stderr, "error: invalid -k\n"); return 1; }
            has_k = true;
        } else if ((arg == "-r" || arg == "--r") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], r)) { std::fprintf(stderr, "error: invalid -r\n"); return 1; }
            has_r = true;
        } else if ((arg == "-s" || arg == "--shard-bytes") && i + 1 < argc) {
            if (!parse_byte_size_strict(argv[++i], shard_bytes) || !is_valid_shard_bytes(shard_bytes)) {
                std::fprintf(stderr, "error: invalid -s/--shard-bytes (must be > 0, <= SIZE_MAX/4, and divisible by plan granularity)\n");
                return 1;
            }
        } else if ((arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid -t\n"); return 1; }
        } else if (arg == "--engine" && i + 1 < argc) {
            if (!parse_engine_name(argv[++i], engine)) { std::fprintf(stderr, "error: unknown --engine\n"); return 1; }
        } else if (arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa\n"); return 1; }
        } else if (arg == "--mode" && i + 1 < argc) {
            mode = to_lower_ascii(argv[++i]);
        } else if ((arg == "-e" || arg == "--errors") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], err_cnt)) { std::fprintf(stderr, "error: invalid -e/--errors\n"); return 1; }
            has_err = true;
        } else if (arg == "--erasures" && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], eras_cnt)) { std::fprintf(stderr, "error: invalid --erasures\n"); return 1; }
            has_eras = true;
        } else if (arg == "--iters" && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], iters) || iters == 0u || iters > 100000u) {
                std::fprintf(stderr, "error: --iters must be in [1, 100000]\n");
                return 1;
            }
        } else if (arg == "--warmup" && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], warmup) || warmup > 10000u) {
                std::fprintf(stderr, "error: --warmup must be in [0, 10000]\n");
                return 1;
            }
        } else if (arg == "--max-mem-mb" && i + 1 < argc) {
            uint64_t mb = 0u;
            if (!parse_u64_strict(argv[++i], mb) || mb == 0u ||
                !checked_mul_u64(mb, UINT64_C(1024) * UINT64_C(1024), max_mem_bytes)) {
                std::fprintf(stderr, "error: invalid --max-mem-mb\n");
                return 1;
            }
        } else {
            std::fprintf(stderr, "error: unknown or incomplete option '%s'\n", argv[i]);
            return 1;
        }
    }

    if (json && csv) { std::fprintf(stderr, "error: --json and --csv are mutually exclusive\n"); return 1; }
    if (!has_k || !has_r || k == 0u ||
        static_cast<uint64_t>(k) + static_cast<uint64_t>(r) > CHEETAH_MAX_SHARDS) {
        std::fprintf(stderr, "error: bench requires -k (> 0) and -r with k + r <= %u\n", CHEETAH_MAX_SHARDS);
        return 1;
    }
    if (mode != "all" && mode != "encode" && mode != "decode" &&
        mode != "verify" && mode != "locate" && mode != "correct") {
        std::fprintf(stderr, "error: invalid --mode '%s'\n", mode.c_str());
        return 1;
    }
    if (!has_err) {
        err_cnt = (r >= 2u && eras_cnt + 2u <= r) ? 1u : 0u;
    }

    size_t sb_sz = 0u;
    if (!u64_to_size(shard_bytes, sb_sz)) {
        std::fprintf(stderr, "error: shard_bytes exceeds size_t\n");
        return 1;
    }

    const uint64_t n_shards = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
    uint64_t orig_bytes_u64 = 0u, rec_bytes_u64 = 0u, total_slab_u64 = 0u, plan_mem_bytes = 0u;
    uint64_t samples_bytes_u64 = 0u, base_mem_u64 = 0u;
    if (!checked_mul_u64(k, shard_bytes, orig_bytes_u64) ||
        !checked_mul_u64(r, shard_bytes, rec_bytes_u64) ||
        !checked_mul_u64(n_shards, shard_bytes, total_slab_u64) ||
        !estimate_plan_mem_bytes(k, r, engine, plan_mem_bytes) ||
        !checked_mul_u64(iters, sizeof(uint64_t), samples_bytes_u64) ||
        !checked_add_u64(total_slab_u64, plan_mem_bytes, base_mem_u64) ||
        !checked_add_u64(base_mem_u64, samples_bytes_u64, base_mem_u64)) {
        std::fprintf(stderr, "error: benchmark stripe size overflows\n");
        return 1;
    }
    if (base_mem_u64 > max_mem_bytes) {
        std::fprintf(stderr,
                     "error: benchmark plan + stripe memory (%" PRIu64 " B) exceeds --max-mem-mb cap (%" PRIu64 " B)\n",
                     base_mem_u64, max_mem_bytes);
        return 1;
    }

    CheetahOptions opts = cheetah_options_default();
    opts.engine = engine;
    opts.cpu_isa = isa;
    opts.num_threads = threads;
    CheetahPlan* raw_plan = nullptr;
    const CheetahResult cr = cli_plan_create(k, r, sb_sz, opts, &raw_plan);
    if (cr != CHEETAH_SUCCESS || !raw_plan) {
        std::fprintf(stderr, "error: cheetah_plan_create failed: %s (%d)\n",
                     cheetah_result_string(cr), static_cast<int>(cr));
        return 1;
    }
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(raw_plan, &cheetah_plan_destroy);

    const CheetahEngine res_eng = cheetah_plan_engine(plan.get());
    const size_t enc_wsb = cli_scratch_or_zero(plan.get(), sb_sz, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
    const size_t ver_wsb = cli_scratch_or_zero(plan.get(), sb_sz, CHEETAH_OP_VERIFY);
    const size_t cor_wsb = cli_scratch_or_zero(plan.get(), sb_sz, CHEETAH_OP_CORRECT);
    const bool cor_supported = (r > 0u) && cor_wsb > 0u;

    const bool want_enc = (mode == "all" || mode == "encode");
    const bool want_dec = (mode == "all" || mode == "decode");
    const bool want_ver = (mode == "all" || mode == "verify");
    const bool want_loc = (mode == "all" || mode == "locate");
    const bool want_cor = (mode == "all" || mode == "correct");

    if ((mode == "verify" || mode == "decode") && r == 0u) {
        std::fprintf(stderr, "error: mode '%s' requires r > 0\n", mode.c_str());
        return 1;
    }
    if ((mode == "locate" || mode == "correct") && !cor_supported) {
        std::fprintf(stderr, "error: mode '%s' is unsupported for engine %s (r=%u)\n",
                     mode.c_str(), cheetah_engine_name(res_eng), r);
        return 1;
    }
    // Strictly validate explicit --erasures / -e instead of silently clamping, ignoring, or substituting!
    if (r == 0u) {
        if (has_eras && eras_cnt > 0u) {
            std::fprintf(stderr, "error: --erasures > 0 requires r > 0\n");
            return 1;
        }
        if (has_err && err_cnt > 0u) {
            std::fprintf(stderr, "error: -e/--errors > 0 requires r > 0\n");
            return 1;
        }
    }
    if (has_eras && want_dec && r > 0u) {
        if (eras_cnt == 0u || eras_cnt > r || eras_cnt > k) {
            std::fprintf(stderr,
                         "error: --erasures must be in [1, min(k, r)] when decode is enabled "
                         "(use --mode locate or --mode correct for 0 erasures)\n");
            return 1;
        }
    }
    if ((want_loc || want_cor) && (has_err || has_eras || mode == "locate" || mode == "correct")) {
        const uint64_t rad = UINT64_C(2) * static_cast<uint64_t>(err_cnt) + static_cast<uint64_t>(eras_cnt);
        if (cor_supported && rad > r) {
            std::fprintf(stderr, "error: 2*errors + erasures (%" PRIu64 ") exceeds r (%u)\n", rad, r);
            return 1;
        }
        if (static_cast<uint64_t>(err_cnt) + static_cast<uint64_t>(eras_cnt) > n_shards) {
            std::fprintf(stderr, "error: errors + erasures exceeds k + r\n");
            return 1;
        }
    }

    const uint32_t d_lost = (want_dec && r > 0u)
        ? (has_eras ? eras_cnt : std::min(k, r))
        : 0u;

    // Account for FULL peak per-phase RAM (plan + slabs + workspace + decode/error scratch) vs --max-mem-mb!
    auto check_phase_budget = [&](uint64_t extra_bytes, const char* phase_name) -> bool {
        uint64_t peak = 0u;
        if (!checked_add_u64(base_mem_u64, extra_bytes, peak) || peak > max_mem_bytes) {
            std::fprintf(stderr,
                         "error: %s peak memory (%" PRIu64 " B) exceeds --max-mem-mb cap (%" PRIu64 " B)\n",
                         phase_name, peak, max_mem_bytes);
            return false;
        }
        return true;
    };

    uint64_t dec_out_u64 = 0u, dec_extra = 0u;
    if (!checked_mul_u64(d_lost, shard_bytes, dec_out_u64) ||
        !checked_add_u64(static_cast<uint64_t>(enc_wsb), dec_out_u64, dec_extra)) {
        std::fprintf(stderr, "error: benchmark memory calculation overflows\n");
        return 1;
    }
    if (!check_phase_budget(static_cast<uint64_t>(enc_wsb), "encode")) return 1;
    if (want_dec && r > 0u && !check_phase_budget(dec_extra, "decode")) return 1;
    if (want_ver && r > 0u && !check_phase_budget(static_cast<uint64_t>(ver_wsb), "verify")) return 1;

    uint64_t err_snap_u64 = 0u, eras_out_u64 = 0u, cor_scratch_u64 = 0u, cor_extra = 0u;
    if ((want_loc || want_cor) && cor_supported) {
        if (!checked_mul_u64(UINT64_C(2) * static_cast<uint64_t>(err_cnt), shard_bytes, err_snap_u64) ||
            !checked_mul_u64(static_cast<uint64_t>(eras_cnt), shard_bytes, eras_out_u64) ||
            !checked_add_u64(err_snap_u64, eras_out_u64, cor_scratch_u64) ||
            !checked_add_u64(cor_scratch_u64, static_cast<uint64_t>(r) * sizeof(uint32_t), cor_scratch_u64) ||
            !checked_add_u64(static_cast<uint64_t>(cor_wsb), cor_scratch_u64, cor_extra)) {
            std::fprintf(stderr, "error: correction benchmark memory calculation overflows\n");
            return 1;
        }
        if (!check_phase_budget(cor_extra, "locate/correct")) return 1;
    }

    size_t orig_slab_sz = 0u, rec_slab_sz = 0u;
    if (!u64_to_size(orig_bytes_u64, orig_slab_sz) || !u64_to_size(rec_bytes_u64, rec_slab_sz)) {
        std::fprintf(stderr, "error: buffer allocation size exceeds size_t\n");
        return 1;
    }

    cheetah::AlignedBuffer orig_slab(orig_slab_sz);
    cheetah::AlignedBuffer rec_slab(rec_slab_sz);
    fill_deterministic(orig_slab.data(), orig_slab_sz, UINT64_C(0xC4EE7A4B0001));

    std::vector<const void*> c_orig(k);
    std::vector<void*> m_orig(k);
    for (uint32_t i = 0u; i < k; ++i) {
        m_orig[i] = orig_slab.data() + static_cast<size_t>(i) * sb_sz;
        c_orig[i] = m_orig[i];
    }
    std::vector<const void*> c_rec(r);
    std::vector<void*> m_rec(r);
    for (uint32_t j = 0u; j < r; ++j) {
        m_rec[j] = rec_slab.data() + static_cast<size_t>(j) * sb_sz;
        c_rec[j] = m_rec[j];
    }

    CliStageBuffers bench_stage(static_cast<size_t>(k) + r);
    const double payload_gb = static_cast<double>(orig_bytes_u64) * 1e-9;
    std::vector<BenchRow> rows;
    double enc_median_ms = 0.0;

    auto finish_row = [&](const std::string& op,
                          std::vector<uint64_t>& samples,
                          size_t ws_bytes,
                          uint32_t e_used,
                          uint32_t s_used) {
        BenchRow row{};
        row.op = op;
        row.median_ms = compute_median_ms(samples);
        row.min_ms = static_cast<double>(samples.front()) * 1e-6;
        row.gb_s = (row.median_ms > 0.0) ? (payload_gb / (row.median_ms * 1e-3)) : 0.0;
        row.workspace_bytes = ws_bytes;
        row.errors = e_used;
        row.erasures = s_used;
        if (op == "encode") {
            enc_median_ms = row.median_ms;
            row.ratio_vs_enc = 1.0;
        } else if (enc_median_ms > 0.0) {
            row.ratio_vs_enc = row.median_ms / enc_median_ms;
        }
        rows.push_back(std::move(row));
    };

    // Phase 1 & 2: Encode + Decode (release enc_ws before verify/correct so workspaces never coexist!)
    {
        cheetah::AlignedBuffer enc_ws(enc_wsb);
        const CheetahResult init_st = cheetah_plan_encode(
            plan.get(), sb_sz, c_orig.data(), r ? m_rec.data() : nullptr,
            enc_ws.data(), enc_ws.size());
        if (init_st != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "error: initial encode failed: %s\n", cheetah_result_string(init_st));
            return 1;
        }

        if (want_enc) {
            for (uint32_t w = 0u; w < warmup; ++w) {
                if (cheetah_plan_encode(plan.get(), sb_sz, c_orig.data(), r ? m_rec.data() : nullptr,
                                        enc_ws.data(), enc_ws.size()) != CHEETAH_SUCCESS) {
                    std::fprintf(stderr, "error: encode failed\n");
                    return 1;
                }
            }
            std::vector<uint64_t> samples(iters);
            for (uint32_t it = 0u; it < iters; ++it) {
                const uint64_t t0 = monotonic_ns();
                const CheetahResult st = cheetah_plan_encode(
                    plan.get(), sb_sz, c_orig.data(), r ? m_rec.data() : nullptr,
                    enc_ws.data(), enc_ws.size());
                const uint64_t t1 = monotonic_ns();
                if (st != CHEETAH_SUCCESS) {
                    std::fprintf(stderr, "error: encode failed: %s\n", cheetah_result_string(st));
                    return 1;
                }
                samples[it] = t1 - t0;
            }
            finish_row("encode", samples, enc_wsb, 0u, 0u);
        }

        if (want_dec && r > 0u) {
            size_t out_slab_sz = 0u;
            if (!u64_to_size(dec_out_u64, out_slab_sz)) {
                std::fprintf(stderr, "error: decode output buffer size exceeds size_t\n");
                return 1;
            }
            cheetah::AlignedBuffer out_slab(out_slab_sz);
            std::vector<const void*> dec_orig = c_orig;
            std::vector<void*> rec_out(k, nullptr);
            for (uint32_t i = 0u; i < d_lost; ++i) {
                dec_orig[i] = nullptr;
                rec_out[i] = out_slab.data() + static_cast<size_t>(i) * sb_sz;
            }
            const CheetahResult cert_st = cli_plan_decode_staged(plan.get(), sb_sz, dec_orig.data(), c_rec.data(), rec_out.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, enc_ws.data(), enc_ws.size(), bench_stage);
            if (cert_st != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "error: decode certification failed: %s\n",
                             cheetah_result_string(cert_st));
                return 1;
            }
            for (uint32_t i = 0u; i < d_lost; ++i) {
                if (std::memcmp(rec_out[i], c_orig[i], sb_sz) != 0) {
                    std::fprintf(stderr, "error: decode bit-exact check failed at shard %u\n", i);
                    return 1;
                }
            }
            for (uint32_t w = 0u; w < warmup; ++w) {
                if (cli_plan_decode_staged(plan.get(), sb_sz, dec_orig.data(), c_rec.data(), rec_out.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, enc_ws.data(), enc_ws.size(), bench_stage) != CHEETAH_SUCCESS) {
                    std::fprintf(stderr, "error: decode failed\n");
                    return 1;
                }
            }
            std::vector<uint64_t> samples(iters);
            for (uint32_t it = 0u; it < iters; ++it) {
                const uint64_t t0 = monotonic_ns();
                const CheetahResult st = cli_plan_decode_staged(plan.get(), sb_sz, dec_orig.data(), c_rec.data(), rec_out.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, enc_ws.data(), enc_ws.size(), bench_stage);
                const uint64_t t1 = monotonic_ns();
                if (st != CHEETAH_SUCCESS) {
                    std::fprintf(stderr, "error: decode failed: %s\n", cheetah_result_string(st));
                    return 1;
                }
                samples[it] = t1 - t0;
            }
            finish_row("decode", samples, enc_wsb, 0u, d_lost);
        }
    }  // enc_ws & out_slab freed here!

    // Phase 3: Fused Verify (clean)
    if (want_ver && r > 0u) {
        cheetah::AlignedBuffer ver_ws(ver_wsb);
        bool ver_ok = false;
        if (cli_plan_verify(plan.get(), sb_sz, c_orig.data(), c_rec.data(),
                            ver_ws.data(), ver_ws.size(), ver_ok) != CHEETAH_SUCCESS || !ver_ok) {
            std::fprintf(stderr, "error: verify certification failed on clean stripe\n");
            return 1;
        }
        for (uint32_t w = 0u; w < warmup; ++w) {
            if (cli_plan_verify(plan.get(), sb_sz, c_orig.data(), c_rec.data(),
                                ver_ws.data(), ver_ws.size(), ver_ok) != CHEETAH_SUCCESS || !ver_ok) {
                std::fprintf(stderr, "error: verify failed\n");
                return 1;
            }
        }
        std::vector<uint64_t> samples(iters);
        for (uint32_t it = 0u; it < iters; ++it) {
            const uint64_t t0 = monotonic_ns();
            const CheetahResult st = cli_plan_verify(
                plan.get(), sb_sz, c_orig.data(), c_rec.data(), ver_ws.data(), ver_ws.size(), ver_ok);
            const uint64_t t1 = monotonic_ns();
            if (st != CHEETAH_SUCCESS || !ver_ok) {
                std::fprintf(stderr, "error: verify failed: %s\n",
                             (st != CHEETAH_SUCCESS) ? cheetah_result_string(st) : "PARITY_MISMATCH");
                return 1;
            }
            samples[it] = t1 - t0;
        }
        finish_row("verify", samples, ver_wsb, 0u, 0u);
    }

    // Phase 4 & 5: Shard-EC Locate + Correct
    if ((want_loc || want_cor) && cor_supported) {
        cheetah::AlignedBuffer cor_ws(cor_wsb);
        std::vector<uint32_t> err_idx_buf(r, 0u);

        if (mode == "all") {
            CheetahErrorReport rep = cheetah::make_error_report(err_idx_buf.data(), r);
            if (cli_plan_correct_staged(plan.get(), sb_sz, m_orig.data(), m_rec.data(),
                                        nullptr, nullptr, CHEETAH_CORRECT_ALL,
                                        &rep, cor_ws.data(), cor_ws.size(), bench_stage) != CHEETAH_SUCCESS ||
                rep.num_errors != 0u || rep.num_erasures != 0u) {
                std::fprintf(stderr, "error: clean correct certification failed\n");
                return 1;
            }
            for (uint32_t w = 0u; w < warmup; ++w) {
                rep = cheetah::make_error_report(err_idx_buf.data(), r);
                (void)cli_plan_correct_staged(plan.get(), sb_sz, m_orig.data(), m_rec.data(),
                                              nullptr, nullptr, CHEETAH_CORRECT_ALL,
                                              &rep, cor_ws.data(), cor_ws.size(), bench_stage);
            }
            std::vector<uint64_t> samples(iters);
            for (uint32_t it = 0u; it < iters; ++it) {
                rep = cheetah::make_error_report(err_idx_buf.data(), r);
                const uint64_t t0 = monotonic_ns();
                const CheetahResult st = cli_plan_correct_staged(
                    plan.get(), sb_sz, m_orig.data(), m_rec.data(),
                    nullptr, nullptr, CHEETAH_CORRECT_ALL,
                    &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                const uint64_t t1 = monotonic_ns();
                if (st != CHEETAH_SUCCESS) {
                    std::fprintf(stderr, "error: clean correct failed: %s\n", cheetah_result_string(st));
                    return 1;
                }
                samples[it] = t1 - t0;
            }
            finish_row("correct_clean", samples, cor_wsb, 0u, 0u);
        }

        const uint64_t rad = UINT64_C(2) * static_cast<uint64_t>(err_cnt) + static_cast<uint64_t>(eras_cnt);
        if (rad <= r && (mode != "all" || err_cnt > 0u || eras_cnt > 0u)) {
            const uint32_t s_d = std::min(eras_cnt, k);
            const uint32_t s_p = eras_cnt - s_d;
            std::vector<uint32_t> corrupted_pos;
            corrupted_pos.reserve(err_cnt);
            for (uint32_t i = s_d; i < k && corrupted_pos.size() < err_cnt; ++i) corrupted_pos.push_back(i);
            for (uint32_t j = s_p; j < r && corrupted_pos.size() < err_cnt; ++j) corrupted_pos.push_back(k + j);
            std::sort(corrupted_pos.begin(), corrupted_pos.end());

            uint64_t work_err_u64 = 0u;
            size_t work_err_sz = 0u, work_out_sz = 0u;
            if (!checked_mul_u64(err_cnt, shard_bytes, work_err_u64) ||
                !u64_to_size(work_err_u64, work_err_sz) ||
                !u64_to_size(eras_out_u64, work_out_sz)) {
                std::fprintf(stderr, "error: benchmark error buffer overflow\n");
                return 1;
            }
            cheetah::AlignedBuffer corrupt_work(work_err_sz);
            cheetah::AlignedBuffer corrupt_snap(work_err_sz);
            cheetah::AlignedBuffer erased_out(work_out_sz);

            std::vector<void*> work_orig = m_orig;
            std::vector<void*> work_rec = m_rec;
            std::vector<void*> out_orig_ptrs(k, nullptr);
            std::vector<void*> out_rec_ptrs(r, nullptr);

            for (uint32_t i = 0u; i < s_d; ++i) {
                work_orig[i] = nullptr;
                out_orig_ptrs[i] = erased_out.data() + static_cast<size_t>(i) * sb_sz;
            }
            for (uint32_t j = 0u; j < s_p; ++j) {
                work_rec[j] = nullptr;
                out_rec_ptrs[j] = erased_out.data() + static_cast<size_t>(s_d + j) * sb_sz;
            }
            for (size_t idx = 0u; idx < corrupted_pos.size(); ++idx) {
                const uint32_t pos = corrupted_pos[idx];
                const uint8_t* clean_src = (pos < k)
                    ? static_cast<const uint8_t*>(c_orig[pos])
                    : static_cast<const uint8_t*>(c_rec[pos - k]);
                uint8_t* snap = corrupt_snap.data() + idx * sb_sz;
                uint8_t* work = corrupt_work.data() + idx * sb_sz;
                std::memcpy(snap, clean_src, sb_sz);
                // Strictly nonzero mask in [1, 255] for EVERY corruption index `idx`.
                const uint8_t mask = static_cast<uint8_t>(1u + ((idx * 73u + 0xA5u) % 255u));
                for (size_t b = 0u; b < sb_sz; b += 64u) {
                    snap[b] ^= mask;
                }
                std::memcpy(work, snap, sb_sz);
                if (pos < k) work_orig[pos] = work;
                else work_rec[pos - k] = work;
            }

            std::vector<const void*> loc_orig(k), loc_rec(r);
            for (uint32_t i = 0u; i < k; ++i) loc_orig[i] = work_orig[i];
            for (uint32_t j = 0u; j < r; ++j) loc_rec[j] = work_rec[j];

            if (want_loc) {
                CheetahErrorReport rep = cheetah::make_error_report(err_idx_buf.data(), r);
                const CheetahResult st = cli_plan_locate_staged(
                    plan.get(), sb_sz, loc_orig.data(), loc_rec.data(),
                    &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                if (st != CHEETAH_SUCCESS || rep.num_errors != err_cnt || rep.num_erasures != eras_cnt) {
                    std::fprintf(stderr, "error: locate certification failed: %s (e=%u/%u s=%u/%u)\n",
                                 cheetah_result_string(st), rep.num_errors, err_cnt, rep.num_erasures, eras_cnt);
                    return 1;
                }
                for (size_t idx = 0u; idx < corrupted_pos.size(); ++idx) {
                    if (err_idx_buf[idx] != corrupted_pos[idx]) {
                        std::fprintf(stderr, "error: locate index mismatch at %zu\n", idx);
                        return 1;
                    }
                }
                for (uint32_t w = 0u; w < warmup; ++w) {
                    rep = cheetah::make_error_report(err_idx_buf.data(), r);
                    (void)cli_plan_locate_staged(plan.get(), sb_sz, loc_orig.data(), loc_rec.data(),
                                                 &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                }
                std::vector<uint64_t> samples(iters);
                for (uint32_t it = 0u; it < iters; ++it) {
                    rep = cheetah::make_error_report(err_idx_buf.data(), r);
                    const uint64_t t0 = monotonic_ns();
                    const CheetahResult rst = cli_plan_locate_staged(
                        plan.get(), sb_sz, loc_orig.data(), loc_rec.data(),
                        &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                    const uint64_t t1 = monotonic_ns();
                    if (rst != CHEETAH_SUCCESS) {
                        std::fprintf(stderr, "error: locate failed: %s\n", cheetah_result_string(rst));
                        return 1;
                    }
                    samples[it] = t1 - t0;
                }
                finish_row("locate", samples, cor_wsb, err_cnt, eras_cnt);
            }

            if (want_cor) {
                auto reset_corrupt = [&]() {
                    if (work_err_sz > 0u) std::memcpy(corrupt_work.data(), corrupt_snap.data(), work_err_sz);
                    if (work_out_sz > 0u) std::memset(erased_out.data(), 0, work_out_sz);
                };
                reset_corrupt();
                CheetahErrorReport rep = cheetah::make_error_report(err_idx_buf.data(), r);
                const CheetahResult st = cli_plan_correct_staged(
                    plan.get(), sb_sz, work_orig.data(), work_rec.data(),
                    s_d ? out_orig_ptrs.data() : nullptr,
                    s_p ? out_rec_ptrs.data() : nullptr,
                    CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                if (st != CHEETAH_SUCCESS || rep.num_errors != err_cnt || rep.num_erasures != eras_cnt) {
                    std::fprintf(stderr, "error: correct certification failed: %s\n",
                                 cheetah_result_string(st));
                    return 1;
                }
                for (size_t idx = 0u; idx < corrupted_pos.size(); ++idx) {
                    const uint32_t pos = corrupted_pos[idx];
                    const void* expected = (pos < k) ? c_orig[pos] : c_rec[pos - k];
                    if (std::memcmp(corrupt_work.data() + idx * sb_sz, expected, sb_sz) != 0) {
                        std::fprintf(stderr, "error: repaired shard %u mismatch\n", pos);
                        return 1;
                    }
                }
                for (uint32_t i = 0u; i < s_d; ++i) {
                    if (std::memcmp(out_orig_ptrs[i], c_orig[i], sb_sz) != 0) {
                        std::fprintf(stderr, "error: recovered erased data %u mismatch\n", i);
                        return 1;
                    }
                }
                for (uint32_t j = 0u; j < s_p; ++j) {
                    if (std::memcmp(out_rec_ptrs[j], c_rec[j], sb_sz) != 0) {
                        std::fprintf(stderr, "error: recovered erased parity %u mismatch\n", j);
                        return 1;
                    }
                }
                for (uint32_t w = 0u; w < warmup; ++w) {
                    reset_corrupt();
                    rep = cheetah::make_error_report(err_idx_buf.data(), r);
                    (void)cli_plan_correct_staged(
                        plan.get(), sb_sz, work_orig.data(), work_rec.data(),
                        s_d ? out_orig_ptrs.data() : nullptr,
                        s_p ? out_rec_ptrs.data() : nullptr,
                        CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                }
                std::vector<uint64_t> samples(iters);
                for (uint32_t it = 0u; it < iters; ++it) {
                    reset_corrupt();
                    rep = cheetah::make_error_report(err_idx_buf.data(), r);
                    const uint64_t t0 = monotonic_ns();
                    const CheetahResult rst = cli_plan_correct_staged(
                        plan.get(), sb_sz, work_orig.data(), work_rec.data(),
                        s_d ? out_orig_ptrs.data() : nullptr,
                        s_p ? out_rec_ptrs.data() : nullptr,
                        CHEETAH_CORRECT_ALL, &rep, cor_ws.data(), cor_ws.size(), bench_stage);
                    const uint64_t t1 = monotonic_ns();
                    if (rst != CHEETAH_SUCCESS) {
                        std::fprintf(stderr, "error: correct failed: %s\n", cheetah_result_string(rst));
                        return 1;
                    }
                    samples[it] = t1 - t0;
                }
                finish_row("correct", samples, cor_wsb, err_cnt, eras_cnt);
            }
        }
    }

    if (json) {
        std::printf("{\n");
        std::printf("  \"version\": \"%u.%u.%u\",\n",
                    CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH);
        std::printf("  \"k\": %u,\n  \"r\": %u,\n  \"shard_bytes\": %" PRIu64 ",\n", k, r, shard_bytes);
        std::printf("  \"payload_bytes\": %" PRIu64 ",\n", orig_bytes_u64);
        std::printf("  \"engine\": \"%s\",\n", json_escape(cheetah_engine_name(res_eng)).c_str());
        std::printf("  \"engine_detail\": \"%s\",\n", json_escape(cheetah_plan_engine_detail(plan.get())).c_str());
        std::printf("  \"isa\": \"%s\",\n", json_escape(cheetah_isa_name(cheetah_plan_isa(plan.get()))).c_str());
        std::printf("  \"threads\": %u,\n  \"iters\": %u,\n  \"warmup\": %u,\n",
                    cheetah_plan_num_threads(plan.get()), iters, warmup);
        std::printf("  \"results\": [\n");
        for (size_t i = 0u; i < rows.size(); ++i) {
            const auto& row = rows[i];
            std::printf(
                "    {\"op\": \"%s\", \"errors\": %u, \"erasures\": %u, "
                "\"median_ms\": %.6f, \"min_ms\": %.6f, \"gb_s\": %.4f, "
                "\"ratio_vs_encode\": %.4f, \"workspace_bytes\": %zu}%s\n",
                row.op.c_str(), row.errors, row.erasures,
                row.median_ms, row.min_ms, row.gb_s, row.ratio_vs_enc,
                row.workspace_bytes, (i + 1u < rows.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else if (csv) {
        std::printf("k,r,shard_bytes,engine,isa,threads,op,errors,erasures,median_ms,min_ms,gb_s,ratio_vs_encode,workspace_bytes\n");
        for (const auto& row : rows) {
            std::printf("%u,%u,%" PRIu64 ",%s,%s,%u,%s,%u,%u,%.6f,%.6f,%.4f,%.4f,%zu\n",
                        k, r, shard_bytes,
                        cheetah_engine_name(res_eng),
                        cheetah_isa_name(cheetah_plan_isa(plan.get())),
                        cheetah_plan_num_threads(plan.get()),
                        row.op.c_str(), row.errors, row.erasures,
                        row.median_ms, row.min_ms, row.gb_s, row.ratio_vs_enc,
                        row.workspace_bytes);
        }
    } else {
        std::printf("Cheetah-RS Bench: %u+%u, shard=%" PRIu64 " B (payload=%.2f MiB), "
                    "engine=%s (%s), isa=%s, threads=%u, iters=%u\n",
                    k, r, shard_bytes, static_cast<double>(orig_bytes_u64) / (1024.0 * 1024.0),
                    cheetah_engine_name(res_eng), cheetah_plan_engine_detail(plan.get()),
                    cheetah_isa_name(cheetah_plan_isa(plan.get())),
                    cheetah_plan_num_threads(plan.get()), iters);
        std::printf("%-14s %4s %4s %11s %11s %10s %9s %14s\n",
                    "Operation", "Err", "Era", "Median(ms)", "Min(ms)", "SI GB/s", "vs Enc", "Workspace(B)");
        for (const auto& row : rows) {
            char ratio_buf[24];
            if (row.ratio_vs_enc > 0.0) std::snprintf(ratio_buf, sizeof(ratio_buf), "%.2fx", row.ratio_vs_enc);
            else std::snprintf(ratio_buf, sizeof(ratio_buf), "-");
            std::printf("%-14s %4u %4u %11.4f %11.4f %10.2f %9s %14zu\n",
                        row.op.c_str(), row.errors, row.erasures,
                        row.median_ms, row.min_ms, row.gb_s, ratio_buf, row.workspace_bytes);
        }
    }
    return 0;
}

// ============================================================================
// Subcommand 3: `cheetah encode` (Direct-Into-Slab Read, Dirty-Dir Guard, Staged Commit)
// ============================================================================

int cmd_encode(int argc, char** argv) {
    bool has_k = false, has_r = false, has_sb = false;
    uint32_t k = 0u, r = 0u, threads = 1u;
    uint64_t shard_bytes = 0u;
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    uint64_t max_mem_bytes = kCliDefaultMaxMemBytes;
    bool force = false;
    bool json = false;
    bool end_opts = false;
    fs::path input_file;
    fs::path out_dir;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_opts && arg == "--") { end_opts = true; continue; }
        if (!end_opts && (arg == "-h" || arg == "--help")) { print_encode_usage(); return 0; }
        else if (!end_opts && arg == "--json") { json = true; }
        else if (!end_opts && (arg == "-f" || arg == "--force")) { force = true; }
        else if (!end_opts && (arg == "-k" || arg == "--k") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], k)) { std::fprintf(stderr, "error: invalid -k\n"); return 1; }
            has_k = true;
        } else if (!end_opts && (arg == "-r" || arg == "--r") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], r)) { std::fprintf(stderr, "error: invalid -r\n"); return 1; }
            has_r = true;
        } else if (!end_opts && (arg == "-s" || arg == "--shard-bytes") && i + 1 < argc) {
            if (!parse_byte_size_strict(argv[++i], shard_bytes) || !is_valid_shard_bytes(shard_bytes)) {
                std::fprintf(stderr, "error: invalid -s/--shard-bytes (must be > 0, <= SIZE_MAX/4, and divisible by plan granularity)\n");
                return 1;
            }
            has_sb = true;
        } else if (!end_opts && (arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid -t\n"); return 1; }
        } else if (!end_opts && arg == "--engine" && i + 1 < argc) {
            if (!parse_engine_name(argv[++i], engine)) { std::fprintf(stderr, "error: unknown --engine\n"); return 1; }
        } else if (!end_opts && arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa\n"); return 1; }
        } else if (!end_opts && arg == "--max-mem-mb" && i + 1 < argc) {
            uint64_t mb = 0u;
            if (!parse_u64_strict(argv[++i], mb) || mb == 0u ||
                !checked_mul_u64(mb, UINT64_C(1024) * UINT64_C(1024), max_mem_bytes)) {
                std::fprintf(stderr, "error: invalid --max-mem-mb\n");
                return 1;
            }
        } else if (!end_opts && (arg == "-o" || arg == "--out-dir") && i + 1 < argc) {
            out_dir = path_from_utf8(argv[++i]);
        } else if ((end_opts || (!arg.empty() && arg[0] != '-')) && input_file.empty()) {
            input_file = path_from_utf8(argv[i]);
        } else {
            std::fprintf(stderr, "error: unexpected option or argument '%s'\n", argv[i]);
            return 1;
        }
    }

    if (!has_k || !has_r || input_file.empty() || out_dir.empty()) {
        print_encode_usage();
        return 1;
    }
    const uint64_t total_shards = static_cast<uint64_t>(k) + static_cast<uint64_t>(r);
    if (k == 0u || total_shards > kCliFileMaxShards) {
        std::fprintf(stderr, "error: file encode requires k > 0 and k + r <= %u\n", kCliFileMaxShards);
        return 1;
    }

    // Check output directory before doing work: refuse symlinks/files and dirty stripe dirs unless --force!
    std::error_code ec;
    const fs::file_status dir_st = fs::symlink_status(out_dir, ec);
    bool dir_existed = false;
    std::vector<fs::path> existing_stripe_files;
    if (!ec && fs::exists(dir_st)) {
        if (fs::is_symlink(dir_st) || !fs::is_directory(dir_st)) {
            std::fprintf(stderr, "error: output path exists and is not a regular directory: %s\n",
                         path_to_utf8(out_dir).c_str());
            return 1;
        }
        dir_existed = true;
        fs::directory_iterator it(out_dir, ec);
        if (ec) {
            std::fprintf(stderr, "error: failed to scan output directory %s: %s\n",
                         path_to_utf8(out_dir).c_str(), ec.message().c_str());
            return 1;
        }
        for (const fs::directory_iterator end_it; it != end_it; it.increment(ec)) {
            if (ec) {
                std::fprintf(stderr, "error: failed to scan output directory %s: %s\n",
                             path_to_utf8(out_dir).c_str(), ec.message().c_str());
                return 1;
            }
            const std::string fname = path_to_utf8(it->path().filename());
            if (is_stripe_shard_filename(fname)) {
                existing_stripe_files.push_back(it->path());
            }
        }
        if (ec) {
            std::fprintf(stderr, "error: failed to scan output directory %s: %s\n",
                         path_to_utf8(out_dir).c_str(), ec.message().c_str());
            return 1;
        }
        if (!existing_stripe_files.empty() && !force) {
            std::fprintf(stderr,
                         "error: output directory '%s' already contains stripe files; pass --force (-f) to overwrite\n",
                         path_to_utf8(out_dir).c_str());
            return 1;
        }
    }

    // Open input file ONCE (non-blocking O_NOFOLLOW) so fstat & read share the exact handle!
    std::string io_err;
    uint64_t orig_len = 0u;
#if !defined(_WIN32)
    ScopedFd in_fd;
    const ReadFileStatus ost = open_regular_readonly_posix(input_file, in_fd, orig_len, io_err);
#else
    ScopedWinHandle in_h;
    const ReadFileStatus ost = open_regular_readonly_win32(input_file, in_h, orig_len, io_err);
#endif
    if (ost != ReadFileStatus::Ok) {
        std::fprintf(stderr, "error: %s\n",
                     io_err.empty() ? ("cannot open input file: " + path_to_utf8(input_file)).c_str()
                                    : io_err.c_str());
        return 1;
    }

    const uint64_t max_in_cap = std::min<uint64_t>(
        max_mem_bytes, static_cast<uint64_t>(std::numeric_limits<size_t>::max() / size_t{4u}));
    if (orig_len > max_in_cap) {
        std::fprintf(stderr, "error: input file (%" PRIu64 " B) exceeds CLI memory ceiling (%" PRIu64 " B)\n",
                     orig_len, max_in_cap);
        return 1;
    }

    if (!has_sb) {
        const uint64_t per_shard = (orig_len == 0u) ? UINT64_C(64) : ((orig_len + k - 1u) / k);
        uint64_t rounded = 0u;
        if (!checked_add_u64(per_shard, UINT64_C(63), rounded)) {
            std::fprintf(stderr, "error: computed shard_bytes overflows\n");
            return 1;
        }
        shard_bytes = std::max<uint64_t>(UINT64_C(64), rounded & ~UINT64_C(63));
    }

    uint64_t data_cap = 0u, rec_cap = 0u, total_stripe = 0u;
    if (!is_valid_shard_bytes(shard_bytes) ||
        !checked_mul_u64(k, shard_bytes, data_cap) ||
        !checked_mul_u64(r, shard_bytes, rec_cap) ||
        !checked_mul_u64(total_shards, shard_bytes, total_stripe)) {
        std::fprintf(stderr, "error: stripe size overflows\n");
        return 1;
    }
    if (orig_len > data_cap) {
        std::fprintf(stderr, "error: input file (%" PRIu64 " B) exceeds k * shard_bytes (%" PRIu64 " B)\n",
                     orig_len, data_cap);
        return 1;
    }

    size_t sb_sz = 0u, data_cap_sz = 0u, rec_cap_sz = 0u;
    if (!u64_to_size(shard_bytes, sb_sz) ||
        !u64_to_size(data_cap, data_cap_sz) ||
        !u64_to_size(rec_cap, rec_cap_sz)) {
        std::fprintf(stderr, "error: allocation exceeds size_t\n");
        return 1;
    }

    uint64_t plan_mem_bytes = 0u, pre_plan_peak = 0u;
    if (!estimate_plan_mem_bytes(k, r, engine, plan_mem_bytes) ||
        !checked_add_u64(total_stripe, plan_mem_bytes, pre_plan_peak)) {
        std::fprintf(stderr, "error: encode memory calculation overflows\n");
        return 1;
    }
    if (pre_plan_peak > max_mem_bytes) {
        std::fprintf(stderr, "error: encode plan + stripe memory (%" PRIu64 " B) exceeds --max-mem-mb cap (%" PRIu64 " B)\n",
                     pre_plan_peak, max_mem_bytes);
        return 1;
    }

    CheetahOptions opts = cheetah_options_default();
    opts.engine = engine;
    opts.cpu_isa = isa;
    opts.num_threads = threads;
    CheetahPlan* raw_plan = nullptr;
    const CheetahResult cr = cli_plan_create(k, r, sb_sz, opts, &raw_plan);
    if (cr != CHEETAH_SUCCESS || !raw_plan) {
        std::fprintf(stderr, "error: cheetah_plan_create failed: %s\n", cheetah_result_string(cr));
        return 1;
    }
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(raw_plan, &cheetah_plan_destroy);

    const size_t wsb = cli_scratch_or_zero(plan.get(), sb_sz, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
    uint64_t peak_bytes = 0u;
    if (!checked_add_u64(pre_plan_peak, static_cast<uint64_t>(wsb), peak_bytes) ||
        peak_bytes > max_mem_bytes) {
        std::fprintf(stderr, "error: encode peak memory (%" PRIu64 " B) exceeds --max-mem-mb cap (%" PRIu64 " B)\n",
                     peak_bytes, max_mem_bytes);
        return 1;
    }

    // Always read through the opened handle (even when orig_len == 0) so the 1-byte tail EOF
    // check rejects 0-reported-size pseudo-files (e.g. /proc/*) and concurrently growing files!
    cheetah::AlignedBuffer data_slab(data_cap_sz);
    {
#if !defined(_WIN32)
        const ReadFileStatus rst = read_exact_from_fd_posix(
            in_fd.fd, input_file, data_slab.data(), static_cast<size_t>(orig_len), io_err);
        in_fd.reset();
#else
        const ReadFileStatus rst = read_exact_from_handle_win32(
            in_h.h, input_file, data_slab.data(), static_cast<size_t>(orig_len), io_err);
        in_h.reset();
#endif
        if (rst != ReadFileStatus::Ok) {
            std::fprintf(stderr, "error: %s\n", io_err.c_str());
            return 1;
        }
    }
    if (data_cap_sz > static_cast<size_t>(orig_len)) {
        std::memset(data_slab.data() + static_cast<size_t>(orig_len), 0,
                    data_cap_sz - static_cast<size_t>(orig_len));
    }
    const uint64_t digest = fnv1a64_update(kFnv1aOffset, data_slab.data(), static_cast<size_t>(orig_len));

    cheetah::AlignedBuffer rec_slab(rec_cap_sz);
    std::vector<const void*> c_orig(k);
    std::vector<void*> m_rec(r);
    for (uint32_t i = 0u; i < k; ++i) c_orig[i] = data_slab.data() + static_cast<size_t>(i) * sb_sz;
    for (uint32_t j = 0u; j < r; ++j) m_rec[j] = rec_slab.data() + static_cast<size_t>(j) * sb_sz;

    cheetah::AlignedBuffer ws(wsb);
    const CheetahResult enc_res = cheetah_plan_encode(
        plan.get(), sb_sz, c_orig.data(), r ? m_rec.data() : nullptr, ws.data(), ws.size());
    if (enc_res != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "error: cheetah_plan_encode failed: %s\n", cheetah_result_string(enc_res));
        return 1;
    }

    if (!dir_existed) {
#if !defined(_WIN32)
        // Find the deepest pre-existing canonical ancestor BEFORE creation (resolving any
        // symlink + `..` prefixes identically to the kernel!), then resolve the actual created
        // directory via fs::canonical() after creation and fsync every newly populated parent.
        std::error_code aec, cec;
        const fs::path abs_out = fs::absolute(out_dir, aec);
        if (aec) {
            std::fprintf(stderr, "error: failed to resolve output directory %s: %s\n",
                         path_to_utf8(out_dir).c_str(), aec.message().c_str());
            return 1;
        }
        fs::path probe = fs::weakly_canonical(abs_out, cec).lexically_normal();
        if (cec) {
            std::fprintf(stderr, "error: failed to canonicalize output directory %s: %s\n",
                         path_to_utf8(out_dir).c_str(), cec.message().c_str());
            return 1;
        }
        while (!probe.empty() && probe.filename().empty()) {
            const fs::path p = probe.parent_path();
            if (p == probe) break;
            probe = p;
        }
        fs::path pre_existing_root;
        while (!probe.empty()) {
            std::error_code pec;
            const bool ex = fs::exists(probe, pec);
            if (pec) {
                std::fprintf(stderr, "error: failed to inspect ancestor %s: %s\n",
                             path_to_utf8(probe).c_str(), pec.message().c_str());
                return 1;
            }
            if (ex) {
                pre_existing_root = fs::canonical(probe, pec);
                if (pec) {
                    std::fprintf(stderr, "error: failed to canonicalize ancestor %s: %s\n",
                                 path_to_utf8(probe).c_str(), pec.message().c_str());
                    return 1;
                }
                break;
            }
            const fs::path p = probe.parent_path();
            if (p == probe) break;
            probe = p;
        }
#endif
        ec.clear();
        fs::create_directories(out_dir, ec);
        if (ec) {
            std::fprintf(stderr, "error: failed to create directory %s: %s\n",
                         path_to_utf8(out_dir).c_str(), ec.message().c_str());
            return 1;
        }
#if !defined(_WIN32)
        std::error_code real_ec;
        const fs::path real_out = fs::canonical(out_dir, real_ec);
        if (real_ec) {
            std::fprintf(stderr, "error: failed to resolve created directory %s: %s\n",
                         path_to_utf8(out_dir).c_str(), real_ec.message().c_str());
            return 1;
        }
        std::vector<fs::path> created_parents;
        fs::path cur = real_out;
        for (;;) {
            const fs::path parent = cur.parent_path();
            if (parent.empty() || parent == cur) break;
            created_parents.push_back(parent);
            if (!pre_existing_root.empty()) {
                std::error_code eq_ec;
                const bool reached = fs::equivalent(parent, pre_existing_root, eq_ec);
                if (eq_ec) {
                    std::fprintf(stderr, "error: failed to compare ancestor %s: %s\n",
                                 path_to_utf8(parent).c_str(), eq_ec.message().c_str());
                    return 1;
                }
                if (reached) break;
            } else {
                break;
            }
            cur = parent;
        }
        std::reverse(created_parents.begin(), created_parents.end());
        for (const auto& pd : created_parents) {
            if (!fsync_directory_posix(pd, io_err)) {
                std::fprintf(stderr, "error: %s\n", io_err.c_str());
                return 1;
            }
        }
#endif
    }

    // Stage ALL new shards and new manifest into temp files FIRST (rollback cleans all on failure!).
    StagedCommit shard_commit;
    for (uint32_t i = 0u; i < k; ++i) {
        if (!shard_commit.stage(shard_file_path(out_dir, false, i),
                                data_slab.data() + static_cast<size_t>(i) * sb_sz, sb_sz, io_err)) {
            std::fprintf(stderr, "error: %s\n", io_err.c_str());
            return 1;
        }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        if (!shard_commit.stage(shard_file_path(out_dir, true, j),
                                rec_slab.data() + static_cast<size_t>(j) * sb_sz, sb_sz, io_err)) {
            std::fprintf(stderr, "error: %s\n", io_err.c_str());
            return 1;
        }
    }
    StripeManifest manifest{};
    manifest.k = k;
    manifest.r = r;
    manifest.shard_bytes = shard_bytes;
    manifest.original_file_bytes = orig_len;
    manifest.engine = engine;
    manifest.resolved_engine = cheetah_engine_name(cheetah_plan_engine(plan.get()));
    manifest.fnv1a64 = digest;
    const std::string mtext = serialize_manifest(manifest);

    StagedCommit manifest_commit;
    if (!manifest_commit.stage(out_dir / kManifestName,
                               reinterpret_cast<const uint8_t*>(mtext.data()), mtext.size(), io_err)) {
        std::fprintf(stderr, "error: %s\n", io_err.c_str());
        return 1;
    }

    // On --force overwrite: remove old manifest AND fsync out_dir BEFORE renaming new shards,
    // then commit shards, clean stale shards + fsync out_dir, and commit the new manifest LAST
    // so an interrupted commit never leaves an old manifest describing mixed shards!
    if (force && !existing_stripe_files.empty()) {
        std::error_code rec;
        fs::remove(out_dir / kManifestName, rec);
        if (rec) {
            std::fprintf(stderr, "error: failed to remove previous manifest %s: %s\n",
                         path_to_utf8(out_dir / kManifestName).c_str(), rec.message().c_str());
            return 1;
        }
#if !defined(_WIN32)
        // Always sync out_dir here (even if manifest was already unlinked by a prior interrupted
        // attempt) so the absence of the old manifest is durable before any new shard is published!
        if (!fsync_directory_posix(out_dir, io_err)) {
            std::fprintf(stderr, "error: %s\n", io_err.c_str());
            return 1;
        }
#endif
    }
    if (!shard_commit.commit_all(io_err, /*allow_overwrite=*/force)) {
        std::fprintf(stderr, "error: %s\n", io_err.c_str());
        return 1;
    }
    if (force && !existing_stripe_files.empty()) {
        bool removed_stale = false;
        for (const auto& old_p : existing_stripe_files) {
            const std::string fname = path_to_utf8(old_p.filename());
            if (fname == kManifestName) continue;
            bool keep = false;
            if (fname.size() > 9u && fname.substr(0u, 5u) == "data_") {
                uint32_t idx = 0u;
                const std::string num = fname.substr(5u, fname.size() - 9u);
                if (parse_u32_strict(num.c_str(), idx) && idx < k &&
                    old_p == shard_file_path(out_dir, false, idx)) {
                    keep = true;
                }
            } else if (fname.size() > 11u && fname.substr(0u, 7u) == "parity_") {
                uint32_t idx = 0u;
                const std::string num = fname.substr(7u, fname.size() - 11u);
                if (parse_u32_strict(num.c_str(), idx) && idx < r &&
                    old_p == shard_file_path(out_dir, true, idx)) {
                    keep = true;
                }
            }
            if (!keep) {
                std::error_code rec;
                const bool rem = fs::remove(old_p, rec);
                if (rec) {
                    std::fprintf(stderr, "error: failed to remove stale shard %s: %s\n",
                                 path_to_utf8(old_p).c_str(), rec.message().c_str());
                    return 1;
                }
                if (rem) removed_stale = true;
            }
        }
#if !defined(_WIN32)
        if (removed_stale && !fsync_directory_posix(out_dir, io_err)) {
            std::fprintf(stderr, "error: %s\n", io_err.c_str());
            return 1;
        }
#else
        (void)removed_stale;
#endif
    }
    if (!manifest_commit.commit_all(io_err, /*allow_overwrite=*/force)) {
        std::fprintf(stderr, "error: %s\n", io_err.c_str());
        return 1;
    }

    if (json) {
        std::printf("{\"status\": \"ok\", \"k\": %u, \"r\": %u, \"shard_bytes\": %" PRIu64
                    ", \"original_file_bytes\": %" PRIu64 ", \"engine\": \"%s\", "
                    "\"resolved_engine\": \"%s\", \"fnv1a64\": \"%s\", \"out_dir\": \"%s\"}\n",
                    k, r, shard_bytes, orig_len,
                    canonical_engine_cli_name(engine),
                    json_escape(manifest.resolved_engine).c_str(),
                    hex_u64(digest).c_str(),
                    json_escape(path_to_utf8(out_dir)).c_str());
    } else {
        std::printf("Encoded %" PRIu64 " B -> %s (%u+%u, shard=%" PRIu64 " B, engine=%s, fnv1a64=%s)\n",
                    orig_len, path_to_utf8(out_dir).c_str(), k, r, shard_bytes,
                    manifest.resolved_engine.c_str(), hex_u64(digest).c_str());
    }
    return 0;
}

// ============================================================================
// Shared Stripe Loader & Payload + Zero-Tail Integrity Checker
// ============================================================================

struct LoadedStripe {
    StripeManifest manifest;
    size_t sb = 0u;
    cheetah::AlignedBuffer data_slab;
    cheetah::AlignedBuffer rec_slab;
    std::vector<uint8_t> data_present;
    std::vector<uint8_t> rec_present;
    std::vector<uint32_t> missing_indices;
};

// Verify BOTH FNV-1a64 digest on [0..original_file_bytes) AND zero-padding on [original_file_bytes..k*sb).
bool verify_stripe_payload_and_tail(const LoadedStripe& st,
                                    uint64_t& out_digest,
                                    bool& out_tail_nonzero) noexcept {
    const size_t orig_len = static_cast<size_t>(st.manifest.original_file_bytes);
    const size_t data_total = static_cast<size_t>(st.manifest.k) * st.sb;
    out_digest = fnv1a64_update(kFnv1aOffset, st.data_slab.data(), orig_len);
    out_tail_nonzero = false;
    const uint8_t* p = st.data_slab.data();
    for (size_t i = orig_len; i < data_total; ++i) {
        if (p[i] != 0u) {
            out_tail_nonzero = true;
            break;
        }
    }
    return (out_digest == st.manifest.fnv1a64) && !out_tail_nonzero;
}

bool prepare_stripe_manifest_and_plan(const fs::path& stripe_dir,
                                      uint32_t threads,
                                      CheetahCpuIsa isa,
                                      uint64_t max_mem_bytes,
                                      StripeManifest& out_manifest,
                                      size_t& out_sb,
                                      uint64_t& out_plan_mem_bytes,
                                      std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)>& out_plan,
                                      std::string& err) {
    out_plan_mem_bytes = 0u;
    std::error_code ec;
    const fs::file_status dir_st = fs::symlink_status(stripe_dir, ec);
    if (ec || !fs::exists(dir_st) || fs::is_symlink(dir_st) || !fs::is_directory(dir_st)) {
        err = "stripe path is not a regular directory: " + path_to_utf8(stripe_dir);
        return false;
    }
    if (!load_and_validate_manifest(stripe_dir, max_mem_bytes, out_manifest, err)) {
        return false;
    }
    if (!u64_to_size(out_manifest.shard_bytes, out_sb)) {
        err = "shard_bytes exceeds size_t";
        return false;
    }
    uint64_t total_stripe = 0u, pre_plan_peak = 0u;
    if (!checked_mul_u64(static_cast<uint64_t>(out_manifest.k) + static_cast<uint64_t>(out_manifest.r),
                         out_manifest.shard_bytes, total_stripe) ||
        !estimate_plan_mem_bytes(out_manifest.k, out_manifest.r, out_manifest.engine, out_plan_mem_bytes) ||
        !checked_add_u64(total_stripe, out_plan_mem_bytes, pre_plan_peak)) {
        err = "stripe memory calculation overflows";
        return false;
    }
    if (pre_plan_peak > max_mem_bytes) {
        err = "plan + stripe memory (" + std::to_string(pre_plan_peak) +
              " B) exceeds --max-mem-mb cap (" + std::to_string(max_mem_bytes) + " B)";
        return false;
    }
    CheetahOptions opts = cheetah_options_default();
    opts.engine = out_manifest.engine;
    opts.cpu_isa = isa;
    opts.num_threads = threads;
    CheetahPlan* raw_plan = nullptr;
    const CheetahResult cr = cli_plan_create(out_manifest.k, out_manifest.r, out_sb, opts, &raw_plan);
    if (cr != CHEETAH_SUCCESS || !raw_plan) {
        err = std::string("cheetah_plan_create failed: ") + cheetah_result_string(cr);
        return false;
    }
    out_plan.reset(raw_plan);
    return true;
}

bool load_stripe_shards_with_budget(const fs::path& stripe_dir,
                                    const StripeManifest& manifest,
                                    size_t sb,
                                    bool allow_missing,
                                    uint64_t extra_bytes,
                                    uint64_t max_mem_bytes,
                                    LoadedStripe& out,
                                    std::string& err) {
    const uint32_t k = manifest.k;
    const uint32_t r = manifest.r;
    uint64_t total_stripe = 0u, peak = 0u;
    if (!checked_mul_u64(static_cast<uint64_t>(k) + static_cast<uint64_t>(r), manifest.shard_bytes, total_stripe) ||
        !checked_add_u64(total_stripe, extra_bytes, peak)) {
        err = "stripe memory calculation overflows";
        return false;
    }
    if (peak > max_mem_bytes) {
        err = "operation peak memory (" + std::to_string(peak) +
              " B) exceeds --max-mem-mb cap (" + std::to_string(max_mem_bytes) + " B)";
        return false;
    }

    size_t d_sz = 0u, r_sz = 0u;
    if (!u64_to_size(static_cast<uint64_t>(k) * manifest.shard_bytes, d_sz) ||
        !u64_to_size(static_cast<uint64_t>(r) * manifest.shard_bytes, r_sz)) {
        err = "stripe allocation exceeds size_t";
        return false;
    }
    out.manifest = manifest;
    out.sb = sb;
    out.data_slab.allocate(d_sz);
    out.rec_slab.allocate(r_sz);
    out.data_present.assign(k, 0u);
    out.rec_present.assign(r, 0u);
    out.missing_indices.clear();

    for (uint32_t i = 0u; i < k; ++i) {
        const fs::path p = shard_file_path(stripe_dir, false, i);
        uint64_t actual = 0u;
        const ReadFileStatus rst = read_regular_file_exact(
            p, out.data_slab.data() + static_cast<size_t>(i) * sb, sb, &actual, err);
        if (rst == ReadFileStatus::Ok) {
            out.data_present[i] = 1u;
        } else if (rst == ReadFileStatus::NotFound && allow_missing) {
            out.data_present[i] = 0u;
            out.missing_indices.push_back(i);
        } else if (rst == ReadFileStatus::NotFound) {
            err = "missing required shard: " + path_to_utf8(p);
            return false;
        } else if (rst == ReadFileStatus::SizeMismatch) {
            err = "shard size mismatch for " + path_to_utf8(p) + " (expected " +
                  std::to_string(sb) + " B, got " + std::to_string(actual) + " B)";
            return false;
        } else {
            return false;
        }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        const fs::path p = shard_file_path(stripe_dir, true, j);
        uint64_t actual = 0u;
        const ReadFileStatus rst = read_regular_file_exact(
            p, out.rec_slab.data() + static_cast<size_t>(j) * sb, sb, &actual, err);
        if (rst == ReadFileStatus::Ok) {
            out.rec_present[j] = 1u;
        } else if (rst == ReadFileStatus::NotFound && allow_missing) {
            out.rec_present[j] = 0u;
            out.missing_indices.push_back(k + j);
        } else if (rst == ReadFileStatus::NotFound) {
            err = "missing required parity shard: " + path_to_utf8(p);
            return false;
        } else if (rst == ReadFileStatus::SizeMismatch) {
            err = "parity shard size mismatch for " + path_to_utf8(p) + " (expected " +
                  std::to_string(sb) + " B, got " + std::to_string(actual) + " B)";
            return false;
        } else {
            return false;
        }
    }
    return true;
}

// ============================================================================
// Subcommand 4: `cheetah verify` (Parity + FNV-1a64 + Zero-Tail Verification)
// ============================================================================

int cmd_verify(int argc, char** argv) {
    fs::path stripe_dir;
    uint32_t threads = 1u;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    uint64_t max_mem_bytes = kCliDefaultMaxMemBytes;
    bool json = false, end_opts = false;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_opts && arg == "--") { end_opts = true; continue; }
        if (!end_opts && (arg == "-h" || arg == "--help")) { print_verify_usage(); return 0; }
        else if (!end_opts && arg == "--json") { json = true; }
        else if (!end_opts && (arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid -t\n"); return 1; }
        } else if (!end_opts && arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa\n"); return 1; }
        } else if (!end_opts && arg == "--max-mem-mb" && i + 1 < argc) {
            uint64_t mb = 0u;
            if (!parse_u64_strict(argv[++i], mb) || mb == 0u ||
                !checked_mul_u64(mb, UINT64_C(1024) * UINT64_C(1024), max_mem_bytes)) {
                std::fprintf(stderr, "error: invalid --max-mem-mb\n");
                return 1;
            }
        } else if ((end_opts || (!arg.empty() && arg[0] != '-')) && stripe_dir.empty()) {
            stripe_dir = path_from_utf8(argv[i]);
        } else {
            std::fprintf(stderr, "error: unexpected option '%s'\n", argv[i]);
            return 1;
        }
    }
    if (stripe_dir.empty()) { print_verify_usage(); return 1; }

    StripeManifest manifest{};
    size_t sb = 0u;
    uint64_t plan_mem_bytes = 0u;
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(nullptr, &cheetah_plan_destroy);
    std::string err;
    if (!prepare_stripe_manifest_and_plan(stripe_dir, threads, isa, max_mem_bytes, manifest, sb, plan_mem_bytes, plan, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const size_t wsb = (manifest.r > 0u) ? cli_scratch_or_zero(plan.get(), sb, CHEETAH_OP_VERIFY) : 0u;
    uint64_t extra = 0u;
    if (!checked_add_u64(plan_mem_bytes, static_cast<uint64_t>(wsb), extra)) {
        std::fprintf(stderr, "error: verify memory calculation overflows\n");
        return 1;
    }
    LoadedStripe st{};
    if (!load_stripe_shards_with_budget(stripe_dir, manifest, sb, /*allow_missing=*/false,
                                        extra, max_mem_bytes, st, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const uint32_t k = manifest.k;
    const uint32_t r = manifest.r;
    CheetahResult vr = CHEETAH_SUCCESS;
    bool parity_valid = true;
    if (r > 0u) {
        std::vector<const void*> c_orig(k), c_rec(r);
        for (uint32_t i = 0u; i < k; ++i) c_orig[i] = st.data_slab.data() + static_cast<size_t>(i) * sb;
        for (uint32_t j = 0u; j < r; ++j) c_rec[j] = st.rec_slab.data() + static_cast<size_t>(j) * sb;
        cheetah::AlignedBuffer ws(wsb);
        vr = cli_plan_verify(plan.get(), sb, c_orig.data(), c_rec.data(), ws.data(), ws.size(), parity_valid);
    }

    if (vr == CHEETAH_SUCCESS && parity_valid) {
        uint64_t digest = 0u;
        bool tail_bad = false;
        if (!verify_stripe_payload_and_tail(st, digest, tail_bad)) {
            if (json) {
                std::printf("{\"status\": \"corrupted\", \"result\": \"%s\", \"k\": %u, \"r\": %u, "
                            "\"shard_bytes\": %zu, \"expected_fnv1a64\": \"%s\", \"actual_fnv1a64\": \"%s\", "
                            "\"tail_nonzero\": %s}\n",
                            tail_bad ? "PADDING_CORRUPTED" : "DIGEST_MISMATCH",
                            k, r, sb, hex_u64(manifest.fnv1a64).c_str(), hex_u64(digest).c_str(),
                            tail_bad ? "true" : "false");
            } else {
                std::printf("CORRUPTED: %s in %s (%u+%u, expected fnv1a64=%s, got %s)\n",
                            tail_bad ? "non-zero tail padding" : "payload FNV-1a64 mismatch (codeword collision)",
                            path_to_utf8(stripe_dir).c_str(), k, r,
                            hex_u64(manifest.fnv1a64).c_str(), hex_u64(digest).c_str());
            }
            return 2;
        }
        if (json) {
            std::printf("{\"status\": \"valid\", \"result\": \"CHEETAH_SUCCESS\", \"k\": %u, \"r\": %u, "
                        "\"shard_bytes\": %zu, \"fnv1a64\": \"%s\"}\n",
                        k, r, sb, hex_u64(digest).c_str());
        } else {
            std::printf("VALID: %s (%u+%u, shard=%zu B, engine=%s, fnv1a64=%s)\n",
                        path_to_utf8(stripe_dir).c_str(), k, r, sb,
                        cheetah_engine_name(cheetah_plan_engine(plan.get())), hex_u64(digest).c_str());
        }
        return 0;
    }
    if (vr == CHEETAH_SUCCESS && !parity_valid) {
        if (json) {
            std::printf("{\"status\": \"corrupted\", \"result\": \"PARITY_MISMATCH\", \"k\": %u, \"r\": %u, \"shard_bytes\": %zu}\n",
                        k, r, sb);
        } else {
            std::printf("CORRUPTED: parity mismatch detected in %s (%u+%u)\n",
                        path_to_utf8(stripe_dir).c_str(), k, r);
        }
        return 2;
    }
    std::fprintf(stderr, "error: cheetah_plan_verify failed: %s (%d)\n",
                 cheetah_result_string(vr), static_cast<int>(vr));
    return 1;
}

// ============================================================================
// Subcommand 5: `cheetah locate`
// ============================================================================

int cmd_locate(int argc, char** argv) {
    fs::path stripe_dir;
    uint32_t threads = 1u;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    uint64_t max_mem_bytes = kCliDefaultMaxMemBytes;
    bool json = false, end_opts = false;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_opts && arg == "--") { end_opts = true; continue; }
        if (!end_opts && (arg == "-h" || arg == "--help")) { print_locate_usage(); return 0; }
        else if (!end_opts && arg == "--json") { json = true; }
        else if (!end_opts && (arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid -t\n"); return 1; }
        } else if (!end_opts && arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa\n"); return 1; }
        } else if (!end_opts && arg == "--max-mem-mb" && i + 1 < argc) {
            uint64_t mb = 0u;
            if (!parse_u64_strict(argv[++i], mb) || mb == 0u ||
                !checked_mul_u64(mb, UINT64_C(1024) * UINT64_C(1024), max_mem_bytes)) {
                std::fprintf(stderr, "error: invalid --max-mem-mb\n");
                return 1;
            }
        } else if ((end_opts || (!arg.empty() && arg[0] != '-')) && stripe_dir.empty()) {
            stripe_dir = path_from_utf8(argv[i]);
        } else {
            std::fprintf(stderr, "error: unexpected option '%s'\n", argv[i]);
            return 1;
        }
    }
    if (stripe_dir.empty()) { print_locate_usage(); return 1; }

    StripeManifest manifest{};
    size_t sb = 0u;
    uint64_t plan_mem_bytes = 0u;
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(nullptr, &cheetah_plan_destroy);
    std::string err;
    if (!prepare_stripe_manifest_and_plan(stripe_dir, threads, isa, max_mem_bytes, manifest, sb, plan_mem_bytes, plan, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const size_t wsb = cli_scratch_or_zero(plan.get(), sb, CHEETAH_OP_CORRECT);
    uint64_t extra = 0u;
    if (!checked_add_u64(plan_mem_bytes, static_cast<uint64_t>(wsb), extra) ||
        !checked_add_u64(extra, static_cast<uint64_t>(manifest.r) * sizeof(uint32_t), extra)) {
        std::fprintf(stderr, "error: locate memory calculation overflows\n");
        return 1;
    }
    LoadedStripe st{};
    if (!load_stripe_shards_with_budget(stripe_dir, manifest, sb, /*allow_missing=*/true,
                                        extra, max_mem_bytes, st, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const uint32_t k = manifest.k;
    const uint32_t r = manifest.r;
    std::vector<const void*> c_orig(k, nullptr), c_rec(r, nullptr);
    uint32_t missing_d = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        if (st.data_present[i]) c_orig[i] = st.data_slab.data() + static_cast<size_t>(i) * sb;
        else ++missing_d;
    }
    for (uint32_t j = 0u; j < r; ++j) {
        if (st.rec_present[j]) c_rec[j] = st.rec_slab.data() + static_cast<size_t>(j) * sb;
    }

    cheetah::AlignedBuffer ws(wsb);
    std::vector<uint32_t> err_idx(r, 0u);
    CheetahErrorReport rep = cheetah::make_error_report(r ? err_idx.data() : nullptr, r);

    const CheetahResult lr = cli_plan_locate_4arr(
        plan.get(), sb, c_orig.data(), r ? c_rec.data() : nullptr, &rep, ws.data(), ws.size());

    if (lr == CHEETAH_SUCCESS) {
        const bool clean = (rep.num_errors == 0u && rep.num_erasures == 0u);
        if (rep.num_errors == 0u && missing_d == 0u) {
            // Whenever all K data shards are present and locate reports 0 errors (even with
            // missing parity shards!), verify FNV-1a64 + zero-tail so codeword collisions or
            // unverified RAID-5 parity erasures never falsely report CLEAN or LOCATED!
            uint64_t digest = 0u;
            bool tail_bad = false;
            if (!verify_stripe_payload_and_tail(st, digest, tail_bad)) {
                if (json) {
                    std::printf("{\"status\": \"uncorrectable\", \"result\": \"%s\", \"k\": %u, \"r\": %u, "
                                "\"num_erasures\": %u, \"expected_fnv1a64\": \"%s\", \"actual_fnv1a64\": \"%s\", "
                                "\"tail_nonzero\": %s}\n",
                                tail_bad ? "PADDING_CORRUPTED" : "CODEWORD_COLLISION_DIGEST_MISMATCH",
                                k, r, rep.num_erasures, hex_u64(manifest.fnv1a64).c_str(), hex_u64(digest).c_str(),
                                tail_bad ? "true" : "false");
                } else {
                    std::printf("UNCORRECTABLE: %s (expected fnv1a64=%s, got %s)\n",
                                tail_bad ? "non-zero tail padding" : "payload digest mismatch (codeword collision beyond radius)",
                                hex_u64(manifest.fnv1a64).c_str(), hex_u64(digest).c_str());
                }
                return 3;
            }
        }
        if (json) {
            std::printf("{\"status\": \"%s\", \"result\": \"%s\", \"k\": %u, \"r\": %u, "
                        "\"num_errors\": %u, \"num_erasures\": %u, \"corrupted_indices\": [",
                        clean ? "clean" : "located", cheetah_result_string(lr), k, r,
                        rep.num_errors, rep.num_erasures);
            const uint32_t shown = std::min(rep.num_errors, r);
            for (uint32_t i = 0u; i < shown; ++i) std::printf("%s%u", i ? ", " : "", err_idx[i]);
            std::printf("], \"missing_indices\": [");
            for (size_t i = 0u; i < st.missing_indices.size(); ++i) {
                std::printf("%s%u", i ? ", " : "", st.missing_indices[i]);
            }
            std::printf("]}\n");
        } else if (clean) {
            std::printf("CLEAN: 0 errors, 0 erasures in %s (%u+%u)\n", path_to_utf8(stripe_dir).c_str(), k, r);
        } else {
            std::printf("LOCATED: %u corrupted, %u missing in %s (%u+%u)\n",
                        rep.num_errors, rep.num_erasures, path_to_utf8(stripe_dir).c_str(), k, r);
            if (rep.num_errors > 0u) {
                std::printf("  Corrupted shards:");
                const uint32_t shown = std::min(rep.num_errors, r);
                for (uint32_t i = 0u; i < shown; ++i) {
                    const uint32_t idx = err_idx[i];
                    if (idx < k) std::printf(" data_%06u(%u)", idx, idx);
                    else std::printf(" parity_%06u(%u)", idx - k, idx);
                }
                std::printf("\n");
            }
            if (!st.missing_indices.empty()) {
                std::printf("  Missing shards  :");
                for (uint32_t idx : st.missing_indices) {
                    if (idx < k) std::printf(" data_%06u(%u)", idx, idx);
                    else std::printf(" parity_%06u(%u)", idx - k, idx);
                }
                std::printf("\n");
            }
        }
        return clean ? 0 : 2;
    }
    if (lr == CHEETAH_UNCORRECTABLE || lr == CHEETAH_NEED_MORE_DATA) {
        if (json) {
            std::printf("{\"status\": \"uncorrectable\", \"result\": \"%s\", \"k\": %u, \"r\": %u, "
                        "\"num_erasures\": %u}\n",
                        cheetah_result_string(lr), k, r, rep.num_erasures);
        } else {
            std::printf("UNCORRECTABLE: %s (missing=%u, r=%u)\n",
                        cheetah_result_string(lr), rep.num_erasures, r);
        }
        return 3;
    }
    std::fprintf(stderr, "error: cheetah_plan_locate failed: %s (%d)\n",
                 cheetah_result_string(lr), static_cast<int>(lr));
    return 1;
}

// ============================================================================
// Subcommand 6: `cheetah correct`
// ============================================================================

int cmd_correct(int argc, char** argv) {
    fs::path stripe_dir;
    fs::path out_file;
    uint32_t threads = 1u;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    uint64_t max_mem_bytes = kCliDefaultMaxMemBytes;
    bool data_only = false, json = false, end_opts = false;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_opts && arg == "--") { end_opts = true; continue; }
        if (!end_opts && (arg == "-h" || arg == "--help")) { print_correct_usage(); return 0; }
        else if (!end_opts && arg == "--json") { json = true; }
        else if (!end_opts && arg == "--data-only") { data_only = true; }
        else if (!end_opts && (arg == "-o" || arg == "--output") && i + 1 < argc) {
            out_file = path_from_utf8(argv[++i]);
        } else if (!end_opts && (arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid -t\n"); return 1; }
        } else if (!end_opts && arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa\n"); return 1; }
        } else if (!end_opts && arg == "--max-mem-mb" && i + 1 < argc) {
            uint64_t mb = 0u;
            if (!parse_u64_strict(argv[++i], mb) || mb == 0u ||
                !checked_mul_u64(mb, UINT64_C(1024) * UINT64_C(1024), max_mem_bytes)) {
                std::fprintf(stderr, "error: invalid --max-mem-mb\n");
                return 1;
            }
        } else if ((end_opts || (!arg.empty() && arg[0] != '-')) && stripe_dir.empty()) {
            stripe_dir = path_from_utf8(argv[i]);
        } else {
            std::fprintf(stderr, "error: unexpected option '%s'\n", argv[i]);
            return 1;
        }
    }
    if (stripe_dir.empty()) { print_correct_usage(); return 1; }
    if (!out_file.empty() && output_path_collides_with_stripe_dir(out_file, stripe_dir)) {
        std::fprintf(stderr, "error: refusing -o path inside stripe directory: %s\n",
                     path_to_utf8(out_file).c_str());
        return 1;
    }

    StripeManifest manifest{};
    size_t sb = 0u;
    uint64_t plan_mem_bytes = 0u;
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(nullptr, &cheetah_plan_destroy);
    std::string err;
    if (!prepare_stripe_manifest_and_plan(stripe_dir, threads, isa, max_mem_bytes, manifest, sb, plan_mem_bytes, plan, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const size_t wsb = cli_scratch_or_zero(plan.get(), sb, CHEETAH_OP_CORRECT);
    uint64_t extra = 0u;
    if (!checked_add_u64(plan_mem_bytes, static_cast<uint64_t>(wsb), extra) ||
        !checked_add_u64(extra, static_cast<uint64_t>(manifest.r) * sizeof(uint32_t), extra)) {
        std::fprintf(stderr, "error: correct memory calculation overflows\n");
        return 1;
    }
    LoadedStripe st{};
    if (!load_stripe_shards_with_budget(stripe_dir, manifest, sb, /*allow_missing=*/true,
                                        extra, max_mem_bytes, st, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const uint32_t k = manifest.k;
    const uint32_t r = manifest.r;
    std::vector<void*> m_orig(k, nullptr), m_rec(r, nullptr);
    std::vector<void*> out_orig(k, nullptr), out_rec(r, nullptr);
    uint32_t missing_d = 0u, missing_p = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        void* slot = st.data_slab.data() + static_cast<size_t>(i) * sb;
        if (st.data_present[i]) m_orig[i] = slot;
        else { out_orig[i] = slot; ++missing_d; }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        void* slot = st.rec_slab.data() + static_cast<size_t>(j) * sb;
        if (st.rec_present[j]) m_rec[j] = slot;
        else { out_rec[j] = slot; ++missing_p; }
    }

    cheetah::AlignedBuffer ws(wsb);
    std::vector<uint32_t> err_idx(r, 0u);
    CheetahErrorReport rep = cheetah::make_error_report(r ? err_idx.data() : nullptr, r);
    const uint32_t cflags = data_only ? CHEETAH_CORRECT_DATA_ONLY : CHEETAH_CORRECT_ALL;

    const CheetahResult res = cli_plan_correct_4arr(
        plan.get(), sb, m_orig.data(), r ? m_rec.data() : nullptr,
        missing_d ? out_orig.data() : nullptr,
        (!data_only && missing_p) ? out_rec.data() : nullptr,
        cflags, &rep, ws.data(), ws.size());

    if (res == CHEETAH_UNCORRECTABLE || res == CHEETAH_NEED_MORE_DATA) {
        if (json) {
            std::printf("{\"status\": \"uncorrectable\", \"result\": \"%s\", \"num_erasures\": %u, \"mutated_files\": 0}\n",
                        cheetah_result_string(res), rep.num_erasures);
        } else {
            std::printf("UNCORRECTABLE: %s (0 files modified)\n", cheetah_result_string(res));
        }
        return 3;
    }
    if (res != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "error: cheetah_plan_correct failed: %s (%d)\n",
                     cheetah_result_string(res), static_cast<int>(res));
        return 1;
    }

    // Verify FNV-1a64 AND zero-tail padding BEFORE staging/writing a single file!
    uint64_t actual_digest = 0u;
    bool tail_bad = false;
    if (!verify_stripe_payload_and_tail(st, actual_digest, tail_bad)) {
        if (json) {
            std::printf("{\"status\": \"uncorrectable\", \"result\": \"%s\", \"mutated_files\": 0, "
                        "\"expected_fnv1a64\": \"%s\", \"actual_fnv1a64\": \"%s\", \"tail_nonzero\": %s}\n",
                        tail_bad ? "PADDING_CORRUPTED" : "DIGEST_MISMATCH",
                        hex_u64(manifest.fnv1a64).c_str(), hex_u64(actual_digest).c_str(),
                        tail_bad ? "true" : "false");
        } else {
            std::fprintf(stderr, "error: healed stripe %s (expected fnv1a64=%s, got %s); 0 files modified\n",
                         tail_bad ? "has non-zero padding" : "FNV-1a64 mismatch",
                         hex_u64(manifest.fnv1a64).c_str(), hex_u64(actual_digest).c_str());
        }
        return 3;
    }

    std::vector<uint8_t> dirty_d(k, 0u), dirty_p(r, 0u);
    uint32_t data_errors = 0u, parity_errors = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        if (!st.data_present[i]) dirty_d[i] = 1u;
    }
    if (!data_only) {
        for (uint32_t j = 0u; j < r; ++j) {
            if (!st.rec_present[j]) dirty_p[j] = 1u;
        }
    }
    const uint32_t shown = std::min(rep.num_errors, r);
    for (uint32_t t = 0u; t < shown; ++t) {
        const uint32_t idx = err_idx[t];
        if (idx < k) {
            dirty_d[idx] = 1u;
            ++data_errors;
        } else if (idx - k < r) {
            ++parity_errors;
            if (!data_only) dirty_p[idx - k] = 1u;
        }
    }

    // Stage ALL dirty shards AND optional -o output file BEFORE committing any renames!
    StagedCommit commit;
    uint32_t written_files = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        if (dirty_d[i]) {
            if (!commit.stage(shard_file_path(stripe_dir, false, i),
                              st.data_slab.data() + static_cast<size_t>(i) * sb, sb, err)) {
                std::fprintf(stderr, "error: %s\n", err.c_str());
                return 1;
            }
            ++written_files;
        }
    }
    if (!data_only) {
        for (uint32_t j = 0u; j < r; ++j) {
            if (dirty_p[j]) {
                if (!commit.stage(shard_file_path(stripe_dir, true, j),
                                  st.rec_slab.data() + static_cast<size_t>(j) * sb, sb, err)) {
                    std::fprintf(stderr, "error: %s\n", err.c_str());
                    return 1;
                }
                ++written_files;
            }
        }
    }
    if (!out_file.empty()) {
        if (!commit.stage(out_file, st.data_slab.data(),
                          static_cast<size_t>(manifest.original_file_bytes), err)) {
            std::fprintf(stderr, "error: %s\n", err.c_str());
            return 1;
        }
    }
    if (!commit.commit_all(err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const uint32_t repaired_errors = data_only ? data_errors : rep.num_errors;
    const uint32_t recovered_erasures = data_only ? missing_d : rep.num_erasures;
    const bool stripe_clean = (rep.num_errors == 0u && rep.num_erasures == 0u);
    const bool parity_untouched = data_only && (parity_errors > 0u || missing_p > 0u);
    const char* status_str = stripe_clean ? "clean"
        : (written_files == 0u ? "data_clean_parity_unmodified"
                               : (parity_untouched ? "healed_data_only" : "healed"));

    if (json) {
        std::printf("{\"status\": \"%s\", \"k\": %u, \"r\": %u, \"data_only\": %s, "
                    "\"num_errors\": %u, \"num_erasures\": %u, \"repaired_errors\": %u, "
                    "\"recovered_erasures\": %u, \"shards_written\": %u, \"fnv1a64\": \"%s\", "
                    "\"corrupted_indices\": [",
                    status_str, k, r, data_only ? "true" : "false",
                    rep.num_errors, rep.num_erasures, repaired_errors, recovered_erasures,
                    written_files, hex_u64(actual_digest).c_str());
        for (uint32_t i = 0u; i < shown; ++i) std::printf("%s%u", i ? ", " : "", err_idx[i]);
        std::printf("]");
        if (!out_file.empty()) {
            std::printf(", \"reassembled_file\": \"%s\"", json_escape(path_to_utf8(out_file)).c_str());
        }
        std::printf("}\n");
    } else {
        if (stripe_clean) {
            std::printf("CLEAN: 0 errors, 0 erasures, 0 shard files written (fnv1a64=%s)\n",
                        hex_u64(actual_digest).c_str());
        } else if (data_only && written_files == 0u) {
            std::printf("DATA CLEAN (--data-only): %u parity error(s) / %u missing parity left untouched, 0 shard files written (fnv1a64=%s)\n",
                        parity_errors, missing_p, hex_u64(actual_digest).c_str());
        } else if (parity_untouched) {
            std::printf("HEALED DATA ONLY (--data-only): %u data error(s) repaired, %u erased data recovered, %u shard file(s) written (%u parity error(s) / %u missing parity left untouched, fnv1a64=%s)\n",
                        repaired_errors, recovered_erasures, written_files,
                        parity_errors, missing_p, hex_u64(actual_digest).c_str());
        } else {
            std::printf("HEALED: %u corrupted repaired, %u erased recovered, %u shard file(s) written (fnv1a64=%s)\n",
                        repaired_errors, recovered_erasures, written_files, hex_u64(actual_digest).c_str());
        }
        if (!out_file.empty()) {
            std::printf("Reassembled %" PRIu64 " B -> %s\n",
                        manifest.original_file_bytes, path_to_utf8(out_file).c_str());
        }
    }
    return 0;
}

// ============================================================================
// Subcommand 7: `cheetah decode`
// ============================================================================

int cmd_decode(int argc, char** argv) {
    fs::path stripe_dir;
    fs::path out_file;
    uint32_t threads = 1u;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    uint64_t max_mem_bytes = kCliDefaultMaxMemBytes;
    bool json = false, end_opts = false;

    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (!end_opts && arg == "--") { end_opts = true; continue; }
        if (!end_opts && (arg == "-h" || arg == "--help")) { print_decode_usage(); return 0; }
        else if (!end_opts && arg == "--json") { json = true; }
        else if (!end_opts && (arg == "-o" || arg == "--output") && i + 1 < argc) {
            out_file = path_from_utf8(argv[++i]);
        } else if (!end_opts && (arg == "-t" || arg == "--threads") && i + 1 < argc) {
            if (!parse_u32_strict(argv[++i], threads)) { std::fprintf(stderr, "error: invalid -t\n"); return 1; }
        } else if (!end_opts && arg == "--isa" && i + 1 < argc) {
            if (!parse_isa_name(argv[++i], isa)) { std::fprintf(stderr, "error: unknown --isa\n"); return 1; }
        } else if (!end_opts && arg == "--max-mem-mb" && i + 1 < argc) {
            uint64_t mb = 0u;
            if (!parse_u64_strict(argv[++i], mb) || mb == 0u ||
                !checked_mul_u64(mb, UINT64_C(1024) * UINT64_C(1024), max_mem_bytes)) {
                std::fprintf(stderr, "error: invalid --max-mem-mb\n");
                return 1;
            }
        } else if ((end_opts || (!arg.empty() && arg[0] != '-')) && stripe_dir.empty()) {
            stripe_dir = path_from_utf8(argv[i]);
        } else {
            std::fprintf(stderr, "error: unexpected option '%s'\n", argv[i]);
            return 1;
        }
    }
    if (stripe_dir.empty() || out_file.empty()) { print_decode_usage(); return 1; }
    if (output_path_collides_with_stripe_dir(out_file, stripe_dir)) {
        std::fprintf(stderr, "error: refusing -o path inside stripe directory: %s\n",
                     path_to_utf8(out_file).c_str());
        return 1;
    }

    StripeManifest manifest{};
    size_t sb = 0u;
    uint64_t plan_mem_bytes = 0u;
    std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(nullptr, &cheetah_plan_destroy);
    std::string err;
    if (!prepare_stripe_manifest_and_plan(stripe_dir, threads, isa, max_mem_bytes, manifest, sb, plan_mem_bytes, plan, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const size_t wsb = cli_scratch_or_zero(plan.get(), sb, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);
    uint64_t extra = 0u;
    if (!checked_add_u64(plan_mem_bytes, static_cast<uint64_t>(wsb), extra)) {
        std::fprintf(stderr, "error: decode memory calculation overflows\n");
        return 1;
    }
    LoadedStripe st{};
    if (!load_stripe_shards_with_budget(stripe_dir, manifest, sb, /*allow_missing=*/true,
                                        extra, max_mem_bytes, st, err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    const uint32_t k = manifest.k;
    const uint32_t r = manifest.r;
    std::vector<const void*> c_orig(k, nullptr), c_rec(r, nullptr);
    std::vector<void*> out_orig(k, nullptr);
    uint32_t missing_d = 0u;
    for (uint32_t i = 0u; i < k; ++i) {
        uint8_t* slot = st.data_slab.data() + static_cast<size_t>(i) * sb;
        if (st.data_present[i]) c_orig[i] = slot;
        else { out_orig[i] = slot; ++missing_d; }
    }
    for (uint32_t j = 0u; j < r; ++j) {
        if (st.rec_present[j]) c_rec[j] = st.rec_slab.data() + static_cast<size_t>(j) * sb;
    }

    cheetah::AlignedBuffer ws(wsb);
    const CheetahResult dr = cli_plan_decode_ex(
        plan.get(), sb, c_orig.data(), r ? c_rec.data() : nullptr,
        missing_d ? out_orig.data() : nullptr, nullptr,
        CHEETAH_RECOVER_DATA_ONLY, ws.data(), ws.size());
    if (dr == CHEETAH_NEED_MORE_DATA) {
        if (json) {
            std::printf("{\"status\": \"uncorrectable\", \"result\": \"CHEETAH_NEED_MORE_DATA\", "
                        "\"k\": %u, \"r\": %u, \"num_erasures\": %zu}\n",
                        k, r, st.missing_indices.size());
        } else {
            std::printf("UNCORRECTABLE: CHEETAH_NEED_MORE_DATA (missing=%zu, r=%u)\n",
                        st.missing_indices.size(), r);
        }
        return 3;
    }
    if (dr != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "error: cheetah_plan_decode_ex failed: %s (%d)\n",
                     cheetah_result_string(dr), static_cast<int>(dr));
        return 1;
    }

    uint64_t actual_digest = 0u;
    bool tail_bad = false;
    if (!verify_stripe_payload_and_tail(st, actual_digest, tail_bad)) {
        if (json) {
            std::printf("{\"status\": \"uncorrectable\", \"result\": \"%s\", "
                        "\"expected_fnv1a64\": \"%s\", \"actual_fnv1a64\": \"%s\", \"tail_nonzero\": %s}\n",
                        tail_bad ? "PADDING_CORRUPTED" : "DIGEST_MISMATCH",
                        hex_u64(manifest.fnv1a64).c_str(), hex_u64(actual_digest).c_str(),
                        tail_bad ? "true" : "false");
        } else {
            std::fprintf(stderr, "error: decoded %s (expected fnv1a64=%s, got %s)\n",
                         tail_bad ? "stripe has non-zero tail padding" : "FNV-1a64 digest mismatch",
                         hex_u64(manifest.fnv1a64).c_str(), hex_u64(actual_digest).c_str());
        }
        return 3;
    }

    StagedCommit commit;
    if (!commit.stage(out_file, st.data_slab.data(),
                      static_cast<size_t>(manifest.original_file_bytes), err) ||
        !commit.commit_all(err)) {
        std::fprintf(stderr, "error: %s\n", err.c_str());
        return 1;
    }

    if (json) {
        std::printf("{\"status\": \"ok\", \"k\": %u, \"r\": %u, \"recovered_data_shards\": %u, "
                    "\"original_file_bytes\": %" PRIu64 ", \"fnv1a64\": \"%s\", \"out_file\": \"%s\"}\n",
                    k, r, missing_d, manifest.original_file_bytes,
                    hex_u64(actual_digest).c_str(), json_escape(path_to_utf8(out_file)).c_str());
    } else {
        std::printf("Decoded %" PRIu64 " B -> %s (recovered %u missing data shard(s), fnv1a64=%s)\n",
                    manifest.original_file_bytes, path_to_utf8(out_file).c_str(),
                    missing_d, hex_u64(actual_digest).c_str());
    }
    return 0;
}

// ============================================================================
// Subcommand 8: `cheetah selftest`
// ============================================================================

struct SelfTestResult {
    std::string name;
    bool passed = false;
    std::string detail;
    uint64_t wire_digest = 0u;
};

int cmd_selftest(int argc, char** argv) {
    bool full = false, json = false;
    for (int i = 0; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "-h" || arg == "--help") { print_selftest_usage(); return 0; }
        else if (arg == "--full") { full = true; }
        else if (arg == "--json") { json = true; }
        else { std::fprintf(stderr, "error: unknown option '%s'\n", argv[i]); return 1; }
    }

    const std::vector<CheetahCpuIsa> isas = probe_supported_isas();
    std::vector<SelfTestResult> results;
    bool all_ok = true;

    struct WireCase {
        const char* label;
        uint32_t k;
        uint32_t r;
        size_t sb;
        CheetahEngine engine;
        bool test_shard_ec;
    };

    // DIRECT_GF16_260+20 uses N = 280 > 256 so DIRECT genuinely routes through DirectGF16!
    std::vector<WireCase> cases = {
        {"DIRECT_RAID5_16+1",     16u,   1u,  4096u, CHEETAH_ENGINE_DIRECT,       true},
        {"DIRECT_RAID6_16+2",     16u,   2u,  4096u, CHEETAH_ENGINE_DIRECT,       true},
        {"DIRECT_GF8_10+4",       10u,   4u,  4096u, CHEETAH_ENGINE_DIRECT,       true},
        {"DIRECT_GF16_260+20",   260u,  20u,  1024u, CHEETAH_ENGINE_DIRECT,       true},
        {"GF256_LCH_128+64",     128u,  64u,  1024u, CHEETAH_ENGINE_GF256_LCH,    true},
        {"TOWER_LCH16_300+64",   300u,  64u,  1024u, CHEETAH_ENGINE_PHILCH16,    true},
    };
    if (full) {
        cases.push_back({"TOWER_LCH16_1000+256",  1000u, 256u,  512u, CHEETAH_ENGINE_PHILCH16, true});
        cases.push_back({"TOWER_LCH32_70000+16", 70000u,  16u,   64u, CHEETAH_ENGINE_PHILCH32, true});
    }

    for (const auto& tc : cases) {
        SelfTestResult tr{};
        tr.name = tc.label;
        bool ok = true;
        std::string note;

        cheetah::AlignedBuffer orig(static_cast<size_t>(tc.k) * tc.sb);
        fill_deterministic(orig.data(), orig.size(),
                           UINT64_C(0x5E1F7E57) ^ (uint64_t{tc.k} << 16u) ^ tc.r);
        std::vector<const void*> c_orig(tc.k);
        for (uint32_t i = 0u; i < tc.k; ++i) c_orig[i] = orig.data() + static_cast<size_t>(i) * tc.sb;

        cheetah::AlignedBuffer ref_rec(static_cast<size_t>(tc.r) * tc.sb);
        bool have_ref = false;

        for (CheetahCpuIsa isa : isas) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = tc.engine;
            opts.cpu_isa = isa;
            opts.num_threads = 1u;
            CheetahPlan* raw_plan = nullptr;
            const CheetahResult cr = cli_plan_create(tc.k, tc.r, tc.sb, opts, &raw_plan);
            if (cr != CHEETAH_SUCCESS || !raw_plan) {
                ok = false;
                note = std::string("plan_create failed on ") + cheetah_isa_name(isa);
                break;
            }
            std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(raw_plan, &cheetah_plan_destroy);

            cheetah::AlignedBuffer rec(static_cast<size_t>(tc.r) * tc.sb);
            std::vector<void*> m_rec(tc.r);
            std::vector<const void*> c_rec(tc.r);
            for (uint32_t j = 0u; j < tc.r; ++j) {
                m_rec[j] = rec.data() + static_cast<size_t>(j) * tc.sb;
                c_rec[j] = m_rec[j];
            }
            cheetah::AlignedBuffer ws(cli_scratch_or_zero(plan.get(), tc.sb, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER));
            if (cheetah_plan_encode(plan.get(), tc.sb, c_orig.data(), m_rec.data(),
                                    ws.data(), ws.size()) != CHEETAH_SUCCESS) {
                ok = false;
                note = std::string("encode failed on ") + cheetah_isa_name(isa);
                break;
            }
            if (!have_ref) {
                std::memcpy(ref_rec.data(), rec.data(), rec.size());
                tr.wire_digest = fnv1a64_update(kFnv1aOffset, ref_rec.data(), ref_rec.size());
                have_ref = true;
            } else if (std::memcmp(ref_rec.data(), rec.data(), rec.size()) != 0) {
                ok = false;
                note = std::string("cross-ISA parity mismatch on ") + cheetah_isa_name(isa);
                break;
            }

            const uint32_t lost = std::min<uint32_t>(std::min(tc.k, tc.r), 8u);
            cheetah::AlignedBuffer out_d(static_cast<size_t>(lost) * tc.sb);
            std::vector<const void*> d_orig = c_orig;
            std::vector<void*> out_ptrs(tc.k, nullptr);
            for (uint32_t i = 0u; i < lost; ++i) {
                d_orig[i] = nullptr;
                out_ptrs[i] = out_d.data() + static_cast<size_t>(i) * tc.sb;
            }
            if (cli_plan_decode_ex(plan.get(), tc.sb, d_orig.data(), c_rec.data(), out_ptrs.data(), nullptr, CHEETAH_RECOVER_DATA_ONLY, ws.data(), ws.size()) != CHEETAH_SUCCESS) {
                ok = false;
                note = std::string("decode failed on ") + cheetah_isa_name(isa);
                break;
            }
            for (uint32_t i = 0u; i < lost; ++i) {
                if (std::memcmp(out_ptrs[i], c_orig[i], tc.sb) != 0) {
                    ok = false;
                    note = std::string("decode mismatch on ") + cheetah_isa_name(isa);
                    break;
                }
            }
            if (!ok) break;

            const size_t vwsb = cli_scratch_or_zero(plan.get(), tc.sb, CHEETAH_OP_VERIFY);
            cheetah::AlignedBuffer vws(vwsb);
            bool selftest_valid = false;
            if (cli_plan_verify(plan.get(), tc.sb, c_orig.data(), c_rec.data(),
                                vws.data(), vws.size(), selftest_valid) != CHEETAH_SUCCESS || !selftest_valid) {
                ok = false;
                note = std::string("verify(clean) failed on ") + cheetah_isa_name(isa);
                break;
            }
            rec.data()[tc.sb - 1u] ^= 0x01u;
            if (cli_plan_verify(plan.get(), tc.sb, c_orig.data(), c_rec.data(),
                                vws.data(), vws.size(), selftest_valid) != CHEETAH_SUCCESS || selftest_valid) {
                ok = false;
                note = std::string("verify(corrupt) missed 1-bit flip on ") + cheetah_isa_name(isa);
                break;
            }
            rec.data()[tc.sb - 1u] ^= 0x01u;
        }

        if (ok && tc.test_shard_ec) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = tc.engine;
            opts.cpu_isa = CHEETAH_ISA_AUTO;
            opts.num_threads = full ? 4u : 1u;
            CheetahPlan* raw_plan = nullptr;
            if (cli_plan_create(tc.k, tc.r, tc.sb, opts, &raw_plan) != CHEETAH_SUCCESS || !raw_plan) {
                ok = false;
                note = "shard-ec plan_create failed";
            } else {
                std::unique_ptr<CheetahPlan, decltype(&cheetah_plan_destroy)> plan(raw_plan, &cheetah_plan_destroy);
                const size_t cwsb = cli_scratch_or_zero(plan.get(), tc.sb, CHEETAH_OP_CORRECT);
                cheetah::AlignedBuffer cws(cwsb);
                std::vector<uint32_t> ebuf(tc.r, 0u);

                const uint32_t e_test = std::min<uint32_t>(tc.r / 2u, 4u);
                const uint32_t s_test = std::min<uint32_t>(tc.r - 2u * e_test, 2u);
                const uint32_t sd = std::min<uint32_t>(s_test, tc.k > e_test ? 1u : 0u);
                const uint32_t sp = s_test - sd;

                cheetah::AlignedBuffer w_orig(orig.size());
                cheetah::AlignedBuffer w_rec(ref_rec.size());
                std::memcpy(w_orig.data(), orig.data(), orig.size());
                std::memcpy(w_rec.data(), ref_rec.data(), ref_rec.size());

                std::vector<void*> mo(tc.k), mr(tc.r);
                std::vector<void*> od(tc.k, nullptr), op(tc.r, nullptr);
                for (uint32_t i = 0u; i < tc.k; ++i) mo[i] = w_orig.data() + static_cast<size_t>(i) * tc.sb;
                for (uint32_t j = 0u; j < tc.r; ++j) mr[j] = w_rec.data() + static_cast<size_t>(j) * tc.sb;

                cheetah::AlignedBuffer out_d(static_cast<size_t>(sd) * tc.sb);
                cheetah::AlignedBuffer out_p(static_cast<size_t>(sp) * tc.sb);
                for (uint32_t i = 0u; i < sd; ++i) {
                    mo[i] = nullptr;
                    od[i] = out_d.data() + static_cast<size_t>(i) * tc.sb;
                }
                for (uint32_t j = 0u; j < sp; ++j) {
                    mr[j] = nullptr;
                    op[j] = out_p.data() + static_cast<size_t>(j) * tc.sb;
                }
                std::vector<uint32_t> injected;
                for (uint32_t t = 0u; t < e_test; ++t) {
                    const uint32_t pos = sd + t;
                    injected.push_back(pos);
                    uint8_t* p = static_cast<uint8_t*>(mo[pos]);
                    p[0] ^= 0x5Au;
                    p[tc.sb - 1u] ^= 0xA5u;
                }

                std::vector<const void*> lo(tc.k), lr(tc.r);
                for (uint32_t i = 0u; i < tc.k; ++i) lo[i] = mo[i];
                for (uint32_t j = 0u; j < tc.r; ++j) lr[j] = mr[j];
                CheetahErrorReport rep = cheetah::make_error_report(ebuf.data(), tc.r);
                if (cli_plan_locate_4arr(plan.get(), tc.sb, lo.data(), lr.data(),
                                        &rep, cws.data(), cws.size()) != CHEETAH_SUCCESS ||
                    rep.num_errors != e_test || rep.num_erasures != s_test) {
                    ok = false;
                    note = "shard-ec locate failed";
                }
                for (size_t t = 0u; ok && t < injected.size(); ++t) {
                    if (ebuf[t] != injected[t]) { ok = false; note = "shard-ec locate index mismatch"; }
                }
                if (ok) {
                    rep = cheetah::make_error_report(ebuf.data(), tc.r);
                    if (cli_plan_correct_4arr(plan.get(), tc.sb, mo.data(), mr.data(),
                                             sd ? od.data() : nullptr, sp ? op.data() : nullptr,
                                             CHEETAH_CORRECT_ALL, &rep, cws.data(), cws.size()) != CHEETAH_SUCCESS) {
                        ok = false;
                        note = "shard-ec correct(ALL) failed";
                    } else {
                        for (uint32_t pos : injected) {
                            if (std::memcmp(mo[pos], c_orig[pos], tc.sb) != 0) {
                                ok = false; note = "shard-ec repaired data mismatch";
                            }
                        }
                        for (uint32_t i = 0u; ok && i < sd; ++i) {
                            if (std::memcmp(od[i], c_orig[i], tc.sb) != 0) {
                                ok = false; note = "shard-ec recovered data mismatch";
                            }
                        }
                        for (uint32_t j = 0u; ok && j < sp; ++j) {
                            if (std::memcmp(op[j], ref_rec.data() + static_cast<size_t>(j) * tc.sb, tc.sb) != 0) {
                                ok = false; note = "shard-ec recovered parity mismatch";
                            }
                        }
                    }
                }
                const uint32_t e_over = tc.r / 2u + 1u;
                if (ok && e_over <= tc.k) {
                    std::memcpy(w_orig.data(), orig.data(), orig.size());
                    std::memcpy(w_rec.data(), ref_rec.data(), ref_rec.size());
                    for (uint32_t i = 0u; i < tc.k; ++i) mo[i] = w_orig.data() + static_cast<size_t>(i) * tc.sb;
                    for (uint32_t j = 0u; j < tc.r; ++j) mr[j] = w_rec.data() + static_cast<size_t>(j) * tc.sb;
                    for (uint32_t t = 0u; t < e_over; ++t) {
                        static_cast<uint8_t*>(mo[t])[0] ^= static_cast<uint8_t>(1u + ((t * 73u + 0x33u) % 255u));
                    }
                    std::vector<uint8_t> snap_o(w_orig.data(), w_orig.data() + w_orig.size());
                    std::vector<uint8_t> snap_r(w_rec.data(), w_rec.data() + w_rec.size());
                    rep = cheetah::make_error_report(ebuf.data(), tc.r);
                    const CheetahResult over_res = cli_plan_correct_4arr(
                        plan.get(), tc.sb, mo.data(), mr.data(), nullptr, nullptr,
                        CHEETAH_CORRECT_ALL, &rep, cws.data(), cws.size());
                    if (over_res != CHEETAH_UNCORRECTABLE ||
                        std::memcmp(w_orig.data(), snap_o.data(), snap_o.size()) != 0 ||
                        std::memcmp(w_rec.data(), snap_r.data(), snap_r.size()) != 0) {
                        ok = false;
                        note = "beyond-radius atomicity check failed";
                    }
                }
            }
        }

        tr.passed = ok;
        tr.detail = ok ? ("PASS (" + std::to_string(isas.size()) + " ISA(s), " +
                          (tc.test_shard_ec ? "wire+verify+shard_ec)" : "wire+verify)"))
                       : ("FAIL: " + note);
        if (!ok) all_ok = false;
        results.push_back(std::move(tr));
    }

    if (json) {
        std::printf("{\n");
        std::printf("  \"status\": \"%s\",\n", all_ok ? "pass" : "fail");
        std::printf("  \"detected_isa\": \"%s\",\n",
                    json_escape(cheetah_isa_name(cheetah_detected_isa())).c_str());
        std::printf("  \"isas_tested\": [");
        for (size_t i = 0u; i < isas.size(); ++i) {
            std::printf("%s\"%s\"", i ? ", " : "", json_escape(cheetah_isa_name(isas[i])).c_str());
        }
        std::printf("],\n  \"checks\": [\n");
        for (size_t i = 0u; i < results.size(); ++i) {
            const auto& r_item = results[i];
            std::printf("    {\"name\": \"%s\", \"passed\": %s, \"wire_fnv1a64\": \"%s\", \"detail\": \"%s\"}%s\n",
                        json_escape(r_item.name).c_str(),
                        r_item.passed ? "true" : "false",
                        hex_u64(r_item.wire_digest).c_str(),
                        json_escape(r_item.detail).c_str(),
                        (i + 1u < results.size()) ? "," : "");
        }
        std::printf("  ]\n}\n");
    } else {
        std::printf("Cheetah-RS Self-Test (v%u.%u.%u, host=%s, testing %zu ISA(s)):\n",
                    CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH,
                    cheetah_isa_name(cheetah_detected_isa()), isas.size());
        for (const auto& r_item : results) {
            std::printf("  [%s] %-22s wire=%s  %s\n",
                        r_item.passed ? "PASS" : "FAIL",
                        r_item.name.c_str(),
                        hex_u64(r_item.wire_digest).c_str(),
                        r_item.detail.c_str());
        }
        std::printf("%s (%zu/%zu checks passed)\n",
                    all_ok ? "ALL SELFTESTS PASSED" : "SELFTEST FAILED",
                    static_cast<size_t>(std::count_if(results.begin(), results.end(),
                                                      [](const SelfTestResult& x) { return x.passed; })),
                    results.size());
    }
    return all_ok ? 0 : 1;
}

}  // namespace

int cli_main(int argc, char** argv) {
#if !defined(_WIN32)
    // Capture process umask once before spawning any library worker threads.
    g_saved_umask = ::umask(0);
    ::umask(g_saved_umask);
#endif
    int rc = 1;
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    try {
#endif
        if (argc < 2) {
            print_usage();
            rc = 1;
        } else {
            const std::string_view cmd(argv[1]);
            if (cmd == "-h" || cmd == "--help" || cmd == "help") {
                print_usage();
                rc = 0;
            } else if (cmd == "-V" || cmd == "--version" || cmd == "version") {
                std::printf("cheetah %u.%u.%u (API v%u, ISA=%s)\n",
                            CHEETAH_VERSION_MAJOR, CHEETAH_VERSION_MINOR, CHEETAH_VERSION_PATCH,
                            CHEETAH_API_VERSION, cheetah_isa_name(cheetah_detected_isa()));
                rc = 0;
            } else {
                if (cmd == "info") {
                    rc = cmd_info(argc - 2, argv + 2);
                } else if (cmd == "bench") {
                    rc = cmd_bench(argc - 2, argv + 2);
                } else if (cmd == "encode") {
                    rc = cmd_encode(argc - 2, argv + 2);
                } else if (cmd == "verify") {
                    rc = cmd_verify(argc - 2, argv + 2);
                } else if (cmd == "locate") {
                    rc = cmd_locate(argc - 2, argv + 2);
                } else if (cmd == "correct") {
                    rc = cmd_correct(argc - 2, argv + 2);
                } else if (cmd == "decode") {
                    rc = cmd_decode(argc - 2, argv + 2);
                } else if (cmd == "selftest") {
                    rc = cmd_selftest(argc - 2, argv + 2);
                } else {
                    std::fprintf(stderr, "error: unknown command '%s' (run `cheetah --help`)\n", argv[1]);
                    rc = 1;
                }
            }
        }
#if defined(__cpp_exceptions) || defined(_CPPUNWIND)
    } catch (const std::bad_alloc&) {
        std::fprintf(stderr, "error: out of memory\n");
        rc = 1;
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "error: %s\n", ex.what());
        rc = 1;
    } catch (...) {
        std::fprintf(stderr, "error: unexpected internal error\n");
        rc = 1;
    }
#endif

    if (std::fflush(stdout) != 0 || std::ferror(stdout) != 0) {
        std::fprintf(stderr, "error: failed to write to stdout\n");
        return (rc != 0) ? rc : 1;
    }
    return rc;
}

#if defined(_MSC_VER)
int wmain(int argc, wchar_t** wargv) {
    std::vector<std::string> utf8_storage;
    utf8_storage.reserve(static_cast<size_t>(argc));
    std::vector<char*> argv_ptrs;
    argv_ptrs.reserve(static_cast<size_t>(argc) + 1u);
    for (int i = 0; i < argc; ++i) {
        const wchar_t* ws = wargv[i] ? wargv[i] : L"";
        const int n = WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, ws, -1, nullptr, 0, nullptr, nullptr);
        if (n <= 0) {
            std::fprintf(stderr, "error: invalid UTF-16 command-line argument\n");
            return 1;
        }
        std::string s(static_cast<size_t>(n - 1), '\0');
        if (n > 1 && WideCharToMultiByte(CP_UTF8, WC_ERR_INVALID_CHARS, ws, -1, s.data(), n, nullptr, nullptr) <= 0) {
            std::fprintf(stderr, "error: failed to convert command-line argument to UTF-8\n");
            return 1;
        }
        utf8_storage.push_back(std::move(s));
    }
    for (auto& s : utf8_storage) {
        argv_ptrs.push_back(s.data());
    }
    argv_ptrs.push_back(nullptr);
    return cli_main(argc, argv_ptrs.data());
}
#else
int main(int argc, char** argv) {
    return cli_main(argc, argv);
}
#endif
