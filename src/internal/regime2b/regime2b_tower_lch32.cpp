// PhiLCH32: Double-Subfield-Collapsed GF(2^32) Tower-LCH Baseline-ISA Engine.
// Compiled in CHEETAH_BASELINE_SOURCES (strict baseline ISA, zero AVX/AVX2/GFNI/SSSE3).
// Dispatches all hot vector loops through const r2b32::R2B32KernelTable* so all 5 CPU ISAs
// (AVX2+GFNI, AVX2, SSSE3, ARM NEON, Scalar) share bit-exact wire format and math.

#include "regime2b/regime2b_tower_lch32.hpp"
#include "core/shard_layout.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <new>
#include <vector>

#if defined(__linux__)
# include <dirent.h>
#endif

#include "cheetah_compiler.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/nothrow_vec.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core {

namespace {

struct R2b32PtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;
    uint32_t offset = 0u;
    bool allow_null = false;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[offset + idx] : static_cast<const uint8_t*>(vp[offset + idx]);
    }
    inline R2b32PtrSlice sub(uint32_t delta) const noexcept {
        return R2b32PtrSlice{u8, vp, offset + delta, allow_null};
    }
};

inline uint32_t sec_isa_tier_from_r2b32_name(const char* name) noexcept {
    if (!name) return 1u;
    if (std::strcmp(name, "AVX512_GFNI") == 0) return 6u;
    if (std::strcmp(name, "AVX512") == 0) return 7u;
    if (std::strcmp(name, "AVX2_GFNI") == 0) return 4u;
    if (std::strcmp(name, "AVX2") == 0) return 3u;
    if (std::strcmp(name, "SSSE3") == 0) return 2u;
#if defined(CHEETAH_HAS_WASM_SIMD128)
    if (std::strcmp(name, "WASM_SIMD128") == 0) return 10u;
#endif
    if (std::strcmp(name, "SVE2") == 0) return 9u;
    if (std::strcmp(name, "NEON_SHA3") == 0) return 8u;
    if (std::strcmp(name, "NEON") == 0) return 5u;
    return 1u;
}

using cheetah_core::kCantor8;
constexpr uint32_t kMaxPhiLCH32Dim = 24u;
constexpr uint32_t kMaxPhiLCH32Cap = uint32_t{1} << kMaxPhiLCH32Dim;  // 16,777,216
constexpr uint32_t kDimBuf = kMaxPhiLCH32Dim + 2u;                    // 26 (safe j+1 <= 24)
constexpr uint32_t kSpilloverCauchyMaxD = 32u;
constexpr uint64_t kSpilloverCauchyMaxEntries = 131072ull;  // <= 2 MiB dense Cauchy matrix
constexpr size_t kTargetSlabBytes = size_t{16u} * 1024u * 1024u;
constexpr size_t kMaxTotalSlabBudget = size_t{64u} * 1024u * 1024u;
constexpr size_t kHybridSlabBudget = size_t{256u} * 1024u * 1024u;
constexpr size_t kL1ResidentBytes = size_t{32u} * 1024u;

// Multi-stage strided L2 staging-tile scheduler constants (Plonky3-inspired):
//   Per-worker contiguous staging tiles sit strictly inside CheckedWorkspaceLayout.
//   Activated only for cooperative teams (ts > 1) on multi-pass LLC-pressure slabs.
constexpr size_t kStageTileCapBytes = size_t{256u} * 1024u;
constexpr size_t kStageTileCapLargeBytes = size_t{512u} * 1024u;
constexpr size_t kStageBotL2Target = size_t{512u} * 1024u;
constexpr size_t kStageMaxRunBytes = size_t{512u};
constexpr uint32_t kStageMaxG = 12u;

struct OnlineHwInfoR2b32 {
    uint32_t num_ccds;
    uint64_t l3_bytes_per_ccd;
};

#if defined(__linux__)
inline uint64_t parse_cache_size_bytes_r2b32(const char* s) noexcept {
    if (!s) return 0ull;
    while (*s == ' ' || *s == '\t') ++s;
    if (*s < '0' || *s > '9') return 0ull;
    uint64_t val = 0ull;
    while (*s >= '0' && *s <= '9') {
        const uint64_t d = static_cast<uint64_t>(*s - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return 0ull;
        val = val * 10ull + d;
        ++s;
    }
    if (*s == 'K' || *s == 'k') {
        if (val > (std::numeric_limits<uint64_t>::max() >> 10u)) return 0ull;
        val <<= 10u;
    } else if (*s == 'M' || *s == 'm') {
        if (val > (std::numeric_limits<uint64_t>::max() >> 20u)) return 0ull;
        val <<= 20u;
    } else if (*s == 'G' || *s == 'g') {
        if (val > (std::numeric_limits<uint64_t>::max() >> 30u)) return 0ull;
        val <<= 30u;
    }
    return val;
}
#endif

inline OnlineHwInfoR2b32 cached_online_hw_info_r2b32() noexcept {
    constexpr uint64_t kDefL3 = uint64_t{32u} * 1024u * 1024u;
#if defined(__wasm__)
    // Avoid sysfs, fork tracking and libc++ atomic wait on the serial target.
    return OnlineHwInfoR2b32{1u, kDefL3};
#else
    constexpr uint64_t kMinL3 = uint64_t{256u} * 1024u;
    // States: 0 = uninitialized, (pid << 2) | 1 = probing in pid, 2 = published.
    // Constant-initialized .bss storage: ZERO .init_array, fork-recoverable if a sibling
    // thread was probing across fork(), coherent publication, single sysfs walk under contention.
    constexpr uint64_t kPublished = 2ull;
    static std::atomic<uint64_t> s_state{0ull};
    static uint32_t s_cached_ccds = 0u;
    static uint64_t s_cached_l3 = 0ull;
    if (s_state.load(std::memory_order_acquire) == kPublished) {
        return OnlineHwInfoR2b32{s_cached_ccds, s_cached_l3};
    }

    const bool can_cache = ensure_fork_tracking_registered();
    if (can_cache) {
        const uint32_t cur_pid = current_process_id();
        const uint64_t cur_epoch = current_fork_epoch();
        const uint64_t my_claim =
            (static_cast<uint64_t>(cur_pid) << 32u) | ((cur_epoch & 0x3FFFFFFFull) << 2u) | 1ull;
        uint64_t expected = 0ull;
        while (!s_state.compare_exchange_strong(expected, my_claim,
                                                std::memory_order_acq_rel,
                                                std::memory_order_acquire)) {
            if (expected == kPublished) {
                return OnlineHwInfoR2b32{s_cached_ccds, s_cached_l3};
            }
            if (expected == 0ull) {
                continue;
            }
            if ((expected & 3ull) == 1ull && expected != my_claim) {
                // Inherited in-progress state from vanished parent/ancestor across fork(): take over.
                continue;
            }
            // Same-(PID, fork_epoch) sibling thread is actively probing: sleep until s_state changes.
            s_state.wait(expected, std::memory_order_acquire);
            expected = 0ull;
        }
    }

    OnlineHwInfoR2b32 out{1u, kDefL3};
    bool probed_ok = false;
#if defined(__linux__)
    {
        struct DirGuard {
            DIR* d = nullptr;
            explicit DirGuard(DIR* p) noexcept : d(p) {}
            ~DirGuard() noexcept { if (d) closedir(d); }
            DirGuard(const DirGuard&) = delete;
            DirGuard& operator=(const DirGuard&) = delete;
        };
        struct FileGuard {
            FILE* f = nullptr;
            explicit FileGuard(FILE* p) noexcept : f(p) {}
            ~FileGuard() noexcept { if (f) std::fclose(f); }
            FileGuard(const FileGuard&) = delete;
            FileGuard& operator=(const FileGuard&) = delete;
        };
        bool have_ccds = false;
        uint64_t min_l3 = 0ull;
        {
            DirGuard dir{opendir("/sys/devices/system/cpu")};
            if (dir.d != nullptr) {
                static constexpr size_t kMaxL3Domains = 64u;
                static constexpr size_t kMaxKeyLen = 256u;
                uint64_t l3_hashes[kMaxL3Domains]{};
                size_t num_l3_keys = 0u;
                bool l3_saturated = false;
                char path_buf[512]{};
                while (dirent* ent = readdir(dir.d)) {
                    const char* nm = ent->d_name;
                    if (std::strncmp(nm, "cpu", 3) != 0 || nm[3] < '0' || nm[3] > '9') continue;
                    bool all_dig = true;
                    for (const char* p = nm + 3; *p != '\0'; ++p) {
                        if (*p < '0' || *p > '9') { all_dig = false; break; }
                    }
                    if (!all_dig) continue;
                    {
                        const int wn = std::snprintf(path_buf, sizeof(path_buf), "/sys/devices/system/cpu/%s/online", nm);
                        if (wn <= 0 || static_cast<size_t>(wn) >= sizeof(path_buf)) continue;
                        FileGuard of{std::fopen(path_buf, "r")};
                        if (of.f != nullptr) {
                            char obuf[16]{};
                            const bool is_offline =
                                (std::fgets(obuf, sizeof(obuf), of.f) != nullptr && obuf[0] == '0');
                            if (is_offline) continue;
                        }
                    }
                    const int cn = std::snprintf(path_buf, sizeof(path_buf), "/sys/devices/system/cpu/%s/cache", nm);
                    if (cn <= 0 || static_cast<size_t>(cn) >= sizeof(path_buf)) continue;
                    DirGuard cdir{opendir(path_buf)};
                    if (cdir.d == nullptr) continue;
                    while (dirent* cent = readdir(cdir.d)) {
                        if (std::strncmp(cent->d_name, "index", 5) != 0) continue;
                        char sub_path[512]{};
                        bool is_l3 = false;
                        {
                            const int ln = std::snprintf(
                                sub_path, sizeof(sub_path), "/sys/devices/system/cpu/%s/cache/%s/level", nm, cent->d_name);
                            if (ln <= 0 || static_cast<size_t>(ln) >= sizeof(sub_path)) continue;
                            FileGuard lf{std::fopen(sub_path, "r")};
                            if (lf.f == nullptr) continue;
                            char lbuf[16]{};
                            const bool got_lvl = (std::fgets(lbuf, sizeof(lbuf), lf.f) != nullptr);
                            is_l3 = got_lvl && lbuf[0] == '3' &&
                                    (lbuf[1] == '\0' || lbuf[1] == '\n' || lbuf[1] == '\r' || lbuf[1] == ' ');
                        }
                        if (is_l3) {
                            {
                                const int sn = std::snprintf(
                                    sub_path, sizeof(sub_path), "/sys/devices/system/cpu/%s/cache/%s/shared_cpu_list", nm, cent->d_name);
                                if (sn > 0 && static_cast<size_t>(sn) < sizeof(sub_path)) {
                                    FileGuard sf{std::fopen(sub_path, "r")};
                                    if (sf.f != nullptr) {
                                        char buf[kMaxKeyLen]{};
                                        if (std::fgets(buf, sizeof(buf), sf.f) != nullptr) {
                                            size_t n = std::strlen(buf);
                                            while (n > 0u &&
                                                   (buf[n - 1u] == '\n' || buf[n - 1u] == '\r' || buf[n - 1u] == ' ')) {
                                                buf[--n] = '\0';
                                            }
                                            if (n > 0u) {
                                                uint64_t h = UINT64_C(14695981039346656037);
                                                for (size_t bi = 0u; bi < n; ++bi) {
                                                    h ^= static_cast<uint64_t>(static_cast<unsigned char>(buf[bi]));
                                                    h *= UINT64_C(1099511628211);
                                                }
                                                bool seen = false;
                                                for (size_t k = 0u; k < num_l3_keys; ++k) {
                                                    if (l3_hashes[k] == h) {
                                                        seen = true;
                                                        break;
                                                    }
                                                }
                                                if (!seen) {
                                                    if (num_l3_keys < kMaxL3Domains) {
                                                        l3_hashes[num_l3_keys++] = h;
                                                    } else {
                                                        l3_saturated = true;
                                                    }
                                                }
                                            }
                                        }
                                    }
                                }
                            }
                            {
                                const int szn = std::snprintf(
                                    sub_path, sizeof(sub_path), "/sys/devices/system/cpu/%s/cache/%s/size", nm, cent->d_name);
                                if (szn > 0 && static_cast<size_t>(szn) < sizeof(sub_path)) {
                                    FileGuard szf{std::fopen(sub_path, "r")};
                                    if (szf.f != nullptr) {
                                        char sbuf[64]{};
                                        if (std::fgets(sbuf, sizeof(sbuf), szf.f) != nullptr) {
                                            const uint64_t bytes = parse_cache_size_bytes_r2b32(sbuf);
                                            if (bytes >= kMinL3) {
                                                min_l3 = (min_l3 == 0ull || bytes < min_l3) ? bytes : min_l3;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                if (num_l3_keys > 0u && !l3_saturated) {
                    out.num_ccds = static_cast<uint32_t>(num_l3_keys);
                    have_ccds = true;
                }
            }
        }
        const bool have_l3 = (min_l3 != 0ull);
        if (have_l3) out.l3_bytes_per_ccd = min_l3;
        if (!have_ccds || !have_l3) {
            const auto topo = discover_topology();
            if (!have_ccds && topo.num_ccds > 1) {
                out.num_ccds = static_cast<uint32_t>(topo.num_ccds);
            }
            const uint64_t topo_l3 = static_cast<uint64_t>(topo.caches.l3_bytes_per_ccd);
            if (!have_l3 && topo_l3 >= kMinL3) {
                out.l3_bytes_per_ccd = topo_l3;
            }
        }
        probed_ok = true;
    }
#else
    {
        const auto topo = discover_topology();
        out.num_ccds = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_ccds));
        const uint64_t topo_l3 = static_cast<uint64_t>(topo.caches.l3_bytes_per_ccd);
        if (topo_l3 >= kMinL3) {
            out.l3_bytes_per_ccd = topo_l3;
        }
        probed_ok = true;
    }
#endif

    if (!can_cache) {
        return out;
    }
    if (probed_ok) {
        s_cached_ccds = out.num_ccds;
        s_cached_l3 = out.l3_bytes_per_ccd;
        s_state.store(kPublished, std::memory_order_release);
        s_state.notify_all();
        return out;
    }
    s_state.store(0ull, std::memory_order_release);
    s_state.notify_all();
    return out;
#endif
}

inline uint32_t next_pow2_u32(uint32_t v) noexcept {
    if (v <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(v - 1u)));
}

inline uint64_t next_pow2_u64(uint64_t v) noexcept {
    if (v <= 1ull) return 1ull;
    uint64_t p = 1ull;
    while (p < v && p < (uint64_t{1} << 63u)) p <<= 1u;
    return p;
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    return (x <= 1u) ? 0u : static_cast<uint32_t>(std::countr_zero(x));
}

inline bool is_aligned64(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & uintptr_t(63u)) == 0u;
}

[[nodiscard]] CHEETAH_NOINLINE bool barrier_sync_r2b32(SpinBarrier* bar) noexcept {
    return (bar == nullptr) || bar->try_arrive_and_wait();
}

// 64B tail pad/unpad between wire [16B b0 | 16B b1 | 16B b2 | 16B b3] and
// 128B internal packet [16B b0 | 16B 0 | 16B b1 | 16B 0 | 16B b2 | 16B 0 | 16B b3 | 16B 0].
inline void pad_64_to_128(uint8_t* __restrict dst128, const uint8_t* __restrict src64) noexcept {
    std::memcpy(dst128 + 0u, src64 + 0u, 16u);
    std::memset(dst128 + 16u, 0, 16u);
    std::memcpy(dst128 + 32u, src64 + 16u, 16u);
    std::memset(dst128 + 48u, 0, 16u);
    std::memcpy(dst128 + 64u, src64 + 32u, 16u);
    std::memset(dst128 + 80u, 0, 16u);
    std::memcpy(dst128 + 96u, src64 + 48u, 16u);
    std::memset(dst128 + 112u, 0, 16u);
}

inline void unpad_128_to_64(uint8_t* __restrict dst64, const uint8_t* __restrict src128) noexcept {
    std::memcpy(dst64 + 0u, src128 + 0u, 16u);
    std::memcpy(dst64 + 16u, src128 + 32u, 16u);
    std::memcpy(dst64 + 32u, src128 + 64u, 16u);
    std::memcpy(dst64 + 48u, src128 + 96u, 16u);
}

inline void unpad_xor_128_into_64(uint8_t* __restrict dst64,
                                  const uint8_t* __restrict src128) noexcept {
    for (size_t i = 0u; i < 16u; ++i) {
        dst64[i] ^= src128[i];
        dst64[16u + i] ^= src128[32u + i];
        dst64[32u + i] ^= src128[64u + i];
        dst64[48u + i] ^= src128[96u + i];
    }
}

inline void pad_tail_to_128(uint8_t* __restrict dst128,
                            const uint8_t* __restrict src_tail,
                            size_t len) noexcept {
    if (len == 64u) [[likely]] {
        pad_64_to_128(dst128, src_tail);
        return;
    }
    const ShardTailLayout tl = make_shard_tail_layout(len, uint8_t{4u}, uint8_t{128u}, true);
    stage_tail_in(dst128, src_tail, tl);
}

inline void unpad_128_to_tail(uint8_t* __restrict dst_tail,
                              const uint8_t* __restrict src128,
                              size_t len) noexcept {
    if (len == 64u) [[likely]] {
        unpad_128_to_64(dst_tail, src128);
        return;
    }
    const ShardTailLayout tl = make_shard_tail_layout(len, uint8_t{4u}, uint8_t{128u}, true);
    commit_tail_out(dst_tail, src128, tl);
}

inline void unpad_xor_128_into_tail(uint8_t* __restrict dst_tail,
                                    const uint8_t* __restrict src128,
                                    size_t len) noexcept {
    if (len == 64u) [[likely]] {
        unpad_xor_128_into_64(dst_tail, src128);
        return;
    }
    const ShardTailLayout tl = make_shard_tail_layout(len, uint8_t{4u}, uint8_t{128u}, true);
    xor_tail_out(dst_tail, src128, tl);
}

enum class StageTier : uint8_t {
    GF256 = 0,
    GF65536 = 1,
    GF2p32 = 2,
};

struct ChunkDesc {
    size_t off = 0u;
    size_t len = 0u;  // Either multiple of 128 B (<= tile) OR exactly 64 B (final tail)
};

struct StageCtx {
    uint8_t* buf = nullptr;
    size_t cap = 0u;
    uint64_t team_l3_bytes = 0ull;
};

inline bool team_width_can_stage(uint32_t ts) noexcept {
    // ts <= 2 exposes at most 1 top stage; ts == 4 exposes 2 stages which fuse into 1 R4 pass
    // on all q >= 10 (GF(2^8)/GF(2^16) top tiers), so only ts >= 3 && ts != 4 can need >= 2 passes.
    return ts >= 3u && ts != 4u;
}

inline bool should_use_slab_nt(size_t total_slab_bytes, StageCtx stg) noexcept {
    return stg.team_l3_bytes > 0ull && static_cast<uint64_t>(total_slab_bytes) >= stg.team_l3_bytes;
}

inline bool should_use_egress_nt(size_t total_slab_bytes, StageCtx stg) noexcept {
    return stg.team_l3_bytes > 0ull && static_cast<uint64_t>(total_slab_bytes) >= (stg.team_l3_bytes >> 1u);
}

enum class StagedIoMode : uint8_t {
    InPlace = 0,
    FromSrc = 1,
    XorAcc = 2,
};

struct StageWindow {
    uint32_t s_lo = 0u;
    uint32_t s_hi = 0u;
};

struct StagePlan {
    uint32_t q_bot = 0u;
    uint32_t num_windows = 0u;
    StageWindow wins[4]{};  // ordered bottom-up: wins[0].s_lo == q_bot, wins[nw-1].s_hi == top_q
};

}  // namespace

ScheduleConfig make_regime2b32_config(uint32_t N,
                                      uint32_t K,
                                      uint32_t num_threads,
                                      uint32_t chunk_bytes) noexcept {
    ScheduleConfig sc{};
    sc.family = CodecFamily::Regime2B_TowerLCH;
    sc.N = N;
    sc.K = K;
    sc.M = (N >= K) ? (N - K) : 0u;
    sc.symbol_bits = 32u;
    sc.chunk_bytes = (chunk_bytes >= 128u) ? (chunk_bytes & ~uint32_t(127u)) : 128u;
    sc.unroll_factor = 2u;
    sc.use_planar_layout = true;
    sc.use_hugepages = true;
    sc.num_threads = (num_threads == 0u) ? 1u : num_threads;
    sc.parallel_strategy = (sc.num_threads <= 1u) ? ParallelStrategy::SingleThread
                                                  : ParallelStrategy::ShardChunkParallel;
    const uint32_t n_par = next_pow2_u32(std::max<uint32_t>(2u, N));
    const uint32_t dim = std::min<uint32_t>(kMaxPhiLCH32Dim, log2_pow2_u32(n_par));
    sc.num_stages = static_cast<uint8_t>(dim);
    for (uint32_t s = 0u; s < dim && s < sc.stage_radices.size(); ++s) {
        sc.stage_radices[s] = StageRadix::Radix8;
    }
    sc.basis.field_bits = 32u;
    sc.basis.frobenius_degree = 1u;
    sc.basis.tower_alpha = kDefaultTowerAlpha;
    sc.basis.dim = static_cast<uint8_t>(dim);
    sc.basis.phi8_invariant_dim = static_cast<uint8_t>(dim);
    sc.basis.deg4_repr = Deg4Representation::IteratedQuadraticTower;
    sc.basis.deg4_extension_poly = kDefaultTower32Beta;
    sc.basis.affine_shift = 0u;
    sc.basis.gl8_conjugation = kGF256AffineIdentity;
    sc.basis.is_standard_cantor = true;
    for (uint32_t j = 0u; j < 8u; ++j) {
        sc.basis.basis_vectors[j] = kCantor8[j];
        sc.basis.basis_vectors[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8;
        sc.basis.basis_vectors[16u + j] = static_cast<uint32_t>(kCantor8[j]) << 16;
    }
    return sc;
}

// ============================================================================
// Regime2BTowerLCH32::Impl
// ============================================================================

struct Regime2BTowerLCH32::Impl {
    const r2b32::R2B32KernelTable* kt = nullptr;
    uint32_t N = 0u;
    uint32_t K = 0u;
    uint32_t M = 0u;
    uint8_t alpha = kDefaultTowerAlpha;
    uint16_t beta = kDefaultTower32Beta;
    uint32_t gamma = 0u;
    uint32_t max_threads = 1u;
    uint32_t hw_num_ccds = 1u;
    uint64_t hw_l3_bytes_per_ccd = uint64_t{32u} * 1024u * 1024u;
    uint32_t cfg_chunk_bytes = 4096u;
    uint32_t eff_cap = 4194304u;
    uint32_t sec_isa_tier = 1u;
    bool use_nt_stores = false;
    uint8_t nt_policy = 0u;

    PhiLCH32Profile profile = PhiLCH32Profile::HighRate;
    PhiLCH32SpilloverMode spillover_mode = PhiLCH32SpilloverMode::None;
    bool has_spillover = false;
    uint32_t n_par = 2u;
    uint32_t n_dim = 1u;
    uint32_t T = 1u;
    uint32_t t_dim = 0u;
    uint32_t num_blocks = 2u;
    uint32_t bulk_k = 0u;         // HighRate: bulk data count in [T..n_par)
    uint32_t bulk_r = 0u;         // LowRate:  bulk parity count in [T..n_par)
    uint32_t spillover_count = 0u;
    uint32_t spillover_d = 0u;

    // Compact LCH recurrence tables (< 8 KiB total!)
    std::array<uint32_t, kDimBuf> basis_v{};
    std::array<uint32_t, kDimBuf> b{};
    std::array<uint32_t, kDimBuf> b_inv{};
    std::array<uint32_t, kDimBuf> c{};
    std::array<uint32_t, kDimBuf> s_gamma{};
    std::array<uint32_t, kDimBuf> sbar_gamma{};
    std::array<uint8_t, kDimBuf> f4_omega{};
    std::array<std::array<uint32_t, kDimBuf>, kDimBuf> s_basis{};
    std::array<std::array<uint32_t, kDimBuf>, kDimBuf> sbar_basis{};
    // Binary-increment prefix XOR table: tw_diff[st][k] = XOR_{j=0..k} sbar_basis[st][st + 1 + j]
    std::array<std::array<uint32_t, kDimBuf>, kDimBuf> tw_diff{};
    bool all_unit_deriv = true;
    bool pts_gf16_ok = false;       // point(pidx) < 65536 for all pidx < 65536
    bool subfield_gf16_ok = false;  // pts_gf16_ok && T <= 32768 && s_t(V_16) subset GF(2^16)
    bool pure_gf8_st0_lo256 = false;   // gamma==0 && all_unit_deriv && sbar_st(V_8) < 256 for st=0..7
    bool pure_gf8_st1_lo512 = false;   // gamma==0 && all_unit_deriv && sbar_st(V_9) < 256 for st=1..8
    bool pure_gf8_st2_lo1024 = false;  // gamma==0 && all_unit_deriv && sbar_st(V_10) < 256 for st=2..9
    bool pure_gf16_st0_lo65536 = false;  // pure_gf8_st0_lo256 && sbar_st(V_16) < 65536 for st=0..t_dim-1
    r2b32::R2B32S64DeferredTables s64_tbl{};

    // Returns the active deferred-shear / zero-copy forward egress callback table (C-3c):
    // checks optional non-GFNI `kt->deferred_shear_ops` first, then `kt->loc_ops`, requiring
    // all 5 callbacks used across the 6 deferred-shear & shared egress sites to be non-null.
    inline const r2b32::R2B32LocatorOps* active_ds_ops() const noexcept {
        const r2b32::R2B32LocatorOps* ops =
            (kt->deferred_shear_ops != nullptr) ? kt->deferred_shear_ops : kt->loc_ops;
        if (!ops) return nullptr;
        if (!ops->tower32_r2_rows_lin || !ops->tower32_leaf_lin ||
            !ops->tower32_st0_fwd_to_ptrs || !ops->sub_r8_rows ||
            !ops->tower32_st0_inv_from_ptrs) {
            return nullptr;
        }
        return ops;
    }

    // 3x8-bit split evaluation point tables (3 KiB, L1d-resident) for up to 2^24 points!
    std::array<uint32_t, 256> pt0{};  // pt0[0] = gamma, span basis_v[0..7]
    std::array<uint32_t, 256> pt1{};  // pt1[0] = 0,     span basis_v[8..15]
    std::array<uint32_t, 256> pt2{};  // pt2[0] = 0,     span basis_v[16..23]

    // Compact SIMD locator & bottom-leaf tables (< 15 KiB, L1d-resident)
    TowerTwiddle tw_beta{};
    r2b32::LinTw32 tw_b0{};
    r2b32::LinTw32 tw32_diff_lin[kDimBuf][kDimBuf]{};
    r2b32::LinTw32 leaf_blk_diff[5][kDimBuf]{};
    uint8_t leaf_rel_tw[5][9][16]{};
    r2b32::LinTw32 batch32_tw_s[5][16]{};
    std::array<uint8_t, 256> alpha_mul_tbl{};
    std::array<uint8_t, 256> alpha_sq_mul_tbl{};
    std::array<uint8_t, 256> alpha_x_sq_tbl{};
    std::array<uint8_t, 256> gf8_sqrt_tbl{};
    bool beta_is_alpha_u = true;

    inline uint16_t gf16_sqrt(uint16_t z) const noexcept {
        const uint8_t z0 = static_cast<uint8_t>(z & 0xFFu);
        const uint8_t z1 = static_cast<uint8_t>(z >> 8u);
        const uint8_t s1 = gf8_sqrt_tbl[z1];
        const uint8_t s0 = gf8_sqrt_tbl[static_cast<uint8_t>(z0 ^ alpha_mul_tbl[z1])];
        return static_cast<uint16_t>(s0) | (static_cast<uint16_t>(s1) << 8u);
    }

    inline uint32_t gf32_sqrt(uint32_t x) const noexcept {
        const uint16_t x0 = static_cast<uint16_t>(x & 0xFFFFu);
        const uint16_t x1 = static_cast<uint16_t>(x >> 16u);
        const uint16_t r1 = gf16_sqrt(x1);
        const uint16_t bx1 = tower_mul_fast(beta, x1);
        const uint16_t r0 = gf16_sqrt(static_cast<uint16_t>(x0 ^ bx1));
        return static_cast<uint32_t>(r0) | (static_cast<uint32_t>(r1) << 16u);
    }

    inline TowerTwiddle make_tw16_fast(uint16_t w) const noexcept {
        const uint8_t lo = static_cast<uint8_t>(w & 0xFFu);
        const uint8_t hi = static_cast<uint8_t>(w >> 8u);
        const TwiddleKind kind =
            (w == 0u) ? TwiddleKind::Zero
                      : ((w == 1u) ? TwiddleKind::One
                                   : ((hi == 0u) ? TwiddleKind::Subfield : TwiddleKind::General));
        return TowerTwiddle{lo, alpha_mul_tbl[hi], static_cast<uint8_t>(lo ^ hi), kind};
    }

    inline uint16_t tower_mul_fast(uint16_t lhs, uint16_t rhs) const noexcept {
        const uint8_t a0 = static_cast<uint8_t>(lhs & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(lhs >> 8u);
        const uint8_t b0 = static_cast<uint8_t>(rhs & 0xFFu);
        const uint8_t b1 = static_cast<uint8_t>(rhs >> 8u);
        const uint8_t p0 = gf256_mul(a0, b0);
        const uint8_t p1 = alpha_mul_tbl[gf256_mul(a1, b1)];
        const uint8_t p2 = gf256_mul(static_cast<uint8_t>(a0 ^ a1), static_cast<uint8_t>(b0 ^ b1));
        return tower_pack(static_cast<uint8_t>(p0 ^ p1), static_cast<uint8_t>(p0 ^ p2));
    }

    inline uint16_t tower_square_fast(uint16_t a) const noexcept {
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
        return tower_pack(static_cast<uint8_t>(gf256_square(a0) ^ alpha_x_sq_tbl[a1]), gf256_square(a1));
    }

    inline uint16_t tower_inv_fast(uint16_t a) const noexcept {
        if (a == 0u) return 0u;
        const uint8_t a0 = static_cast<uint8_t>(a & 0xFFu);
        const uint8_t a1 = static_cast<uint8_t>(a >> 8u);
        const uint8_t a01 = static_cast<uint8_t>(a0 ^ a1);
        const uint8_t n = static_cast<uint8_t>(gf256_mul(a0, a01) ^ alpha_x_sq_tbl[a1]);
        const uint8_t inv_n = kGF256Tables.inv_table[n];
        return tower_pack(gf256_mul(a01, inv_n), gf256_mul(a1, inv_n));
    }

    inline r2b32::LinTw32 make_lin_tw32_fast(uint32_t w) const noexcept {
        if (beta_is_alpha_u) {
            const uint8_t w00 = static_cast<uint8_t>(w);
            const uint8_t w01 = static_cast<uint8_t>(w >> 8u);
            const uint8_t w10 = static_cast<uint8_t>(w >> 16u);
            const uint8_t w11 = static_cast<uint8_t>(w >> 24u);
            const uint8_t z0 = alpha_sq_mul_tbl[w11];
            const uint8_t z1 = alpha_mul_tbl[static_cast<uint8_t>(w10 ^ w11)];
            const uint8_t s0 = static_cast<uint8_t>(w00 ^ w10);
            const uint8_t s1 = static_cast<uint8_t>(w01 ^ w11);
            return r2b32::LinTw32{{
                w00, alpha_mul_tbl[w01], static_cast<uint8_t>(w00 ^ w01),
                z0, alpha_mul_tbl[z1], static_cast<uint8_t>(z0 ^ z1),
                s0, alpha_mul_tbl[s1], static_cast<uint8_t>(s0 ^ s1),
                0u, 0u, 0u, 0u, 0u, 0u, 0u
            }};
        }
        return r2b32::make_lin_tw32(w, alpha, beta);
    }

    // Static Spillover Block-0 Interpolation tables (computed ONCE at plan time; <= 32 MiB max!):
    //   - Cauchy:   M * d (HighRate) or d * K (LowRate) pre-folded Tower32Twiddles (<= 2 MiB)
    //   - MiniLCH:  mini_lam_surv + mini_inv_lam_d (total T uint32_ts <= 32 MiB)
    NothrowVec<Tower32Twiddle> cauchy_tw;
    NothrowVec<uint32_t> mini_lam_surv;
    NothrowVec<uint32_t> mini_inv_lam_d;
    bool init_oom = false;

    // ------------------------------------------------------------------------
    // O(1) Finite Field & Evaluation Point Helpers
    // ------------------------------------------------------------------------

    inline uint32_t gf_mul(uint32_t a, uint32_t b_val) const noexcept {
        return tower32_mul(a, b_val, alpha, beta);
    }

    inline uint32_t gf_inv(uint32_t a) const noexcept {
        return tower32_inv(a, alpha, beta);
    }

    inline uint32_t gf_div(uint32_t a, uint32_t b_val) const noexcept {
        return tower32_div(a, b_val, alpha, beta);
    }

    inline uint32_t point(uint32_t idx) const noexcept {
        return pt0[idx & 255u] ^ pt1[(idx >> 8u) & 255u] ^ pt2[(idx >> 16u) & 255u];
    }

    inline uint32_t subspace_point(uint32_t idx) const noexcept {
        return (pt0[idx & 255u] ^ gamma) ^ pt1[(idx >> 8u) & 255u] ^ pt2[(idx >> 16u) & 255u];
    }

    // Exact s_j(subspace_point(idx)) in O(popcount(idx >> j)) XORs!
    inline uint32_t eval_s_subspace(uint32_t j, uint32_t idx) const noexcept {
        if (j >= n_dim) return 0u;
        uint32_t acc = 0u;
        uint32_t bits = idx >> j;
        while (bits != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(bits));
            if (j + k < kMaxPhiLCH32Dim) acc ^= s_basis[j][j + k];
            bits &= bits - 1u;
        }
        return acc;
    }

    inline uint32_t eval_s_bar_point(uint32_t j, uint32_t idx) const noexcept {
        if (j >= n_dim) return sbar_gamma[j];
        uint32_t acc = sbar_gamma[j];
        uint32_t bits = idx >> j;
        while (bits != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(bits));
            if (j + k < kMaxPhiLCH32Dim) acc ^= sbar_basis[j][j + k];
            bits &= bits - 1u;
        }
        return acc;
    }

    // Exact twiddle s_bar_st(point(blk)) for butterfly group at index `blk` (aligned to 2^(st+1)).
    inline uint32_t twiddle_raw(uint32_t st, uint32_t blk) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return 0u;
        uint32_t acc = sbar_gamma[st];
        uint32_t bits = blk >> (st + 1u);
        while (bits != 0u) {
            const uint32_t k = static_cast<uint32_t>(std::countr_zero(bits));
            const uint32_t idx = st + 1u + k;
            if (idx < kMaxPhiLCH32Dim) acc ^= sbar_basis[st][idx];
            bits &= bits - 1u;
        }
        return acc;
    }

    // Dynamic per-(shift, q) subfield collapse tier (exact match with tower_lch32.py:211-225).
    inline StageTier stage_tier_in_block(uint32_t st, uint32_t shift, uint32_t q) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return StageTier::GF2p32;
        uint32_t mask_or = twiddle_raw(st, shift);
        const uint32_t lim = std::min<uint32_t>(q, kMaxPhiLCH32Dim);
        for (uint32_t k = st + 1u; k < lim; ++k) {
            mask_or |= sbar_basis[st][k];
        }
        if ((mask_or >> 8u) == 0u) return StageTier::GF256;
        if ((mask_or >> 16u) == 0u) return StageTier::GF65536;
        return StageTier::GF2p32;
    }

    // O(1) coordinate mapping between parent [0..n_par) and user [0..K-1] data / [0..M-1] parity.
    inline uint32_t data_parent_idx(uint32_t j) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            return j;
        }
        if (!has_spillover || j < bulk_k) {
            return T + j;
        }
        return M + (j - bulk_k);
    }

    inline uint32_t parity_parent_idx(uint32_t j) const noexcept {
        if (profile == PhiLCH32Profile::HighRate) {
            return j;
        }
        if (!has_spillover || j < bulk_r) {
            return T + j;
        }
        return K + (j - bulk_r);
    }

    // ------------------------------------------------------------------------
    // Montgomery Batch Inversion (Zero Heap Allocations! SIMD + Parallel!)
    //   out[i] = vals[i]^{-1} for i in [0..n-1] (out must not alias vals when n > 1).
    // ------------------------------------------------------------------------

    void montgomery_batch_inv_scalar(const uint32_t* vals, uint32_t* out, uint32_t n) const noexcept {
        if (n == 0u) return;
        if (n == 1u) {
            out[0] = gf_inv(vals[0]);
            return;
        }
        out[0] = vals[0];
        for (uint32_t i = 1u; i < n; ++i) {
            out[i] = gf_mul(out[i - 1u], vals[i]);
        }
        uint32_t inv_acc = gf_inv(out[n - 1u]);
        for (uint32_t i = n - 1u; i > 0u; --i) {
            out[i] = gf_mul(inv_acc, out[i - 1u]);
            inv_acc = gf_mul(inv_acc, vals[i]);
        }
        out[0] = inv_acc;
    }

    void montgomery_batch_inv(const uint32_t* vals, uint32_t* out, uint32_t n) const noexcept {
        if (n == 0u) return;
        if (kt->loc_ops != nullptr && n >= 64u) {
            const uint32_t n_blocks = n >> 5u;
            const uint32_t n_main = n_blocks << 5u;
            alignas(64) uint32_t final32[32];
            alignas(64) uint32_t inv32[32];
            alignas(64) uint8_t scr256[256];
            kt->loc_ops->mont_fwd_pass(vals, out, n_blocks, final32, alpha, tw_beta);
            // Invert 32 lane products (1 gf_inv + 93 gf_muls if all nonzero, else lane-safe gf_inv)
            bool any_zero = false;
            for (uint32_t k = 0u; k < 32u; ++k) {
                if (final32[k] == 0u) { any_zero = true; break; }
            }
            if (!any_zero) {
                montgomery_batch_inv_scalar(final32, inv32, 32u);
            } else {
                for (uint32_t k = 0u; k < 32u; ++k) inv32[k] = gf_inv(final32[k]);
            }
            kt->loc_ops->mont_bwd_pass(vals, out, n_blocks, inv32, scr256, alpha, tw_beta);
            if (n_main < n) {
                montgomery_batch_inv_scalar(vals + n_main, out + n_main, n - n_main);
            }
            return;
        }
        montgomery_batch_inv_scalar(vals, out, n);
    }

    [[nodiscard]] bool montgomery_batch_inv_par(const uint32_t* vals,
                                                uint32_t* out,
                                                uint32_t n,
                                                PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || n < 16384u) {
            montgomery_batch_inv(vals, out, n);
            return true;
        }
        const uint32_t max_chunks = std::min<uint32_t>(pool->num_threads(), n / 2048u);
        if (max_chunks <= 1u) {
            montgomery_batch_inv(vals, out, n);
            return true;
        }
        const uint32_t total_blks = (n + 31u) >> 5u;
        return pool->dispatch_shard_chunk_parallel(
            max_chunks, [&](const ThreadContext&, size_t cb, size_t ce) noexcept {
                for (size_t c_idx = cb; c_idx < ce; ++c_idx) {
                    const uint32_t b0 = static_cast<uint32_t>((static_cast<uint64_t>(total_blks) * c_idx) / max_chunks);
                    const uint32_t b1 = static_cast<uint32_t>((static_cast<uint64_t>(total_blks) * (c_idx + 1u)) / max_chunks);
                    const uint32_t i0 = std::min<uint32_t>(n, b0 << 5u);
                    const uint32_t i1 = std::min<uint32_t>(n, b1 << 5u);
                    if (i0 < i1) {
                        montgomery_batch_inv(vals + i0, out + i0, i1 - i0);
                    }
                }
            });
    }

    // ------------------------------------------------------------------------
    // Scalar GF(2^32) LCH-FFT / IFFT, Formal Derivative & Monic Subproduct Tree
    //   (100% Zero Heap Allocations — operates strictly on caller workspace slices!)
    // ------------------------------------------------------------------------

    inline uint32_t mul_scalar_tier(uint32_t a, uint32_t w, StageTier tier) const noexcept {
        if (w == 0u || a == 0u) return 0u;
        if (w == 1u) return a;
        if (tier == StageTier::GF256) {
            const uint8_t c0 = static_cast<uint8_t>(w & 0xFFu);
            return tower32_pack4(
                gf256_mul(static_cast<uint8_t>(a & 0xFFu), c0),
                gf256_mul(static_cast<uint8_t>((a >> 8u) & 0xFFu), c0),
                gf256_mul(static_cast<uint8_t>((a >> 16u) & 0xFFu), c0),
                gf256_mul(static_cast<uint8_t>((a >> 24u) & 0xFFu), c0));
        }
        if (tier == StageTier::GF65536) {
            const uint16_t w16 = static_cast<uint16_t>(w & 0xFFFFu);
            return tower32_pack(tower_mul(tower32_lo16(a), w16, alpha),
                                tower_mul(tower32_hi16(a), w16, alpha));
        }
        return gf_mul(a, w);
    }

    void lch_fft_scalar(uint32_t* buf, uint32_t size, uint32_t shift) const noexcept {
        if (size <= 1u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        for (int s = static_cast<int>(q) - 1; s >= 0; --s) {
            const uint32_t st = static_cast<uint32_t>(s);
            const StageTier tier = stage_tier_in_block(st, shift, q);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            uint32_t tw = twiddle_raw(st, shift);
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(g));
                    if (tz < kMaxPhiLCH32Dim) tw ^= tw_diff[st][tz];
                }
                uint32_t* px = buf + static_cast<size_t>(g) * step;
                uint32_t* py = px + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) py[i] ^= px[i];
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ox = px[i];
                        px[i] = ox ^ py[i];
                        py[i] = ox;
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t yv = py[i];
                        const uint32_t nx = px[i] ^ mul_scalar_tier(yv, tw, tier);
                        px[i] = nx;
                        py[i] = nx ^ yv;
                    }
                }
            }
        }
    }

    void lch_ifft_scalar(uint32_t* buf, uint32_t size, uint32_t shift) const noexcept {
        if (size <= 1u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        for (uint32_t st = 0u; st < q; ++st) {
            const StageTier tier = stage_tier_in_block(st, shift, q);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const uint32_t num_g = size >> (st + 1u);
            uint32_t tw = twiddle_raw(st, shift);
            for (uint32_t g = 0u; g < num_g; ++g) {
                if (g > 0u) {
                    const uint32_t tz = static_cast<uint32_t>(std::countr_zero(g));
                    if (tz < kMaxPhiLCH32Dim) tw ^= tw_diff[st][tz];
                }
                uint32_t* px = buf + static_cast<size_t>(g) * step;
                uint32_t* py = px + half;
                if (tw == 0u) {
                    for (uint32_t i = 0u; i < half; ++i) py[i] ^= px[i];
                } else if (tw == 1u) {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ox = px[i];
                        const uint32_t oy = py[i];
                        px[i] = oy;
                        py[i] = ox ^ oy;
                    }
                } else {
                    for (uint32_t i = 0u; i < half; ++i) {
                        const uint32_t ny = px[i] ^ py[i];
                        py[i] = ny;
                        px[i] ^= mul_scalar_tier(ny, tw, tier);
                    }
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 32-Wide Planar SIMD LCH-FFT / IFFT on uint32_t Arrays (Stages >= 5 reuse
    // 128B slab kernels; Stages 0..4 run fused 32-lane leaf5 GFNI!)
    // ------------------------------------------------------------------------

    CHEETAH_NOINLINE void lch_planar_upper_step(uint8_t* planar,
                                                uint32_t q,
                                                uint32_t shift,
                                                uint32_t step,
                                                StageTier tier,
                                                bool forward) const noexcept {
        const uint32_t R = uint32_t{1} << (q - 5u);
        constexpr size_t kRowStride = 128u;
        if (step == 3u) {
            const uint32_t eighth_r = R >> 3u;
            const uint32_t eighth_e = eighth_r << 5u;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(q - 1u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift + 4u * eighth_e)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 2u * eighth_e)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 4u * eighth_e)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 6u * eighth_e)),
            };
            const size_t row_step = static_cast<size_t>(eighth_r) * kRowStride;
            if (kt->loc_ops != nullptr) {
                kt->loc_ops->sub_r8_rows(planar, row_step, eighth_r, kRowStride, tw7, forward);
            } else {
                for (uint32_t i = 0u; i < eighth_r; ++i) {
                    uint8_t* p = planar + static_cast<size_t>(i) * kRowStride;
                    if (forward) kt->sub_r8_fwd(p, row_step, tw7, kRowStride);
                    else kt->sub_r8_inv(p, row_step, tw7, kRowStride);
                }
            }
            return;
        }
        if (step == 2u) {
            const uint32_t quarter_r = R >> 2u;
            const uint32_t quarter_e = quarter_r << 5u;
            const uint32_t w02 = twiddle_raw(q - 1u, shift);
            const uint32_t w01 = twiddle_raw(q - 2u, shift);
            const uint32_t w23 = twiddle_raw(q - 2u, shift + 2u * quarter_e);
            if (tier == StageTier::GF256) {
                for (uint32_t i = 0u; i < quarter_r; ++i) {
                    uint8_t* p0 = planar + static_cast<size_t>(i) * kRowStride;
                    uint8_t* p1 = planar + static_cast<size_t>(i + quarter_r) * kRowStride;
                    uint8_t* p2 = planar + static_cast<size_t>(i + 2u * quarter_r) * kRowStride;
                    uint8_t* p3 = planar + static_cast<size_t>(i + 3u * quarter_r) * kRowStride;
                    if (forward) {
                        kt->sub_r4_fwd(p0, p1, p2, p3, static_cast<uint8_t>(w02),
                                       static_cast<uint8_t>(w01), static_cast<uint8_t>(w23), kRowStride);
                    } else {
                        kt->sub_r4_inv(p0, p1, p2, p3, static_cast<uint8_t>(w02),
                                       static_cast<uint8_t>(w01), static_cast<uint8_t>(w23), kRowStride);
                    }
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                if (kt->loc_ops != nullptr) {
                    kt->loc_ops->tower16_r4_rows(
                        planar,
                        planar + static_cast<size_t>(quarter_r) * kRowStride,
                        planar + static_cast<size_t>(2u * quarter_r) * kRowStride,
                        planar + static_cast<size_t>(3u * quarter_r) * kRowStride,
                        quarter_r, kRowStride, tw02, tw01, tw23, forward);
                } else {
                    for (uint32_t i = 0u; i < quarter_r; ++i) {
                        uint8_t* p0 = planar + static_cast<size_t>(i) * kRowStride;
                        uint8_t* p1 = planar + static_cast<size_t>(i + quarter_r) * kRowStride;
                        uint8_t* p2 = planar + static_cast<size_t>(i + 2u * quarter_r) * kRowStride;
                        uint8_t* p3 = planar + static_cast<size_t>(i + 3u * quarter_r) * kRowStride;
                        if (forward) kt->tower16_r4_fwd(p0, p1, p2, p3, tw02, tw01, tw23, kRowStride);
                        else kt->tower16_r4_inv(p0, p1, p2, p3, tw02, tw01, tw23, kRowStride);
                    }
                }
            }
            return;
        }
        const uint32_t half_r = R >> 1u;
        const uint32_t w = twiddle_raw(q - 1u, shift);
        if (tier != StageTier::GF2p32) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
            for (uint32_t i = 0u; i < half_r; ++i) {
                uint8_t* px = planar + static_cast<size_t>(i) * kRowStride;
                uint8_t* py = planar + static_cast<size_t>(i + half_r) * kRowStride;
                if (forward) kt->tower16_r2_fwd(px, py, tw, kRowStride);
                else kt->tower16_r2_inv(px, py, tw, kRowStride);
            }
        } else if (kt->loc_ops != nullptr) {
            const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
            kt->loc_ops->tower32_r2_rows_lin(
                planar, planar + static_cast<size_t>(half_r) * kRowStride, half_r, kRowStride, ltw, forward);
        } else {
            const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
            for (uint32_t i = 0u; i < half_r; ++i) {
                uint8_t* px = planar + static_cast<size_t>(i) * kRowStride;
                uint8_t* py = planar + static_cast<size_t>(i + half_r) * kRowStride;
                if (forward) kt->tower32_r2_fwd(px, py, tw, kRowStride);
                else kt->tower32_r2_inv(px, py, tw, kRowStride);
            }
        }
    }

    void choose_planar_upper_step(uint32_t q,
                                  uint32_t shift,
                                  uint32_t& step,
                                  StageTier& tier) const noexcept {
        const uint32_t rem = q - 5u;
        const StageTier t_hi = stage_tier_in_block(q - 1u, shift, q);
        if (rem >= 3u && t_hi == StageTier::GF256 &&
            stage_tier_in_block(q - 2u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 3u, shift, q) == StageTier::GF256) {
            step = 3u;
            tier = StageTier::GF256;
            return;
        }
        if (rem >= 2u && t_hi != StageTier::GF2p32 &&
            stage_tier_in_block(q - 2u, shift, q) != StageTier::GF2p32) {
            const StageTier t_lo = stage_tier_in_block(q - 2u, shift, q);
            step = 2u;
            tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                       ? StageTier::GF256
                       : StageTier::GF65536;
            return;
        }
        step = 1u;
        tier = t_hi;
    }

    void lch_fft_planar_rec(uint8_t* root_planar, uint32_t root_q, uint32_t root_shift) const noexcept {
        if (root_q <= 5u) return;
        struct PlanarFftFrame {
            uint32_t shift;
            uint8_t q;
            uint8_t step;
            uint8_t next_child;
        };
        PlanarFftFrame stk[kMaxPhiLCH32Dim];
        uint32_t sp = 0u;
        stk[sp++] = PlanarFftFrame{root_shift, static_cast<uint8_t>(root_q), 0u, 0u};
        while (sp > 0u) {
            PlanarFftFrame& fr = stk[sp - 1u];
            if (fr.step == 0u) {
                uint32_t step = 1u;
                StageTier tier = StageTier::GF2p32;
                choose_planar_upper_step(fr.q, fr.shift, step, tier);
                uint8_t* const cur_pl =
                    root_planar + (static_cast<size_t>((fr.shift - root_shift) >> 5u) << 7u);
                lch_planar_upper_step(cur_pl, fr.q, fr.shift, step, tier, true);
                if (static_cast<uint32_t>(fr.q) - step <= 5u) {
                    --sp;
                    continue;
                }
                fr.step = static_cast<uint8_t>(step);
                fr.next_child = 0u;
            }
            const uint32_t nsub = uint32_t{1} << fr.step;
            if (fr.next_child >= nsub) {
                --sp;
                continue;
            }
            const uint32_t c_idx = fr.next_child++;
            const uint32_t sub_q = static_cast<uint32_t>(fr.q) - fr.step;
            const uint32_t sub_e = uint32_t{1} << sub_q;
            stk[sp++] = PlanarFftFrame{fr.shift + c_idx * sub_e, static_cast<uint8_t>(sub_q), 0u, 0u};
        }
    }

    void lch_ifft_planar_rec(uint8_t* root_planar, uint32_t root_q, uint32_t root_shift) const noexcept {
        if (root_q <= 5u) return;
        struct PlanarIfftFrame {
            uint32_t shift;
            uint8_t q;
            uint8_t step;
            StageTier tier;
            uint8_t next_child;
        };
        PlanarIfftFrame stk[kMaxPhiLCH32Dim];
        uint32_t sp = 0u;
        stk[sp++] = PlanarIfftFrame{root_shift, static_cast<uint8_t>(root_q), 0u, StageTier::GF2p32, 0u};
        while (sp > 0u) {
            PlanarIfftFrame& fr = stk[sp - 1u];
            if (fr.step == 0u) {
                uint32_t step = 1u;
                StageTier tier = StageTier::GF2p32;
                choose_planar_upper_step(fr.q, fr.shift, step, tier);
                fr.step = static_cast<uint8_t>(step);
                fr.tier = tier;
                fr.next_child = 0u;
            }
            const uint32_t sub_q = static_cast<uint32_t>(fr.q) - fr.step;
            const uint32_t nsub = (sub_q > 5u) ? (uint32_t{1} << fr.step) : 0u;
            if (fr.next_child < nsub) {
                const uint32_t c_idx = fr.next_child++;
                const uint32_t sub_e = uint32_t{1} << sub_q;
                stk[sp++] = PlanarIfftFrame{
                    fr.shift + c_idx * sub_e, static_cast<uint8_t>(sub_q), 0u, StageTier::GF2p32, 0u};
                continue;
            }
            uint8_t* const cur_pl =
                root_planar + (static_cast<size_t>((fr.shift - root_shift) >> 5u) << 7u);
            lch_planar_upper_step(cur_pl, fr.q, fr.shift, fr.step, fr.tier, false);
            --sp;
        }
    }

    void run_leaf5_planar(uint8_t* planar, uint32_t size, uint32_t shift, bool forward) const noexcept {
        r2b32::LinTw32 base5[5];
        for (uint32_t st = 0u; st < 5u; ++st) {
            base5[st] = r2b32::make_lin_tw32(twiddle_raw(st, shift), alpha, beta);
        }
        kt->loc_ops->lch_leaf5_planar(planar, size >> 5u, base5, leaf_blk_diff, leaf_rel_tw, forward);
    }

    // Full planar FFT/IFFT on an ALREADY-packed planar buffer (size >= 64, shift % size == 0).
    void lch_fft_planar_st(uint8_t* planar, uint32_t size, uint32_t shift) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        lch_fft_planar_rec(planar, q, shift);
        run_leaf5_planar(planar, size, shift, true);
    }

    void lch_ifft_planar_st(uint8_t* planar, uint32_t size, uint32_t shift) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        run_leaf5_planar(planar, size, shift, false);
        lch_ifft_planar_rec(planar, q, shift);
    }

    void lch_fft_u32(uint32_t* buf, uint32_t size, uint32_t shift) const noexcept {
        if (size <= 1u) return;
        if (kt->loc_ops != nullptr && size >= 64u && (shift & (size - 1u)) == 0u) {
            auto* pl = reinterpret_cast<uint8_t*>(buf);
            kt->loc_ops->pack_u32_to_planar(pl, buf, size);
            lch_fft_planar_st(pl, size, shift);
            kt->loc_ops->unpack_planar_to_u32(buf, pl, size);
            return;
        }
        lch_fft_scalar(buf, size, shift);
    }

    void lch_ifft_u32(uint32_t* buf, uint32_t size, uint32_t shift) const noexcept {
        if (size <= 1u) return;
        if (kt->loc_ops != nullptr && size >= 64u && (shift & (size - 1u)) == 0u) {
            auto* pl = reinterpret_cast<uint8_t*>(buf);
            kt->loc_ops->pack_u32_to_planar(pl, buf, size);
            lch_ifft_planar_st(pl, size, shift);
            kt->loc_ops->unpack_planar_to_u32(buf, pl, size);
            return;
        }
        lch_ifft_scalar(buf, size, shift);
    }

    // Cooperative parallel SIMD LCH-FFT/IFFT on uint32_t buffer (optional keep_planar / already_planar).
    [[nodiscard]] bool lch_fft_u32_par_impl(uint32_t* buf, uint32_t size, uint32_t shift,
                                            PinnedThreadPool* pool, bool do_pack, bool do_unpack) const noexcept {
        if (size <= 1u) return true;
        if (kt->loc_ops == nullptr || size < 64u || (shift & (size - 1u)) != 0u) {
            return lch_fft_scalar_par(buf, size, shift, pool);
        }
        auto* pl = reinterpret_cast<uint8_t*>(buf);
        if (!pool || pool->num_threads() <= 1u || size < 32768u) {
            if (do_pack) kt->loc_ops->pack_u32_to_planar(pl, buf, size);
            lch_fft_planar_st(pl, size, shift);
            if (do_unpack) kt->loc_ops->unpack_planar_to_u32(buf, pl, size);
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        const uint32_t R = size >> 5u;
        const uint32_t ts_pool = pool->num_threads();
        const uint32_t min_subs = ((ts_pool & (ts_pool - 1u)) == 0u) ? ts_pool : (ts_pool * 4u);
        uint32_t q_sub = q;
        while (q_sub > 6u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        std::atomic<bool> ok{true};
        const bool disp_ok = pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            if (do_pack) {
                const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(R) * lt) / ts);
                const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(R) * (lt + 1u)) / ts);
                if (rb < re) {
                    kt->loc_ops->pack_u32_to_planar(
                        pl + static_cast<size_t>(rb) * 128u, buf + static_cast<size_t>(rb) * 32u, (re - rb) * 32u);
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            for (uint32_t rem = q; rem > q_sub; --rem) {
                const uint32_t st = rem - 1u;
                const StageTier tier = stage_tier_in_block(st, shift, q);
                const uint32_t half_r = uint32_t{1} << (st - 5u);
                const uint32_t total_b = R >> 1u;
                const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
                const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
                uint32_t last_grp = UINT32_MAX;
                TowerTwiddle tw16{};
                Tower32Twiddle tw32{};
                for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
                    const uint32_t grp = b_idx >> (st - 5u);
                    const uint32_t off = b_idx & (half_r - 1u);
                    const uint32_t r = grp << (st - 4u);
                    if (grp != last_grp) {
                        last_grp = grp;
                        const uint32_t w = twiddle_raw(st, shift + (r << 5u));
                        if (tier != StageTier::GF2p32) tw16 = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                        else tw32 = make_tower32_twiddle(w, alpha, beta);
                    }
                    uint8_t* px = pl + static_cast<size_t>(r + off) * 128u;
                    uint8_t* py = pl + static_cast<size_t>(r + off + half_r) * 128u;
                    if (tier != StageTier::GF2p32) kt->tower16_r2_fwd(px, py, tw16, 128u);
                    else kt->tower32_r2_fwd(px, py, tw32, 128u);
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            const uint32_t sub_sz = uint32_t{1} << q_sub;
            const uint32_t num_subs = size >> q_sub;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * lt) / ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (lt + 1u)) / ts);
            for (uint32_t s = sb; s < se; ++s) {
                uint8_t* sub_pl = pl + static_cast<size_t>(s) * (sub_sz >> 5u) * 128u;
                lch_fft_planar_st(sub_pl, sub_sz, shift + s * sub_sz);
                if (do_unpack) {
                    kt->loc_ops->unpack_planar_to_u32(buf + static_cast<size_t>(s) * sub_sz, sub_pl, sub_sz);
                }
            }
            if (!barrier_sync_r2b32(bar)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
        });
        return disp_ok && ok.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool lch_ifft_u32_par_impl(uint32_t* buf, uint32_t size, uint32_t shift,
                                             PinnedThreadPool* pool, bool do_pack, bool do_unpack) const noexcept {
        if (size <= 1u) return true;
        if (kt->loc_ops == nullptr || size < 64u || (shift & (size - 1u)) != 0u) {
            return lch_ifft_scalar_par(buf, size, shift, pool);
        }
        auto* pl = reinterpret_cast<uint8_t*>(buf);
        if (!pool || pool->num_threads() <= 1u || size < 32768u) {
            if (do_pack) kt->loc_ops->pack_u32_to_planar(pl, buf, size);
            lch_ifft_planar_st(pl, size, shift);
            if (do_unpack) kt->loc_ops->unpack_planar_to_u32(buf, pl, size);
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        const uint32_t R = size >> 5u;
        const uint32_t ts_pool = pool->num_threads();
        const uint32_t min_subs = ((ts_pool & (ts_pool - 1u)) == 0u) ? ts_pool : (ts_pool * 4u);
        uint32_t q_sub = q;
        while (q_sub > 6u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        std::atomic<bool> ok{true};
        const bool disp_ok = pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            const uint32_t sub_sz = uint32_t{1} << q_sub;
            const uint32_t num_subs = size >> q_sub;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * lt) / ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (lt + 1u)) / ts);
            for (uint32_t s = sb; s < se; ++s) {
                uint8_t* sub_pl = pl + static_cast<size_t>(s) * (sub_sz >> 5u) * 128u;
                if (do_pack) {
                    kt->loc_ops->pack_u32_to_planar(sub_pl, buf + static_cast<size_t>(s) * sub_sz, sub_sz);
                }
                lch_ifft_planar_st(sub_pl, sub_sz, shift + s * sub_sz);
            }
            if (!barrier_sync_r2b32(bar)) {
                ok.store(false, std::memory_order_relaxed);
                return;
            }
            for (uint32_t st = q_sub; st < q; ++st) {
                const StageTier tier = stage_tier_in_block(st, shift, q);
                const uint32_t half_r = uint32_t{1} << (st - 5u);
                const uint32_t total_b = R >> 1u;
                const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
                const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
                uint32_t last_grp = UINT32_MAX;
                TowerTwiddle tw16{};
                Tower32Twiddle tw32{};
                for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
                    const uint32_t grp = b_idx >> (st - 5u);
                    const uint32_t off = b_idx & (half_r - 1u);
                    const uint32_t r = grp << (st - 4u);
                    if (grp != last_grp) {
                        last_grp = grp;
                        const uint32_t w = twiddle_raw(st, shift + (r << 5u));
                        if (tier != StageTier::GF2p32) tw16 = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                        else tw32 = make_tower32_twiddle(w, alpha, beta);
                    }
                    uint8_t* px = pl + static_cast<size_t>(r + off) * 128u;
                    uint8_t* py = pl + static_cast<size_t>(r + off + half_r) * 128u;
                    if (tier != StageTier::GF2p32) kt->tower16_r2_inv(px, py, tw16, 128u);
                    else kt->tower32_r2_inv(px, py, tw32, 128u);
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (do_unpack) {
                const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(R) * lt) / ts);
                const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(R) * (lt + 1u)) / ts);
                if (rb < re) {
                    kt->loc_ops->unpack_planar_to_u32(
                        buf + static_cast<size_t>(rb) * 32u, pl + static_cast<size_t>(rb) * 128u, (re - rb) * 32u);
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        return disp_ok && ok.load(std::memory_order_acquire);
    }

    // Evaluate LCH polynomial `coeffs[0..len-1]` (len <= block_size + 1) on [shift .. shift+block_size)
    // into `out[0..block_size-1]`.
    void lch_eval_poly_on_block_scalar(const uint32_t* coeffs,
                                       uint32_t len,
                                       uint32_t shift,
                                       uint32_t block_size,
                                       uint32_t* out) const noexcept {
        if (len <= block_size) {
            if (len > 0u) std::memcpy(out, coeffs, static_cast<size_t>(len) * sizeof(uint32_t));
            if (len < block_size) {
                std::memset(out + len, 0, static_cast<size_t>(block_size - len) * sizeof(uint32_t));
            }
            lch_fft_u32(out, block_size, shift);
            return;
        }
        // len == block_size + 1: leading monic term coeffs[block_size] * Xbar_T(x) is constant on block!
        const uint32_t q = log2_pow2_u32(block_size);
        const uint32_t lead_val = gf_mul(coeffs[block_size], eval_s_bar_point(q, shift));
        std::memcpy(out, coeffs, static_cast<size_t>(block_size) * sizeof(uint32_t));
        out[0] ^= lead_val;
        lch_fft_u32(out, block_size, shift);
    }

    // Cache-oblivious in-place Cantor formal derivative on uint32_t array of arbitrary length `len`.
    void lch_deriv_cantor_co_u32(uint32_t* p, uint32_t len) const noexcept {
        if (len <= 1u) {
            if (len == 1u) p[0] = 0u;
            return;
        }
        if (len <= 32u) {
            for (uint32_t r = 0u; r < len; ++r) {
                uint32_t acc = 0u;
                for (uint32_t j = 0u; j < 5u; ++j) {
                    const uint32_t bit = uint32_t{1} << j;
                    if (bit >= len) break;
                    if ((r & bit) == 0u) {
                        const uint32_t idx = r | bit;
                        if (idx < len) acc ^= p[idx];
                    }
                }
                p[r] = acc;
            }
            return;
        }
        const uint32_t half = uint32_t{1} << (31u - static_cast<uint32_t>(std::countl_zero(len - 1u)));
        const uint32_t rem = len - half;
        lch_deriv_cantor_co_u32(p, half);
        const size_t rem_bytes = static_cast<size_t>(rem) * sizeof(uint32_t);
        const size_t simd_bytes = rem_bytes & ~size_t(63u);
        if (simd_bytes > 0u) {
            kt->xor_mem(reinterpret_cast<uint8_t*>(p),
                        reinterpret_cast<const uint8_t*>(p + half), simd_bytes);
        }
        for (uint32_t i = static_cast<uint32_t>(simd_bytes >> 2u); i < rem; ++i) {
            p[i] ^= p[half + i];
        }
        lch_deriv_cantor_co_u32(p + half, rem);
    }

    // Exact formal derivative of LCH polynomial `poly[0..len-1]` (len >= 1).
    // Writes derivative into `out[0..out_len-1]`. Safe when `out == poly`.
    void lch_formal_derivative_scalar(const uint32_t* poly,
                                      uint32_t len,
                                      uint32_t* out,
                                      uint32_t out_len) const noexcept {
        if (out_len == 0u) return;
        if (len <= 1u) {
            std::memset(out, 0, static_cast<size_t>(out_len) * sizeof(uint32_t));
            return;
        }
        if (all_unit_deriv) {
            if (out == poly) {
                lch_deriv_cantor_co_u32(out, len);
                if (len < out_len) {
                    std::memset(out + len, 0, static_cast<size_t>(out_len - len) * sizeof(uint32_t));
                }
                return;
            }
            if (len <= out_len) {
                std::memcpy(out, poly, static_cast<size_t>(len) * sizeof(uint32_t));
                lch_deriv_cantor_co_u32(out, len);
                if (len < out_len) {
                    std::memset(out + len, 0, static_cast<size_t>(out_len - len) * sizeof(uint32_t));
                }
                return;
            }
            if (len == out_len + 1u && (out_len & (out_len - 1u)) == 0u) {
                std::memcpy(out, poly, static_cast<size_t>(out_len) * sizeof(uint32_t));
                lch_deriv_cantor_co_u32(out, out_len);
                out[0] ^= poly[out_len];
                return;
            }
        }
        for (uint32_t r = 0u; r < out_len; ++r) {
            uint32_t acc = 0u;
            for (uint32_t j = 0u; j < kMaxPhiLCH32Dim + 1u; ++j) {
                const uint32_t bit = uint32_t{1} << j;
                if (bit >= len) break;
                if ((r & bit) == 0u) {
                    const uint32_t idx = r | bit;
                    if (idx < len) {
                        const uint32_t coeff = poly[idx];
                        if (all_unit_deriv) {
                            acc ^= coeff;
                        } else {
                            acc ^= gf_mul(coeff, gf_mul(c[j], b_inv[j]));
                        }
                    }
                }
            }
            out[r] = acc;
        }
    }

    static inline bool is_aligned_dyadic_coset(const uint32_t* pidxs, uint32_t e) noexcept {
        return e >= 2u && (e & (e - 1u)) == 0u &&
               (pidxs[0] & (e - 1u)) == 0u &&
               pidxs[e - 1u] == pidxs[0] + e - 1u;
    }

    static inline uint32_t choose_aligned_split(const uint32_t* pidxs, uint32_t e, uint32_t half_s) noexcept {
        const uint32_t lo_mid = e - half_s;
        const uint32_t hi_mid = half_s;
        if (lo_mid >= hi_mid) return half_s;
        // Fast path: contiguous interval [L, L + e)
        if (pidxs[e - 1u] == pidxs[0] + e - 1u) {
            const uint32_t L = pidxs[0];
            const uint32_t A = L + lo_mid;
            const uint32_t B = L + hi_mid;
            const uint32_t msb = 31u - static_cast<uint32_t>(std::countl_zero(A ^ B));
            const uint32_t cand = (A != 0u && static_cast<uint32_t>(std::countr_zero(A)) > msb)
                                      ? A
                                      : (B & ~((uint32_t{1} << msb) - 1u));
            return cand - L;
        }
        // General sorted indices: snap split toward highest dyadic boundary inside [pidxs[lo_mid], pidxs[hi_mid]]
        const uint32_t A = pidxs[lo_mid];
        const uint32_t B = pidxs[hi_mid];
        if (A < B) {
            const uint32_t msb = 31u - static_cast<uint32_t>(std::countl_zero(A ^ B));
            const uint32_t cand = (A != 0u && static_cast<uint32_t>(std::countr_zero(A)) > msb)
                                      ? A
                                      : (B & ~((uint32_t{1} << msb) - 1u));
            const uint32_t* it = std::lower_bound(pidxs + lo_mid, pidxs + hi_mid + 1u, cand);
            const uint32_t m = static_cast<uint32_t>(it - pidxs);
            if (m >= lo_mid && m <= hi_mid && m > 0u && m < e) return m;
        }
        return e >> 1u;
    }

    // Multiply two LCH polynomials `pa[0..d_a]` and `pb[0..d_b]` into `out[0..d_a+d_b]`
    // using `buf_a[0..sm-1]` and `buf_b[0..sm-1]` where `sm = next_pow2(d_a + d_b)`.
    void lch_mul_monic_polys(const uint32_t* pa, uint32_t d_a,
                             const uint32_t* pb, uint32_t d_b,
                             uint32_t* out,
                             uint32_t* buf_a, uint32_t* buf_b,
                             uint32_t sm) const noexcept {
        const uint32_t d = d_a + d_b;
        std::memcpy(buf_a, pa, static_cast<size_t>(d_a + 1u) * sizeof(uint32_t));
        if (d_a + 1u < sm) std::memset(buf_a + (d_a + 1u), 0, static_cast<size_t>(sm - (d_a + 1u)) * sizeof(uint32_t));
        std::memcpy(buf_b, pb, static_cast<size_t>(d_b + 1u) * sizeof(uint32_t));
        if (d_b + 1u < sm) std::memset(buf_b + (d_b + 1u), 0, static_cast<size_t>(sm - (d_b + 1u)) * sizeof(uint32_t));

        if (kt->loc_ops != nullptr && sm >= 64u) {
            auto* pl_a = reinterpret_cast<uint8_t*>(buf_a);
            auto* pl_b = reinterpret_cast<uint8_t*>(buf_b);
            kt->loc_ops->pack_u32_to_planar(pl_a, buf_a, sm);
            kt->loc_ops->pack_u32_to_planar(pl_b, buf_b, sm);
            lch_fft_planar_st(pl_a, sm, 0u);
            lch_fft_planar_st(pl_b, sm, 0u);
            kt->loc_ops->gf32_mul_planar(pl_a, pl_b, static_cast<size_t>(sm) * 4u, alpha, tw_beta);
            lch_ifft_planar_st(pl_a, sm, 0u);
            kt->loc_ops->unpack_planar_to_u32(buf_a, pl_a, sm);
        } else {
            lch_fft_scalar(buf_a, sm, 0u);
            lch_fft_scalar(buf_b, sm, 0u);
            for (uint32_t i = 0u; i < sm; ++i) buf_a[i] = gf_mul(buf_a[i], buf_b[i]);
            lch_ifft_scalar(buf_a, sm, 0u);
        }
        if (d < sm) {
            std::memcpy(out, buf_a, static_cast<size_t>(d + 1u) * sizeof(uint32_t));
        } else {
            std::memcpy(out, buf_a, static_cast<size_t>(sm) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(sm);
            if (gamma != 0u && q < 24u) out[0] ^= s_gamma[q];
            out[sm] = (q < 24u) ? b[q] : 1u;
        }
    }

    // Multiply polynomial `buf_a[0..d_other]` (already zero-padded to `S`) by aligned coset
    // `P(x) = s_k(x) + s_k(point(coset_base))` of degree `2^k` in 1 FFT + 1 IFFT!
    void lch_mul_poly_by_coset(uint32_t* buf_a,
                               uint32_t d_other,
                               uint32_t coset_base,
                               uint32_t k,
                               uint32_t S,
                               uint32_t* out) const noexcept {
        const uint32_t e_coset = uint32_t{1} << k;
        const uint32_t e_tot = d_other + e_coset;
        if (d_other + 1u < S) {
            std::memset(buf_a + (d_other + 1u), 0, static_cast<size_t>(S - (d_other + 1u)) * sizeof(uint32_t));
        }
        const uint32_t s_base = eval_s_subspace(k, coset_base);
        const uint32_t num_blks = S >> k;
        if (kt->loc_ops != nullptr && S >= 64u && e_coset >= 32u) {
            auto* pl_a = reinterpret_cast<uint8_t*>(buf_a);
            kt->loc_ops->pack_u32_to_planar(pl_a, buf_a, S);
            lch_fft_planar_st(pl_a, S, 0u);
            const size_t blk_bytes = static_cast<size_t>(e_coset) * 4u;
            for (uint32_t g = 0u; g < num_blks; ++g) {
                const uint32_t vg = eval_s_subspace(k, g << k) ^ s_base;
                const Tower32Twiddle tw = make_tower32_twiddle(vg, alpha, beta);
                kt->tower32_scale(pl_a + static_cast<size_t>(g) * blk_bytes,
                                  pl_a + static_cast<size_t>(g) * blk_bytes, tw, blk_bytes);
            }
            lch_ifft_planar_st(pl_a, S, 0u);
            kt->loc_ops->unpack_planar_to_u32(buf_a, pl_a, S);
        } else {
            lch_fft_u32(buf_a, S, 0u);
            for (uint32_t g = 0u; g < num_blks; ++g) {
                const uint32_t vg = eval_s_subspace(k, g << k) ^ s_base;
                uint32_t* p = buf_a + static_cast<size_t>(g) * e_coset;
                if (vg == 0u) {
                    std::memset(p, 0, static_cast<size_t>(e_coset) * sizeof(uint32_t));
                } else if (vg != 1u) {
                    const Tower32Twiddle tw = make_tower32_twiddle(vg, alpha, beta);
                    for (uint32_t i = 0u; i < e_coset; ++i) p[i] = gf32_mul_const(p[i], tw);
                }
            }
            lch_ifft_u32(buf_a, S, 0u);
        }
        if (e_tot < S) {
            std::memcpy(out, buf_a, static_cast<size_t>(e_tot + 1u) * sizeof(uint32_t));
        } else {
            std::memcpy(out, buf_a, static_cast<size_t>(S) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(S);
            if (gamma != 0u && q < 24u) out[0] ^= s_gamma[q];
            out[S] = (q < 24u) ? b[q] : 1u;
        }
    }

    // Non-inlined 32-wide batched SIMD leaf for 64 <= e <= 1024.
    // Kept out-of-line so recursive frames of `lch_subproduct_tree_idx` stay < 256 bytes
    // (never reserving ~37 KiB of leaf buffers on recursive stack frames!).
    CHEETAH_NOINLINE void lch_subproduct_tree_batch32_leaf(const uint32_t* pidxs,
                                                           uint32_t e,
                                                           uint32_t* out,
                                                           uint32_t* scratch16k) const noexcept {
        uint32_t starts32[32];
        uint8_t degs32[32];
        for (uint32_t l = 0u; l < 32u; ++l) {
            const uint32_t sb = (e * l) / 32u;
            const uint32_t se = (e * (l + 1u)) / 32u;
            starts32[l] = sb;
            degs32[l] = static_cast<uint8_t>(se - sb);
        }
        // Stage roots into `out[0..e-1]` (`out` has `e + 1 >= 514` words) and unpack the 32 degree-<=32
        // polynomials (`1056` words = `33 * 128 B < 36 * 128 B`) directly into `scratch16k[0..1055]`
        // (rows `0..35` of `work16k` are dead during `subproduct_batch32`'s final rows[36..68] unpack!).
        for (uint32_t i = 0u; i < e; ++i) out[i] = point(pidxs[i]);
        uint8_t* work16k = reinterpret_cast<uint8_t*>(scratch16k);
        uint32_t* polys_a = scratch16k;            // 1056 words [0..1056)
        kt->loc_ops->subproduct_batch32(out, starts32, degs32, polys_a, work16k,
                                        batch32_tw_s, s_gamma.data(), b.data(), tw_b0, alpha, tw_beta);

        uint32_t cur_degs[32];
        for (uint32_t l = 0u; l < 32u; ++l) cur_degs[l] = degs32[l];
        uint32_t* polys_b = scratch16k + 1056u;    // 1040 words [1056..2096)
        uint32_t* src_p = polys_a;
        uint32_t* dst_p = polys_b;
        uint32_t cur_cnt = 32u;
        uint32_t cur_stride = 33u;
        while (cur_cnt > 1u) {
            const uint32_t pairs = cur_cnt >> 1u;
            const uint32_t next_stride = (cur_stride - 1u) * 2u + 1u;
            // For pairs >= 2, da + db <= 512 so sm <= 512 (`tmp_a/b` fit in `[2096..3120)`).
            // For pairs == 1 (`target == out`), `src_p == polys_a` (`[0..1026)`) and `polys_b` is dead,
            // so `tmp_a = scratch16k + 1056` (`1024` words) and `tmp_b = scratch16k + 2080` (`1024` words)
            // fit in `3104 <= 4096` words with 0 B extra stack!
            uint32_t* tmp_a = (pairs == 1u) ? (scratch16k + 1056u) : (scratch16k + 2096u);
            uint32_t* tmp_b = (pairs == 1u) ? (scratch16k + 2080u) : (scratch16k + 2608u);
            for (uint32_t j = 0u; j < pairs; ++j) {
                const uint32_t da = cur_degs[2u * j];
                const uint32_t db = cur_degs[2u * j + 1u];
                const uint32_t sm = next_pow2_u32(std::max<uint32_t>(2u, da + db));
                uint32_t* target = (pairs == 1u) ? out : (dst_p + static_cast<size_t>(j) * next_stride);
                lch_mul_monic_polys(src_p + static_cast<size_t>(2u * j) * cur_stride, da,
                                    src_p + static_cast<size_t>(2u * j + 1u) * cur_stride, db,
                                    target, tmp_a, tmp_b, sm);
                cur_degs[j] = da + db;
            }
            std::swap(src_p, dst_p);
            cur_cnt = pairs;
            cur_stride = next_stride;
        }
    }

    // Zero-allocation Coset-Collapsed + 32-Wide Batched SIMD Monic LCH Subproduct Tree:
    //   Computes Lambda(x) = prod_{i=0}^{e-1} (x ^ point(pidxs[i])) of length `e + 1` into `out[0..e]`.
    //   `pidxs[0..e-1]` MUST be strictly ascending parent indices in [0..n_par).
    //   Requires `scratch` of at least `4 * next_pow2(e)` uint32_t words when e >= 2.
    void lch_subproduct_tree_idx(const uint32_t* pidxs,
                                 uint32_t e,
                                 uint32_t* out,
                                 uint32_t* scratch) const noexcept {
        if (e == 0u) {
            out[0] = 1u;
            return;
        }
        if (e == 1u) {
            out[0] = point(pidxs[0]);
            out[1] = b[0];
            return;
        }
        if (e == 2u) {
            const uint32_t r0 = point(pidxs[0]);
            const uint32_t r1 = point(pidxs[1]);
            out[0] = gf_mul(r0, r1);
            const uint32_t sum = r0 ^ r1 ^ b[0];
            out[1] = (b[0] == 1u) ? sum : gf_mul(b[0], sum);
            out[2] = b[1];
            return;
        }
        // O(1) Aligned Dyadic Coset Collapse!
        if (is_aligned_dyadic_coset(pidxs, e)) {
            const uint32_t k = log2_pow2_u32(e);
            std::memset(out, 0, static_cast<size_t>(e) * sizeof(uint32_t));
            out[0] = s_gamma[k] ^ eval_s_subspace(k, pidxs[0]);
            out[e] = b[k];
            return;
        }

        // 32-Wide Batched SIMD Leaf for 64 <= e <= 1024 (when NOT a single contiguous run that collapses faster)
        if (kt->loc_ops != nullptr && e >= 513u && e <= 1024u &&
            (reinterpret_cast<uintptr_t>(scratch) & uintptr_t{63u}) == 0u &&
            pidxs[e - 1u] != pidxs[0] + e - 1u) {
            lch_subproduct_tree_batch32_leaf(pidxs, e, out, scratch);
            return;
        }

        const uint32_t S = next_pow2_u32(e);
        const uint32_t half_s = S >> 1u;
        const uint32_t mid = choose_aligned_split(pidxs, e, half_s);
        const uint32_t e_l = mid;
        const uint32_t e_r = e - mid;

        uint32_t* buf_a = scratch;
        uint32_t* buf_b = scratch + S;
        uint32_t* child_scratch = scratch + (static_cast<size_t>(S) << 1u);

        // Single-child aligned coset short-circuit: cuts burst merges in half (1 FFT + 1 IFFT)!
        if (is_aligned_dyadic_coset(pidxs, e_l)) {
            lch_subproduct_tree_idx(pidxs + e_l, e_r, buf_a, child_scratch);
            lch_mul_poly_by_coset(buf_a, e_r, pidxs[0], log2_pow2_u32(e_l), S, out);
            return;
        }
        if (is_aligned_dyadic_coset(pidxs + e_l, e_r)) {
            lch_subproduct_tree_idx(pidxs, e_l, buf_a, child_scratch);
            lch_mul_poly_by_coset(buf_a, e_l, pidxs[e_l], log2_pow2_u32(e_r), S, out);
            return;
        }

        lch_subproduct_tree_idx(pidxs, e_l, buf_a, child_scratch);
        lch_subproduct_tree_idx(pidxs + e_l, e_r, buf_b, child_scratch);

        if (e_l + 1u < S) {
            std::memset(buf_a + (e_l + 1u), 0, static_cast<size_t>(S - (e_l + 1u)) * sizeof(uint32_t));
        }
        if (e_r + 1u < S) {
            std::memset(buf_b + (e_r + 1u), 0, static_cast<size_t>(S - (e_r + 1u)) * sizeof(uint32_t));
        }

        if (kt->loc_ops != nullptr && S >= 64u) {
            auto* pl_a = reinterpret_cast<uint8_t*>(buf_a);
            auto* pl_b = reinterpret_cast<uint8_t*>(buf_b);
            kt->loc_ops->pack_u32_to_planar(pl_a, buf_a, S);
            kt->loc_ops->pack_u32_to_planar(pl_b, buf_b, S);
            lch_fft_planar_st(pl_a, S, 0u);
            lch_fft_planar_st(pl_b, S, 0u);
            kt->loc_ops->gf32_mul_planar(pl_a, pl_b, static_cast<size_t>(S) * 4u, alpha, tw_beta);
            lch_ifft_planar_st(pl_a, S, 0u);
            kt->loc_ops->unpack_planar_to_u32(buf_a, pl_a, S);
        } else {
            lch_fft_scalar(buf_a, S, 0u);
            lch_fft_scalar(buf_b, S, 0u);
            for (uint32_t i = 0u; i < S; ++i) buf_a[i] = gf_mul(buf_a[i], buf_b[i]);
            lch_ifft_scalar(buf_a, S, 0u);
        }

        if (e < S) {
            std::memcpy(out, buf_a, static_cast<size_t>(e + 1u) * sizeof(uint32_t));
        } else {
            std::memcpy(out, buf_a, static_cast<size_t>(S) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(S);
            if (gamma != 0u && q < 24u) {
                out[0] ^= s_gamma[q];
            }
            out[S] = (q < 24u) ? b[q] : 1u;
        }
    }

    // Parallel cooperative scalar GF(2^32) LCH-FFT / IFFT (0 extra scratch, used for huge E >= 16K).
    [[nodiscard]] bool lch_fft_scalar_par(uint32_t* buf, uint32_t size, uint32_t shift,
                                          PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || size < 16384u) {
            lch_fft_scalar(buf, size, shift);
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > kMaxPhiLCH32Dim) return true;
        const uint32_t ts_pool = pool->num_threads();
        uint32_t q_sub = q;
        while (q_sub > 0u && ((uint32_t{1} << (q - q_sub)) < ts_pool || (uint32_t{1} << q_sub) > 4096u)) {
            --q_sub;
        }
        std::atomic<bool> ok{true};
        const bool disp_ok = pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            for (uint32_t rem = q; rem > q_sub; --rem) {
                const uint32_t st = rem - 1u;
                const StageTier tier = stage_tier_in_block(st, shift, q);
                const uint32_t half = uint32_t{1} << st;
                const uint32_t total_b = size >> 1u;
                const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
                const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
                uint32_t last_grp = UINT32_MAX;
                uint32_t tw = 0u;
                for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
                    const uint32_t grp = b_idx >> st;
                    const uint32_t off = b_idx & (half - 1u);
                    const uint32_t r = grp << (st + 1u);
                    if (grp != last_grp) {
                        last_grp = grp;
                        tw = twiddle_raw(st, shift + r);
                    }
                    uint32_t& xv = buf[r + off];
                    uint32_t& yv = buf[r + off + half];
                    if (tw == 0u) {
                        yv ^= xv;
                    } else if (tw == 1u) {
                        const uint32_t ox = xv;
                        xv = ox ^ yv;
                        yv = ox;
                    } else {
                        const uint32_t oy = yv;
                        const uint32_t nx = xv ^ mul_scalar_tier(oy, tw, tier);
                        xv = nx;
                        yv = nx ^ oy;
                    }
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            if (q_sub > 0u) {
                const uint32_t sub_sz = uint32_t{1} << q_sub;
                const uint32_t num_subs = size >> q_sub;
                for (uint32_t s = lt; s < num_subs; s += ts) {
                    lch_fft_scalar(buf + static_cast<size_t>(s) * sub_sz, sub_sz, shift + s * sub_sz);
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        return disp_ok && ok.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool lch_ifft_scalar_par(uint32_t* buf, uint32_t size, uint32_t shift,
                                           PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || size < 16384u) {
            lch_ifft_scalar(buf, size, shift);
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > kMaxPhiLCH32Dim) return true;
        const uint32_t ts_pool = pool->num_threads();
        uint32_t q_sub = q;
        while (q_sub > 0u && ((uint32_t{1} << (q - q_sub)) < ts_pool || (uint32_t{1} << q_sub) > 4096u)) {
            --q_sub;
        }
        std::atomic<bool> ok{true};
        const bool disp_ok = pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            if (q_sub > 0u) {
                const uint32_t sub_sz = uint32_t{1} << q_sub;
                const uint32_t num_subs = size >> q_sub;
                for (uint32_t s = lt; s < num_subs; s += ts) {
                    lch_ifft_scalar(buf + static_cast<size_t>(s) * sub_sz, sub_sz, shift + s * sub_sz);
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
            for (uint32_t st = q_sub; st < q; ++st) {
                const StageTier tier = stage_tier_in_block(st, shift, q);
                const uint32_t half = uint32_t{1} << st;
                const uint32_t total_b = size >> 1u;
                const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
                const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
                uint32_t last_grp = UINT32_MAX;
                uint32_t tw = 0u;
                for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
                    const uint32_t grp = b_idx >> st;
                    const uint32_t off = b_idx & (half - 1u);
                    const uint32_t r = grp << (st + 1u);
                    if (grp != last_grp) {
                        last_grp = grp;
                        tw = twiddle_raw(st, shift + r);
                    }
                    uint32_t& xv = buf[r + off];
                    uint32_t& yv = buf[r + off + half];
                    if (tw == 0u) {
                        yv ^= xv;
                    } else if (tw == 1u) {
                        const uint32_t ox = xv;
                        const uint32_t oy = yv;
                        xv = oy;
                        yv = ox ^ oy;
                    } else {
                        const uint32_t ny = xv ^ yv;
                        yv = ny;
                        xv ^= mul_scalar_tier(ny, tw, tier);
                    }
                }
                if (!barrier_sync_r2b32(bar)) {
                    ok.store(false, std::memory_order_relaxed);
                    return;
                }
            }
        });
        return disp_ok && ok.load(std::memory_order_acquire);
    }

    [[nodiscard]] bool lch_eval_poly_on_block_par(const uint32_t* coeffs,
                                                  uint32_t len,
                                                  uint32_t shift,
                                                  uint32_t block_size,
                                                  uint32_t* out,
                                                  PinnedThreadPool* pool) const noexcept {
        if (len <= block_size) {
            if (len > 0u) std::memcpy(out, coeffs, static_cast<size_t>(len) * sizeof(uint32_t));
            if (len < block_size) {
                std::memset(out + len, 0, static_cast<size_t>(block_size - len) * sizeof(uint32_t));
            }
            return lch_fft_u32_par_impl(out, block_size, shift, pool, true, true);
        }
        const uint32_t q = log2_pow2_u32(block_size);
        const uint32_t lead_val = gf_mul(coeffs[block_size], eval_s_bar_point(q, shift));
        std::memcpy(out, coeffs, static_cast<size_t>(block_size) * sizeof(uint32_t));
        out[0] ^= lead_val;
        return lch_fft_u32_par_impl(out, block_size, shift, pool, true, true);
    }

    template <typename Fn>
    [[nodiscard]] static CHEETAH_NOINLINE bool r2b32_pool_dispatch_chunks(PinnedThreadPool* pl, size_t n, Fn fn) noexcept {
        return pl->dispatch_shard_chunk_parallel(n, fn);
    }

    template <typename Fn>
    [[nodiscard]] static CHEETAH_NOINLINE bool r2b32_pool_dispatch_subset(PinnedThreadPool* pl, uint32_t nt_w, Fn fn) noexcept {
        return pl->dispatch_subset(nt_w, fn);
    }

    // Parallel Zero-Alloc Monic LCH Subproduct Tree (requires >= 5*S + 128 scratch words):
    //   Splits into P in {2, 4, 8, 16, 32, 64} independent subtrees, runs them in parallel, then merges bottom-up!
    struct SubprodParCtx {
        const Impl* self;
        const uint32_t* pidxs;
        uint32_t* cur_polys;
        uint32_t* work_scr;
        uint32_t* next_polys;
        uint32_t* degs;
        size_t cur_stride;
        size_t next_stride;
        uint32_t e;
        uint32_t P;
        uint32_t chunk_s;
        uint32_t pair_s;
    };

    [[nodiscard]] static CHEETAH_NOINLINE bool dispatch_subprod_leaves_mt(PinnedThreadPool* pool,
                                                                          uint32_t P,
                                                                          SubprodParCtx* sp_ctx) noexcept {
        return r2b32_pool_dispatch_chunks(
            pool, P, [sp_ctx](const ThreadContext&, size_t pb, size_t pe) noexcept {
                for (size_t p = pb; p < pe; ++p) {
                    const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(sp_ctx->e) * p) / sp_ctx->P);
                    uint32_t* dst_p = sp_ctx->cur_polys + p * sp_ctx->cur_stride;
                    uint32_t* scr_p = sp_ctx->work_scr + p * (static_cast<size_t>(sp_ctx->chunk_s) * 4u);
                    sp_ctx->self->lch_subproduct_tree_idx(sp_ctx->pidxs + sb, sp_ctx->degs[p], dst_p, scr_p);
                }
            });
    }

    [[nodiscard]] static CHEETAH_NOINLINE bool dispatch_subprod_pairs_mt(PinnedThreadPool* pool,
                                                                         uint32_t num_pairs,
                                                                         SubprodParCtx* sp_ctx) noexcept {
        return r2b32_pool_dispatch_chunks(
            pool, num_pairs, [sp_ctx](const ThreadContext&, size_t jb, size_t je) noexcept {
                for (size_t j = jb; j < je; ++j) {
                    const uint32_t d_a = sp_ctx->degs[2u * j];
                    const uint32_t d_b = sp_ctx->degs[2u * j + 1u];
                    const uint32_t sm = next_pow2_u32(d_a + d_b);
                    const uint32_t* pa = sp_ctx->cur_polys + (2u * j) * sp_ctx->cur_stride;
                    const uint32_t* pb_ptr = sp_ctx->cur_polys + (2u * j + 1u) * sp_ctx->cur_stride;
                    uint32_t* buf_a = sp_ctx->work_scr + j * (static_cast<size_t>(sp_ctx->pair_s) * 2u);
                    uint32_t* dst_j = sp_ctx->next_polys + j * sp_ctx->next_stride;
                    sp_ctx->self->lch_mul_monic_polys(pa, d_a, pb_ptr, d_b, dst_j, buf_a, buf_a + sm, sm);
                }
            });
    }

    [[nodiscard]] bool lch_subproduct_tree_idx_par(const uint32_t* pidxs,
                                                   uint32_t e,
                                                   uint32_t* out,
                                                   uint32_t* scratch,
                                                   PinnedThreadPool* pool) const noexcept {
        if (e <= 2u || is_aligned_dyadic_coset(pidxs, e)) {
            lch_subproduct_tree_idx(pidxs, e, out, scratch);
            return true;
        }
        if (!pool || pool->num_threads() <= 1u || e < 4096u ||
            pidxs[e - 1u] == pidxs[0] + e - 1u) {
            lch_subproduct_tree_idx(pidxs, e, out, scratch);
            return true;
        }
        const uint32_t S = next_pow2_u32(e);
        uint32_t P = 1u;
        while ((P << 1u) <= pool->num_threads() && (P << 1u) <= 64u &&
               (S >> 1u) >= (P << 1u) * 256u) {
            P <<= 1u;
        }
        if (P <= 1u) {
            lch_subproduct_tree_idx(pidxs, e, out, scratch);
            return true;
        }

        const uint32_t chunk_s = S / P;
        const size_t leaf_stride = static_cast<size_t>(chunk_s) + 1u;
        uint32_t* cur_polys = scratch;
        uint32_t* work_scr = scratch + static_cast<size_t>(P) * leaf_stride;
        uint32_t* degs = work_scr + static_cast<size_t>(S) * 4u;
        for (uint32_t p = 0u; p < P; ++p) {
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(e) * p) / P);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(e) * (p + 1u)) / P);
            degs[p] = se - sb;
        }

        auto* sp_ctx = reinterpret_cast<SubprodParCtx*>(
            (reinterpret_cast<uintptr_t>(degs + 64u) + alignof(SubprodParCtx) - 1u) &
            ~(uintptr_t{alignof(SubprodParCtx) - 1u}));
        sp_ctx->self = this;
        sp_ctx->pidxs = pidxs;
        sp_ctx->cur_polys = cur_polys;
        sp_ctx->work_scr = work_scr;
        sp_ctx->next_polys = work_scr + static_cast<size_t>(S) * 2u;
        sp_ctx->degs = degs;
        sp_ctx->cur_stride = leaf_stride;
        sp_ctx->next_stride = 0u;
        sp_ctx->e = e;
        sp_ctx->P = P;
        sp_ctx->chunk_s = chunk_s;
        sp_ctx->pair_s = 0u;

        if (!dispatch_subprod_leaves_mt(pool, P, sp_ctx)) return false;

        uint32_t cur_cnt = P;
        while (cur_cnt > 2u) {
            const uint32_t num_pairs = cur_cnt >> 1u;
            sp_ctx->pair_s = S / num_pairs;
            sp_ctx->next_stride = static_cast<size_t>(sp_ctx->pair_s) + 1u;
            if (!dispatch_subprod_pairs_mt(pool, num_pairs, sp_ctx)) return false;
            std::memcpy(cur_polys, sp_ctx->next_polys,
                        static_cast<size_t>(num_pairs) * sp_ctx->next_stride * sizeof(uint32_t));
            for (uint32_t j = 0u; j < num_pairs; ++j) degs[j] = degs[2u * j] + degs[2u * j + 1u];
            cur_cnt = num_pairs;
            sp_ctx->cur_stride = sp_ctx->next_stride;
        }

        return finish_subproduct_root_par(sp_ctx, S, e, out, pool);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool finish_subproduct_root_par(SubprodParCtx* sp_ctx,
                                                                   uint32_t S,
                                                                   uint32_t e,
                                                                   uint32_t* out,
                                                                   PinnedThreadPool* pool) const noexcept {
        const uint32_t d_a = sp_ctx->degs[0];
        const uint32_t d_b = sp_ctx->degs[1];
        const uint32_t* pa = sp_ctx->cur_polys;
        const uint32_t* pb_ptr = sp_ctx->cur_polys + sp_ctx->cur_stride;
        uint32_t* buf_a = sp_ctx->work_scr;
        uint32_t* buf_b = sp_ctx->work_scr + S;
        std::memcpy(buf_a, pa, static_cast<size_t>(d_a + 1u) * sizeof(uint32_t));
        if (d_a + 1u < S) {
            std::memset(buf_a + (d_a + 1u), 0, static_cast<size_t>(S - (d_a + 1u)) * sizeof(uint32_t));
        }
        std::memcpy(buf_b, pb_ptr, static_cast<size_t>(d_b + 1u) * sizeof(uint32_t));
        if (d_b + 1u < S) {
            std::memset(buf_b + (d_b + 1u), 0, static_cast<size_t>(S - (d_b + 1u)) * sizeof(uint32_t));
        }
        sp_ctx->pair_s = S;
        if (kt->loc_ops != nullptr && S >= 64u) {
            if (!lch_fft_u32_par_impl(buf_a, S, 0u, pool, true, false)) return false;
            if (!lch_fft_u32_par_impl(buf_b, S, 0u, pool, true, false)) return false;
            if (!dispatch_subprod_pointwise_gfni(pool, S >> 5u, sp_ctx)) return false;
            if (!lch_ifft_u32_par_impl(buf_a, S, 0u, pool, false, true)) return false;
        } else {
            if (!lch_fft_scalar_par(buf_a, S, 0u, pool)) return false;
            if (!lch_fft_scalar_par(buf_b, S, 0u, pool)) return false;
            if (!dispatch_subprod_pointwise_scalar(pool, S, sp_ctx)) return false;
            if (!lch_ifft_scalar_par(buf_a, S, 0u, pool)) return false;
        }
        if (e < S) {
            std::memcpy(out, buf_a, static_cast<size_t>(e + 1u) * sizeof(uint32_t));
        } else {
            std::memcpy(out, buf_a, static_cast<size_t>(S) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(S);
            if (gamma != 0u && q < 24u) out[0] ^= s_gamma[q];
            out[S] = (q < 24u) ? b[q] : 1u;
        }
        return true;
    }

    [[nodiscard]] static CHEETAH_NOINLINE bool dispatch_subprod_pointwise_gfni(PinnedThreadPool* pool,
                                                                               uint32_t n_blks,
                                                                               SubprodParCtx* sp_ctx) noexcept {
        return r2b32_pool_dispatch_chunks(
            pool, n_blks, [sp_ctx](const ThreadContext&, size_t bb, size_t be) noexcept {
                if (bb < be) {
                    uint32_t* ba = sp_ctx->work_scr;
                    const uint32_t* bb_p = sp_ctx->work_scr + sp_ctx->pair_s;
                    sp_ctx->self->kt->loc_ops->gf32_mul_planar(
                        reinterpret_cast<uint8_t*>(ba) + bb * 128u,
                        reinterpret_cast<const uint8_t*>(bb_p) + bb * 128u,
                        (be - bb) * 128u, sp_ctx->self->alpha, sp_ctx->self->tw_beta);
                }
            });
    }

    [[nodiscard]] static CHEETAH_NOINLINE bool dispatch_subprod_pointwise_scalar(PinnedThreadPool* pool,
                                                                                 uint32_t S,
                                                                                 SubprodParCtx* sp_ctx) noexcept {
        return r2b32_pool_dispatch_chunks(
            pool, S, [sp_ctx](const ThreadContext&, size_t ib, size_t ie) noexcept {
                uint32_t* ba = sp_ctx->work_scr;
                const uint32_t* bb_p = sp_ctx->work_scr + sp_ctx->pair_s;
                for (size_t i = ib; i < ie; ++i) ba[i] = sp_ctx->self->gf_mul(ba[i], bb_p[i]);
            });
    }

    // ------------------------------------------------------------------------
    // Slab Ingress / Egress Helpers (Zero-Copy on 128B*k, Pad/Unpad on 64B Tail)
    // ------------------------------------------------------------------------

    inline void load_row_slice(uint8_t* dst_row,
                               const uint8_t* src_shard,
                               size_t off,
                               size_t len) const noexcept {
        if (len < 128u) {
            pad_tail_to_128(dst_row, src_shard + off, len);
        } else {
            kt->copy_mem(dst_row, src_shard + off, len);
        }
    }

    inline void store_row_slice(uint8_t* dst_shard,
                                const uint8_t* src_row,
                                size_t off,
                                size_t len,
                                bool nt_store) const noexcept {
        if (len < 128u) {
            unpad_128_to_tail(dst_shard + off, src_row, len);
        } else if (nt_store && is_aligned64(dst_shard + off)) {
            kt->store_mem_nt(dst_shard + off, src_row, len);
        } else {
            kt->copy_mem(dst_shard + off, src_row, len);
        }
    }

    inline void store_scaled_row_slice(uint8_t* dst_shard,
                                       const uint8_t* src_row,
                                       const Tower32Twiddle& tw,
                                       size_t off,
                                       size_t len) const noexcept {
        if (len < 128u) {
            alignas(64) uint8_t tmp128[128];
            kt->tower32_scale(tmp128, src_row, tw, 128u);
            unpad_128_to_tail(dst_shard + off, tmp128, len);
        } else {
            kt->tower32_scale(dst_shard + off, src_row, tw, len);
        }
    }

    inline void xor_scaled_row_into_shard(uint8_t* dst_shard,
                                          const uint8_t* src_row,
                                          const Tower32Twiddle& tw,
                                          size_t off,
                                          size_t len) const noexcept {
        if (len < 128u) {
            alignas(64) uint8_t tmp128[128];
            kt->tower32_scale(tmp128, src_row, tw, 128u);
            unpad_xor_128_into_tail(dst_shard + off, tmp128, len);
        } else {
            kt->tower32_scale_xor(dst_shard + off, src_row, tw, len);
        }
    }

    // ------------------------------------------------------------------------
    // Stage Step Selection & Single-Thread Cache-Oblivious Slab FFT / IFFT
    // ------------------------------------------------------------------------

    inline void choose_top_step(uint32_t q,
                                uint32_t shift,
                                bool allow_f4,
                                uint32_t& out_step,
                                StageTier& out_tier,
                                bool& out_use_f4) const noexcept {
        out_step = 1u;
        out_tier = StageTier::GF2p32;
        out_use_f4 = false;
        if (q == 0u || q > kMaxPhiLCH32Dim) return;

        const StageTier t_hi = stage_tier_in_block(q - 1u, shift, q);
        if (q >= 3u && t_hi == StageTier::GF256 &&
            stage_tier_in_block(q - 2u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 3u, shift, q) == StageTier::GF256) {
            out_step = 3u;
            out_tier = StageTier::GF256;
            return;
        }
        if (q >= 2u && t_hi != StageTier::GF2p32) {
            const StageTier t_lo = stage_tier_in_block(q - 2u, shift, q);
            if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                out_step = 2u;
                out_tier = StageTier::GF256;
                return;
            }
            if (t_lo != StageTier::GF2p32) {
                out_step = 2u;
                out_tier = StageTier::GF65536;
                out_use_f4 = allow_f4 && (f4_omega[q - 2u] != 0u);
                return;
            }
        }
        out_step = 1u;
        out_tier = t_hi;
    }

    void exec_top_fft_step(uint8_t* slab,
                           uint32_t q,
                           uint32_t shift,
                           size_t stride,
                           uint32_t step,
                           StageTier tier,
                           bool use_f4) const noexcept {
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            if (kt->loc_ops != nullptr) {
                kt->loc_ops->sub_r8_rows(slab, row_step, eighth, stride, tw7, true);
            } else {
                for (uint32_t i = 0u; i < eighth; ++i) {
                    kt->sub_r8_fwd(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
                }
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint32_t w02 = twiddle_raw(st_hi, shift);
            const uint32_t w01 = twiddle_raw(st_lo, shift);
            const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * quarter);
            if (tier == StageTier::GF256) {
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->sub_r4_fwd(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + quarter) * stride,
                                   slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                   slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                   static_cast<uint8_t>(w02),
                                   static_cast<uint8_t>(w01),
                                   static_cast<uint8_t>(w23), stride);
                }
            } else if (use_f4 && w01 == 0u) {
                const r2b32::R2B32DecoupledF4 prep = r2b32::prepare_r2b32_decoupled_f4(
                    static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->tower16_r4_f4_fwd(slab + static_cast<size_t>(i) * stride,
                                          slab + static_cast<size_t>(i + quarter) * stride,
                                          slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                          slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                          prep, stride);
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                if (kt->loc_ops != nullptr) {
                    kt->loc_ops->tower16_r4_rows(
                        slab,
                        slab + static_cast<size_t>(quarter) * stride,
                        slab + static_cast<size_t>(2u * quarter) * stride,
                        slab + static_cast<size_t>(3u * quarter) * stride,
                        quarter, stride, tw02, tw01, tw23, true);
                } else {
                    for (uint32_t i = 0u; i < quarter; ++i) {
                        kt->tower16_r4_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + quarter) * stride,
                                           slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                           slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                           tw02, tw01, tw23, stride);
                    }
                }
            }
            return;
        }
        // step == 1
        const uint32_t half = size >> 1u;
        const uint32_t st = q - 1u;
        const uint32_t w = twiddle_raw(st, shift);
        if (tier != StageTier::GF2p32) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower16_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        } else if (kt->loc_ops != nullptr) {
            const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
            kt->loc_ops->tower32_r2_rows_lin(
                slab, slab + static_cast<size_t>(half) * stride, half, stride, ltw, true);
        } else {
            const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower32_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        }
    }

    void exec_top_ifft_step(uint8_t* slab,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint32_t step,
                            StageTier tier,
                            bool use_f4) const noexcept {
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        const uint32_t size = uint32_t{1} << q;
        if (step == 3u) {
            if (q < 3u) return;
            const uint32_t eighth = size >> 3u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            if (kt->loc_ops != nullptr) {
                kt->loc_ops->sub_r8_rows(slab, row_step, eighth, stride, tw7, false);
            } else {
                for (uint32_t i = 0u; i < eighth; ++i) {
                    kt->sub_r8_inv(slab + static_cast<size_t>(i) * stride, row_step, tw7, stride);
                }
            }
            return;
        }
        if (step == 2u) {
            if (q < 2u) return;
            const uint32_t quarter = size >> 2u;
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint32_t w02 = twiddle_raw(st_hi, shift);
            const uint32_t w01 = twiddle_raw(st_lo, shift);
            const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * quarter);
            if (tier == StageTier::GF256) {
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->sub_r4_inv(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + quarter) * stride,
                                   slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                   slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                   static_cast<uint8_t>(w02),
                                   static_cast<uint8_t>(w01),
                                   static_cast<uint8_t>(w23), stride);
                }
            } else if (use_f4 && w01 == 0u) {
                const r2b32::R2B32DecoupledF4 prep = r2b32::prepare_r2b32_decoupled_f4(
                    static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                for (uint32_t i = 0u; i < quarter; ++i) {
                    kt->tower16_r4_f4_inv(slab + static_cast<size_t>(i) * stride,
                                          slab + static_cast<size_t>(i + quarter) * stride,
                                          slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                          slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                          prep, stride);
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                if (kt->loc_ops != nullptr) {
                    kt->loc_ops->tower16_r4_rows(
                        slab,
                        slab + static_cast<size_t>(quarter) * stride,
                        slab + static_cast<size_t>(2u * quarter) * stride,
                        slab + static_cast<size_t>(3u * quarter) * stride,
                        quarter, stride, tw02, tw01, tw23, false);
                } else {
                    for (uint32_t i = 0u; i < quarter; ++i) {
                        kt->tower16_r4_inv(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + quarter) * stride,
                                           slab + static_cast<size_t>(i + 2u * quarter) * stride,
                                           slab + static_cast<size_t>(i + 3u * quarter) * stride,
                                           tw02, tw01, tw23, stride);
                    }
                }
            }
            return;
        }
        const uint32_t half = size >> 1u;
        const uint32_t st = q - 1u;
        const uint32_t w = twiddle_raw(st, shift);
        if (tier != StageTier::GF2p32) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower16_r2_inv(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        } else if (kt->loc_ops != nullptr) {
            const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
            kt->loc_ops->tower32_r2_rows_lin(
                slab, slab + static_cast<size_t>(half) * stride, half, stride, ltw, false);
        } else {
            const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
            for (uint32_t i = 0u; i < half; ++i) {
                kt->tower32_r2_inv(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
            }
        }
    }

    // Iterative L1d-resident forward FFT (0 self-calls; compact 8B * 64 = 512B explicit stack).
    CHEETAH_NOINLINE void fft_full_st(uint8_t* root_slab,
                                      uint32_t root_q,
                                      uint32_t root_shift,
                                      size_t stride) const noexcept {
        if (root_q == 0u || root_q > kMaxPhiLCH32Dim) return;
        if (root_q < 2u || static_cast<size_t>(uint32_t{1} << root_q) * stride <= kL1ResidentBytes) [[likely]] {
            fft_rec_st_leaf(root_slab, root_q, root_shift, stride);
            return;
        }
        struct Task {
            uint32_t sub_idx;
            uint8_t q;
        };
        Task stk[64];
        uint32_t sp = 0u;
        stk[sp++] = Task{0u, static_cast<uint8_t>(root_q)};
        while (sp > 0u) {
            const Task cur = stk[--sp];
            const uint32_t cq = cur.q;
            const uint32_t cshift = root_shift + cur.sub_idx;
            uint8_t* cslab = root_slab + static_cast<size_t>(cur.sub_idx) * stride;
            const uint32_t size = uint32_t{1} << cq;
            if (cq >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
                uint32_t step = 1u;
                StageTier tier = StageTier::GF2p32;
                bool use_f4 = false;
                choose_top_step(cq, cshift, true, step, tier, use_f4);
                exec_top_fft_step(cslab, cq, cshift, stride, step, tier, use_f4);
                const uint32_t sub_q = cq - step;
                if (sub_q > 0u) {
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    const uint32_t nsub = uint32_t{1} << step;
                    for (uint32_t bi = nsub; bi > 0u; --bi) {
                        const uint32_t b_idx = bi - 1u;
                        stk[sp++] = Task{cur.sub_idx + b_idx * sub_sz, static_cast<uint8_t>(sub_q)};
                    }
                }
                continue;
            }
            fft_rec_st_leaf(cslab, cq, cshift, stride);
        }
    }

    void fft_rec_st(uint8_t* slab,
                    uint32_t q,
                    uint32_t shift,
                    size_t stride,
                    uint32_t out_lim) const noexcept {
        if (q == 0u || q > kMaxPhiLCH32Dim || out_lim == 0u) return;
        uint32_t size = uint32_t{1} << q;
        if (out_lim > size) out_lim = size;
        while (q > 0u && out_lim > 0u && out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const uint32_t w = twiddle_raw(st, shift);
            const bool is_gf16 = ((w >> 16u) == 0u);
            if (out_lim <= half) {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd_lo_only(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_fwd_lo_only(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw, stride);
                    }
                }
                --q;
                size = half;
            } else {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                }
                if (q > 1u) {
                    fft_full_st(slab, q - 1u, shift, stride);
                }
                slab += static_cast<size_t>(half) * stride;
                shift += half;
                out_lim -= half;
                --q;
                size = half;
            }
        }
        if (q > 0u && out_lim >= size) {
            fft_full_st(slab, q, shift, stride);
        }
    }

    CHEETAH_NOINLINE void fft_rec_st_leaf(uint8_t* slab,
                                          uint32_t q,
                                          uint32_t shift,
                                          size_t stride) const noexcept {
        const uint32_t size = uint32_t{1} << q;
        // L1d-resident iterative stages top-down
        uint32_t rem = q;
        while (rem > 0u) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (t_hi == StageTier::GF2p32 && kt->loc_ops != nullptr && (shift & (size - 1u)) == 0u) {
                uint32_t st_lo = rem - 1u;
                while (st_lo > 0u && stage_tier_in_block(st_lo - 1u, shift, q) == StageTier::GF2p32) {
                    --st_lo;
                }
                r2b32::LinTw32 base_tw[kDimBuf];
                for (uint32_t st = st_lo; st < rem; ++st) {
                    base_tw[st] = make_lin_tw32_fast(twiddle_raw(st, shift));
                }
                kt->loc_ops->tower32_leaf_lin(slab, size, stride, st_lo, rem - 1u, base_tw, tw32_diff_lin, true);
                rem = st_lo;
                continue;
            }
            uint32_t step = 1u;
            StageTier tier = t_hi;
            bool use_f4 = false;
            if (rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                step = 3u;
                tier = StageTier::GF256;
            } else if (rem >= 2u && t_hi != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                    step = 2u;
                    tier = StageTier::GF256;
                } else if (t_lo != StageTier::GF2p32) {
                    step = 2u;
                    tier = StageTier::GF65536;
                    use_f4 = (f4_omega[rem - 2u] != 0u);
                }
            }
            const uint32_t blk_sz = uint32_t{1} << rem;
            for (uint32_t blk = 0u; blk < size; blk += blk_sz) {
                exec_top_fft_step(slab + static_cast<size_t>(blk) * stride,
                                  rem, shift + blk, stride, step, tier, use_f4);
            }
            rem -= step;
        }
    }

    CHEETAH_NOINLINE void ifft_full_st(uint8_t* root_slab,
                                       uint32_t root_q,
                                       uint32_t root_shift,
                                       size_t stride) const noexcept {
        if (root_q == 0u || root_q > kMaxPhiLCH32Dim) return;
        if (root_q < 2u || static_cast<size_t>(uint32_t{1} << root_q) * stride <= kL1ResidentBytes) [[likely]] {
            ifft_rec_st_leaf(root_slab, root_q, root_shift, stride);
            return;
        }
        struct Task {
            uint32_t sub_idx;
            uint8_t q;
            uint8_t step;
            StageTier tier;
            uint8_t flags; // bit0: stage1, bit1: use_f4
        };
        Task stk[64];
        uint32_t sp = 0u;
        stk[sp++] = Task{0u, static_cast<uint8_t>(root_q), 0u, StageTier::GF2p32, 0u};
        while (sp > 0u) {
            Task& top = stk[sp - 1u];
            if ((top.flags & 1u) != 0u) {
                const Task cur = top;
                --sp;
                exec_top_ifft_step(root_slab + static_cast<size_t>(cur.sub_idx) * stride,
                                   cur.q, root_shift + cur.sub_idx, stride,
                                   cur.step, cur.tier, (cur.flags & 2u) != 0u);
                continue;
            }
            const uint32_t tq = top.q;
            const uint32_t tshift = root_shift + top.sub_idx;
            const uint32_t size = uint32_t{1} << tq;
            if (tq >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
                uint32_t step = 1u;
                StageTier tier = StageTier::GF2p32;
                bool use_f4 = false;
                choose_top_step(tq, tshift, true, step, tier, use_f4);
                top.step = static_cast<uint8_t>(step);
                top.tier = tier;
                top.flags = static_cast<uint8_t>(1u | (use_f4 ? 2u : 0u));
                const uint32_t sub_q = tq - step;
                if (sub_q > 0u) {
                    const uint32_t sub_sz = uint32_t{1} << sub_q;
                    const uint32_t nsub = uint32_t{1} << step;
                    const uint32_t base_idx = top.sub_idx;
                    for (uint32_t bi = nsub; bi > 0u; --bi) {
                        const uint32_t b_idx = bi - 1u;
                        stk[sp++] = Task{base_idx + b_idx * sub_sz, static_cast<uint8_t>(sub_q),
                                         0u, StageTier::GF2p32, 0u};
                    }
                }
                continue;
            }
            const Task cur = top;
            --sp;
            ifft_rec_st_leaf(root_slab + static_cast<size_t>(cur.sub_idx) * stride,
                             cur.q, root_shift + cur.sub_idx, stride);
        }
    }

    void ifft_rec_st(uint8_t* slab,
                     uint32_t q,
                     uint32_t shift,
                     size_t stride,
                     uint32_t in_lim) const noexcept {
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        uint32_t size = uint32_t{1} << q;
        if (in_lim > size) in_lim = size;
        if (in_lim == 0u) {
            std::memset(slab, 0, static_cast<size_t>(size) * stride);
            return;
        }
        if (in_lim == size) {
            ifft_full_st(slab, q, shift, stride);
            return;
        }

        struct PrunedLvl {
            uint8_t* slab;
            uint32_t q;
            uint32_t shift;
            uint8_t full_inv;
        };
        PrunedLvl lvls[kDimBuf];
        uint32_t nl = 0u;
        while (q > 0u && in_lim < size) {
            if (in_lim == 0u) {
                std::memset(slab, 0, static_cast<size_t>(size) * stride);
                q = 0u;
                break;
            }
            const uint32_t half = size >> 1u;
            if (in_lim <= half) {
                lvls[nl++] = PrunedLvl{slab, q, shift, 0u};
                --q;
                size = half;
            } else {
                if (q > 1u) {
                    ifft_full_st(slab, q - 1u, shift, stride);
                }
                lvls[nl++] = PrunedLvl{slab, q, shift, 1u};
                slab += static_cast<size_t>(half) * stride;
                shift += half;
                in_lim -= half;
                --q;
                size = half;
            }
        }
        if (q > 0u && in_lim >= size) {
            ifft_full_st(slab, q, shift, stride);
        }
        while (nl > 0u) {
            const PrunedLvl& lv = lvls[--nl];
            const uint32_t half = uint32_t{1} << (lv.q - 1u);
            const uint32_t st = lv.q - 1u;
            const uint32_t w = twiddle_raw(st, lv.shift);
            const bool is_gf16 = ((w >> 16u) == 0u);
            if (lv.full_inv == 0u) {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_inv_zero_hi(lv.slab + static_cast<size_t>(i) * stride,
                                                   lv.slab + static_cast<size_t>(i + half) * stride,
                                                   tw, alpha, stride);
                    }
                } else {
                    const Tower32Twiddle tw_1x = make_tower32_twiddle(w ^ 1u, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_inv_zero_hi(lv.slab + static_cast<size_t>(i) * stride,
                                                   lv.slab + static_cast<size_t>(i + half) * stride,
                                                   tw_1x, stride);
                    }
                }
            } else {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_inv(lv.slab + static_cast<size_t>(i) * stride,
                                           lv.slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_inv(lv.slab + static_cast<size_t>(i) * stride,
                                           lv.slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                }
            }
        }
    }

    CHEETAH_NOINLINE void ifft_rec_st_leaf(uint8_t* slab,
                                           uint32_t q,
                                           uint32_t shift,
                                           size_t stride) const noexcept {
        const uint32_t size = uint32_t{1} << q;
        uint32_t g32_bot = 0u;
        if (kt->loc_ops != nullptr && (shift & (size - 1u)) == 0u) {
            while (g32_bot < q && stage_tier_in_block(g32_bot, shift, q) == StageTier::GF2p32) {
                ++g32_bot;
            }
            if (g32_bot > 0u) {
                r2b32::LinTw32 base_tw[kDimBuf];
                for (uint32_t st = 0u; st < g32_bot; ++st) {
                    base_tw[st] = make_lin_tw32_fast(twiddle_raw(st, shift));
                }
                kt->loc_ops->tower32_leaf_lin(slab, size, stride, 0u, g32_bot - 1u, base_tw, tw32_diff_lin, false);
            }
        }
        struct Group { uint32_t rem; uint32_t step; StageTier tier; bool use_f4; };
        Group groups[kDimBuf]{};
        uint32_t ng = 0u;
        uint32_t rem = q;
        while (rem > g32_bot && ng < kDimBuf) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            uint32_t step = 1u;
            StageTier tier = t_hi;
            bool use_f4 = false;
            if (rem - g32_bot >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                step = 3u;
                tier = StageTier::GF256;
            } else if (rem - g32_bot >= 2u && t_hi != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                    step = 2u;
                    tier = StageTier::GF256;
                } else if (t_lo != StageTier::GF2p32) {
                    step = 2u;
                    tier = StageTier::GF65536;
                    use_f4 = (f4_omega[rem - 2u] != 0u);
                }
            }
            groups[ng++] = Group{rem, step, tier, use_f4};
            rem -= step;
        }
        for (uint32_t gi = ng; gi > 0u; --gi) {
            const Group& gr = groups[gi - 1u];
            const uint32_t blk_sz = uint32_t{1} << gr.rem;
            for (uint32_t blk = 0u; blk < size; blk += blk_sz) {
                exec_top_ifft_step(slab + static_cast<size_t>(blk) * stride,
                                   gr.rem, shift + blk, stride, gr.step, gr.tier, gr.use_f4);
            }
        }
    }

    // Zero-copy shard ingress IFFT leaf body (CHEETAH_NOINLINE keeps recursive ifft_rec_st_from_ptrs
    // frame ~160 B instead of 4.6 KiB across deep T = 2^23 recursion!).
    CHEETAH_NOINLINE void ifft_rec_st_from_ptrs_leaf(uint8_t* slab,
                                                     uint32_t q,
                                                     uint32_t shift,
                                                     size_t stride,
                                                     R2b32PtrSlice src_shards,
                                                     size_t src_off) const noexcept {
        constexpr uint32_t kMaxLeafStagePtrs = 128u;
        const uint32_t size = uint32_t{1} << q;
        // L1d leaf: fuse Stage 0 read directly from src_shards into slab!
        const uint8_t* leaf_u8[kMaxLeafStagePtrs];
        const uint8_t* const* raw_ptrs = nullptr;
        if (src_shards.u8 != nullptr) {
            raw_ptrs = src_shards.u8 + src_shards.offset;
        } else {
            for (uint32_t i = 0u; i < size; ++i) leaf_u8[i] = src_shards.get(i);
            raw_ptrs = leaf_u8;
        }
        const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, shift));
        kt->loc_ops->tower32_st0_inv_from_ptrs(
            slab, size, stride, raw_ptrs, src_off, tw0, tw32_diff_lin[0]);
        uint32_t g32_bot = 1u;
        while (g32_bot < q && stage_tier_in_block(g32_bot, shift, q) == StageTier::GF2p32) {
            ++g32_bot;
        }
        if (g32_bot > 1u) {
            r2b32::LinTw32 base_tw[kDimBuf];
            for (uint32_t st = 1u; st < g32_bot; ++st) {
                base_tw[st] = make_lin_tw32_fast(twiddle_raw(st, shift));
            }
            kt->loc_ops->tower32_leaf_lin(slab, size, stride, 1u, g32_bot - 1u, base_tw, tw32_diff_lin, false);
        }
        struct Group { uint32_t rem; uint32_t step; StageTier tier; bool use_f4; };
        Group groups[kDimBuf]{};
        uint32_t ng = 0u;
        uint32_t rem = q;
        while (rem > g32_bot && ng < kDimBuf) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            uint32_t step = 1u;
            StageTier tier = t_hi;
            bool use_f4 = false;
            if (rem - g32_bot >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                step = 3u;
                tier = StageTier::GF256;
            } else if (rem - g32_bot >= 2u && t_hi != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                    step = 2u;
                    tier = StageTier::GF256;
                } else if (t_lo != StageTier::GF2p32) {
                    step = 2u;
                    tier = StageTier::GF65536;
                    use_f4 = (f4_omega[rem - 2u] != 0u);
                }
            }
            groups[ng++] = Group{rem, step, tier, use_f4};
            rem -= step;
        }
        for (uint32_t gi = ng; gi > 0u; --gi) {
            const Group& gr = groups[gi - 1u];
            const uint32_t blk_sz = uint32_t{1} << gr.rem;
            for (uint32_t blk = 0u; blk < size; blk += blk_sz) {
                exec_top_ifft_step(slab + static_cast<size_t>(blk) * stride,
                                   gr.rem, shift + blk, stride, gr.step, gr.tier, gr.use_f4);
            }
        }
    }

    // Zero-copy shard ingress IFFT: Stage 0 reads directly from `src_shards[0..size-1] + src_off`!
    // Preconditions: q >= 1, stride % 128 == 0, kt->loc_ops != nullptr, (shift & (size - 1)) == 0.
    // All pointers in `src_shards[0..size-1]` must be non-NULL.
    CHEETAH_NOINLINE void ifft_rec_st_from_ptrs(uint8_t* root_slab,
                                                uint32_t root_q,
                                                uint32_t root_shift,
                                                size_t stride,
                                                R2b32PtrSlice root_shards,
                                                size_t src_off) const noexcept {
        constexpr uint32_t kMaxLeafStagePtrs = 128u;
        struct Task {
            uint32_t sub_idx;
            uint8_t q;
            uint8_t step;
            StageTier tier;
            uint8_t flags; // bit0: stage1, bit1: use_f4
        };
        Task stk[64];
        uint32_t sp = 0u;
        stk[sp++] = Task{0u, static_cast<uint8_t>(root_q), 0u, StageTier::GF2p32, 0u};
        while (sp > 0u) {
            Task& top = stk[sp - 1u];
            if ((top.flags & 1u) != 0u) {
                const Task cur = top;
                --sp;
                exec_top_ifft_step(root_slab + static_cast<size_t>(cur.sub_idx) * stride,
                                   cur.q, root_shift + cur.sub_idx, stride,
                                   cur.step, cur.tier, (cur.flags & 2u) != 0u);
                continue;
            }
            const uint32_t tq = top.q;
            const uint32_t tshift = root_shift + top.sub_idx;
            const uint32_t size = uint32_t{1} << tq;
            if (tq >= 2u && (static_cast<size_t>(size) * stride > kL1ResidentBytes ||
                             (!root_shards.u8 && size > kMaxLeafStagePtrs))) {
                uint32_t step = 1u;
                StageTier tier = StageTier::GF2p32;
                bool use_f4 = false;
                choose_top_step(tq, tshift, true, step, tier, use_f4);
                if (step >= tq) {
                    if (tq == 3u) {
                        step = 2u;
                        tier = StageTier::GF256;
                        use_f4 = false;
                    } else {
                        step = 1u;
                        tier = stage_tier_in_block(tq - 1u, tshift, tq);
                        use_f4 = false;
                    }
                }
                top.step = static_cast<uint8_t>(step);
                top.tier = tier;
                top.flags = static_cast<uint8_t>(1u | (use_f4 ? 2u : 0u));
                const uint32_t sub_q = tq - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t nsub = uint32_t{1} << step;
                const uint32_t base_idx = top.sub_idx;
                for (uint32_t bi = nsub; bi > 0u; --bi) {
                    const uint32_t b_idx = bi - 1u;
                    stk[sp++] = Task{base_idx + b_idx * sub_sz, static_cast<uint8_t>(sub_q),
                                     0u, StageTier::GF2p32, 0u};
                }
                continue;
            }
            const Task cur = top;
            --sp;
            ifft_rec_st_from_ptrs_leaf(root_slab + static_cast<size_t>(cur.sub_idx) * stride,
                                       cur.q, root_shift + cur.sub_idx, stride,
                                       root_shards.sub(cur.sub_idx), src_off);
        }
    }

    CHEETAH_NOINLINE void fft_full_st_to_ptrs(uint8_t* root_slab,
                                              uint32_t root_q,
                                              uint32_t root_shift,
                                              size_t stride,
                                              uint8_t* const* root_dsts,
                                              size_t dst_off,
                                              uint32_t root_out_lim,
                                              bool nt_store,
                                              const r2b32::R2B32LocatorOps* ds_ops) const noexcept {
        struct Task {
            uint32_t sub_idx;
            uint32_t out_lim;
            uint8_t q;
        };
        Task stk[64];
        uint32_t sp = 0u;
        stk[sp++] = Task{0u, root_out_lim, static_cast<uint8_t>(root_q)};
        while (sp > 0u) {
            const Task cur = stk[--sp];
            const uint32_t cq = cur.q;
            const uint32_t cshift = root_shift + cur.sub_idx;
            uint8_t* cslab = root_slab + static_cast<size_t>(cur.sub_idx) * stride;
            uint8_t* const* cdsts = root_dsts + cur.sub_idx;
            const uint32_t size = uint32_t{1} << cq;
            if (cq >= 2u && cur.out_lim == size &&
                static_cast<size_t>(size) * stride > kL1ResidentBytes) {
                uint32_t step = 1u;
                StageTier tier = StageTier::GF2p32;
                bool use_f4 = false;
                choose_top_step(cq, cshift, true, step, tier, use_f4);
                if (step >= cq) {
                    if (cq == 3u) {
                        step = 2u;
                        tier = StageTier::GF256;
                        use_f4 = false;
                    } else {
                        step = 1u;
                        tier = stage_tier_in_block(cq - 1u, cshift, cq);
                        use_f4 = false;
                    }
                }
                exec_top_fft_step(cslab, cq, cshift, stride, step, tier, use_f4);
                const uint32_t sub_q = cq - step;
                const uint32_t sub_sz = uint32_t{1} << sub_q;
                const uint32_t nsub = uint32_t{1} << step;
                for (uint32_t bi = nsub; bi > 0u; --bi) {
                    const uint32_t b_idx = bi - 1u;
                    stk[sp++] = Task{cur.sub_idx + b_idx * sub_sz, sub_sz, static_cast<uint8_t>(sub_q)};
                }
                continue;
            }
            fft_rec_st_to_ptrs_leaf(cslab, cq, cshift, stride,
                                    cdsts, dst_off, cur.out_lim, nt_store, ds_ops);
        }
    }

    // Zero-copy shard egress FFT leaf: Stage 0 writes directly into `dst_shards[0..out_lim-1] + dst_off`!
    // Preconditions: q >= 1, stride % 128 == 0, active_ds_ops() != nullptr, (shift & (size - 1)) == 0.
    void fft_rec_st_to_ptrs(uint8_t* slab,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint8_t* const* dst_shards,
                            size_t dst_off,
                            uint32_t out_lim,
                            bool nt_store = false) const noexcept {
        if (q == 0u || out_lim == 0u) return;
        const r2b32::R2B32LocatorOps* ds_ops = active_ds_ops();
        if (!ds_ops) return;
        uint32_t size = uint32_t{1} << q;
        if (out_lim > size) out_lim = size;
        while (q >= 2u && out_lim > 0u && out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const uint32_t w = twiddle_raw(st, shift);
            const bool is_gf16 = ((w >> 16u) == 0u);
            if (out_lim <= half) {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd_lo_only(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_fwd_lo_only(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride, tw, stride);
                    }
                }
                --q;
                size = half;
            } else {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride, tw, stride);
                    }
                } else {
                    const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
                    ds_ops->tower32_r2_rows_lin(
                        slab, slab + static_cast<size_t>(half) * stride, half, stride, ltw, true);
                }
                fft_full_st_to_ptrs(slab, q - 1u, shift, stride, dst_shards, dst_off, half,
                                    nt_store, ds_ops);
                slab += static_cast<size_t>(half) * stride;
                shift += half;
                dst_shards += half;
                out_lim -= half;
                --q;
                size = half;
            }
        }
        if (q > 0u && out_lim > 0u) {
            fft_full_st_to_ptrs(slab, q, shift, stride, dst_shards, dst_off, out_lim,
                                nt_store, ds_ops);
        }
    }

    CHEETAH_NOINLINE void fft_rec_st_to_ptrs_leaf(uint8_t* slab,
                                                  uint32_t q,
                                                  uint32_t shift,
                                                  size_t stride,
                                                  uint8_t* const* dst_shards,
                                                  size_t dst_off,
                                                  uint32_t out_lim,
                                                  bool nt_store,
                                                  const r2b32::R2B32LocatorOps* ds_ops) const noexcept {
        const uint32_t size = uint32_t{1} << q;
        uint32_t rem = q;
        while (rem > 1u) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (t_hi == StageTier::GF2p32) {
                uint32_t st_lo = rem - 1u;
                while (st_lo > 1u && stage_tier_in_block(st_lo - 1u, shift, q) == StageTier::GF2p32) {
                    --st_lo;
                }
                r2b32::LinTw32 base_tw[kDimBuf];
                for (uint32_t st = st_lo; st < rem; ++st) {
                    base_tw[st] = make_lin_tw32_fast(twiddle_raw(st, shift));
                }
                ds_ops->tower32_leaf_lin(slab, size, stride, st_lo, rem - 1u, base_tw, tw32_diff_lin, true);
                rem = st_lo;
                continue;
            }
            uint32_t step = 1u;
            StageTier tier = t_hi;
            bool use_f4 = false;
            if (rem >= 4u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                step = 3u;
                tier = StageTier::GF256;
            } else if (rem >= 3u && t_hi != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                    step = 2u;
                    tier = StageTier::GF256;
                } else if (t_lo != StageTier::GF2p32) {
                    step = 2u;
                    tier = StageTier::GF65536;
                    use_f4 = (f4_omega[rem - 2u] != 0u);
                }
            }
            const uint32_t blk_sz = uint32_t{1} << rem;
            for (uint32_t blk = 0u; blk < size; blk += blk_sz) {
                exec_top_fft_step(slab + static_cast<size_t>(blk) * stride,
                                  rem, shift + blk, stride, step, tier, use_f4);
            }
            rem -= step;
        }
        const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, shift));
        ds_ops->tower32_st0_fwd_to_ptrs(
            slab, size, stride, dst_shards, dst_off, out_lim, tw0, tw32_diff_lin[0], nt_store);
    }

    // ------------------------------------------------------------------------
    // Cooperative Multi-Threaded Butterfly Stages (ts > 1, bar != nullptr)
    // ------------------------------------------------------------------------

    [[nodiscard]] bool par_stage_sub_r8(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st_lo,
                          size_t stride, bool forward,
                          uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st_lo + 2u >= kMaxPhiLCH32Dim) return true;
        const uint32_t eighth = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 3u;
        const uint32_t gb = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * lt) / ts);
        const uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * (lt + 1u)) / ts);
        const size_t row_step = static_cast<size_t>(eighth) * stride;
        for (uint32_t g = gb; g < ge; ) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (eighth - 1u);
            const uint32_t run = std::min<uint32_t>(ge - g, eighth - off);
            const uint32_t r = grp << (st_lo + 3u);
            const uint32_t base_s = shift + r;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_lo + 2u, base_s)),
                static_cast<uint8_t>(twiddle_raw(st_lo + 1u, base_s)),
                static_cast<uint8_t>(twiddle_raw(st_lo + 1u, base_s + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, base_s + 6u * eighth)),
            };
            uint8_t* base = slab + static_cast<size_t>(r + off) * stride;
            if (kt->loc_ops != nullptr) {
                kt->loc_ops->sub_r8_rows(base, row_step, run, stride, tw7, forward);
            } else {
                for (uint32_t k = 0u; k < run; ++k) {
                    uint8_t* p = base + static_cast<size_t>(k) * stride;
                    if (forward) kt->sub_r8_fwd(p, row_step, tw7, stride);
                    else kt->sub_r8_inv(p, row_step, tw7, stride);
                }
            }
            g += run;
        }
        if (!barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] bool par_stage_r4(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st_lo,
                      size_t stride, bool forward, StageTier tier, bool use_f4,
                      uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st_lo + 1u >= kMaxPhiLCH32Dim) return true;
        const uint32_t quarter = uint32_t{1} << st_lo;
        const uint32_t total_g = size >> 2u;
        const uint32_t gb = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * lt) / ts);
        const uint32_t ge = static_cast<uint32_t>((static_cast<uint64_t>(total_g) * (lt + 1u)) / ts);
        const size_t q_step = static_cast<size_t>(quarter) * stride;
        for (uint32_t g = gb; g < ge; ) {
            const uint32_t grp = g >> st_lo;
            const uint32_t off = g & (quarter - 1u);
            const uint32_t run = std::min<uint32_t>(ge - g, quarter - off);
            const uint32_t r = grp << (st_lo + 2u);
            const uint32_t base_s = shift + r;
            const uint32_t w02 = twiddle_raw(st_lo + 1u, base_s);
            const uint32_t w01 = twiddle_raw(st_lo, base_s);
            const uint32_t w23 = twiddle_raw(st_lo, base_s + 2u * quarter);
            uint8_t* p0 = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* p1 = p0 + q_step;
            uint8_t* p2 = p1 + q_step;
            uint8_t* p3 = p2 + q_step;
            if (tier == StageTier::GF256) {
                const uint8_t m02 = static_cast<uint8_t>(w02);
                const uint8_t m01 = static_cast<uint8_t>(w01);
                const uint8_t m23 = static_cast<uint8_t>(w23);
                for (uint32_t k = 0u; k < run; ++k) {
                    const size_t ko = static_cast<size_t>(k) * stride;
                    if (forward) kt->sub_r4_fwd(p0 + ko, p1 + ko, p2 + ko, p3 + ko, m02, m01, m23, stride);
                    else kt->sub_r4_inv(p0 + ko, p1 + ko, p2 + ko, p3 + ko, m02, m01, m23, stride);
                }
            } else if (use_f4 && w01 == 0u) {
                const r2b32::R2B32DecoupledF4 f4_prep = r2b32::prepare_r2b32_decoupled_f4(
                    static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                for (uint32_t k = 0u; k < run; ++k) {
                    const size_t ko = static_cast<size_t>(k) * stride;
                    if (forward) kt->tower16_r4_f4_fwd(p0 + ko, p1 + ko, p2 + ko, p3 + ko, f4_prep, stride);
                    else kt->tower16_r4_f4_inv(p0 + ko, p1 + ko, p2 + ko, p3 + ko, f4_prep, stride);
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                if (kt->loc_ops != nullptr) {
                    kt->loc_ops->tower16_r4_rows(p0, p1, p2, p3, run, stride, tw02, tw01, tw23, forward);
                } else {
                    for (uint32_t k = 0u; k < run; ++k) {
                        const size_t ko = static_cast<size_t>(k) * stride;
                        if (forward) kt->tower16_r4_fwd(p0 + ko, p1 + ko, p2 + ko, p3 + ko, tw02, tw01, tw23, stride);
                        else kt->tower16_r4_inv(p0 + ko, p1 + ko, p2 + ko, p3 + ko, tw02, tw01, tw23, stride);
                    }
                }
            }
            g += run;
        }
        if (!barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] bool par_stage_r2(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                      size_t stride, bool forward, StageTier tier,
                      uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return true;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t total_b = size >> 1u;
        const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
        const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
        const size_t h_step = static_cast<size_t>(half) * stride;
        for (uint32_t b_idx = bb; b_idx < be; ) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t run = std::min<uint32_t>(be - b_idx, half - off);
            const uint32_t r = grp << (st + 1u);
            const uint32_t w = twiddle_raw(st, shift + r);
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = px + h_step;
            if (tier != StageTier::GF2p32) {
                const TowerTwiddle tw16 = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t k = 0u; k < run; ++k) {
                    const size_t ko = static_cast<size_t>(k) * stride;
                    if (forward) kt->tower16_r2_fwd(px + ko, py + ko, tw16, stride);
                    else kt->tower16_r2_inv(px + ko, py + ko, tw16, stride);
                }
            } else if (kt->loc_ops != nullptr) {
                const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
                kt->loc_ops->tower32_r2_rows_lin(px, py, run, stride, ltw, forward);
            } else {
                const Tower32Twiddle tw32 = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t k = 0u; k < run; ++k) {
                    const size_t ko = static_cast<size_t>(k) * stride;
                    if (forward) kt->tower32_r2_fwd(px + ko, py + ko, tw32, stride);
                    else kt->tower32_r2_inv(px + ko, py + ko, tw32, stride);
                }
            }
            b_idx += run;
        }
        if (!barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] bool par_stage_r2_fwd_pruned(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                                 size_t stride, uint32_t out_lim, StageTier tier,
                                 uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return true;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1u;
        const uint32_t active_end = std::min<uint32_t>(
            size, static_cast<uint32_t>(ceil_div_sz(out_lim, step) * step));
        const uint32_t total_b = active_end >> 1u;
        const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
        const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
        uint32_t last_grp = UINT32_MAX;
        TowerTwiddle tw16{};
        Tower32Twiddle tw32{};
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            if (grp != last_grp) {
                last_grp = grp;
                const uint32_t w = twiddle_raw(st, shift + r);
                if (tier != StageTier::GF2p32) {
                    tw16 = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                } else {
                    tw32 = make_tower32_twiddle(w, alpha, beta);
                }
            }
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < out_lim) {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_fwd(px, py, tw16, stride);
                } else {
                    kt->tower32_r2_fwd(px, py, tw32, stride);
                }
            } else {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_fwd_lo_only(px, py, tw16, stride);
                } else {
                    kt->tower32_r2_fwd_lo_only(px, py, tw32, stride);
                }
            }
        }
        if (!barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] bool par_stage_r2_inv_pruned(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                                 size_t stride, uint32_t in_lim, StageTier tier,
                                 uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return true;
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1u;
        const uint32_t active_end = std::min<uint32_t>(
            size, static_cast<uint32_t>(ceil_div_sz(in_lim, step) * step));
        const uint32_t total_b = active_end >> 1u;
        const uint32_t bb = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * lt) / ts);
        const uint32_t be = static_cast<uint32_t>((static_cast<uint64_t>(total_b) * (lt + 1u)) / ts);
        uint32_t last_grp = UINT32_MAX;
        TowerTwiddle tw16{};
        Tower32Twiddle tw32{};
        Tower32Twiddle tw32_1x{};
        for (uint32_t b_idx = bb; b_idx < be; ++b_idx) {
            const uint32_t grp = b_idx >> st;
            const uint32_t off = b_idx & (half - 1u);
            const uint32_t r = grp << (st + 1u);
            if (grp != last_grp) {
                last_grp = grp;
                const uint32_t w = twiddle_raw(st, shift + r);
                if (tier != StageTier::GF2p32) {
                    tw16 = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                } else {
                    tw32 = make_tower32_twiddle(w, alpha, beta);
                    tw32_1x = make_tower32_twiddle(w ^ 1u, alpha, beta);
                }
            }
            uint8_t* px = slab + static_cast<size_t>(r + off) * stride;
            uint8_t* py = slab + static_cast<size_t>(r + off + half) * stride;
            if (r + half < in_lim) {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_inv(px, py, tw16, stride);
                } else {
                    kt->tower32_r2_inv(px, py, tw32, stride);
                }
            } else {
                if (tier != StageTier::GF2p32) {
                    kt->tower16_r2_inv_zero_hi(px, py, tw16, alpha, stride);
                } else {
                    kt->tower32_r2_inv_zero_hi(px, py, tw32_1x, stride);
                }
            }
        }
        if (!barrier_sync_r2b32(bar)) return false;
        return true;
    }

    // ------------------------------------------------------------------------
    // Multi-Stage Strided L2 Staging-Tile Scheduler (Plonky3-inspired)
    //   Gathers a closed strided cube of 2^g runs (each run_bytes >= 256 B)
    //   into per-worker L2-resident staging tile, executes ALL g stages inside
    //   L1/L2 via existing subfield-collapsed GFNI/portable kernels (0 barriers),
    //   and scatters back ONCE (with NT streaming stores when slab exceeds LLC).
    // ------------------------------------------------------------------------

    inline bool can_use_nt_stores() const noexcept {
        if (nt_policy == 1u) return false;
        return kt != nullptr &&
               kt->has_nt_stores &&
               kt->store_mem_nt != nullptr &&
               kt->store_mem_nt != kt->copy_mem &&
               kt->sfence != nullptr;
    }

    inline void choose_staged_top_step(uint32_t local_q,
                                       uint32_t base_st,
                                       uint32_t global_shift,
                                       uint32_t s_top_bound,
                                       bool allow_f4,
                                       uint32_t& out_step,
                                       StageTier& out_tier,
                                       bool& out_use_f4) const noexcept {
        out_step = 1u;
        out_tier = StageTier::GF2p32;
        out_use_f4 = false;
        const uint32_t s_top = base_st + local_q;
        if (local_q == 0u || s_top > kMaxPhiLCH32Dim) return;

        const StageTier t_hi = stage_tier_in_block(s_top - 1u, global_shift, s_top_bound);
        if (local_q >= 3u && t_hi == StageTier::GF256 &&
            stage_tier_in_block(s_top - 2u, global_shift, s_top_bound) == StageTier::GF256 &&
            stage_tier_in_block(s_top - 3u, global_shift, s_top_bound) == StageTier::GF256) {
            out_step = 3u;
            out_tier = StageTier::GF256;
            return;
        }
        if (local_q >= 2u && t_hi != StageTier::GF2p32) {
            const StageTier t_lo = stage_tier_in_block(s_top - 2u, global_shift, s_top_bound);
            if (t_lo == StageTier::GF256 && t_hi == StageTier::GF256) {
                out_step = 2u;
                out_tier = StageTier::GF256;
                return;
            }
            if (t_lo != StageTier::GF2p32) {
                out_step = 2u;
                out_tier = StageTier::GF65536;
                out_use_f4 = allow_f4 && (f4_omega[s_top - 2u] != 0u);
                return;
            }
        }
        out_step = 1u;
        out_tier = t_hi;
    }

    void exec_staged_step(uint8_t* buf,
                          uint32_t local_q,
                          uint32_t base_st,
                          uint32_t global_shift,
                          size_t eff_stride,
                          uint32_t step,
                          StageTier tier,
                          bool use_f4,
                          bool forward) const noexcept {
        const uint32_t s_top = base_st + local_q;
        if (local_q == 0u || s_top > kMaxPhiLCH32Dim) return;
        const uint32_t local_sz = uint32_t{1} << local_q;
        if (step == 3u) {
            if (local_q < 3u) return;
            const uint32_t local_eighth = local_sz >> 3u;
            const uint32_t st_hi = s_top - 1u;
            const uint32_t st_mid = s_top - 2u;
            const uint32_t st_lo = s_top - 3u;
            const uint32_t global_eighth = uint32_t{1} << st_lo;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_hi, global_shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, global_shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, global_shift + 4u * global_eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, global_shift)),
                static_cast<uint8_t>(twiddle_raw(st_lo, global_shift + 2u * global_eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, global_shift + 4u * global_eighth)),
                static_cast<uint8_t>(twiddle_raw(st_lo, global_shift + 6u * global_eighth)),
            };
            const size_t row_step = static_cast<size_t>(local_eighth) * eff_stride;
            if (kt->loc_ops != nullptr) {
                kt->loc_ops->sub_r8_rows(buf, row_step, local_eighth, eff_stride, tw7, forward);
            } else {
                for (uint32_t i = 0u; i < local_eighth; ++i) {
                    uint8_t* p = buf + static_cast<size_t>(i) * eff_stride;
                    if (forward) kt->sub_r8_fwd(p, row_step, tw7, eff_stride);
                    else kt->sub_r8_inv(p, row_step, tw7, eff_stride);
                }
            }
            return;
        }
        if (step == 2u) {
            if (local_q < 2u) return;
            const uint32_t local_quarter = local_sz >> 2u;
            const uint32_t st_hi = s_top - 1u;
            const uint32_t st_lo = s_top - 2u;
            const uint32_t global_quarter = uint32_t{1} << st_lo;
            const uint32_t w02 = twiddle_raw(st_hi, global_shift);
            const uint32_t w01 = twiddle_raw(st_lo, global_shift);
            const uint32_t w23 = twiddle_raw(st_lo, global_shift + 2u * global_quarter);
            const size_t q_step = static_cast<size_t>(local_quarter) * eff_stride;
            if (tier == StageTier::GF256) {
                const uint8_t m02 = static_cast<uint8_t>(w02);
                const uint8_t m01 = static_cast<uint8_t>(w01);
                const uint8_t m23 = static_cast<uint8_t>(w23);
                for (uint32_t i = 0u; i < local_quarter; ++i) {
                    uint8_t* p0 = buf + static_cast<size_t>(i) * eff_stride;
                    if (forward) {
                        kt->sub_r4_fwd(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                       m02, m01, m23, eff_stride);
                    } else {
                        kt->sub_r4_inv(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                       m02, m01, m23, eff_stride);
                    }
                }
            } else if (use_f4 && w01 == 0u) {
                const r2b32::R2B32DecoupledF4 prep = r2b32::prepare_r2b32_decoupled_f4(
                    static_cast<uint16_t>(w01), f4_omega[st_lo], alpha);
                for (uint32_t i = 0u; i < local_quarter; ++i) {
                    uint8_t* p0 = buf + static_cast<size_t>(i) * eff_stride;
                    if (forward) {
                        kt->tower16_r4_f4_fwd(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                              prep, eff_stride);
                    } else {
                        kt->tower16_r4_f4_inv(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                              prep, eff_stride);
                    }
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                if (kt->loc_ops != nullptr) {
                    kt->loc_ops->tower16_r4_rows(buf, buf + q_step, buf + 2u * q_step,
                                                 buf + 3u * q_step, local_quarter, eff_stride,
                                                 tw02, tw01, tw23, forward);
                } else {
                    for (uint32_t i = 0u; i < local_quarter; ++i) {
                        uint8_t* p0 = buf + static_cast<size_t>(i) * eff_stride;
                        if (forward) {
                            kt->tower16_r4_fwd(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                               tw02, tw01, tw23, eff_stride);
                        } else {
                            kt->tower16_r4_inv(p0, p0 + q_step, p0 + 2u * q_step, p0 + 3u * q_step,
                                               tw02, tw01, tw23, eff_stride);
                        }
                    }
                }
            }
            return;
        }
        const uint32_t local_half = local_sz >> 1u;
        const uint32_t st = s_top - 1u;
        const uint32_t w = twiddle_raw(st, global_shift);
        const size_t h_step = static_cast<size_t>(local_half) * eff_stride;
        if (tier != StageTier::GF2p32) {
            const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
            for (uint32_t i = 0u; i < local_half; ++i) {
                uint8_t* px = buf + static_cast<size_t>(i) * eff_stride;
                if (forward) kt->tower16_r2_fwd(px, px + h_step, tw, eff_stride);
                else kt->tower16_r2_inv(px, px + h_step, tw, eff_stride);
            }
        } else if (kt->loc_ops != nullptr) {
            const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
            kt->loc_ops->tower32_r2_rows_lin(buf, buf + h_step, local_half, eff_stride, ltw, forward);
        } else {
            const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
            for (uint32_t i = 0u; i < local_half; ++i) {
                uint8_t* px = buf + static_cast<size_t>(i) * eff_stride;
                if (forward) kt->tower32_r2_fwd(px, px + h_step, tw, eff_stride);
                else kt->tower32_r2_inv(px, px + h_step, tw, eff_stride);
            }
        }
    }

    CHEETAH_NOINLINE void staged_tile_fft_base(uint8_t* buf,
                                               uint32_t local_q,
                                               uint32_t base_st,
                                               uint32_t global_shift,
                                               size_t eff_stride) const noexcept {
        const uint32_t local_sz = uint32_t{1} << local_q;
        const uint32_t s_top_bound = base_st + local_q;
        uint32_t rem = local_q;
        while (rem > 0u) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_staged_top_step(rem, base_st, global_shift, s_top_bound, true, step, tier, use_f4);
            const uint32_t blk_sz = uint32_t{1} << rem;
            for (uint32_t blk = 0u; blk < local_sz; blk += blk_sz) {
                exec_staged_step(buf + static_cast<size_t>(blk) * eff_stride,
                                 rem, base_st, global_shift + (blk << base_st),
                                 eff_stride, step, tier, use_f4, true);
            }
            rem -= step;
        }
    }

    void staged_tile_fft_rec(uint8_t* buf,
                             uint32_t local_q,
                             uint32_t base_st,
                             uint32_t global_shift,
                             size_t eff_stride) const noexcept {
        if (local_q == 0u || base_st + local_q > kMaxPhiLCH32Dim) return;
        const uint32_t local_sz = uint32_t{1} << local_q;
        if (local_q >= 2u && static_cast<size_t>(local_sz) * eff_stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_staged_top_step(local_q, base_st, global_shift, base_st + local_q,
                                   true, step, tier, use_f4);
            exec_staged_step(buf, local_q, base_st, global_shift, eff_stride, step, tier, use_f4, true);
            const uint32_t sub_lq = local_q - step;
            const uint32_t sub_lsz = uint32_t{1} << sub_lq;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                staged_tile_fft_rec(buf + static_cast<size_t>(b_idx) * sub_lsz * eff_stride,
                                    sub_lq, base_st,
                                    global_shift + ((b_idx * sub_lsz) << base_st),
                                    eff_stride);
            }
            return;
        }
        staged_tile_fft_base(buf, local_q, base_st, global_shift, eff_stride);
    }

    CHEETAH_NOINLINE void staged_tile_ifft_base(uint8_t* buf,
                                                uint32_t local_q,
                                                uint32_t base_st,
                                                uint32_t global_shift,
                                                size_t eff_stride) const noexcept {
        const uint32_t local_sz = uint32_t{1} << local_q;
        struct StGroup { uint32_t rem; uint32_t step; StageTier tier; bool use_f4; };
        StGroup groups[kDimBuf]{};
        uint32_t ng = 0u;
        const uint32_t s_top_bound = base_st + local_q;
        uint32_t rem = local_q;
        while (rem > 0u && ng < kDimBuf) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_staged_top_step(rem, base_st, global_shift, s_top_bound, true, step, tier, use_f4);
            groups[ng++] = StGroup{rem, step, tier, use_f4};
            rem -= step;
        }
        for (uint32_t gi = ng; gi > 0u; --gi) {
            const StGroup& gr = groups[gi - 1u];
            const uint32_t blk_sz = uint32_t{1} << gr.rem;
            for (uint32_t blk = 0u; blk < local_sz; blk += blk_sz) {
                exec_staged_step(buf + static_cast<size_t>(blk) * eff_stride,
                                 gr.rem, base_st, global_shift + (blk << base_st),
                                 eff_stride, gr.step, gr.tier, gr.use_f4, false);
            }
        }
    }

    void staged_tile_ifft_rec(uint8_t* buf,
                              uint32_t local_q,
                              uint32_t base_st,
                              uint32_t global_shift,
                              size_t eff_stride) const noexcept {
        if (local_q == 0u || base_st + local_q > kMaxPhiLCH32Dim) return;
        const uint32_t local_sz = uint32_t{1} << local_q;
        if (local_q >= 2u && static_cast<size_t>(local_sz) * eff_stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_staged_top_step(local_q, base_st, global_shift, base_st + local_q,
                                   true, step, tier, use_f4);
            const uint32_t sub_lq = local_q - step;
            const uint32_t sub_lsz = uint32_t{1} << sub_lq;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                staged_tile_ifft_rec(buf + static_cast<size_t>(b_idx) * sub_lsz * eff_stride,
                                     sub_lq, base_st,
                                     global_shift + ((b_idx * sub_lsz) << base_st),
                                     eff_stride);
            }
            exec_staged_step(buf, local_q, base_st, global_shift, eff_stride, step, tier, use_f4, false);
            return;
        }
        staged_tile_ifft_base(buf, local_q, base_st, global_shift, eff_stride);
    }

    uint32_t count_unstaged_passes(uint32_t s_lo,
                                   uint32_t s_hi,
                                   uint32_t shift,
                                   uint32_t q) const noexcept {
        uint32_t passes = 0u;
        uint32_t rem = s_hi;
        while (rem > s_lo) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (rem - s_lo >= 3u && rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                rem -= 3u;
            } else if (rem - s_lo >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                rem -= 2u;
            } else {
                rem -= 1u;
            }
            ++passes;
        }
        return passes;
    }

    bool plan_staged_top_windows(uint32_t q,
                                 uint32_t top_q,
                                 uint32_t shift,
                                 size_t stride,
                                 uint32_t ts,
                                 StageCtx stg,
                                 StagePlan& out) const noexcept {
        out = StagePlan{};
        if (!team_width_can_stage(ts) || stg.buf == nullptr || stg.cap < size_t{16384u} ||
            top_q < 6u || top_q > q || q > kMaxPhiLCH32Dim) {
            return false;
        }
        const uint32_t top_mask = (uint32_t{1} << top_q) - 1u;
        if ((shift & top_mask) != 0u) return false;
        const size_t active_bytes = static_cast<size_t>(uint32_t{1} << top_q) * stride;
        const uint64_t min_stage_bytes =
            std::max<uint64_t>(uint64_t{32u} * 1024u * 1024u, stg.team_l3_bytes >> 1u);
        if (static_cast<uint64_t>(active_bytes) < min_stage_bytes) return false;

        // Require unstaged cooperative execution to incur >= 2 full-slab passes before staging.
        const uint32_t min_subs = ((ts & (ts - 1u)) == 0u) ? ts : (ts * 4u);
        uint32_t q_sub_unstaged = top_q;
        while (q_sub_unstaged > 1u && (uint32_t{1} << (q - q_sub_unstaged)) < min_subs) {
            --q_sub_unstaged;
        }
        if (count_unstaged_passes(q_sub_unstaged, top_q, shift, q) < 2u) return false;

        // Pick largest contiguous bottom sub-block dimension q_bot fitting inside L2 target
        // (and <= stg.cap whenever slab exceeds team L3 so Phase-1 NT / Phase-2 RO fit in stg.buf!)
        // while keeping >= min_subs independent contiguous sub-blocks across the team.
        const size_t total_slab_bytes = static_cast<size_t>(uint32_t{1} << q) * stride;
        const size_t bot_target = should_use_slab_nt(total_slab_bytes, stg)
                                      ? std::min<size_t>(kStageBotL2Target, stg.cap)
                                      : kStageBotL2Target;
        uint32_t q_bot = top_q - 1u;
        while (q_bot > 1u && (static_cast<size_t>(uint32_t{1} << q_bot) * stride) > bot_target) {
            --q_bot;
        }
        while (q_bot > 1u && (uint32_t{1} << (q - q_bot)) < min_subs) {
            --q_bot;
        }
        if (q_bot < 1u || q_bot >= top_q) return false;

        const uint32_t g_total = top_q - q_bot;
        if (g_total < 4u) return false;

        const size_t bot_bytes = static_cast<size_t>(uint32_t{1} << q_bot) * stride;
        const size_t min_run = std::min<size_t>(bot_bytes, std::max<size_t>(stride, size_t{256u}));
        const size_t max_runs = stg.cap / min_run;
        if (max_runs < 16u) return false;
        uint32_t g_max = 0u;
        while ((size_t{1} << (g_max + 1u)) <= max_runs && g_max < kStageMaxG) {
            ++g_max;
        }
        if (g_max < 4u) return false;

        const uint32_t nw = (g_total + g_max - 1u) / g_max;
        if (nw == 0u || nw > 4u) return false;

        uint32_t cur = q_bot;
        for (uint32_t i = 0u; i < nw; ++i) {
            const uint32_t rem_w = nw - i;
            const uint32_t rem_g = top_q - cur;
            // Put smaller share lower and larger share higher so top GF(2^8) stages fuse maximally.
            const uint32_t gi = rem_g / rem_w;
            if (gi == 0u) return false;
            out.wins[i] = StageWindow{cur, cur + gi};
            const uint32_t n_h = uint32_t{1} << (q - (cur + gi));
            const uint32_t sub_rows = uint32_t{1} << cur;
            if (static_cast<uint64_t>(n_h) * static_cast<uint64_t>(sub_rows) < ts) return false;
            cur += gi;
        }
        out.q_bot = q_bot;
        out.num_windows = nw;
        return true;
    }

    bool transform_uses_staging(uint32_t size,
                                uint32_t shift,
                                uint32_t limit,
                                size_t stride,
                                uint32_t ts,
                                StageCtx stg) const noexcept {
        if (size <= 2u || limit == 0u) return false;
        if (limit > size) limit = size;
        const uint32_t q = log2_pow2_u32(size);
        if (limit == size) {
            StagePlan sp{};
            return plan_staged_top_windows(q, q, shift, stride, ts, stg, sp);
        }
        const uint32_t half = size >> 1u;
        if (limit <= half) {
            return transform_uses_staging(half, shift, limit, stride, ts, stg);
        }
        return transform_uses_staging(half, shift, half, stride, ts, stg) ||
               transform_uses_staging(half, shift + half, limit - half, stride, ts, stg);
    }

    bool encode_uses_staging(size_t stride, uint32_t ts, StageCtx stg) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            if (!has_spillover) {
                if (transform_uses_staging(T, 0u, K, stride, ts, stg)) return true;
                uint32_t written = 0u;
                for (uint32_t blk = 1u; written < M; ++blk) {
                    const uint32_t take = std::min<uint32_t>(T, M - written);
                    if (transform_uses_staging(T, blk * T, take, stride, ts, stg)) return true;
                    written += take;
                }
                return false;
            }
            if (transform_uses_staging(T, 0u, T, stride, ts, stg)) return true;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                if (transform_uses_staging(T, blk * T, T, stride, ts, stg)) return true;
            }
            return false;
        }
        uint32_t pos = 0u;
        uint32_t blk = 1u;
        while (pos < bulk_k) {
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            if (transform_uses_staging(T, blk * T, take, stride, ts, stg)) return true;
            pos += take;
            ++blk;
        }
        return transform_uses_staging(T, 0u, has_spillover ? T : M, stride, ts, stg);
    }

    [[nodiscard]] bool exec_staged_window(uint8_t* dst_or_acc,
                            const uint8_t* src,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint32_t s_lo,
                            uint32_t s_hi,
                            bool forward,
                            StagedIoMode io_mode,
                            bool allow_nt,
                            uint32_t lt,
                            uint32_t ts,
                            SpinBarrier* bar,
                            StageCtx stg) const noexcept {
        const uint32_t g = s_hi - s_lo;
        const uint32_t num_runs = uint32_t{1} << g;
        const uint32_t sub_rows = uint32_t{1} << s_lo;
        const uint32_t n_h = uint32_t{1} << (q - s_hi);
        const size_t run_stride = static_cast<size_t>(sub_rows) * stride;

        // Pack R_run consecutive low-index rows per run (run_bytes >= 256..512 B for DDR5 & WC bursts)
        // while keeping total tile <= stg.cap and total tiles >= min_tiles for clean team balance.
        const size_t max_run_bytes = std::max<size_t>(stride, kStageMaxRunBytes);
        const uint64_t min_tiles =
            (ts <= 1u) ? 1ull
                       : (((ts & (ts - 1u)) == 0u) ? (static_cast<uint64_t>(ts) * 2ull)
                                                   : (static_cast<uint64_t>(ts) * 4ull));
        uint32_t r_run = 1u;
        while ((r_run << 1u) <= sub_rows &&
               static_cast<size_t>(r_run << 1u) * stride <= max_run_bytes &&
               static_cast<size_t>(num_runs) * static_cast<size_t>(r_run << 1u) * stride <= stg.cap &&
               (static_cast<uint64_t>(n_h) * static_cast<uint64_t>(sub_rows / (r_run << 1u))) >= min_tiles) {
            r_run <<= 1u;
        }
        const size_t run_bytes = static_cast<size_t>(r_run) * stride;
        const uint32_t n_l = sub_rows / r_run;
        const uint64_t total_tiles = static_cast<uint64_t>(n_h) * static_cast<uint64_t>(n_l);
        const uint64_t tb = (total_tiles * static_cast<uint64_t>(lt)) / static_cast<uint64_t>(ts);
        const uint64_t te = (total_tiles * static_cast<uint64_t>(lt + 1u)) / static_cast<uint64_t>(ts);

        const uint8_t* read_base = (io_mode == StagedIoMode::InPlace) ? dst_or_acc : src;
        const size_t total_slab_bytes = static_cast<size_t>(uint32_t{1} << q) * stride;
        const bool do_nt = allow_nt &&
                           (io_mode != StagedIoMode::XorAcc) &&
                           can_use_nt_stores() &&
                           should_use_slab_nt(total_slab_bytes, stg);

        for (uint64_t tidx = tb; tidx < te; ++tidx) {
            const uint32_t h = static_cast<uint32_t>(tidx / n_l);
            const uint32_t l_grp = static_cast<uint32_t>(tidx % n_l);
            const size_t row_off = (static_cast<size_t>(h) << s_hi) + static_cast<size_t>(l_grp) * r_run;
            const size_t byte_off = row_off * stride;
            const uint32_t global_shift = shift + (h << s_hi);

            // 1. Gather strided runs into L2-resident staging tile
            if (kt->loc_ops != nullptr && kt->loc_ops->gather_strided != nullptr) {
                kt->loc_ops->gather_strided(stg.buf, read_base + byte_off, num_runs, run_bytes, run_stride);
            } else {
                const uint8_t* sp = read_base + byte_off;
                for (uint32_t m = 0u; m < num_runs; ++m) {
                    kt->copy_mem(stg.buf + static_cast<size_t>(m) * run_bytes,
                                 sp + static_cast<size_t>(m) * run_stride, run_bytes);
                }
            }

            // 2. Execute ALL g stages inside L1/L2 (0 barriers, 0 DRAM traffic!)
            if (forward) {
                staged_tile_fft_rec(stg.buf, g, s_lo, global_shift, run_bytes);
            } else {
                staged_tile_ifft_rec(stg.buf, g, s_lo, global_shift, run_bytes);
            }

            // 3. Scatter (or fused XOR-scatter) back ONCE
            if (io_mode == StagedIoMode::XorAcc) {
                if (kt->loc_ops != nullptr && kt->loc_ops->scatter_xor_strided != nullptr) {
                    kt->loc_ops->scatter_xor_strided(
                        dst_or_acc + byte_off, stg.buf, num_runs, run_bytes, run_stride);
                } else {
                    uint8_t* ap = dst_or_acc + byte_off;
                    for (uint32_t m = 0u; m < num_runs; ++m) {
                        kt->xor_mem(ap + static_cast<size_t>(m) * run_stride,
                                    stg.buf + static_cast<size_t>(m) * run_bytes, run_bytes);
                    }
                }
            } else {
                if (kt->loc_ops != nullptr && kt->loc_ops->scatter_strided != nullptr) {
                    kt->loc_ops->scatter_strided(
                        dst_or_acc + byte_off, stg.buf, num_runs, run_bytes, run_stride, do_nt);
                } else {
                    uint8_t* dp = dst_or_acc + byte_off;
                    for (uint32_t m = 0u; m < num_runs; ++m) {
                        if (do_nt && kt->store_mem_nt != nullptr) {
                            kt->store_mem_nt(dp + static_cast<size_t>(m) * run_stride,
                                             stg.buf + static_cast<size_t>(m) * run_bytes, run_bytes);
                        } else {
                            kt->copy_mem(dp + static_cast<size_t>(m) * run_stride,
                                         stg.buf + static_cast<size_t>(m) * run_bytes, run_bytes);
                        }
                    }
                }
            }
        }
        // CRITICAL: Drain WC buffers BEFORE cross-thread barrier or next phase read!
        if (do_nt && kt->sfence != nullptr) {
            kt->sfence();
        }
        if (ts > 1u) {
            if (!barrier_sync_r2b32(bar)) return false;
        }
        return true;
    }

    // Unified partial-stage cooperative FFT (stages start_q-1 .. 0 across ALL size = 2^q rows).
    // Flattens sibling sub-blocks into ONE work domain per stage (8x fewer barriers!).
    [[nodiscard]] bool fft_slab_partial(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                          uint32_t start_q, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                          StageCtx stg = {}) const noexcept {
        if (start_q == 0u || size <= 1u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (start_q > q) start_q = q;
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;

        StagePlan sp{};
        if (plan_staged_top_windows(q, start_q, shift, stride, eff_ts, stg, sp)) {
            for (uint32_t wi = sp.num_windows; wi > 0u; --wi) {
                const StageWindow& w = sp.wins[wi - 1u];
                if (!exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   true, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
            }
            const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
            const uint32_t num_subs = size >> sp.q_bot;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
            for (uint32_t s = sb; s < se; ++s) {
                fft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                           sp.q_bot, shift + s * sub_sz, stride, sub_sz);
            }
            if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
            return true;
        }
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << start_q;
            const uint32_t nsub = size >> start_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                fft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                           start_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            return true;
        }
        const uint32_t min_subs = ((ts & (ts - 1u)) == 0u) ? ts : (ts * 4u);
        uint32_t q_sub = start_q;
        while (q_sub > 0u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        uint32_t rem = start_q;
        while (rem > q_sub) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (rem - q_sub >= 3u && rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                if (!par_stage_sub_r8(slab, size, shift, rem - 3u, stride, true, lt, ts, bar)) return false;
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                if (!par_stage_r4(slab, size, shift, rem - 2u, stride, true, pair_tier, use_f4, lt, ts, bar)) return false;
                rem -= 2u;
            } else {
                if (!par_stage_r2(slab, size, shift, rem - 1u, stride, true, t_hi, lt, ts, bar)) return false;
                rem -= 1u;
            }
        }
        if (q_sub > 0u) {
            const uint32_t sub_sz = uint32_t{1} << q_sub;
            const uint32_t num_subs = size >> q_sub;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * lt) / ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (lt + 1u)) / ts);
            for (uint32_t s = sb; s < se; ++s) {
                fft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                           q_sub, shift + s * sub_sz, stride, sub_sz);
            }
            if (!barrier_sync_r2b32(bar)) return false;
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool ifft_slab_unstaged_top_par(uint8_t* slab,
                                                                   uint32_t size,
                                                                   uint32_t shift,
                                                                   size_t stride,
                                                                   uint32_t q,
                                                                   uint32_t q_sub,
                                                                   uint32_t stop_q,
                                                                   uint32_t lt,
                                                                   uint32_t ts,
                                                                   SpinBarrier* bar) const noexcept {
        struct ParStage { uint32_t st_lo; uint32_t step; StageTier tier; bool use_f4; };
        ParStage stages[kDimBuf]{};
        uint32_t ns = 0u;
        uint32_t rem = stop_q;
        while (rem > q_sub && ns < kDimBuf) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (rem - q_sub >= 3u && rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                stages[ns++] = ParStage{rem - 3u, 3u, StageTier::GF256, false};
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                stages[ns++] = ParStage{rem - 2u, 2u, pair_tier, use_f4};
                rem -= 2u;
            } else {
                stages[ns++] = ParStage{rem - 1u, 1u, t_hi, false};
                rem -= 1u;
            }
        }
        for (uint32_t si = ns; si > 0u; --si) {
            const ParStage& ps = stages[si - 1u];
            if (ps.step == 3u) {
                if (!par_stage_sub_r8(slab, size, shift, ps.st_lo, stride, false, lt, ts, bar)) return false;
            } else if (ps.step == 2u) {
                if (!par_stage_r4(slab, size, shift, ps.st_lo, stride, false, ps.tier, ps.use_f4, lt, ts, bar)) return false;
            } else {
                if (!par_stage_r2(slab, size, shift, ps.st_lo, stride, false, ps.tier, lt, ts, bar)) return false;
            }
        }
        return true;
    }

    // Unified partial-stage cooperative IFFT (stages 0 .. stop_q-1 across ALL size = 2^q rows).
    [[nodiscard]] bool ifft_slab_partial(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                           uint32_t stop_q, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                           StageCtx stg = {}) const noexcept {
        if (stop_q == 0u || size <= 1u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (stop_q > q) stop_q = q;
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;

        StagePlan sp{};
        if (plan_staged_top_windows(q, stop_q, shift, stride, eff_ts, stg, sp)) {
            const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
            const uint32_t num_subs = size >> sp.q_bot;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
            for (uint32_t s = sb; s < se; ++s) {
                ifft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                            sp.q_bot, shift + s * sub_sz, stride, sub_sz);
            }
            if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
            for (uint32_t wi = 0u; wi < sp.num_windows; ++wi) {
                const StageWindow& w = sp.wins[wi];
                if (!exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   false, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
            }
            return true;
        }
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << stop_q;
            const uint32_t nsub = size >> stop_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                            stop_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            return true;
        }
        const uint32_t min_subs = ((ts & (ts - 1u)) == 0u) ? ts : (ts * 4u);
        uint32_t q_sub = stop_q;
        while (q_sub > 0u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        if (q_sub > 0u) {
            const uint32_t sub_sz = uint32_t{1} << q_sub;
            const uint32_t num_subs = size >> q_sub;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * lt) / ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (lt + 1u)) / ts);
            for (uint32_t s = sb; s < se; ++s) {
                ifft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                            q_sub, shift + s * sub_sz, stride, sub_sz);
            }
            if (!barrier_sync_r2b32(bar)) return false;
        }
        return ifft_slab_unstaged_top_par(slab, size, shift, stride, q, q_sub, stop_q, lt, ts, bar);
    }

    // Unified slab FFT / IFFT entry points (both single-thread & cooperative ButterflyParallel; 0 self-calls).
    [[nodiscard]] bool fft_slab(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                  uint32_t out_lim, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                  StageCtx stg = {}) const noexcept {
        if (size <= 1u || out_lim == 0u) return true;
        if (out_lim > size) out_lim = size;
        uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_rec_st(slab, q, shift, stride, out_lim);
            return true;
        }
        while (size > 1u && out_lim > 0u && out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const StageTier tier = stage_tier_in_block(st, shift, q);
            if (out_lim <= half) {
                if (!par_stage_r2_fwd_pruned(slab, size, shift, st, stride, out_lim, tier, lt, ts, bar)) return false;
                size = half;
                --q;
            } else {
                if (!par_stage_r2(slab, size, shift, st, stride, true, tier, lt, ts, bar)) return false;
                if (half > 1u) {
                    if (!fft_slab_partial(slab, half, shift, stride, q - 1u, lt, ts, bar, stg)) return false;
                }
                slab += static_cast<size_t>(half) * stride;
                shift += half;
                out_lim -= half;
                size = half;
                --q;
            }
        }
        if (size > 1u && out_lim >= size) {
            if (!fft_slab_partial(slab, size, shift, stride, q, lt, ts, bar, stg)) return false;
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool ifft_slab_pruned_par(uint8_t* slab,
                                                             uint32_t size,
                                                             uint32_t shift,
                                                             size_t stride,
                                                             uint32_t in_lim,
                                                             uint32_t q,
                                                             uint32_t lt,
                                                             uint32_t ts,
                                                             SpinBarrier* bar,
                                                             StageCtx stg) const noexcept {
        auto zero_slab_par = [&](uint8_t* s_ptr, uint32_t sz) noexcept -> bool {
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(sz) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(sz) * (lt + 1u)) / ts);
            if (rb < re) {
                std::memset(s_ptr + static_cast<size_t>(rb) * stride, 0,
                            static_cast<size_t>(re - rb) * stride);
            }
            return barrier_sync_r2b32(bar);
        };
        if (in_lim == 0u) {
            return zero_slab_par(slab, size);
        }
        struct PrunedParLvl {
            uint8_t* slab;
            uint32_t size;
            uint32_t shift;
            uint32_t in_lim;
            uint8_t q;
            StageTier tier;
            uint8_t full_inv;
        };
        PrunedParLvl lvls[kDimBuf];
        uint32_t nl = 0u;
        while (size > 1u && in_lim < size) {
            if (in_lim == 0u) {
                if (!zero_slab_par(slab, size)) return false;
                size = 0u;
                break;
            }
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const StageTier tier = stage_tier_in_block(st, shift, q);
            if (in_lim <= half) {
                lvls[nl++] = PrunedParLvl{slab, size, shift, in_lim, static_cast<uint8_t>(q), tier, 0u};
                size = half;
                --q;
            } else {
                if (half > 1u) {
                    if (!ifft_slab_partial(slab, half, shift, stride, q - 1u, lt, ts, bar, stg)) return false;
                }
                lvls[nl++] = PrunedParLvl{slab, size, shift, in_lim, static_cast<uint8_t>(q), tier, 1u};
                slab += static_cast<size_t>(half) * stride;
                shift += half;
                in_lim -= half;
                size = half;
                --q;
            }
        }
        if (size > 1u && in_lim >= size) {
            if (!ifft_slab_partial(slab, size, shift, stride, q, lt, ts, bar, stg)) return false;
        }
        while (nl > 0u) {
            const PrunedParLvl& lv = lvls[--nl];
            const uint32_t st = static_cast<uint32_t>(lv.q) - 1u;
            if (lv.full_inv == 0u) {
                if (!par_stage_r2_inv_pruned(lv.slab, lv.size, lv.shift, st, stride, lv.in_lim,
                                        lv.tier, lt, ts, bar)) return false;
            } else {
                if (!par_stage_r2(lv.slab, lv.size, lv.shift, st, stride, false, lv.tier, lt, ts, bar)) return false;
            }
        }
        return true;
    }

    [[nodiscard]] bool ifft_slab(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                   uint32_t in_lim, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                   StageCtx stg = {}) const noexcept {
        if (size <= 1u) return true;
        if (in_lim > size) in_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_rec_st(slab, q, shift, stride, in_lim);
            return true;
        }
        if (in_lim == size) {
            return ifft_slab_partial(slab, size, shift, stride, q, lt, ts, bar, stg);
        }
        return ifft_slab_pruned_par(slab, size, shift, stride, in_lim, q, lt, ts, bar, stg);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool ifft_slab_xor_acc_full(uint8_t* acc,
                                                               uint8_t* tmp,
                                                               uint32_t size,
                                                               uint32_t shift,
                                                               size_t stride,
                                                               uint32_t lt,
                                                               uint32_t ts,
                                                               SpinBarrier* bar,
                                                               StageCtx stg = {}) const noexcept {
        if (size <= 1u) {
            if (lt == 0u) kt->xor_mem(acc, tmp, stride);
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        {
            const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
            const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
            SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;
            StagePlan sp{};
            if (plan_staged_top_windows(q, q, shift, stride, eff_ts, stg, sp)) {
                const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
                const uint32_t num_subs = size >> sp.q_bot;
                const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
                const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
                for (uint32_t s = sb; s < se; ++s) {
                    ifft_rec_st(tmp + static_cast<size_t>(s) * sub_sz * stride,
                                sp.q_bot, shift + s * sub_sz, stride, sub_sz);
                }
                if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
                for (uint32_t wi = 0u; wi + 1u < sp.num_windows; ++wi) {
                    const StageWindow& w = sp.wins[wi];
                    if (!exec_staged_window(tmp, tmp, q, shift, stride, w.s_lo, w.s_hi,
                                       false, StagedIoMode::InPlace, true,
                                       eff_lt, eff_ts, eff_bar, stg)) return false;
                }
                const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
                if (!exec_staged_window(acc, tmp, q, shift, stride, w_top.s_lo, w_top.s_hi,
                                   false, StagedIoMode::XorAcc, false,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
                return true;
            }
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, /*allow_f4=*/false, step, tier, use_f4);

            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            if (sub_q > 0u) {
                if (!ifft_slab_partial(tmp, size, shift, stride, sub_q, lt, ts, bar, stg)) return false;
            }
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(sub_sz) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(sub_sz) * (lt + 1u)) / ts);
            const size_t row_step = static_cast<size_t>(sub_sz) * stride;
            if (step == 3u && q >= 3u) {
                const uint32_t st_hi = q - 1u;
                const uint32_t st_mid = q - 2u;
                const uint32_t st_lo = q - 3u;
                const uint8_t tw7[7] = {
                    static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                    static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                    static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * sub_sz)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * sub_sz)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * sub_sz)),
                    static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * sub_sz)),
                };
                for (uint32_t i = rb; i < re; ++i) {
                    kt->sub_r8_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                           tmp + static_cast<size_t>(i) * stride,
                                           row_step, tw7, stride);
                }
            } else if (step == 2u && q >= 2u) {
                const uint32_t st_hi = q - 1u;
                const uint32_t st_lo = q - 2u;
                const uint32_t w02 = twiddle_raw(st_hi, shift);
                const uint32_t w01 = twiddle_raw(st_lo, shift);
                const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * sub_sz);
                if (tier == StageTier::GF256) {
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->sub_r4_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                               tmp + static_cast<size_t>(i) * stride,
                                               row_step,
                                               static_cast<uint8_t>(w02),
                                               static_cast<uint8_t>(w01),
                                               static_cast<uint8_t>(w23), stride);
                    }
                } else {
                    const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                    const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                    const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->tower16_r4_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   row_step, tw02, tw01, tw23, stride);
                    }
                }
            } else {
                const uint32_t w = twiddle_raw(q - 1u, shift);
                if (tier != StageTier::GF2p32) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->tower16_r2_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                                   acc + static_cast<size_t>(i + sub_sz) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i + sub_sz) * stride,
                                                   tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = rb; i < re; ++i) {
                        kt->tower32_r2_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                                   acc + static_cast<size_t>(i + sub_sz) * stride,
                                                   tmp + static_cast<size_t>(i) * stride,
                                                   tmp + static_cast<size_t>(i + sub_sz) * stride,
                                                   tw, stride);
                    }
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
    }

    // Fused IFFT + XOR accumulate into `acc`: computes `acc ^= IFFT(tmp)`!
    [[nodiscard]] bool ifft_slab_xor_acc(uint8_t* acc,
                           uint8_t* tmp,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t in_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar,
                           StageCtx stg = {}) const noexcept {
        if (size <= 1u || in_lim >= size) {
            return ifft_slab_xor_acc_full(acc, tmp, size, shift, stride, lt, ts, bar, stg);
        }
        // Pruned in_lim < size fallback
        if (!ifft_slab(tmp, size, shift, stride, in_lim, lt, ts, bar, stg)) return false;
        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(size) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(size) * (lt + 1u)) / ts);
        for (uint32_t i = rb; i < re; ++i) {
            kt->xor_mem(acc + static_cast<size_t>(i) * stride,
                        tmp + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    // Out-of-place FFT: writes `dst = FFT(src)` without mutating `src`.
    [[nodiscard]] bool fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar,
                           StageCtx stg = {}) const noexcept {
        if (out_lim == 0u) return true;
        if (out_lim > size) out_lim = size;
        if (size <= 1u) {
            if (lt == 0u) kt->copy_mem(dst, src, stride);
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (out_lim == size) {
            const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
            const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
            SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;
            StagePlan sp{};
            if (plan_staged_top_windows(q, q, shift, stride, eff_ts, stg, sp)) {
                const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
                if (!exec_staged_window(dst, src, q, shift, stride, w_top.s_lo, w_top.s_hi,
                                   true, StagedIoMode::FromSrc, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
                for (uint32_t wi = sp.num_windows - 1u; wi > 0u; --wi) {
                    const StageWindow& w = sp.wins[wi - 1u];
                    if (!exec_staged_window(dst, dst, q, shift, stride, w.s_lo, w.s_hi,
                                       true, StagedIoMode::InPlace, true,
                                       eff_lt, eff_ts, eff_bar, stg)) return false;
                }
                const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
                const uint32_t num_subs = size >> sp.q_bot;
                const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
                const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
                for (uint32_t s = sb; s < se; ++s) {
                    fft_rec_st(dst + static_cast<size_t>(s) * sub_sz * stride,
                               sp.q_bot, shift + s * sub_sz, stride, sub_sz);
                }
                if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
                return true;
            }
        }
        if (out_lim == size && q >= 3u &&
            stage_tier_in_block(q - 1u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 2u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 3u, shift, q) == StageTier::GF256) {
            const uint32_t eighth = size >> 3u;
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(eighth) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(eighth) * (lt + 1u)) / ts);
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(q - 1u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = rb; i < re; ++i) {
                kt->sub_r8_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                   src + static_cast<size_t>(i) * stride,
                                   row_step, tw7, stride);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (q > 3u) {
                if (!fft_slab_partial(dst, size, shift, stride, q - 3u, lt, ts, bar, stg)) return false;
            }
            return true;
        }
        if (out_lim == size) {
            const uint32_t half = size >> 1u;
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(half) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(half) * (lt + 1u)) / ts);
            const uint32_t w = twiddle_raw(q - 1u, shift);
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (q > 1u) {
                if (!fft_slab_partial(dst, size, shift, stride, q - 1u, lt, ts, bar, stg)) return false;
            }
            return true;
        }
        // Pruned out_lim < size: fuse top R2 out-of-place step (eliminates full-slab copy!)
        const uint32_t half = size >> 1u;
        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(half) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(half) * (lt + 1u)) / ts);
        const uint32_t w = twiddle_raw(q - 1u, shift);
        if (out_lim <= half) {
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* di = dst + static_cast<size_t>(i) * stride;
                    kt->copy_mem(di, src + static_cast<size_t>(i) * stride, stride);
                    kt->tower16_r2_fwd_lo_only(di, src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* di = dst + static_cast<size_t>(i) * stride;
                    kt->copy_mem(di, src + static_cast<size_t>(i) * stride, stride);
                    kt->tower32_r2_fwd_lo_only(di, src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!fft_slab(dst, half, shift, stride, out_lim, lt, ts, bar, stg)) return false;
        } else {
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!fft_slab(dst, half, shift, stride, half, lt, ts, bar, stg)) return false;
            if (!fft_slab(dst + static_cast<size_t>(half) * stride,
                     half, shift + half, stride, out_lim - half, lt, ts, bar, stg)) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Cooperative Zero-Copy Shard Ingress / Egress Slab FFT / IFFT Wrappers
    //   Preconditions: size >= 2, stride % 128 == 0, kt->loc_ops != nullptr,
    //                  (shift & (size - 1)) == 0.
    // ------------------------------------------------------------------------

    [[nodiscard]] bool ifft_slab_partial_from_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                                     uint32_t stop_q, R2b32PtrSlice src_shards, size_t src_off,
                                     uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                     StageCtx stg = {}) const noexcept {
        if (stop_q == 0u || size <= 1u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (stop_q > q) stop_q = q;
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;

        StagePlan sp{};
        if (plan_staged_top_windows(q, stop_q, shift, stride, eff_ts, stg, sp)) {
            const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
            const uint32_t num_subs = size >> sp.q_bot;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
            const size_t sub_bytes = static_cast<size_t>(sub_sz) * stride;
            const size_t total_slab_bytes = static_cast<size_t>(size) * stride;
            const bool do_p1_nt = can_use_nt_stores() &&
                                  should_use_slab_nt(total_slab_bytes, stg) &&
                                  (sub_bytes <= stg.cap);
            for (uint32_t s = sb; s < se; ++s) {
                uint8_t* dst_sub = slab + static_cast<size_t>(s) * sub_bytes;
                if (do_p1_nt) {
                    ifft_rec_st_from_ptrs(stg.buf, sp.q_bot, shift + s * sub_sz, stride,
                                          src_shards.sub(s * sub_sz), src_off);
                    kt->store_mem_nt(dst_sub, stg.buf, sub_bytes);
                } else {
                    ifft_rec_st_from_ptrs(dst_sub, sp.q_bot, shift + s * sub_sz, stride,
                                          src_shards.sub(s * sub_sz), src_off);
                }
            }
            if (do_p1_nt && kt->sfence != nullptr) kt->sfence();
            if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
            for (uint32_t wi = 0u; wi < sp.num_windows; ++wi) {
                const StageWindow& w = sp.wins[wi];
                if (!exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   false, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
            }
            return true;
        }
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << stop_q;
            const uint32_t nsub = size >> stop_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st_from_ptrs(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                                      stop_q, shift + b_idx * sub_sz, stride,
                                      src_shards.sub(b_idx * sub_sz), src_off);
            }
            return true;
        }
        const uint32_t min_subs = ((ts & (ts - 1u)) == 0u) ? ts : (ts * 4u);
        uint32_t q_sub = stop_q;
        while (q_sub > 1u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        const uint32_t sub_sz = uint32_t{1} << q_sub;
        const uint32_t num_subs = size >> q_sub;
        const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * lt) / ts);
        const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (lt + 1u)) / ts);
        for (uint32_t s = sb; s < se; ++s) {
            ifft_rec_st_from_ptrs(slab + static_cast<size_t>(s) * sub_sz * stride,
                                  q_sub, shift + s * sub_sz, stride,
                                  src_shards.sub(s * sub_sz), src_off);
        }
        if (!barrier_sync_r2b32(bar)) return false;

        return ifft_slab_unstaged_top_par(slab, size, shift, stride, q, q_sub, stop_q, lt, ts, bar);
    }

    [[nodiscard]] bool ifft_slab_from_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                             R2b32PtrSlice src_shards, size_t src_off,
                             uint32_t lt, uint32_t ts, SpinBarrier* bar,
                             StageCtx stg = {}) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        if (!ifft_slab_partial_from_ptrs(slab, size, shift, stride, q, src_shards, src_off, lt, ts, bar, stg)) return false;
        return true;
    }

    [[nodiscard]] inline bool ifft_slab_from_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                                    const uint8_t* const* src_shards, size_t src_off,
                                    uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                    StageCtx stg = {}) const noexcept {
        if (!ifft_slab_from_ptrs(slab, size, shift, stride, R2b32PtrSlice{src_shards, nullptr, 0u},
                            src_off, lt, ts, bar, stg)) return false;
        return true;
    }

    [[nodiscard]] inline bool ifft_slab_xor_acc_from_ptrs(uint8_t* acc, uint8_t* tmp, uint32_t size,
                                            uint32_t shift, size_t stride,
                                            const uint8_t* const* src_shards, size_t src_off,
                                            uint32_t lt, uint32_t ts,
                                            SpinBarrier* bar,
                                            StageCtx stg = {}) const noexcept {
        if (!ifft_slab_xor_acc_from_ptrs(acc, tmp, size, shift, stride,
                                    R2b32PtrSlice{src_shards, nullptr, 0u}, src_off, lt, ts, bar, stg)) return false;
        return true;
    }

    [[nodiscard]] bool ifft_slab_xor_acc_from_ptrs(uint8_t* acc, uint8_t* tmp, uint32_t size, uint32_t shift,
                                     size_t stride, R2b32PtrSlice src_shards, size_t src_off,
                                     uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                     StageCtx stg = {}) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        if (q <= 1u) {
            if (!ifft_slab_from_ptrs(tmp, size, shift, stride, src_shards, src_off, lt, ts, bar, stg)) return false;
            if (lt == 0u) {
                for (uint32_t i = 0u; i < size; ++i) {
                    kt->xor_mem(acc + static_cast<size_t>(i) * stride,
                                tmp + static_cast<size_t>(i) * stride, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;
        StagePlan sp{};
        if (plan_staged_top_windows(q, q, shift, stride, eff_ts, stg, sp)) {
            const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
            const uint32_t num_subs = size >> sp.q_bot;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
            const size_t sub_bytes = static_cast<size_t>(sub_sz) * stride;
            const size_t total_slab_bytes = static_cast<size_t>(size) * stride;
            const bool do_p1_nt = can_use_nt_stores() &&
                                  should_use_slab_nt(total_slab_bytes, stg) &&
                                  (sub_bytes <= stg.cap);
            for (uint32_t s = sb; s < se; ++s) {
                uint8_t* dst_sub = tmp + static_cast<size_t>(s) * sub_bytes;
                if (do_p1_nt) {
                    ifft_rec_st_from_ptrs(stg.buf, sp.q_bot, shift + s * sub_sz, stride,
                                          src_shards.sub(s * sub_sz), src_off);
                    kt->store_mem_nt(dst_sub, stg.buf, sub_bytes);
                } else {
                    ifft_rec_st_from_ptrs(dst_sub, sp.q_bot, shift + s * sub_sz, stride,
                                          src_shards.sub(s * sub_sz), src_off);
                }
            }
            if (do_p1_nt && kt->sfence != nullptr) kt->sfence();
            if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
            for (uint32_t wi = 0u; wi + 1u < sp.num_windows; ++wi) {
                const StageWindow& w = sp.wins[wi];
                if (!exec_staged_window(tmp, tmp, q, shift, stride, w.s_lo, w.s_hi,
                                   false, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
            }
            const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
            if (!exec_staged_window(acc, tmp, q, shift, stride, w_top.s_lo, w_top.s_hi,
                               false, StagedIoMode::XorAcc, false,
                               eff_lt, eff_ts, eff_bar, stg)) return false;
            return true;
        }
        uint32_t step = 1u;
        StageTier tier = StageTier::GF2p32;
        bool use_f4 = false;
        choose_top_step(q, shift, /*allow_f4=*/false, step, tier, use_f4);
        if (step >= q) {
            if (q == 3u) {
                step = 2u;
                tier = StageTier::GF256;
            } else {
                step = 1u;
                tier = stage_tier_in_block(q - 1u, shift, q);
            }
        }
        const uint32_t sub_q = q - step;
        const uint32_t sub_sz = uint32_t{1} << sub_q;
        if (!ifft_slab_partial_from_ptrs(tmp, size, shift, stride, sub_q, src_shards, src_off, lt, ts, bar, stg)) return false;

        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(sub_sz) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(sub_sz) * (lt + 1u)) / ts);
        const size_t row_step = static_cast<size_t>(sub_sz) * stride;
        if (step == 3u && q >= 3u) {
            const uint32_t st_hi = q - 1u;
            const uint32_t st_mid = q - 2u;
            const uint32_t st_lo = q - 3u;
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(st_hi, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift)),
                static_cast<uint8_t>(twiddle_raw(st_mid, shift + 4u * sub_sz)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 2u * sub_sz)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 4u * sub_sz)),
                static_cast<uint8_t>(twiddle_raw(st_lo, shift + 6u * sub_sz)),
            };
            for (uint32_t i = rb; i < re; ++i) {
                kt->sub_r8_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                       tmp + static_cast<size_t>(i) * stride,
                                       row_step, tw7, stride);
            }
        } else if (step == 2u && q >= 2u) {
            const uint32_t st_hi = q - 1u;
            const uint32_t st_lo = q - 2u;
            const uint32_t w02 = twiddle_raw(st_hi, shift);
            const uint32_t w01 = twiddle_raw(st_lo, shift);
            const uint32_t w23 = twiddle_raw(st_lo, shift + 2u * sub_sz);
            if (tier == StageTier::GF256) {
                for (uint32_t i = rb; i < re; ++i) {
                    kt->sub_r4_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                           tmp + static_cast<size_t>(i) * stride,
                                           row_step,
                                           static_cast<uint8_t>(w02),
                                           static_cast<uint8_t>(w01),
                                           static_cast<uint8_t>(w23), stride);
                }
            } else {
                const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r4_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                               tmp + static_cast<size_t>(i) * stride,
                                               row_step, tw02, tw01, tw23, stride);
                }
            }
        } else {
            const uint32_t w = twiddle_raw(q - 1u, shift);
            if (tier != StageTier::GF2p32) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r2_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                               acc + static_cast<size_t>(i + sub_sz) * stride,
                                               tmp + static_cast<size_t>(i) * stride,
                                               tmp + static_cast<size_t>(i + sub_sz) * stride,
                                               tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_r2_inv_xor_acc(acc + static_cast<size_t>(i) * stride,
                                               acc + static_cast<size_t>(i + sub_sz) * stride,
                                               tmp + static_cast<size_t>(i) * stride,
                                               tmp + static_cast<size_t>(i + sub_sz) * stride,
                                               tw, stride);
                }
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] bool fft_slab_partial_to_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                                  uint32_t start_q, uint8_t* const* dst_shards, size_t dst_off,
                                  bool allow_nt, bool nt_store, uint32_t lt, uint32_t ts,
                                  SpinBarrier* bar, StageCtx stg = {}) const noexcept {
        if (start_q == 0u || size <= 1u) return true;
        const uint32_t q = log2_pow2_u32(size);
        if (start_q > q) start_q = q;
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;

        StagePlan sp{};
        if (plan_staged_top_windows(q, start_q, shift, stride, eff_ts, stg, sp)) {
            for (uint32_t wi = sp.num_windows; wi > 0u; --wi) {
                const StageWindow& w = sp.wins[wi - 1u];
                if (!exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   true, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
            }
            const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
            const uint32_t num_subs = size >> sp.q_bot;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
            const size_t sub_bytes = static_cast<size_t>(sub_sz) * stride;
            const size_t total_slab_bytes = static_cast<size_t>(size) * stride;
            const bool do_p2_ro = should_use_slab_nt(total_slab_bytes, stg) &&
                                  (sub_bytes <= stg.cap);
            const bool do_eg_nt = allow_nt &&
                                  (nt_store || (can_use_nt_stores() && should_use_egress_nt(total_slab_bytes, stg)));
            for (uint32_t s = sb; s < se; ++s) {
                uint8_t* src_sub = slab + static_cast<size_t>(s) * sub_bytes;
                if (do_p2_ro) {
                    kt->copy_mem(stg.buf, src_sub, sub_bytes);
                    fft_rec_st_to_ptrs(stg.buf, sp.q_bot, shift + s * sub_sz, stride,
                                       dst_shards + s * sub_sz, dst_off, sub_sz, do_eg_nt);
                } else {
                    fft_rec_st_to_ptrs(src_sub, sp.q_bot, shift + s * sub_sz, stride,
                                       dst_shards + s * sub_sz, dst_off, sub_sz, do_eg_nt);
                }
            }
            if (do_eg_nt && kt->sfence != nullptr) kt->sfence();
            if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
            return true;
        }
        const bool leaf_nt = allow_nt && nt_store;
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << start_q;
            const uint32_t nsub = size >> start_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                fft_rec_st_to_ptrs(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                                   start_q, shift + b_idx * sub_sz, stride,
                                   dst_shards + b_idx * sub_sz, dst_off, sub_sz, leaf_nt);
            }
            return true;
        }
        const uint32_t min_subs = ((ts & (ts - 1u)) == 0u) ? ts : (ts * 4u);
        uint32_t q_sub = start_q;
        while (q_sub > 1u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        uint32_t rem = start_q;
        while (rem > q_sub) {
            const StageTier t_hi = stage_tier_in_block(rem - 1u, shift, q);
            if (rem - q_sub >= 3u && rem >= 3u && t_hi == StageTier::GF256 &&
                stage_tier_in_block(rem - 2u, shift, q) == StageTier::GF256 &&
                stage_tier_in_block(rem - 3u, shift, q) == StageTier::GF256) {
                if (!par_stage_sub_r8(slab, size, shift, rem - 3u, stride, true, lt, ts, bar)) return false;
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                if (!par_stage_r4(slab, size, shift, rem - 2u, stride, true, pair_tier, use_f4, lt, ts, bar)) return false;
                rem -= 2u;
            } else {
                if (!par_stage_r2(slab, size, shift, rem - 1u, stride, true, t_hi, lt, ts, bar)) return false;
                rem -= 1u;
            }
        }
        const uint32_t sub_sz = uint32_t{1} << q_sub;
        const uint32_t num_subs = size >> q_sub;
        const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * lt) / ts);
        const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (lt + 1u)) / ts);
        for (uint32_t s = sb; s < se; ++s) {
            fft_rec_st_to_ptrs(slab + static_cast<size_t>(s) * sub_sz * stride,
                               q_sub, shift + s * sub_sz, stride,
                               dst_shards + s * sub_sz, dst_off, sub_sz, leaf_nt);
        }
        if (!barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] bool fft_slab_to_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                          uint8_t* const* dst_shards, size_t dst_off, uint32_t out_lim,
                          bool allow_nt, bool nt_store, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                          StageCtx stg = {}) const noexcept {
        if (size <= 1u || out_lim == 0u) return true;
        if (out_lim > size) out_lim = size;
        uint32_t q = log2_pow2_u32(size);
        const bool leaf_nt = allow_nt && nt_store;
        if (ts <= 1u || !bar) {
            fft_rec_st_to_ptrs(slab, q, shift, stride, dst_shards, dst_off, out_lim, leaf_nt);
            return true;
        }
        while (size > 2u && out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const StageTier tier = stage_tier_in_block(st, shift, q);
            if (out_lim <= half) {
                if (!par_stage_r2_fwd_pruned(slab, size, shift, st, stride, out_lim, tier, lt, ts, bar)) return false;
                size = half;
                --q;
            } else {
                if (!par_stage_r2(slab, size, shift, st, stride, true, tier, lt, ts, bar)) return false;
                if (half == 2u) {
                    if (lt == 0u) {
                        fft_rec_st_to_ptrs(slab, 1u, shift, stride, dst_shards, dst_off, 2u, leaf_nt);
                    }
                    if (!barrier_sync_r2b32(bar)) return false;
                } else {
                    if (!fft_slab_partial_to_ptrs(slab, half, shift, stride, q - 1u, dst_shards, dst_off,
                                             allow_nt, nt_store, lt, ts, bar, stg)) return false;
                }
                slab += static_cast<size_t>(half) * stride;
                shift += half;
                dst_shards += half;
                out_lim -= half;
                size = half;
                --q;
            }
        }
        if (size == 2u) {
            if (lt == 0u) {
                fft_rec_st_to_ptrs(slab, 1u, shift, stride, dst_shards, dst_off, out_lim, leaf_nt);
            }
            if (!barrier_sync_r2b32(bar)) return false;
            return true;
        }
        if (!fft_slab_partial_to_ptrs(slab, size, shift, stride, q, dst_shards, dst_off,
                                 allow_nt, nt_store, lt, ts, bar, stg)) return false;
        return true;
    }

    [[nodiscard]] bool fft_slab_from_src_to_ptrs(uint8_t* dst, const uint8_t* src, uint32_t size, uint32_t shift,
                                   size_t stride, uint8_t* const* dst_shards, size_t dst_off,
                                   uint32_t out_lim, bool allow_nt, bool nt_store, uint32_t lt,
                                   uint32_t ts, SpinBarrier* bar, StageCtx stg = {}) const noexcept {
        if (out_lim == 0u || size <= 1u) return true;
        if (out_lim > size) out_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (q == 1u) {
            if (lt == 0u) {
                const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, shift));
                kt->loc_ops->tower32_st0_fwd_to_ptrs(
                    src, 2u, stride, dst_shards, dst_off, out_lim, tw0, tw32_diff_lin[0],
                    allow_nt && nt_store);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        if (out_lim == size) {
            const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
            const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
            SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;
            StagePlan sp{};
            if (plan_staged_top_windows(q, q, shift, stride, eff_ts, stg, sp)) {
                const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
                if (!exec_staged_window(dst, src, q, shift, stride, w_top.s_lo, w_top.s_hi,
                                   true, StagedIoMode::FromSrc, true,
                                   eff_lt, eff_ts, eff_bar, stg)) return false;
                for (uint32_t wi = sp.num_windows - 1u; wi > 0u; --wi) {
                    const StageWindow& w = sp.wins[wi - 1u];
                    if (!exec_staged_window(dst, dst, q, shift, stride, w.s_lo, w.s_hi,
                                       true, StagedIoMode::InPlace, true,
                                       eff_lt, eff_ts, eff_bar, stg)) return false;
                }
                const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
                const uint32_t num_subs = size >> sp.q_bot;
                const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
                const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
                const size_t sub_bytes = static_cast<size_t>(sub_sz) * stride;
                const size_t total_slab_bytes = static_cast<size_t>(size) * stride;
                const bool do_p2_ro = should_use_slab_nt(total_slab_bytes, stg) &&
                                      (sub_bytes <= stg.cap);
                const bool do_eg_nt = allow_nt &&
                                      (nt_store || (can_use_nt_stores() && should_use_egress_nt(total_slab_bytes, stg)));
                for (uint32_t s = sb; s < se; ++s) {
                    uint8_t* src_sub = dst + static_cast<size_t>(s) * sub_bytes;
                    if (do_p2_ro) {
                        kt->copy_mem(stg.buf, src_sub, sub_bytes);
                        fft_rec_st_to_ptrs(stg.buf, sp.q_bot, shift + s * sub_sz, stride,
                                           dst_shards + s * sub_sz, dst_off, sub_sz, do_eg_nt);
                    } else {
                        fft_rec_st_to_ptrs(src_sub, sp.q_bot, shift + s * sub_sz, stride,
                                           dst_shards + s * sub_sz, dst_off, sub_sz, do_eg_nt);
                    }
                }
                if (do_eg_nt && kt->sfence != nullptr) kt->sfence();
                if (eff_ts > 1u && !barrier_sync_r2b32(eff_bar)) return false;
                return true;
            }
        }
        if (out_lim == size && q >= 4u &&
            stage_tier_in_block(q - 1u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 2u, shift, q) == StageTier::GF256 &&
            stage_tier_in_block(q - 3u, shift, q) == StageTier::GF256) {
            const uint32_t eighth = size >> 3u;
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(eighth) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(eighth) * (lt + 1u)) / ts);
            const uint8_t tw7[7] = {
                static_cast<uint8_t>(twiddle_raw(q - 1u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 2u, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 2u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 4u * eighth)),
                static_cast<uint8_t>(twiddle_raw(q - 3u, shift + 6u * eighth)),
            };
            const size_t row_step = static_cast<size_t>(eighth) * stride;
            for (uint32_t i = rb; i < re; ++i) {
                kt->sub_r8_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                   src + static_cast<size_t>(i) * stride,
                                   row_step, tw7, stride);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!fft_slab_partial_to_ptrs(dst, size, shift, stride, q - 3u, dst_shards, dst_off,
                                     allow_nt, nt_store, lt, ts, bar, stg)) return false;
            return true;
        }
        if (out_lim == size) {
            const uint32_t half = size >> 1u;
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(half) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(half) * (lt + 1u)) / ts);
            const uint32_t w = twiddle_raw(q - 1u, shift);
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!fft_slab_partial_to_ptrs(dst, size, shift, stride, q - 1u, dst_shards, dst_off,
                                     allow_nt, nt_store, lt, ts, bar, stg)) return false;
            return true;
        }
        // Pruned out_lim < size: fuse top R2 OOP + zero-copy egress
        const uint32_t half = size >> 1u;
        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(half) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(half) * (lt + 1u)) / ts);
        const uint32_t w = twiddle_raw(q - 1u, shift);
        if (out_lim <= half) {
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* di = dst + static_cast<size_t>(i) * stride;
                    kt->copy_mem(di, src + static_cast<size_t>(i) * stride, stride);
                    kt->tower16_r2_fwd_lo_only(di, src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* di = dst + static_cast<size_t>(i) * stride;
                    kt->copy_mem(di, src + static_cast<size_t>(i) * stride, stride);
                    kt->tower32_r2_fwd_lo_only(di, src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!fft_slab_to_ptrs(dst, half, shift, stride, dst_shards, dst_off, out_lim,
                             allow_nt, nt_store, lt, ts, bar, stg)) return false;
        } else {
            if ((w >> 16u) == 0u) {
                const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower16_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            } else {
                const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_r2_fwd_oop(dst + static_cast<size_t>(i) * stride,
                                           dst + static_cast<size_t>(i + half) * stride,
                                           src + static_cast<size_t>(i) * stride,
                                           src + static_cast<size_t>(i + half) * stride, tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!fft_slab_to_ptrs(dst, half, shift, stride, dst_shards, dst_off, half,
                             allow_nt, nt_store, lt, ts, bar, stg)) return false;
            if (!fft_slab_to_ptrs(dst + static_cast<size_t>(half) * stride,
                             half, shift + half, stride, dst_shards + half, dst_off, out_lim - half,
                             allow_nt, nt_store, lt, ts, bar, stg)) return false;
        }
        return true;
    }

    // Cache-oblivious in-place Cantor formal derivative: D(A, B) = (D(A) ^ B, D(B)).
    void formal_deriv_cantor_co_range(uint8_t* slab, uint32_t n, size_t stride,
                                      size_t col_begin, size_t col_end) const noexcept {
        if (n <= 1u || col_begin >= col_end) {
            if (n == 1u && col_begin < col_end) {
                std::memset(slab + col_begin, 0, col_end - col_begin);
            }
            return;
        }
        const size_t col_len = col_end - col_begin;
        if (n <= 32u || static_cast<size_t>(n) * col_len <= size_t{16384u}) {
            kt->formal_deriv_cantor_range(slab, n, stride, col_begin, col_end);
            return;
        }
        const uint32_t half = n >> 1u;
        uint8_t* hi = slab + static_cast<size_t>(half) * stride;
        formal_deriv_cantor_co_range(slab, half, stride, col_begin, col_end);
        if (col_begin == 0u && col_len == stride) {
            kt->xor_mem(slab, hi, static_cast<size_t>(half) * stride);
        } else {
            for (uint32_t i = 0u; i < half; ++i) {
                kt->xor_mem(slab + static_cast<size_t>(i) * stride + col_begin,
                            hi + static_cast<size_t>(i) * stride + col_begin, col_len);
            }
        }
        formal_deriv_cantor_co_range(hi, half, stride, col_begin, col_end);
    }

    // Parallel Cache-Oblivious Cantor formal derivative on slab (exact, race-free).
    [[nodiscard]] bool formal_deriv_slab(uint8_t* slab, uint32_t n, size_t stride,
                           uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (n <= 1u) {
            if (n == 1u && lt == 0u) std::memset(slab, 0, stride);
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        if (ts <= 1u || !bar) {
            formal_deriv_cantor_co_range(slab, n, stride, 0u, stride);
            return true;
        }
        const size_t num_cols = stride / 64u;
        if (num_cols >= ts) {
            const size_t base = num_cols / ts;
            const size_t rem = num_cols % ts;
            const size_t cb = lt * base + (lt < rem ? lt : rem);
            const size_t ce = cb + base + (lt < rem ? 1u : 0u);
            formal_deriv_cantor_co_range(slab, n, stride, cb * 64u, ce * 64u);
            if (!barrier_sync_r2b32(bar)) return false;
            return true;
        }
        // Small-stride parallel: P = 2^p_bits (<= 128) block-level Hamming-weight ranks 0..p_bits inclusive!
        // Within rank `pop`: each block h computes D_local(B_h) FIRST, then XORs unmodified successors
        // B_{h | 2^j} (rank pop + 1), partitioned across (block, 64B column) tasks -> 100% race-free!
        const uint32_t log_n = log2_pow2_u32(n);
        const uint32_t max_pbits = (ts >= 16u && log_n >= 7u) ? 7u : 6u;
        const uint32_t p_bits = std::min<uint32_t>(log_n, max_pbits);
        const uint32_t num_blks = uint32_t{1} << p_bits;
        const uint32_t blk_sz = n >> p_bits;
        const size_t blk_bytes = static_cast<size_t>(blk_sz) * stride;

        uint32_t rank_blks[128]{};
        for (uint32_t pop = 0u; pop <= p_bits; ++pop) {
            uint32_t cnt = 0u;
            for (uint32_t h = 0u; h < num_blks; ++h) {
                if (static_cast<uint32_t>(std::popcount(h)) == pop) {
                    rank_blks[cnt++] = h;
                }
            }
            const size_t total_tasks = static_cast<size_t>(cnt) * num_cols;
            for (size_t tidx = lt; tidx < total_tasks; tidx += ts) {
                const uint32_t h = rank_blks[tidx / num_cols];
                const size_t col = tidx % num_cols;
                const size_t cb = col * 64u;
                const size_t ce = cb + 64u;
                uint8_t* bh = slab + static_cast<size_t>(h) * blk_bytes;
                formal_deriv_cantor_co_range(bh, blk_sz, stride, cb, ce);
                for (uint32_t j = 0u; j < p_bits; ++j) {
                    const uint32_t bit = uint32_t{1} << j;
                    if ((h & bit) == 0u) {
                        const uint8_t* bs = slab + static_cast<size_t>(h | bit) * blk_bytes;
                        for (uint32_t r = 0u; r < blk_sz; ++r) {
                            kt->xor_mem(bh + static_cast<size_t>(r) * stride + cb,
                                        bs + static_cast<size_t>(r) * stride + cb, 64u);
                        }
                    }
                }
            }
            if (!barrier_sync_r2b32(bar)) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Single-Source-of-Truth Checked Workspace Layout
    // ------------------------------------------------------------------------

    struct WsLayout {
        uint32_t tile_bytes = 128u;
        uint32_t num_slabs = 1u;
        uint32_t stage_tile_bytes = 0u;
        uint16_t stage_slots = 0u;
        bool use_chunk_parallel = false;
        bool use_hybrid_ccd = false;
        size_t num_chunks = 1u;
        size_t slab_bytes = 0u;  // T * tile_bytes

        uint8_t* slabs_base = nullptr;      // num_slabs * 2 * slab_bytes
        uint32_t* loc_roots = nullptr;      // HighRate: T; LowRate: n_par
        uint32_t* loc_lam_poly = nullptr;   // HighRate: T + 1; LowRate: n_par + 1
        uint32_t* loc_scratch = nullptr;    // HighRate: max(4*T, 5*T+64); LowRate: max(5*S_tree+64, n_par+3*T)
        uint32_t* loc_aux = nullptr;        // HighRate: 2*T (lam_blk0 + dlam_poly); LowRate: 0
        uint32_t* dirty_blk_list = nullptr; // HighRate: num_blocks
        uint8_t* blk_erased_flag = nullptr; // HighRate: num_blocks
        uint32_t* nw6_nodes_ws = nullptr;   // HighRate (M >= 2): 1024 u32s (512 Nw6Nodes, 0 stack!)
        uint32_t* nw6_poly_ws = nullptr;    // HighRate (M >= 32): 2048..18432 u32s (NW-6 overflow poly pool, 0 stack!)
        uint64_t* nw6_meta_ws = nullptr;    // HighRate (M >= 2): 64 u64s ([0..45) Nw6Tree + [45..64) WsLayout)
        uint8_t** par_ptrs_scratch = nullptr; // M > 8: min(M, 256) parity pointer staging for encode_prevalidated
        uint8_t* stage_base = nullptr;      // optional per-worker L2 staging tiles (stage_slots * stage_tile_bytes)
        size_t total_ws_bytes = 0u;
    };

    inline size_t stage_tile_cap_for_plan() const noexcept {
        return (T >= (uint32_t{1} << 21u)) ? kStageTileCapLargeBytes : kStageTileCapBytes;
    }

    inline uint64_t stage_min_ws_slab_bytes() const noexcept {
        const uint64_t eff_ccds = static_cast<uint64_t>(
            std::max<uint32_t>(1u, std::min<uint32_t>(hw_num_ccds, max_threads)));
        const uint64_t stage_l3 = std::clamp<uint64_t>(
            hw_l3_bytes_per_ccd,
            uint64_t{4u} * 1024u * 1024u,
            uint64_t{256u} * 1024u * 1024u);
        return std::max<uint64_t>(uint64_t{32u} * 1024u * 1024u,
                                  (eff_ccds * stage_l3) >> 1u);
    }

    size_t compute_tile_bytes(size_t shard_bytes) const noexcept {
        if (shard_bytes <= 128u) return 128u;
        const size_t sb128 = (shard_bytes / 128u) * 128u;
        size_t max_tile = std::max<size_t>(size_t{128u}, static_cast<size_t>(cfg_chunk_bytes) & ~size_t(127u));
        max_tile = std::min<size_t>(max_tile, sb128);
        size_t per_128 = 0u;
        if (!checked_mul_sz(static_cast<size_t>(2u) * T, size_t{128u}, per_128) ||
            per_128 >= kTargetSlabBytes) {
            return 128u;
        }
        const size_t mult = std::max<size_t>(size_t{1u}, kTargetSlabBytes / per_128);
        size_t target = 0u;
        if (!checked_mul_sz(mult, size_t{128u}, target)) return max_tile;
        return std::min<size_t>(max_tile, target);
    }

    size_t compute_num_chunks(size_t shard_bytes, size_t tile) const noexcept {
        if (shard_bytes == 0u) return 0u;
        const size_t full128 = shard_bytes & ~size_t(127u);
        const size_t n_full = (full128 == 0u) ? 0u : ceil_div_sz(full128, tile);
        const size_t has_tail = ((shard_bytes & size_t(127u)) != 0u) ? 1u : 0u;
        return n_full + has_tail;
    }

    inline ChunkDesc chunk_desc(size_t shard_bytes, size_t tile, size_t idx) const noexcept {
        const size_t full128 = shard_bytes & ~size_t(127u);
        const size_t n_full = (full128 == 0u) ? 0u : ceil_div_sz(full128, tile);
        if (idx < n_full) {
            const size_t off = idx * tile;
            const size_t rem = full128 - off;
            return ChunkDesc{off, std::min<size_t>(tile, rem)};
        }
        return ChunkDesc{full128, shard_bytes - full128};
    }

    size_t layout_ws(size_t shard_bytes,
                     uint8_t* base,
                     size_t cap,
                     WsLayout& out) const noexcept {
        out = WsLayout{};
        if (shard_bytes == 0u || (shard_bytes & size_t(3u)) != 0u) {
            return kWorkspaceOverflow;
        }
        size_t tile = compute_tile_bytes(shard_bytes);
        size_t num_chunks = compute_num_chunks(shard_bytes, tile);
        size_t slab_bytes = 0u;
        size_t group_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(T), tile, slab_bytes) ||
            !checked_mul_sz(size_t{2u}, slab_bytes, group_bytes)) {
            return kWorkspaceOverflow;
        }

        size_t num_slabs = 1u;
        bool use_chunk_par = false;
        bool use_hybrid_ccd = false;
        if (max_threads > 1u) {
            const size_t max_chunks_128 = compute_num_chunks(shard_bytes, 128u);
            size_t min_sb = 0u;
            size_t min_gb = 0u;
            const bool min_ok = checked_mul_sz(static_cast<size_t>(T), size_t{128u}, min_sb) &&
                                checked_mul_sz(size_t{2u}, min_sb, min_gb);
            if (min_ok && max_chunks_128 >= 2u) {
                // Priority 1: Zero-barrier ShardChunkParallel if all threads get private slabs in <= 64 MiB.
                const size_t need_sc = std::min<size_t>(static_cast<size_t>(max_threads), max_chunks_128);
                size_t sc_min_tot = 0u;
                if (max_chunks_128 >= static_cast<size_t>(max_threads) &&
                    checked_mul_sz(need_sc, min_gb, sc_min_tot) &&
                    sc_min_tot <= kMaxTotalSlabBudget) {
                    const size_t full128 = shard_bytes & ~size_t(127u);
                    const size_t has_tail64 = ((shard_bytes & size_t(127u)) != 0u) ? 1u : 0u;
                    const size_t need_full = need_sc - has_tail64;
                    const size_t max_chunk_tile =
                        (need_full <= 1u)
                            ? tile
                            : (((full128 - 1u) / (need_full - 1u)) & ~size_t(127u));
                    const size_t budget_tile =
                        (kMaxTotalSlabBudget / (need_sc * static_cast<size_t>(2u) * T)) & ~size_t(127u);
                    const size_t best_tile = std::max<size_t>(
                        size_t{128u}, std::min<size_t>({tile, max_chunk_tile, budget_tile}));
                    tile = best_tile;
                    num_chunks = compute_num_chunks(shard_bytes, tile);
                    if (!checked_mul_sz(static_cast<size_t>(T), tile, slab_bytes) ||
                        !checked_mul_sz(size_t{2u}, slab_bytes, group_bytes)) {
                        return kWorkspaceOverflow;
                    }
                    num_slabs = std::min<size_t>(static_cast<size_t>(max_threads), num_chunks);
                    use_chunk_par = (num_slabs > 1u);
                }
                // Priority 2: Hybrid2DCCD (independent L3-resident slab per CCD, intra-CCD barriers only!).
                if (!use_chunk_par) {
                    const size_t eff_ccds = std::min<size_t>(static_cast<size_t>(hw_num_ccds),
                                                             static_cast<size_t>(max_threads));
                    const size_t need_ccd = std::min<size_t>(eff_ccds, max_chunks_128);
                    size_t ccd_min_tot = 0u;
                    if (need_ccd >= 2u &&
                        checked_mul_sz(need_ccd, min_gb, ccd_min_tot) &&
                        ccd_min_tot <= kHybridSlabBudget) {
                        const size_t full128 = shard_bytes & ~size_t(127u);
                        const size_t has_tail64 = ((shard_bytes & size_t(127u)) != 0u) ? 1u : 0u;
                        const size_t need_full = need_ccd - has_tail64;
                        const size_t max_chunk_tile =
                            (need_full <= 1u)
                                ? tile
                                : (((full128 - 1u) / (need_full - 1u)) & ~size_t(127u));
                        const size_t budget_tile =
                            (kHybridSlabBudget / (need_ccd * static_cast<size_t>(2u) * T)) & ~size_t(127u);
                        const size_t best_tile = std::max<size_t>(
                            size_t{128u}, std::min<size_t>({tile, max_chunk_tile, budget_tile}));
                        tile = best_tile;
                        num_chunks = compute_num_chunks(shard_bytes, tile);
                        if (!checked_mul_sz(static_cast<size_t>(T), tile, slab_bytes) ||
                            !checked_mul_sz(size_t{2u}, slab_bytes, group_bytes)) {
                            return kWorkspaceOverflow;
                        }
                        num_slabs = std::min<size_t>(eff_ccds, num_chunks);
                        use_hybrid_ccd = (num_slabs > 1u);
                    }
                }
            }
        }

        out.tile_bytes = static_cast<uint32_t>(tile);
        out.num_chunks = num_chunks;
        out.num_slabs = static_cast<uint32_t>(num_slabs);
        out.slab_bytes = slab_bytes;
        out.use_chunk_parallel = use_chunk_par;
        out.use_hybrid_ccd = use_hybrid_ccd;

        CheckedWorkspaceLayout lay(base, cap);
        size_t all_slabs_bytes = 0u;
        if (!checked_mul_sz(num_slabs, group_bytes, all_slabs_bytes)) {
            return kWorkspaceOverflow;
        }
        out.slabs_base = lay.alloc_bytes(all_slabs_bytes);

        if (profile == PhiLCH32Profile::HighRate) {
            const size_t t_sz = static_cast<size_t>(T);
            const size_t min_ctx_words = (M >= 2u) ? size_t{256u} : size_t{0u};
            out.loc_roots = lay.alloc_array<uint32_t>(std::max(t_sz, min_ctx_words));
            out.loc_lam_poly = lay.alloc_array<uint32_t>(t_sz + 1u);
            // 5*T + 128 words for P<=64 parallel subproduct tree (also hosts DualLagCtx / BarySubCtx / PrivReduceCtx)
            out.loc_scratch = lay.alloc_array<uint32_t>(std::max(t_sz * 5u + 128u, min_ctx_words));
            // lam_blk0[T] + dlam_poly[T]
            out.loc_aux = lay.alloc_array<uint32_t>(std::max(t_sz * 2u, (M == 1u) ? size_t{256u} : size_t{0u}));
            size_t dirty_words = static_cast<size_t>(num_blocks);
            if (!has_spillover && max_threads > 1u && T <= 64u &&
                bulk_k >= 2u * T && (bulk_k % T) == 0u) {
                const size_t c3b_need_words =
                    size_t{4096u} +
                    static_cast<size_t>(max_threads - 1u) * static_cast<size_t>(T) * size_t{64u};
                dirty_words = std::max<size_t>(dirty_words, c3b_need_words);
            }
            out.dirty_blk_list = lay.alloc_array<uint32_t>(dirty_words);
            out.blk_erased_flag = lay.alloc_array<uint8_t>(static_cast<size_t>(num_blocks));
            if (M >= 32u) {
                out.nw6_nodes_ws = lay.alloc_array<uint32_t>(1024u);
                out.nw6_poly_ws = lay.alloc_array<uint32_t>((T >= 4096u) ? 18432u : 2048u);
            }
            if (M >= 2u) {
                out.nw6_meta_ws = lay.alloc_array<uint64_t>(64u);
            }
        } else {
            const size_t n_sz = static_cast<size_t>(n_par);
            const size_t t_sz = static_cast<size_t>(T);
            const uint32_t max_e = n_par - K;
            const size_t s_tree = static_cast<size_t>(next_pow2_u32(std::max<uint32_t>(1u, max_e)));
            const size_t scr_words = std::max<size_t>({s_tree * 5u + 128u, n_sz * 5u, n_sz + t_sz * 3u, size_t{256u}});
            out.loc_roots = lay.alloc_array<uint32_t>(std::max(n_sz, size_t{256u}));
            out.loc_lam_poly = lay.alloc_array<uint32_t>(n_sz + 1u);
            out.loc_scratch = lay.alloc_array<uint32_t>(scr_words);
            out.nw6_meta_ws = lay.alloc_array<uint64_t>(64u);
        }
        if (M > 8u) {
            out.par_ptrs_scratch =
                lay.alloc_array<uint8_t*>(std::min<size_t>(static_cast<size_t>(M), size_t{256u}));
        }
        const size_t base_total = lay.total_bytes();
        if (base_total == kWorkspaceOverflow) {
            return kWorkspaceOverflow;
        }
        // Carve per-worker L2 staging tiles ONLY for eligible ButterflyParallel multi-thread plans
        // on LLC-pressure slabs when caller capacity permits (graceful non-staged fallback!).
        if (base != nullptr &&
            team_width_can_stage(max_threads) &&
            t_dim >= 6u &&
            !use_chunk_par && !use_hybrid_ccd &&
            static_cast<uint64_t>(slab_bytes) >= stage_min_ws_slab_bytes()) {
            const size_t st_tile = stage_tile_cap_for_plan();
            const size_t st_slots = static_cast<size_t>(max_threads);
            size_t st_total = 0u;
            size_t with_stage = 0u;
            if (checked_mul_sz(st_slots, st_tile, st_total) &&
                checked_add_sz(base_total, st_total, with_stage) &&
                with_stage <= cap) {
                out.stage_base = lay.alloc_bytes(st_total);
                if (out.stage_base != nullptr) {
                    out.stage_tile_bytes = static_cast<uint32_t>(st_tile);
                    out.stage_slots = static_cast<uint16_t>(st_slots);
                }
            }
        }
        out.total_ws_bytes = base_total;
        return base_total;
    }

    // Strictly monotone high-water workspace reservation (independent of execution tile
    // rounding/mode transitions): guarantees workspace_bytes(S1) <= workspace_bytes(S2) for
    // all 0 < S1 <= S2 and workspace_bytes(S) >= layout_ws(s) for every 0 < s <= S!
    size_t required_workspace_bytes_monotone(size_t shard_bytes,
                                             bool include_staging = true) const noexcept {
        if (M == 0u || shard_bytes == 0u) {
            return 0u;
        }
        if ((shard_bytes & size_t(3u)) != 0u) {
            return kWorkspaceOverflow;
        }
        const size_t tile_hi = compute_tile_bytes(shard_bytes);
        size_t slab_hi = 0u, group_hi = 0u;
        if (!checked_mul_sz(static_cast<size_t>(T), tile_hi, slab_hi) ||
            !checked_mul_sz(size_t{2u}, slab_hi, group_hi)) {
            return kWorkspaceOverflow;
        }
        size_t max_all_slabs = group_hi;
        if (max_threads > 1u) {
            const size_t max_chunks_128 = compute_num_chunks(shard_bytes, 128u);
            size_t min_sb = 0u, min_gb = 0u;
            const bool min_ok = checked_mul_sz(static_cast<size_t>(T), size_t{128u}, min_sb) &&
                                checked_mul_sz(size_t{2u}, min_sb, min_gb);
            if (min_ok && max_chunks_128 >= 2u) {
                const size_t mt = static_cast<size_t>(max_threads);
                size_t sc_min_tot = 0u;
                const bool sc_possible = checked_mul_sz(mt, min_gb, sc_min_tot) &&
                                         sc_min_tot <= kMaxTotalSlabBudget;
                if (sc_possible && max_chunks_128 >= mt) {
                    const size_t sc_budget_tile =
                        (kMaxTotalSlabBudget / (mt * static_cast<size_t>(2u) * T)) & ~size_t(127u);
                    const size_t sc_tile_hi = std::min<size_t>(tile_hi, sc_budget_tile);
                    size_t sc_sb = 0u, sc_gb = 0u, sc_tot = 0u;
                    if (checked_mul_sz(static_cast<size_t>(T), sc_tile_hi, sc_sb) &&
                        checked_mul_sz(size_t{2u}, sc_sb, sc_gb) &&
                        checked_mul_sz(mt, sc_gb, sc_tot) &&
                        sc_tot > max_all_slabs) {
                        max_all_slabs = sc_tot;
                    }
                }
                const size_t ccd_s_cap =
                    sc_possible ? std::min<size_t>(shard_bytes, (mt - 1u) * size_t{128u})
                                : shard_bytes;
                const size_t ccd_chunks_cap = compute_num_chunks(ccd_s_cap, 128u);
                const size_t eff_ccds = std::min<size_t>(static_cast<size_t>(hw_num_ccds), mt);
                const size_t ccd_lim = std::min<size_t>(eff_ccds, ccd_chunks_cap);
                const size_t ccd_tile_hi = compute_tile_bytes(ccd_s_cap);
                for (size_t ccd_count = 2u; ccd_count <= ccd_lim; ++ccd_count) {
                    size_t c_min_tot = 0u;
                    if (!checked_mul_sz(ccd_count, min_gb, c_min_tot) || c_min_tot > kHybridSlabBudget) {
                        break;
                    }
                    const size_t c_budget_tile =
                        (kHybridSlabBudget / (ccd_count * static_cast<size_t>(2u) * T)) & ~size_t(127u);
                    const size_t c_tile_hi = std::min<size_t>(ccd_tile_hi, c_budget_tile);
                    size_t c_sb = 0u, c_gb = 0u, c_tot = 0u;
                    if (checked_mul_sz(static_cast<size_t>(T), c_tile_hi, c_sb) &&
                        checked_mul_sz(size_t{2u}, c_sb, c_gb) &&
                        checked_mul_sz(ccd_count, c_gb, c_tot) &&
                        c_tot > max_all_slabs) {
                        max_all_slabs = c_tot;
                    }
                }
            }
        }
        CheckedWorkspaceLayout lay(nullptr, 0u);
        (void)lay.alloc_bytes(max_all_slabs);
        if (profile == PhiLCH32Profile::HighRate) {
            const size_t t_sz = static_cast<size_t>(T);
            const size_t min_ctx_words = (M >= 2u) ? size_t{256u} : size_t{0u};
            (void)lay.alloc_array<uint32_t>(std::max(t_sz, min_ctx_words));
            (void)lay.alloc_array<uint32_t>(t_sz + 1u);
            (void)lay.alloc_array<uint32_t>(std::max(t_sz * 5u + 128u, min_ctx_words));
            (void)lay.alloc_array<uint32_t>(std::max(t_sz * 2u, (M == 1u) ? size_t{256u} : size_t{0u}));
            size_t dirty_words = static_cast<size_t>(num_blocks);
            if (!has_spillover && max_threads > 1u && T <= 64u &&
                bulk_k >= 2u * T && (bulk_k % T) == 0u) {
                const size_t c3b_need_words =
                    size_t{4096u} +
                    static_cast<size_t>(max_threads - 1u) * static_cast<size_t>(T) * size_t{64u};
                dirty_words = std::max<size_t>(dirty_words, c3b_need_words);
            }
            (void)lay.alloc_array<uint32_t>(dirty_words);
            (void)lay.alloc_array<uint8_t>(static_cast<size_t>(num_blocks));
            if (M >= 32u) {
                (void)lay.alloc_array<uint32_t>(1024u);
                (void)lay.alloc_array<uint32_t>((T >= 4096u) ? 18432u : 2048u);
            }
            if (M >= 2u) {
                (void)lay.alloc_array<uint64_t>(64u);
            }
        } else {
            const size_t n_sz = static_cast<size_t>(n_par);
            const size_t t_sz = static_cast<size_t>(T);
            const uint32_t max_e = n_par - K;
            const size_t s_tree = static_cast<size_t>(next_pow2_u32(std::max<uint32_t>(1u, max_e)));
            const size_t scr_words = std::max<size_t>({s_tree * 5u + 128u, n_sz * 5u, n_sz + t_sz * 3u, size_t{256u}});
            (void)lay.alloc_array<uint32_t>(std::max(n_sz, size_t{256u}));
            (void)lay.alloc_array<uint32_t>(n_sz + 1u);
            (void)lay.alloc_array<uint32_t>(scr_words);
            (void)lay.alloc_array<uint64_t>(64u);
        }
        if (M > 8u) {
            (void)lay.alloc_array<uint8_t*>(std::min<size_t>(static_cast<size_t>(M), size_t{256u}));
        }
        if (include_staging &&
            team_width_can_stage(max_threads) &&
            t_dim >= 6u &&
            static_cast<uint64_t>(slab_hi) >= stage_min_ws_slab_bytes()) {
            const size_t st_tile = stage_tile_cap_for_plan();
            const size_t st_slots = static_cast<size_t>(max_threads);
            size_t st_total = 0u;
            if (!checked_mul_sz(st_slots, st_tile, st_total)) {
                return kWorkspaceOverflow;
            }
            (void)lay.alloc_bytes(st_total);
        }
        return lay.total_bytes();
    }

    // ------------------------------------------------------------------------
    // Plan-Time Initialization (Recurrence + Split Points + Spillover Static)
    // ------------------------------------------------------------------------

    bool init(const ScheduleConfig& sc,
              const r2b32::R2B32KernelTable* kernels_in,
              bool allow_parent_bump,
              uint32_t max_capacity) {
        if (!kernels_in) {
            return false;
        }
        if (sc.K == 0u || sc.M == 0u || sc.N == 0u ||
            static_cast<uint64_t>(sc.K) + static_cast<uint64_t>(sc.M) !=
                static_cast<uint64_t>(sc.N)) {
            return false;
        }
        const uint32_t cap = std::min<uint32_t>(kMaxPhiLCH32Cap, std::max<uint32_t>(2u, max_capacity));
        if (sc.N > cap) {
            return false;
        }
        // Preserve 100% bit-exact f008eb7 wire format for ALL N <= 4,194,304 (2^22):
        // never bump n_par from 2^22 to 2^23 on boundary spillover configs when N <= 4M.
        eff_cap = (sc.N <= 4194304u) ? std::min<uint32_t>(4194304u, cap) : cap;
        kt = kernels_in;
        sec_isa_tier = sec_isa_tier_from_r2b32_name(kt->isa_name);
        N = sc.N;
        K = sc.K;
        M = sc.M;
        alpha = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
        beta = (alpha == kDefaultTowerAlpha) ? kDefaultTower32Beta : tower_pack(0u, alpha);
        gamma = sc.basis.affine_shift;
        max_threads = std::max<uint32_t>(1u, sc.num_threads);
        // Capture cached hardware topology once at plan creation (ZERO lazy allocs in hot paths,
        // ZERO .init_array; 1T non-NT plans skip sysfs while 1T NT-capable plans keep detected L3).
        if (max_threads > 1u || can_use_nt_stores()) {
            const OnlineHwInfoR2b32 hw = cached_online_hw_info_r2b32();
            hw_num_ccds = (max_threads > 1u) ? hw.num_ccds : 1u;
            hw_l3_bytes_per_ccd = hw.l3_bytes_per_ccd;
        } else {
            hw_num_ccds = 1u;
            hw_l3_bytes_per_ccd = uint64_t{32u} * 1024u * 1024u;
        }
        cfg_chunk_bytes = (sc.chunk_bytes >= 128u) ? (sc.chunk_bytes & ~uint32_t(127u)) : 128u;
        nt_policy = sc.nt_policy;
        use_nt_stores = (sc.nt_policy == 2u);

        // Canonical 24-vector 2-level Frobenius-aligned Cantor basis
        for (uint32_t j = 0u; j < 8u; ++j) {
            basis_v[j] = kCantor8[j];
            basis_v[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8u;
            basis_v[16u + j] = static_cast<uint32_t>(kCantor8[j]) << 16u;
        }

        // Select ZERO-MidRateFull profile (HighRate vs Dual LowRate + Spillover Block-0 Interpolation)
        const uint32_t n_par_min = next_pow2_u32(std::max<uint32_t>(2u, N));
        if (M <= K) {
            profile = PhiLCH32Profile::HighRate;
            T = next_pow2_u32(M);
            const uint64_t need = static_cast<uint64_t>(T) + static_cast<uint64_t>(K);
            if (need <= n_par_min) {
                n_par = n_par_min;
                has_spillover = false;
                bulk_k = K;
            } else if (allow_parent_bump && next_pow2_u64(need) <= eff_cap) {
                n_par = static_cast<uint32_t>(next_pow2_u64(need));
                has_spillover = false;
                bulk_k = K;
            } else {
                n_par = n_par_min;
                has_spillover = true;
                bulk_k = n_par - T;
                spillover_count = K - bulk_k;
                spillover_d = T - M;
            }
        } else {
            profile = PhiLCH32Profile::LowRate;
            T = next_pow2_u32(K);
            const uint64_t need = static_cast<uint64_t>(T) + static_cast<uint64_t>(M);
            if (need <= n_par_min) {
                n_par = n_par_min;
                has_spillover = false;
                bulk_r = M;
            } else if (allow_parent_bump && next_pow2_u64(need) <= eff_cap) {
                n_par = static_cast<uint32_t>(next_pow2_u64(need));
                has_spillover = false;
                bulk_r = M;
            } else {
                n_par = n_par_min;
                has_spillover = true;
                bulk_r = n_par - T;
                spillover_count = M - bulk_r;
                spillover_d = T - K;
            }
        }
        n_dim = log2_pow2_u32(n_par);
        t_dim = log2_pow2_u32(T);
        num_blocks = n_par / T;

        // Build exact LCH subspace polynomial recurrence tables (s_basis, sbar_basis, b, c, tw_diff)
        c[0] = 1u;
        s_gamma[0] = gamma;
        for (uint32_t k = 0u; k < n_dim; ++k) {
            s_basis[0][k] = basis_v[k];
        }
        all_unit_deriv = true;
        for (uint32_t j = 0u; j < n_dim; ++j) {
            b[j] = s_basis[j][j];
            b_inv[j] = gf_inv(b[j]);
            sbar_gamma[j] = gf_mul(s_gamma[j], b_inv[j]);
            for (uint32_t k = 0u; k < n_dim; ++k) {
                sbar_basis[j][k] = gf_mul(s_basis[j][k], b_inv[j]);
            }
            if (j + 1u <= n_dim) {
                for (uint32_t k = 0u; k < n_dim; ++k) {
                    const uint32_t sv = s_basis[j][k];
                    s_basis[j + 1u][k] = gf_mul(sv, sv ^ b[j]);
                }
                s_gamma[j + 1u] = gf_mul(s_gamma[j], s_gamma[j] ^ b[j]);
                c[j + 1u] = gf_mul(b[j], c[j]);
            }
            if (c[j] != b[j]) all_unit_deriv = false;
        }
        for (uint32_t j = 0u; j + 1u < n_dim; ++j) {
            const uint32_t om = sbar_basis[j][j + 1u];
            if (om == kF4_W || om == kF4_W2) {
                f4_omega[j] = static_cast<uint8_t>(om);
            }
        }
        for (uint32_t st = 0u; st < n_dim; ++st) {
            uint32_t pref = 0u;
            for (uint32_t k = 0u; st + 1u + k < n_dim; ++k) {
                pref ^= sbar_basis[st][st + 1u + k];
                tw_diff[st][k] = pref;
            }
        }
        // Check exact GF(2^16) subfield membership for pidx < 65536 (ALGO-08 guardrail):
        // handles both standard Cantor bases AND arbitrary custom bases safely!
        {
            bool ok_pts = ((gamma >> 16u) == 0u);
            const uint32_t lim16 = std::min<uint32_t>(n_dim, 16u);
            for (uint32_t j = 0u; j < lim16 && ok_pts; ++j) {
                if ((basis_v[j] >> 16u) != 0u) ok_pts = false;
            }
            pts_gf16_ok = ok_pts;
            bool ok_sub = ok_pts && (T <= 32768u) && (t_dim < kDimBuf) &&
                          ((s_gamma[t_dim] >> 16u) == 0u);
            for (uint32_t j = t_dim; j < lim16 && ok_sub; ++j) {
                if ((s_basis[t_dim][j] >> 16u) != 0u) ok_sub = false;
            }
            subfield_gf16_ok = ok_sub;
        }
        // Check exact pure-GF(2^8) local-shift memberships for deferred-shear coset groups:
        // handles standard Cantor bases AND arbitrary custom F_2 bases with 0 assumptions!
        {
            auto check_pure_gf8 = [&](uint32_t st_begin, uint32_t bits) noexcept -> bool {
                if (gamma != 0u || !all_unit_deriv) return false;
                const uint32_t lim = std::min<uint32_t>(n_dim, bits);
                for (uint32_t st = st_begin; st < lim; ++st) {
                    if ((sbar_gamma[st] >> 8u) != 0u) return false;
                    for (uint32_t j = st + 1u; j < lim; ++j) {
                        if ((sbar_basis[st][j] >> 8u) != 0u) return false;
                    }
                }
                return true;
            };
            pure_gf8_st0_lo256 = check_pure_gf8(0u, 8u);
            pure_gf8_st1_lo512 = check_pure_gf8(1u, 9u);
            pure_gf8_st2_lo1024 = check_pure_gf8(2u, 10u);

            // Check exact GF(2^16) subfield membership for two-level 256 -> 65,536 S=64 deferred shear
            // and precompute compact ~1.3 KiB pure-POD lookup tables for native packed-64B kernels.
            bool ok_gf16_s64 = pure_gf8_st0_lo256 && (t_dim >= 2u && t_dim <= 6u);
            const uint32_t lim_j16 = std::min<uint32_t>(n_dim, 16u);
            for (uint32_t st = 0u; st < t_dim && ok_gf16_s64; ++st) {
                if (sbar_gamma[st] != 0u) ok_gf16_s64 = false;
                for (uint32_t j = st + 1u; j < lim_j16 && ok_gf16_s64; ++j) {
                    if ((sbar_basis[st][j] >> 16u) != 0u) ok_gf16_s64 = false;
                }
            }
            pure_gf16_st0_lo65536 = ok_gf16_s64;
            if (pure_gf16_st0_lo65536) {
                s64_tbl.t_dim = t_dim;
                s64_tbl.T = T;
                s64_tbl.alpha = alpha;
                s64_tbl.beta = beta;
                for (uint32_t st = 0u; st < t_dim; ++st) {
                    const uint32_t n_lo = uint32_t{256u} >> (st + 1u);
                    for (uint32_t g = 0u; g < n_lo; ++g) {
                        s64_tbl.lo_tw8[st][g] = static_cast<uint8_t>(twiddle_raw(st, g << (st + 1u)));
                    }
                    for (uint32_t bit = 0u; bit < 8u; ++bit) {
                        const uint32_t idx = 8u + bit;
                        s64_tbl.sbar_hi16[st][bit] =
                            (idx < n_dim) ? static_cast<uint16_t>(sbar_basis[st][idx]) : uint16_t{0u};
                    }
                    for (uint32_t bit = 0u; bit < 16u; ++bit) {
                        const uint32_t idx = 16u + bit;
                        s64_tbl.sbar_hi32[st][bit] =
                            (idx < n_dim && idx < kMaxPhiLCH32Dim) ? sbar_basis[st][idx] : uint32_t{0u};
                    }
                }
            }
        }

        // Precompute compact SIMD locator & bottom-leaf tables (< 13 KiB)
        tw_beta = make_tower_twiddle(beta, alpha);
        tw_b0 = r2b32::make_lin_tw32(b[0], alpha, beta);
        beta_is_alpha_u = (beta == tower_pack(0u, alpha));
        const uint8_t alpha_sq = gf256_mul(alpha, alpha);
        for (uint32_t x = 0u; x < 256u; ++x) {
            alpha_mul_tbl[x] = gf256_mul(alpha, static_cast<uint8_t>(x));
            alpha_sq_mul_tbl[x] = gf256_mul(alpha_sq, static_cast<uint8_t>(x));
            alpha_x_sq_tbl[x] = gf256_mul(alpha, gf256_square(static_cast<uint8_t>(x)));
            gf8_sqrt_tbl[gf256_square(static_cast<uint8_t>(x))] = static_cast<uint8_t>(x);
        }
        std::memset(tw32_diff_lin, 0, sizeof(tw32_diff_lin));
        for (uint32_t st = 0u; st < n_dim && st < kMaxPhiLCH32Dim; ++st) {
            for (uint32_t k = 0u; st + 1u + k < n_dim && k < kMaxPhiLCH32Dim; ++k) {
                tw32_diff_lin[st][k] = make_lin_tw32_fast(tw_diff[st][k]);
            }
        }
        std::memset(leaf_blk_diff, 0, sizeof(leaf_blk_diff));
        std::memset(leaf_rel_tw, 0, sizeof(leaf_rel_tw));
        std::memset(batch32_tw_s, 0, sizeof(batch32_tw_s));
        for (uint32_t st = 0u; st < 5u && st < n_dim; ++st) {
            uint32_t pref = 0u;
            for (uint32_t k = 0u; 5u + k < n_dim && k < kMaxPhiLCH32Dim; ++k) {
                pref ^= sbar_basis[st][5u + k];
                leaf_blk_diff[st][k] = r2b32::make_lin_tw32(pref, alpha, beta);
            }
            for (uint32_t p = 0u; p < 16u; ++p) {
                const uint32_t g = p >> st;
                uint32_t w_rel = 0u;
                for (uint32_t bit = 0u; bit < 4u; ++bit) {
                    if (((g >> bit) & 1u) != 0u && st + 1u + bit < n_dim) {
                        w_rel ^= sbar_basis[st][st + 1u + bit];
                    }
                }
                const r2b32::LinTw32 ltw = r2b32::make_lin_tw32(w_rel, alpha, beta);
                for (uint32_t bi = 0u; bi < 9u; ++bi) {
                    leaf_rel_tw[st][bi][p] = ltw.k[bi];
                }
            }
            const uint32_t ng = uint32_t{16} >> st;
            for (uint32_t g = 0u; g < ng; ++g) {
                batch32_tw_s[st][g] = r2b32::make_lin_tw32(twiddle_raw(st, g << (st + 1u)), alpha, beta);
            }
        }

        // Build 3x8-bit split evaluation point tables (3 KiB, L1d-resident) for up to 2^24 points!
        pt0[0] = gamma;
        const uint32_t lo_bits = std::min<uint32_t>(8u, n_dim);
        for (uint32_t bit = 0u; bit < lo_bits; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint32_t bv = basis_v[bit];
            for (uint32_t i = 0u; i < w; ++i) {
                pt0[i + w] = pt0[i] ^ bv;
            }
        }
        pt1[0] = 0u;
        if (n_dim > 8u) {
            const uint32_t mid_bits = std::min<uint32_t>(8u, n_dim - 8u);
            for (uint32_t bit = 0u; bit < mid_bits; ++bit) {
                const uint32_t w = uint32_t{1} << bit;
                const uint32_t bv = basis_v[8u + bit];
                for (uint32_t i = 0u; i < w; ++i) {
                    pt1[i + w] = pt1[i] ^ bv;
                }
            }
        }
        pt2[0] = 0u;
        if (n_dim > 16u) {
            const uint32_t hi_bits = std::min<uint32_t>(8u, n_dim - 16u);
            for (uint32_t bit = 0u; bit < hi_bits; ++bit) {
                const uint32_t w = uint32_t{1} << bit;
                const uint32_t bv = basis_v[16u + bit];
                for (uint32_t i = 0u; i < w; ++i) {
                    pt2[i + w] = pt2[i] ^ bv;
                }
            }
        }

        // Static Spillover Block-0 Interpolation setup (ONLY at capacity boundary; <= 32 MiB!)
        if (has_spillover) {
            const bool spill_ok = (profile == PhiLCH32Profile::HighRate)
                                      ? init_high_spillover_static()
                                      : init_low_spillover_static();
            if (!spill_ok) return false;
        }
        return true;
    }

    [[nodiscard]] bool init_high_spillover_static() noexcept {
        const uint32_t d = spillover_d;
        if (d <= kSpilloverCauchyMaxD &&
            static_cast<uint64_t>(M) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
            spillover_mode = PhiLCH32SpilloverMode::Cauchy;
            NothrowVec<uint32_t> s_pts, ws_der, inv_ws_der;
            if (!s_pts.try_resize(d) || !ws_der.try_resize(d) || !inv_ws_der.try_resize(d)) {
                init_oom = true;
                return false;
            }
            for (uint32_t j = 0u; j < d; ++j) s_pts[j] = point(M + j);
            for (uint32_t j = 0u; j < d; ++j) {
                uint32_t p = 1u;
                const uint32_t sj = s_pts[j];
                for (uint32_t l = 0u; l < d; ++l) {
                    if (l != j) p = gf_mul(p, sj ^ s_pts[l]);
                }
                ws_der[j] = p;
            }
            montgomery_batch_inv(ws_der.data(), inv_ws_der.data(), d);

            const size_t total = static_cast<size_t>(M) * d;
            NothrowVec<uint32_t> ws_u, diffs, inv_diffs;
            if (!ws_u.try_resize(M) || !diffs.try_resize(total) || !inv_diffs.try_resize(total) ||
                !cauchy_tw.try_resize(total)) {
                init_oom = true;
                return false;
            }
            size_t idx = 0u;
            for (uint32_t i = 0u; i < M; ++i) {
                const uint32_t ui = point(i);
                uint32_t p = 1u;
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint32_t df = ui ^ s_pts[j];
                    p = gf_mul(p, df);
                    diffs[idx++] = df;
                }
                ws_u[i] = p;
            }
            montgomery_batch_inv(diffs.data(), inv_diffs.data(), static_cast<uint32_t>(total));

            idx = 0u;
            for (uint32_t i = 0u; i < M; ++i) {
                const uint32_t wu = ws_u[i];
                for (uint32_t j = 0u; j < d; ++j) {
                    const uint32_t c_ij = gf_mul(gf_mul(wu, inv_ws_der[j]), inv_diffs[idx]);
                    cauchy_tw[idx] = make_tower32_twiddle(c_ij, alpha, beta);
                    ++idx;
                }
            }
        } else {
            spillover_mode = PhiLCH32SpilloverMode::MiniLCH;
            NothrowVec<uint32_t> pidxs, lam_poly, scr, lam_ev, dlam_poly;
            const uint32_t s_tree = next_pow2_u32(std::max<uint32_t>(1u, M));
            if (!pidxs.try_resize(M) ||
                !lam_poly.try_resize(static_cast<size_t>(M) + 1u) ||
                !scr.try_resize(static_cast<size_t>(s_tree) * 4u) ||
                !lam_ev.try_resize(T) ||
                !dlam_poly.try_assign(T, 0u) ||
                !mini_inv_lam_d.try_resize(M)) {
                init_oom = true;
                return false;
            }
            for (uint32_t i = 0u; i < M; ++i) pidxs[i] = i;
            lch_subproduct_tree_idx(pidxs.data(), M, lam_poly.data(), scr.data());

            lch_eval_poly_on_block_scalar(lam_poly.data(), M + 1u, 0u, T, lam_ev.data());
            if (!mini_lam_surv.copy_from_span(lam_ev.data() + M, static_cast<size_t>(T - M))) {
                init_oom = true;
                return false;
            }

            lch_formal_derivative_scalar(lam_poly.data(), M + 1u, dlam_poly.data(), M);
            lch_fft_u32(dlam_poly.data(), T, 0u);
            montgomery_batch_inv(dlam_poly.data(), mini_inv_lam_d.data(), M);
        }
        return true;
    }

    [[nodiscard]] bool init_low_spillover_static() noexcept {
        const uint32_t d = spillover_d;
        if (d <= kSpilloverCauchyMaxD &&
            static_cast<uint64_t>(K) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
            spillover_mode = PhiLCH32SpilloverMode::Cauchy;
            NothrowVec<uint32_t> s_pts, u_pts, wu_der, inv_wu_der, wu_s;
            if (!s_pts.try_resize(K) || !u_pts.try_resize(d) || !wu_der.try_resize(d) ||
                !inv_wu_der.try_resize(d) || !wu_s.try_resize(K)) {
                init_oom = true;
                return false;
            }
            for (uint32_t i = 0u; i < K; ++i) s_pts[i] = point(i);
            for (uint32_t j = 0u; j < d; ++j) u_pts[j] = point(K + j);
            for (uint32_t j = 0u; j < d; ++j) {
                uint32_t p = 1u;
                const uint32_t uj = u_pts[j];
                for (uint32_t l = 0u; l < d; ++l) {
                    if (l != j) p = gf_mul(p, uj ^ u_pts[l]);
                }
                wu_der[j] = p;
            }
            montgomery_batch_inv(wu_der.data(), inv_wu_der.data(), d);
            for (uint32_t i = 0u; i < K; ++i) {
                uint32_t p = 1u;
                const uint32_t si = s_pts[i];
                for (uint32_t j = 0u; j < d; ++j) p = gf_mul(p, si ^ u_pts[j]);
                wu_s[i] = p;
            }
            const size_t total = static_cast<size_t>(d) * K;
            NothrowVec<uint32_t> diffs, inv_diffs;
            if (!diffs.try_resize(total) || !inv_diffs.try_resize(total) ||
                !cauchy_tw.try_resize(total)) {
                init_oom = true;
                return false;
            }
            size_t idx = 0u;
            for (uint32_t j = 0u; j < d; ++j) {
                const uint32_t uj = u_pts[j];
                for (uint32_t i = 0u; i < K; ++i) diffs[idx++] = uj ^ s_pts[i];
            }
            montgomery_batch_inv(diffs.data(), inv_diffs.data(), static_cast<uint32_t>(total));

            idx = 0u;
            for (uint32_t j = 0u; j < d; ++j) {
                const uint32_t iw = inv_wu_der[j];
                for (uint32_t i = 0u; i < K; ++i) {
                    const uint32_t c_ji = gf_mul(gf_mul(wu_s[i], iw), inv_diffs[idx]);
                    cauchy_tw[idx] = make_tower32_twiddle(c_ji, alpha, beta);
                    ++idx;
                }
            }
        } else {
            spillover_mode = PhiLCH32SpilloverMode::MiniLCH;
            NothrowVec<uint32_t> pidxs, lam_poly, scr, lam_ev, dlam_poly;
            const uint32_t s_tree = next_pow2_u32(std::max<uint32_t>(1u, d));
            if (!pidxs.try_resize(d) ||
                !lam_poly.try_resize(static_cast<size_t>(d) + 1u) ||
                !scr.try_resize(static_cast<size_t>(s_tree) * 4u) ||
                !lam_ev.try_resize(T) ||
                !dlam_poly.try_assign(T, 0u) ||
                !mini_inv_lam_d.try_resize(d)) {
                init_oom = true;
                return false;
            }
            for (uint32_t j = 0u; j < d; ++j) pidxs[j] = K + j;
            lch_subproduct_tree_idx(pidxs.data(), d, lam_poly.data(), scr.data());

            lch_eval_poly_on_block_scalar(lam_poly.data(), d + 1u, 0u, T, lam_ev.data());
            if (!mini_lam_surv.copy_from_span(lam_ev.data(), K)) {
                init_oom = true;
                return false;
            }

            lch_formal_derivative_scalar(lam_poly.data(), d + 1u, dlam_poly.data(), d);
            lch_fft_u32(dlam_poly.data(), T, 0u);
            montgomery_batch_inv(dlam_poly.data() + K, mini_inv_lam_d.data(), d);
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Systematic Encode Core (One Chunk `off`, `len` with Optional Parity Mask)
    //   If `write_parity_mask != nullptr`, ONLY writes parity `j` when mask[j] != 0!
    // ------------------------------------------------------------------------

    [[nodiscard]] bool encode_chunk(R2b32PtrSlice data_shards,
                      size_t data_base_off,
                      uint8_t* const* parity_shards,
                      const uint8_t* write_parity_mask,
                      size_t off,
                      size_t len,
                      uint8_t* slab_a,
                      uint8_t* slab_b,
                      bool allow_nt,
                      bool eff_nt,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar,
                      StageCtx stg) const noexcept {
        const size_t d_off = data_base_off + off;
        const size_t stride = (len < 128u) ? size_t{128u} : len;
        auto load_or_zero = [&](uint8_t* dst_row, const uint8_t* src_shard) noexcept {
            if (src_shard != nullptr) {
                load_row_slice(dst_row, src_shard, d_off, len);
            } else {
                std::memset(dst_row, 0, stride);
            }
        };
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };

        if (profile == PhiLCH32Profile::LowRate) {
            uint32_t rb = 0u, re = 0u;
            auto can_zc_blk = [&](uint32_t shift) noexcept {
                return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                       stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
            };
            if (!has_spillover) {
                bool can_zc_lr = (can_zc_blk(0u) && K == T);
                if (can_zc_lr && data_shards.allow_null && data_shards.u8 == nullptr) {
                    for (uint32_t i = 0u; i < T; ++i) {
                        if (data_shards.get(i) == nullptr) {
                            can_zc_lr = false;
                            break;
                        }
                    }
                }
                if (can_zc_lr) {
                    if (!ifft_slab_from_ptrs(slab_a, T, 0u, stride, data_shards, d_off, lt, ts, bar, stg)) return false;
                } else {
                    row_range(K, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        load_or_zero(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i));
                    }
                    if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                    if (!ifft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg)) return false;
                }
                uint32_t written = 0u;
                for (uint32_t blk = 1u; written < M; ++blk) {
                    const uint32_t take = std::min<uint32_t>(T, M - written);
                    bool need_any = (write_parity_mask == nullptr);
                    if (!need_any) {
                        for (uint32_t i = 0u; i < take; ++i) {
                            if (write_parity_mask[written + i] != 0u) { need_any = true; break; }
                        }
                    }
                    if (need_any) {
                        if (can_zc_blk(blk * T) && write_parity_mask == nullptr) {
                            if (!fft_slab_from_src_to_ptrs(
                                slab_b, slab_a, T, blk * T, stride, parity_shards + written, off, take,
                                allow_nt, eff_nt, lt, ts, bar, stg)) return false;
                        } else {
                            if (!fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
                            row_range(take, rb, re);
                            for (uint32_t i = rb; i < re; ++i) {
                                if (!write_parity_mask || write_parity_mask[written + i] != 0u) {
                                    store_row_slice(parity_shards[written + i],
                                                    slab_b + static_cast<size_t>(i) * stride, off, len,
                                                    eff_nt);
                                }
                            }
                            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                        }
                    }
                    written += take;
                }
                return true;
            }

            // Spillover LowRate: load K data into slab_a[0..K-1], recover slab_a[K..T-1]
            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_or_zero(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i));
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

            const uint32_t d = spillover_d;
            if (spillover_mode == PhiLCH32SpilloverMode::Cauchy) {
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    uint8_t* dst_row = slab_a + static_cast<size_t>(K + j) * stride;
                    const Tower32Twiddle* row_tw = cauchy_tw.data() + static_cast<size_t>(j) * K;
                    kt->tower32_scale(dst_row, slab_a, row_tw[0], stride);
                    for (uint32_t i = 1u; i < K; ++i) {
                        kt->tower32_scale_xor(
                            dst_row, slab_a + static_cast<size_t>(i) * stride, row_tw[i], stride);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            } else {
                // Static-locator size-T mini-LCH in slab_b
                row_range(K, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i], alpha, beta);
                    kt->tower32_scale(slab_b + static_cast<size_t>(i) * stride,
                                      slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!ifft_slab(slab_b, T, 0u, stride, K, lt, ts, bar, stg)) return false;
                if (!formal_deriv_slab(slab_b, T, stride, lt, ts, bar)) return false;
                if (!fft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg)) return false;
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[j], alpha, beta);
                    kt->tower32_scale(slab_a + static_cast<size_t>(K + j) * stride,
                                      slab_b + static_cast<size_t>(K + j) * stride, tw, stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }

            // Store spillover parities [K .. K + spillover_count - 1]
            row_range(spillover_count, rb, re);
            for (uint32_t j = rb; j < re; ++j) {
                const uint32_t p_slot = bulk_r + j;
                if (!write_parity_mask || write_parity_mask[p_slot] != 0u) {
                    store_row_slice(parity_shards[p_slot],
                                    slab_a + static_cast<size_t>(K + j) * stride, off, len, eff_nt);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

            // IFFT_0(slab_a) -> polynomial coeffs[0..K-1], then stream bulk parity blocks
            if (!ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg)) return false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t p_base = (blk - 1u) * T;
                bool need_any = (write_parity_mask == nullptr);
                if (!need_any) {
                    for (uint32_t i = 0u; i < T; ++i) {
                        if (write_parity_mask[p_base + i] != 0u) { need_any = true; break; }
                    }
                }
                if (need_any) {
                    if (can_zc_blk(blk * T) && write_parity_mask == nullptr) {
                        if (!fft_slab_from_src_to_ptrs(
                            slab_b, slab_a, T, blk * T, stride, parity_shards + p_base, off, T,
                            allow_nt, eff_nt, lt, ts, bar, stg)) return false;
                    } else {
                        if (!fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, T, lt, ts, bar, stg)) return false;
                        row_range(T, rb, re);
                        for (uint32_t i = rb; i < re; ++i) {
                            if (!write_parity_mask || write_parity_mask[p_base + i] != 0u) {
                                store_row_slice(parity_shards[p_base + i],
                                                slab_b + static_cast<size_t>(i) * stride, off, len,
                                                eff_nt);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                    }
                }
            }
            return true;
        }

        // HighRate (Zero-Spillover OR Spillover Block-0 Interpolation!)
        auto can_zc_blk = [&](uint32_t shift) noexcept {
            return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                   stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
        };
        uint32_t rb = 0u, re = 0u;
        uint32_t pos = 0u;
        uint32_t blk = 1u;
        bool acc_init = false;
        while (pos < bulk_k) {
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            bool any_null = false;
            bool any_non_null = !data_shards.allow_null || (data_shards.u8 != nullptr);
            if (data_shards.allow_null && data_shards.u8 == nullptr) {
                for (uint32_t i = 0u; i < take; ++i) {
                    if (data_shards.get(pos + i) != nullptr) any_non_null = true;
                    else any_null = true;
                    if (any_null && any_non_null) break;
                }
                if (!any_non_null) {
                    pos += take;
                    ++blk;
                    continue;
                }
            }
            if (!any_null && can_zc_blk(blk * T) && take == T) {
                if (!acc_init) {
                    if (!ifft_slab_from_ptrs(slab_a, T, blk * T, stride,
                                        data_shards.sub(pos), d_off, lt, ts, bar, stg)) return false;
                    acc_init = true;
                } else {
                    if (!ifft_slab_xor_acc_from_ptrs(
                        slab_a, slab_b, T, blk * T, stride,
                        data_shards.sub(pos), d_off, lt, ts, bar, stg)) return false;
                }
            } else {
                uint8_t* target = acc_init ? slab_b : slab_a;
                row_range(take, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_or_zero(target + static_cast<size_t>(i) * stride, data_shards.get(pos + i));
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!acc_init) {
                    if (!ifft_slab(slab_a, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
                    acc_init = true;
                } else {
                    if (!ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
                }
            }
            pos += take;
            ++blk;
        }
        if (!acc_init) {
            row_range(T, rb, re);
            if (rb < re) {
                std::memset(slab_a + static_cast<size_t>(rb) * stride,
                            0, static_cast<size_t>(re - rb) * stride);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        }

        if (!has_spillover) {
            if (can_zc_blk(0u) && write_parity_mask == nullptr) {
                if (!fft_slab_to_ptrs(slab_a, T, 0u, stride, parity_shards, off, M, allow_nt, eff_nt, lt, ts, bar, stg)) return false;
                return true;
            }
            if (!fft_slab(slab_a, T, 0u, stride, M, lt, ts, bar, stg)) return false;
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (!write_parity_mask || write_parity_mask[i] != 0u) {
                    store_row_slice(parity_shards[i], slab_a + static_cast<size_t>(i) * stride, off, len,
                                    eff_nt);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }

        // Spillover HighRate: FFT_0(h_later) on ALL T slots -> slab_a = h0[0..T-1]
        if (!fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg)) return false;
        const uint32_t d = spillover_d;
        // Form discrepancies delta[j] = h0[M + j] ^ u_j into slab_a[M + j] (in-place!)
        row_range(spillover_count, rb, re);
        for (uint32_t j = rb; j < re; ++j) {
            const uint8_t* p = data_shards.get(bulk_k + j);
            if (!p) continue;
            uint8_t* d_row = slab_a + static_cast<size_t>(M + j) * stride;
            if (len < 128u) {
                alignas(64) uint8_t u128[128];
                pad_tail_to_128(u128, p + d_off, len);
                kt->xor_mem(d_row, u128, 128u);
            } else {
                kt->xor_mem(d_row, p + d_off, stride);
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

        if (spillover_mode == PhiLCH32SpilloverMode::Cauchy) {
            // For each parity i in [0..M-1]: h0[i] ^= sum_{j=0}^{d-1} C[i][j] * delta[j]
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (write_parity_mask && write_parity_mask[i] == 0u) continue;
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle* row_tw = cauchy_tw.data() + static_cast<size_t>(i) * d;
                for (uint32_t j = 0u; j < d; ++j) {
                    kt->tower32_scale_xor(
                        h_row, slab_a + static_cast<size_t>(M + j) * stride, row_tw[j], stride);
                }
                store_row_slice(parity_shards[i], h_row, off, len, eff_nt);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        } else {
            // Static-locator size-T mini-LCH in slab_b:
            //   w[0..M-1] = 0, w[M+j] = delta[j] * mini_lam_surv[j]
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* w_row = slab_b + static_cast<size_t>(i) * stride;
                if (i < M) {
                    std::memset(w_row, 0, stride);
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i - M], alpha, beta);
                    kt->tower32_scale(w_row, slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg)) return false;
            if (!formal_deriv_slab(slab_b, T, stride, lt, ts, bar)) return false;
            if (!fft_slab(slab_b, T, 0u, stride, M, lt, ts, bar, stg)) return false;
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (write_parity_mask && write_parity_mask[i] == 0u) continue;
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[i], alpha, beta);
                kt->tower32_scale_xor(h_row, slab_b + static_cast<size_t>(i) * stride, tw, stride);
                store_row_slice(parity_shards[i], h_row, off, len, eff_nt);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        }
        return true;
    }

    [[nodiscard]] bool verify_chunk(R2b32PtrSlice data_shards,
                      R2b32PtrSlice rec_shards,
                      size_t base_off,
                      size_t off,
                      size_t len,
                      uint8_t* slab_a,
                      uint8_t* slab_b,
                      const shard_ec::ShardECKernelTable& sec,
                      std::atomic<uint32_t>& mismatch,
                      uint32_t lt,
                      uint32_t ts,
                      SpinBarrier* bar,
                      StageCtx stg) const noexcept {
        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return true;
        const size_t abs_off = base_off + off;
        const size_t stride = (len < 128u) ? size_t{128u} : len;
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };
        auto cmp_row = [&](const uint8_t* slab_row, const uint8_t* rec_shard) noexcept {
            if (len < 128u) {
                alignas(64) uint8_t tmp_tail[128];
                unpad_128_to_tail(tmp_tail, slab_row, len);
                if (sec.xor_cmp_or_reduce(tmp_tail, rec_shard + abs_off, len) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                }
            } else {
                if (sec.xor_cmp_or_reduce(slab_row, rec_shard + abs_off, len) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                }
            }
        };

        auto can_zc_blk = [&](uint32_t shift) noexcept {
            return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                   stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
        };

        if (profile == PhiLCH32Profile::LowRate) {
            uint32_t rb = 0u, re = 0u;
            if (!has_spillover) {
                if (can_zc_blk(0u) && K == T) {
                    if (!ifft_slab_from_ptrs(slab_a, T, 0u, stride, data_shards, abs_off, lt, ts, bar, stg)) return false;
                } else {
                    row_range(K, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        load_row_slice(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i),
                                       abs_off, len);
                    }
                    if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                    if (!ifft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg)) return false;
                }
                uint32_t written = 0u;
                for (uint32_t blk = 1u; written < M; ++blk) {
                    const uint32_t take = std::min<uint32_t>(T, M - written);
                    if (!fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
                    row_range(take, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        cmp_row(slab_b + static_cast<size_t>(i) * stride,
                                rec_shards.get(written + i));
                    }
                    if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                    written += take;
                }
                return true;
            }

            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i),
                               abs_off, len);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

            const uint32_t d = spillover_d;
            if (spillover_mode == PhiLCH32SpilloverMode::Cauchy) {
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    uint8_t* dst_row = slab_a + static_cast<size_t>(K + j) * stride;
                    const Tower32Twiddle* row_tw = cauchy_tw.data() + static_cast<size_t>(j) * K;
                    kt->tower32_scale(dst_row, slab_a, row_tw[0], stride);
                    for (uint32_t i = 1u; i < K; ++i) {
                        kt->tower32_scale_xor(
                            dst_row, slab_a + static_cast<size_t>(i) * stride, row_tw[i], stride);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            } else {
                row_range(K, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i], alpha, beta);
                    kt->tower32_scale(slab_b + static_cast<size_t>(i) * stride,
                                      slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!ifft_slab(slab_b, T, 0u, stride, K, lt, ts, bar, stg)) return false;
                if (!formal_deriv_slab(slab_b, T, stride, lt, ts, bar)) return false;
                if (!fft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg)) return false;
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[j], alpha, beta);
                    kt->tower32_scale(slab_a + static_cast<size_t>(K + j) * stride,
                                      slab_b + static_cast<size_t>(K + j) * stride, tw, stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }

            row_range(spillover_count, rb, re);
            for (uint32_t j = rb; j < re; ++j) {
                cmp_row(slab_a + static_cast<size_t>(K + j) * stride,
                        rec_shards.get(bulk_r + j));
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

            if (!ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg)) return false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t p_base = (blk - 1u) * T;
                if (!fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, T, lt, ts, bar, stg)) return false;
                row_range(T, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    cmp_row(slab_b + static_cast<size_t>(i) * stride,
                            rec_shards.get(p_base + i));
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }
            return true;
        }

        // HighRate verify (with zero-copy Stage-0 ingress matching encode_chunk!)
        uint32_t rb = 0u, re = 0u;
        uint32_t pos = 0u;
        uint32_t blk = 1u;
        bool acc_init = false;
        while (pos < bulk_k) {
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            if (can_zc_blk(blk * T) && take == T) {
                if (!acc_init) {
                    if (!ifft_slab_from_ptrs(slab_a, T, blk * T, stride,
                                        data_shards.sub(pos), abs_off, lt, ts, bar, stg)) return false;
                    acc_init = true;
                } else {
                    if (!ifft_slab_xor_acc_from_ptrs(
                        slab_a, slab_b, T, blk * T, stride,
                        data_shards.sub(pos), abs_off, lt, ts, bar, stg)) return false;
                }
            } else {
                uint8_t* target = acc_init ? slab_b : slab_a;
                row_range(take, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_row_slice(target + static_cast<size_t>(i) * stride,
                                   data_shards.get(pos + i), abs_off, len);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!acc_init) {
                    if (!ifft_slab(slab_a, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
                    acc_init = true;
                } else {
                    if (!ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
                }
            }
            pos += take;
            ++blk;
        }
        if (!acc_init) {
            row_range(T, rb, re);
            if (rb < re) {
                std::memset(slab_a + static_cast<size_t>(rb) * stride,
                            0, static_cast<size_t>(re - rb) * stride);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        }

        if (!has_spillover) {
            if (!fft_slab(slab_a, T, 0u, stride, M, lt, ts, bar, stg)) return false;
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                cmp_row(slab_a + static_cast<size_t>(i) * stride, rec_shards.get(i));
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }

        if (!fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg)) return false;
        const uint32_t d = spillover_d;
        row_range(spillover_count, rb, re);
        for (uint32_t j = rb; j < re; ++j) {
            uint8_t* d_row = slab_a + static_cast<size_t>(M + j) * stride;
            const uint8_t* p = data_shards.get(bulk_k + j);
            if (len < 128u) {
                alignas(64) uint8_t u128[128];
                pad_tail_to_128(u128, p + abs_off, len);
                kt->xor_mem(d_row, u128, 128u);
            } else {
                kt->xor_mem(d_row, p + abs_off, stride);
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

        if (spillover_mode == PhiLCH32SpilloverMode::Cauchy) {
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle* row_tw = cauchy_tw.data() + static_cast<size_t>(i) * d;
                for (uint32_t j = 0u; j < d; ++j) {
                    kt->tower32_scale_xor(
                        h_row, slab_a + static_cast<size_t>(M + j) * stride, row_tw[j], stride);
                }
                cmp_row(h_row, rec_shards.get(i));
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        } else {
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* w_row = slab_b + static_cast<size_t>(i) * stride;
                if (i < M) {
                    std::memset(w_row, 0, stride);
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i - M], alpha, beta);
                    kt->tower32_scale(w_row, slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg)) return false;
            if (!formal_deriv_slab(slab_b, T, stride, lt, ts, bar)) return false;
            if (!fft_slab(slab_b, T, 0u, stride, M, lt, ts, bar, stg)) return false;
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[i], alpha, beta);
                kt->tower32_scale_xor(h_row, slab_b + static_cast<size_t>(i) * stride, tw, stride);
                cmp_row(h_row, rec_shards.get(i));
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Fastpath A: Closed-Form 1-Pass Streaming Barycentric (1 <= E_d <= 4)
    //   ZERO subproduct tree, ZERO FFTs, ZERO workspace overhead (batched 256!)
    // ------------------------------------------------------------------------

    inline uint32_t closed_form_wb_deriv_data(uint32_t parent_idx) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            return c[t_dim];
        }
        const uint32_t st_val = eval_s_subspace(t_dim, parent_idx);
        return gf_div(c[n_dim], st_val);
    }

    inline uint32_t closed_form_wb_val_parity(uint32_t parent_idx) const noexcept {
        if (profile == PhiLCH32Profile::LowRate) {
            return eval_s_subspace(t_dim, parent_idx);
        }
        return gf_div(c[n_dim], c[t_dim]);
    }

    // Helper: vectorize `dst[i] = gf_mul(dst[i], src[i])` for `cnt` words (`cnt <= 256`).
    inline void mul_u32_batch(uint32_t* __restrict dst,
                              const uint32_t* __restrict src,
                              uint32_t cnt) const noexcept {
        if (kt->loc_ops != nullptr && cnt >= 32u) {
            const uint32_t main32 = cnt & ~uint32_t(31u);
            kt->loc_ops->gf32_mul_u32(dst, src, main32, alpha, tw_beta);
            for (uint32_t i = main32; i < cnt; ++i) dst[i] = gf_mul(dst[i], src[i]);
        } else {
            for (uint32_t i = 0u; i < cnt; ++i) dst[i] = gf_mul(dst[i], src[i]);
        }
    }

    // Closed-form O(e^2) inverse A = B^{-1} in GF(2^32) for column-scaled Cauchy matrix:
    //   B[r][j] = col_scales[j] / (y_pts[r] ^ z_pts[j]),  0 <= r, j < e <= 16.
    void invert_scaled_cauchy_gf32(uint32_t e,
                                   const uint32_t* y_pts,
                                   const uint32_t* z_pts,
                                   const uint32_t* col_scales,
                                   uint32_t (*inv_out)[16]) const noexcept {
        uint32_t py[16]{};
        uint32_t pz[16]{};
        uint32_t qy[16]{};
        uint32_t qz[16]{};
        for (uint32_t r = 0u; r < e; ++r) {
            uint32_t p = 1u;
            for (uint32_t k = 0u; k < e; ++k) p = gf_mul(p, y_pts[r] ^ z_pts[k]);
            py[r] = p;
            uint32_t qv = 1u;
            for (uint32_t k = 0u; k < e; ++k) {
                if (k != r) qv = gf_mul(qv, y_pts[r] ^ y_pts[k]);
            }
            qy[r] = qv;
        }
        for (uint32_t j = 0u; j < e; ++j) {
            uint32_t p = 1u;
            for (uint32_t k = 0u; k < e; ++k) p = gf_mul(p, z_pts[j] ^ y_pts[k]);
            pz[j] = p;
            uint32_t qv = 1u;
            for (uint32_t k = 0u; k < e; ++k) {
                if (k != j) qv = gf_mul(qv, z_pts[j] ^ z_pts[k]);
            }
            qz[j] = qv;
        }
        for (uint32_t j = 0u; j < e; ++j) {
            const uint32_t den_j = gf_mul(col_scales[j], qz[j]);
            for (uint32_t r = 0u; r < e; ++r) {
                const uint32_t num = gf_mul(pz[j], py[r]);
                const uint32_t den = gf_mul(den_j, gf_mul(y_pts[r] ^ z_pts[j], qy[r]));
                inv_out[j][r] = gf_div(num, den);
            }
        }
    }

    // Closed-form O(e^2) inverse V^{-1} in GF(2^32) for Vandermonde V[k][j] = x_pts[j]^k:
    //   Row j holds coefficients of Lagrange basis polynomial L_j(X) = sum_{k=0}^{e-1} inv_out[j][k] X^k.
    void invert_vandermonde_gf32(uint32_t e,
                                 const uint32_t* x_pts,
                                 uint32_t (*inv_out)[16]) const noexcept {
        for (uint32_t j = 0u; j < e; ++j) {
            uint32_t poly[16]{};
            poly[0] = 1u;
            uint32_t deg = 0u;
            uint32_t den = 1u;
            for (uint32_t m = 0u; m < e; ++m) {
                if (m == j) continue;
                const uint32_t xm = x_pts[m];
                den = gf_mul(den, x_pts[j] ^ xm);
                poly[deg + 1u] = poly[deg];
                for (uint32_t k = deg; k > 0u; --k) {
                    poly[k] = poly[k - 1u] ^ gf_mul(poly[k], xm);
                }
                poly[0] = gf_mul(poly[0], xm);
                ++deg;
            }
            const uint32_t inv_d = gf_inv(den);
            for (uint32_t k = 0u; k < e; ++k) {
                inv_out[j][k] = gf_mul(poly[k], inv_d);
            }
        }
    }

    // Helper: accumulate `k_out` (1..4) weighted outputs using precomputed LinTw32 (GFNI).
    inline void accum_fewloss_lin_precomp(uint32_t k_out,
                                          uint8_t* const* out_dsts,
                                          const uint8_t* const* srcs,
                                          const r2b32::LinTw32* const* ltw,
                                          uint32_t cnt,
                                          size_t len,
                                          bool first_batch,
                                          bool nt_store = false) const noexcept {
        if (k_out == 1u) {
            if (kt->loc_ops->bary32_accum_1_dk_lin != nullptr) {
                kt->loc_ops->bary32_accum_1_dk_lin(out_dsts[0], srcs, ltw[0], cnt, len, first_batch, nt_store);
            } else {
                kt->loc_ops->bary32_accum_1_lin(out_dsts[0], srcs, ltw[0], cnt, len, first_batch, nt_store);
            }
        } else if (k_out == 2u) {
            if (kt->loc_ops->bary32_accum_2_dk_lin != nullptr) {
                kt->loc_ops->bary32_accum_2_dk_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                   cnt, len, first_batch, nt_store);
            } else {
                kt->loc_ops->bary32_accum_2_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                cnt, len, first_batch, nt_store);
            }
        } else if (k_out == 3u) {
            if (kt->loc_ops->bary32_accum_3_dk_lin != nullptr) {
                kt->loc_ops->bary32_accum_3_dk_lin(out_dsts, srcs, ltw[0], ltw[1], ltw[2],
                                                   cnt, len, first_batch, nt_store);
            } else {
                kt->loc_ops->bary32_accum_2_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                cnt, len, first_batch, nt_store);
                kt->loc_ops->bary32_accum_1_lin(out_dsts[2], srcs, ltw[2], cnt, len, first_batch, nt_store);
            }
        } else {
            if (kt->loc_ops->bary32_accum_4_dk_lin != nullptr) {
                kt->loc_ops->bary32_accum_4_dk_lin(out_dsts, srcs, ltw[0], ltw[1], ltw[2], ltw[3],
                                                   cnt, len, first_batch, nt_store);
            } else {
                kt->loc_ops->bary32_accum_2_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                cnt, len, first_batch, nt_store);
                kt->loc_ops->bary32_accum_2_lin(out_dsts[2], out_dsts[3], srcs, ltw[2], ltw[3],
                                                cnt, len, first_batch, nt_store);
            }
        }
    }

    // Helper: accumulate `k_out` (1..4) GF(2^16)-subfield-weighted outputs on GF(2^32) wire packets.
    // Mandatory P0 fallback: when `kt->bary32_accum_1_gf16sub == nullptr` (portable AVX2/SSSE3/NEON/Scalar),
    // lifts each TowerTwiddle (w_lo = k0, w_hi = k0 ^ k2) to Tower32Twiddle and calls kt->bary32_accum_{1..4},
    // preserving exact 128B + 64B [16B x 4] tail wire layout across EVERY ISA!
    inline void accum_fewloss_gf16sub(uint32_t k_out,
                                      uint8_t* const* out_dsts,
                                      const uint8_t* const* srcs,
                                      const TowerTwiddle* const* tw16,
                                      uint32_t cnt,
                                      size_t len,
                                      bool first_batch,
                                      bool nt_store = false) const noexcept {
        if (cnt == 0u) {
            if (first_batch && len > 0u) {
                for (uint32_t d = 0u; d < k_out; ++d) std::memset(out_dsts[d], 0, len);
            }
            return;
        }
        if (k_out == 1u && kt->bary32_accum_1_gf16sub != nullptr) {
            kt->bary32_accum_1_gf16sub(out_dsts[0], srcs, tw16[0], cnt, len, first_batch, nt_store);
            return;
        }
        if (k_out == 2u && kt->bary32_accum_2_gf16sub != nullptr) {
            kt->bary32_accum_2_gf16sub(out_dsts[0], out_dsts[1], srcs, tw16[0], tw16[1],
                                       cnt, len, first_batch, nt_store);
            return;
        }
        if (k_out == 3u && kt->bary32_accum_3_gf16sub != nullptr) {
            kt->bary32_accum_3_gf16sub(out_dsts, srcs, tw16[0], tw16[1], tw16[2],
                                       cnt, len, first_batch, nt_store);
            return;
        }
        if (k_out == 4u && kt->bary32_accum_4_gf16sub != nullptr) {
            kt->bary32_accum_4_gf16sub(out_dsts, srcs, tw16[0], tw16[1], tw16[2], tw16[3],
                                       cnt, len, first_batch, nt_store);
            return;
        }
        // Portable fallback (decoupled from Track 4 portable SIMD tables): lift TowerTwiddle -> Tower32Twiddle
        constexpr uint32_t kChunk = 16u;
        Tower32Twiddle tw32[4][kChunk];
        for (uint32_t base = 0u; base < cnt; base += kChunk) {
            const uint32_t cur = std::min<uint32_t>(kChunk, cnt - base);
            const bool fb = first_batch && (base == 0u);
            const bool nt = nt_store && (base + cur == cnt);
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (uint32_t i = 0u; i < cur; ++i) {
                    const TowerTwiddle& t = tw16[d][base + i];
                    const uint16_t w16 = tower_pack(t.k0, static_cast<uint8_t>(t.k0 ^ t.k2));
                    tw32[d][i] = make_tower32_twiddle(static_cast<uint32_t>(w16), alpha, beta);
                }
            }
            if (k_out == 1u) {
                kt->bary32_accum_1(out_dsts[0], srcs + base, tw32[0], cur, 0u, len, fb, nt);
            } else if (k_out == 2u) {
                kt->bary32_accum_2(out_dsts[0], out_dsts[1], srcs + base, tw32[0], tw32[1], cur, 0u, len, fb, nt);
            } else if (k_out == 3u) {
                kt->bary32_accum_3(out_dsts, srcs + base, tw32[0], tw32[1], tw32[2], cur, 0u, len, fb, nt);
            } else {
                kt->bary32_accum_4(out_dsts, srcs + base, tw32[0], tw32[1], tw32[2], tw32[3], cur, 0u, len, fb, nt);
            }
        }
    }

    // Helper: accumulate `k_out` (1..4) weighted outputs using LinTw32 (GFNI) or Tower32Twiddle (portable).
    // `srcs[j]` MUST already be shifted to tile offset; writes `out_dsts[d][0 .. len)`.
    template <size_t WCap>
    CHEETAH_NOINLINE void accum_fewloss_weights_lin(uint32_t k_out,
                                                    uint8_t* const* out_dsts,
                                                    const uint8_t* const* srcs,
                                                    const uint32_t (*w_u32)[WCap],
                                                    uint32_t cnt,
                                                    size_t len,
                                                    bool first_batch) const noexcept {
        constexpr uint32_t kSub = 16u;
        alignas(64) r2b32::LinTw32 ltw[4][kSub];
        const r2b32::LinTw32* ltw_ptrs[4] = {ltw[0], ltw[1], ltw[2], ltw[3]};
        for (uint32_t base = 0u; base < cnt; base += kSub) {
            const uint32_t cur = std::min<uint32_t>(kSub, cnt - base);
            const bool fb = first_batch && (base == 0u);
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (uint32_t i = 0u; i < cur; ++i) {
                    ltw[d][i] = make_lin_tw32_fast(w_u32[d][base + i]);
                }
            }
            accum_fewloss_lin_precomp(k_out, out_dsts, srcs + base, ltw_ptrs, cur, len, fb, false);
        }
    }

    template <size_t WCap>
    CHEETAH_NOINLINE void accum_fewloss_weights_gen(uint32_t k_out,
                                                    uint8_t* const* out_dsts,
                                                    const uint8_t* const* srcs,
                                                    const uint32_t (*w_u32)[WCap],
                                                    uint32_t cnt,
                                                    size_t len,
                                                    bool first_batch) const noexcept {
        constexpr uint32_t kSub = 16u;
        Tower32Twiddle tw_batch[4][kSub];
        for (uint32_t base = 0u; base < cnt; base += kSub) {
            const uint32_t cur = std::min<uint32_t>(kSub, cnt - base);
            const bool fb = first_batch && (base == 0u);
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (uint32_t i = 0u; i < cur; ++i) {
                    tw_batch[d][i] = make_tower32_twiddle(w_u32[d][base + i], alpha, beta);
                }
            }
            if (k_out == 1u) {
                kt->bary32_accum_1(out_dsts[0], srcs + base, tw_batch[0], cur, 0u, len, fb, false);
            } else if (k_out == 2u) {
                kt->bary32_accum_2(out_dsts[0], out_dsts[1], srcs + base, tw_batch[0], tw_batch[1],
                                   cur, 0u, len, fb, false);
            } else if (k_out == 3u) {
                kt->bary32_accum_3(out_dsts, srcs + base, tw_batch[0], tw_batch[1], tw_batch[2],
                                   cur, 0u, len, fb, false);
            } else {
                kt->bary32_accum_4(out_dsts, srcs + base, tw_batch[0], tw_batch[1], tw_batch[2], tw_batch[3],
                                   cur, 0u, len, fb, false);
            }
        }
    }

    template <size_t WCap>
    inline void accum_fewloss_weights(uint32_t k_out,
                                      uint8_t* const* out_dsts,
                                      const uint8_t* const* srcs,
                                      const uint32_t (*w_u32)[WCap],
                                      uint32_t cnt,
                                      size_t len,
                                      bool first_batch) const noexcept {
        if (kt->loc_ops != nullptr) {
            accum_fewloss_weights_lin(k_out, out_dsts, srcs, w_u32, cnt, len, first_batch);
        } else {
            accum_fewloss_weights_gen(k_out, out_dsts, srcs, w_u32, cnt, len, first_batch);
        }
    }

    // NW-5 Toom-2.5 multi-output tiny matrix apply (out_cnt <= 16, in_cnt <= 16; 4 KiB stack frame!).
    CHEETAH_NOINLINE void apply_gf32_matrix_tile_many(uint32_t out_cnt,
                                                      uint32_t in_cnt,
                                                      uint8_t* const* out_dsts,
                                                      const uint8_t* const* in_ptrs,
                                                      const uint32_t (*mat)[16],
                                                      size_t len) const noexcept {
        Tower32Twiddle tw_batch[4][16];
        const Tower32Twiddle* tw_ptrs[4]{};
        for (uint32_t r0 = 0u; r0 < out_cnt; r0 += 4u) {
            const uint32_t nr = std::min<uint32_t>(4u, out_cnt - r0);
            for (uint32_t d = 0u; d < nr; ++d) {
                for (uint32_t c_i = 0u; c_i < in_cnt; ++c_i) {
                    tw_batch[d][c_i] = make_tower32_twiddle(mat[r0 + d][c_i], alpha, beta);
                }
                tw_ptrs[d] = tw_batch[d];
            }
            kt->bary32_accum_many(nr, out_dsts + r0, in_ptrs, tw_ptrs, in_cnt, 0u, len, true, false);
        }
    }

    CHEETAH_NOINLINE void apply_gf32_matrix_tile_lin4(uint32_t out_cnt,
                                                      uint32_t in_cnt,
                                                      uint8_t* const* out_dsts,
                                                      const uint8_t* const* in_ptrs,
                                                      const uint32_t (*mat)[16],
                                                      size_t len) const noexcept {
        alignas(64) r2b32::LinTw32 ltw[4][16];
        const r2b32::LinTw32* ltw_ptrs[4] = {ltw[0], ltw[1], ltw[2], ltw[3]};
        for (uint32_t r0 = 0u; r0 < out_cnt; r0 += 4u) {
            const uint32_t nr = std::min<uint32_t>(4u, out_cnt - r0);
            for (uint32_t d = 0u; d < nr; ++d) {
                for (uint32_t c_i = 0u; c_i < in_cnt; ++c_i) {
                    ltw[d][c_i] = make_lin_tw32_fast(mat[r0 + d][c_i]);
                }
            }
            accum_fewloss_lin_precomp(nr, out_dsts + r0, in_ptrs, ltw_ptrs, in_cnt, len, true, false);
        }
    }

    CHEETAH_NOINLINE void apply_gf32_matrix_tile_gen4(uint32_t out_cnt,
                                                      uint32_t in_cnt,
                                                      uint8_t* const* out_dsts,
                                                      const uint8_t* const* in_ptrs,
                                                      const uint32_t (*mat)[16],
                                                      size_t len) const noexcept {
        Tower32Twiddle tw_batch[4][16];
        for (uint32_t r0 = 0u; r0 < out_cnt; r0 += 4u) {
            const uint32_t nr = std::min<uint32_t>(4u, out_cnt - r0);
            for (uint32_t d = 0u; d < nr; ++d) {
                for (uint32_t c_i = 0u; c_i < in_cnt; ++c_i) {
                    tw_batch[d][c_i] = make_tower32_twiddle(mat[r0 + d][c_i], alpha, beta);
                }
            }
            if (nr == 1u) {
                kt->bary32_accum_1(out_dsts[r0], in_ptrs, tw_batch[0], in_cnt, 0u, len, true, false);
            } else if (nr == 2u) {
                kt->bary32_accum_2(out_dsts[r0], out_dsts[r0 + 1u], in_ptrs, tw_batch[0], tw_batch[1],
                                   in_cnt, 0u, len, true, false);
            } else if (nr == 3u) {
                kt->bary32_accum_3(out_dsts + r0, in_ptrs, tw_batch[0], tw_batch[1], tw_batch[2],
                                   in_cnt, 0u, len, true, false);
            } else {
                kt->bary32_accum_4(out_dsts + r0, in_ptrs, tw_batch[0], tw_batch[1], tw_batch[2], tw_batch[3],
                                   in_cnt, 0u, len, true, false);
            }
        }
    }

    inline void apply_gf32_matrix_tile(uint32_t out_cnt,
                                       uint32_t in_cnt,
                                       uint8_t* const* out_dsts,
                                       const uint8_t* const* in_ptrs,
                                       const uint32_t (*mat)[16],
                                       size_t len) const noexcept {
        if (alpha == kDefaultTowerAlpha && beta == kDefaultTower32Beta &&
            kt->bary32_accum_many != nullptr &&
            out_cnt >= 5u && out_cnt <= 16u && in_cnt >= 5u && in_cnt <= 16u &&
            (kt->loc_ops == nullptr || len >= size_t{2048u})) {
            apply_gf32_matrix_tile_many(out_cnt, in_cnt, out_dsts, in_ptrs, mat, len);
            return;
        }
        if (kt->loc_ops != nullptr) {
            apply_gf32_matrix_tile_lin4(out_cnt, in_cnt, out_dsts, in_ptrs, mat, len);
            return;
        }
        apply_gf32_matrix_tile_gen4(out_cnt, in_cnt, out_dsts, in_ptrs, mat, len);
    }

    CHEETAH_NOINLINE void apply_gf32_matrix_inplace_4(uint32_t out_cnt,
                                                      uint32_t in_cnt,
                                                      uint8_t* const* out_dsts,
                                                      const uint8_t* const* in_ptrs,
                                                      const uint32_t (*mat)[16],
                                                      size_t len) const noexcept {
        constexpr size_t kMatTile = 128u;
        alignas(64) uint8_t tmp[size_t{4u} * kMatTile];
        const uint8_t* tmp_ptrs[4]{};
        uint8_t* dst_slice[4]{};
        for (size_t off = 0u; off < len; ) {
            const size_t slen = std::min<size_t>(kMatTile, len - off);
            for (uint32_t c_i = 0u; c_i < in_cnt; ++c_i) {
                uint8_t* slot = tmp + static_cast<size_t>(c_i) * kMatTile;
                kt->copy_mem(slot, in_ptrs[c_i] + off, slen);
                tmp_ptrs[c_i] = slot;
            }
            for (uint32_t r = 0u; r < out_cnt; ++r) {
                dst_slice[r] = out_dsts[r] + off;
            }
            apply_gf32_matrix_tile(out_cnt, in_cnt, dst_slice, tmp_ptrs, mat, slen);
            off += slen;
        }
    }

    CHEETAH_NOINLINE void apply_gf32_matrix_inplace(uint32_t out_cnt,
                                                    uint32_t in_cnt,
                                                    uint8_t* const* out_dsts,
                                                    const uint8_t* const* in_ptrs,
                                                    const uint32_t (*mat)[16],
                                                    size_t len) const noexcept {
        constexpr size_t kMatTile = 128u;
        alignas(64) uint8_t tmp[size_t{16u} * kMatTile];
        const uint8_t* tmp_ptrs[16]{};
        uint8_t* dst_slice[16]{};
        for (size_t off = 0u; off < len; ) {
            const size_t slen = std::min<size_t>(kMatTile, len - off);
            for (uint32_t c_i = 0u; c_i < in_cnt; ++c_i) {
                uint8_t* slot = tmp + static_cast<size_t>(c_i) * kMatTile;
                kt->copy_mem(slot, in_ptrs[c_i] + off, slen);
                tmp_ptrs[c_i] = slot;
            }
            for (uint32_t r = 0u; r < out_cnt; ++r) {
                dst_slice[r] = out_dsts[r] + off;
            }
            apply_gf32_matrix_tile(out_cnt, in_cnt, dst_slice, tmp_ptrs, mat, slen);
            off += slen;
        }
    }

    inline void accum_xor_batch(uint8_t* dst,
                                const uint8_t* const* srcs,
                                uint32_t cnt,
                                size_t len,
                                bool first_batch) const noexcept {
        if (cnt == 0u) {
            if (first_batch && len > 0u) std::memset(dst, 0, len);
            return;
        }
        const size_t bulk64 = len & ~size_t{63u};
        if (bulk64 > 0u) {
            if (kt->loc_ops != nullptr) {
                kt->loc_ops->bary32_xor_accum(dst, srcs, cnt, bulk64, first_batch, false);
            } else if (kt->deferred_shear_ops != nullptr &&
                       kt->deferred_shear_ops->bary32_xor_accum != nullptr) {
                kt->deferred_shear_ops->bary32_xor_accum(dst, srcs, cnt, bulk64, first_batch, false);
            } else {
                for (uint32_t j = 0u; j < cnt; ++j) {
                    if (first_batch && j == 0u) kt->copy_mem(dst, srcs[0], bulk64);
                    else kt->xor_mem(dst, srcs[j], bulk64);
                }
            }
        }
        if (const size_t rem = len & size_t{63u}; rem > 0u) [[unlikely]] {
            uint8_t* dt = dst + bulk64;
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint8_t* st = srcs[j] + bulk64;
                if (first_batch && j == 0u) kt->copy_mem(dt, st, rem);
                else kt->xor_mem(dt, st, rem);
            }
        }
    }

    // ------------------------------------------------------------------------
    // Fastpath A0: HighRate Dual-Lagrange Constant-Weight Few-Loss (1 <= |D| <= min(4, M))
    //   Valid on ALL HighRate Spillover (Cauchy & MiniLCH) AND zero-spillover M == T!
    //   ZERO per-survivor inversions, pure XOR for e==1, (e-1) MACs + XOR when out_cnt==e!
    //   Recovers BOTH erased data and (under RecoverAllErased) erased parities in ONE pass!
    // ------------------------------------------------------------------------

    struct DualLagCtx {
        uint8_t* const* shards = nullptr;
        const uint8_t* erased_mask = nullptr;
        uint32_t e = 0u;
        uint32_t out_cnt = 0u;
        uint32_t w_cnt = 0u;
        bool use_gf16_vander = false;
        bool use_xor_shortcut = false;
        uint32_t unk_slots[4]{};
        uint32_t unk_pts[4]{};
        uint32_t inv_v[4][16]{};
        Tower32Twiddle tw_inv_den[4]{};
    };

    CHEETAH_NOINLINE void dual_lagrange_setup(DualLagCtx& ctx,
                                              uint8_t* const* shards,
                                              const uint8_t* erased_mask,
                                              DecodeMode mode,
                                              uint32_t erased_data,
                                              uint32_t total_erased) const noexcept {
        ctx.shards = shards;
        ctx.erased_mask = erased_mask;
        ctx.e = total_erased;
        uint32_t u_cnt = 0u;
        for (uint32_t i = 0u; i < K && u_cnt < ctx.e; ++i) {
            if (erased_mask[i] != 0u) {
                ctx.unk_slots[u_cnt] = i;
                ctx.unk_pts[u_cnt] = point(data_parent_idx(i));
                ++u_cnt;
            }
        }
        for (uint32_t j = 0u; j < M && u_cnt < ctx.e; ++j) {
            if (erased_mask[K + j] != 0u) {
                ctx.unk_slots[u_cnt] = K + j;
                ctx.unk_pts[u_cnt] = point(parity_parent_idx(j));
                ++u_cnt;
            }
        }
        ctx.out_cnt = (mode == DecodeMode::RecoverDataOnly) ? erased_data : ctx.e;
        if (ctx.out_cnt == 0u) return;
        ctx.use_gf16_vander = (ctx.e >= 2u && pts_gf16_ok);
        ctx.use_xor_shortcut = (ctx.out_cnt == ctx.e);
        ctx.w_cnt = ctx.use_xor_shortcut ? (ctx.e - 1u) : ctx.out_cnt;
        if (ctx.use_gf16_vander) {
            uint32_t full_inv[16][16]{};
            invert_vandermonde_gf32(ctx.e, ctx.unk_pts, full_inv);
            for (uint32_t r = 0u; r < ctx.e; ++r) {
                std::memcpy(ctx.inv_v[r], full_inv[r], sizeof(ctx.inv_v[r]));
            }
        } else if (ctx.e >= 2u) {
            uint32_t dens_f[4]{1u, 1u, 1u, 1u};
            uint32_t inv_den[4]{1u, 1u, 1u, 1u};
            for (uint32_t i = 0u; i < ctx.e; ++i) {
                uint32_t p = 1u;
                for (uint32_t j = 0u; j < ctx.e; ++j) {
                    if (j != i) p = gf_mul(p, ctx.unk_pts[i] ^ ctx.unk_pts[j]);
                }
                dens_f[i] = p;
            }
            montgomery_batch_inv_scalar(dens_f, inv_den, ctx.e);
            for (uint32_t i = 0u; i < ctx.e; ++i) {
                ctx.tw_inv_den[i] = make_tower32_twiddle(inv_den[i], alpha, beta);
            }
        }
    }

    CHEETAH_NOINLINE void dual_lagrange_run_slice_gf16(const DualLagCtx& ctx,
                                                       uint32_t slot_begin,
                                                       uint32_t slot_end,
                                                       size_t off,
                                                       size_t len,
                                                       uint8_t* const* out_dsts,
                                                       uint8_t* stag_base,
                                                       size_t wire_tail,
                                                       uint8_t (*in_pkts_a)[128],
                                                       uint8_t (*in_pkts_b)[128]) const noexcept {
        const uint32_t e = ctx.e;
        const uint32_t out_cnt = ctx.out_cnt;
        {
            // Only sub-tile by 128 B when unstaged AND out_cnt < e (where len <= 1024 anyway);
            // when out_cnt == e, stream the full 64 KiB tile in ONE pass into out_dsts!
            const bool use_stag = (stag_base != nullptr);
            const bool tile_128 = (!use_stag && (out_cnt < e || len <= size_t{128u}));
            const size_t step_b = tile_128 ? size_t{128u} : len;
            alignas(64) uint8_t local_s[4][128];
            constexpr uint32_t kBatch = 16u;
            const uint32_t b_cap = (wire_tail > 0u) ? uint32_t{2u} : kBatch;
            const uint8_t* srcs16[kBatch]{};
            TowerTwiddle tw16[4][kBatch];
            const TowerTwiddle tw_one = make_tw16_fast(1u);
            for (uint32_t i = 0u; i < kBatch; ++i) tw16[0][i] = tw_one;
            const TowerTwiddle* tw16_ptrs[4] = {tw16[0], tw16[1], tw16[2], tw16[3]};
            const uint8_t* srcs32[kBatch]{};
            uint32_t w32[4][kBatch]{};

            for (size_t sub = 0u; sub < len; sub += step_b) {
                const size_t slen = std::min<size_t>(step_b, len - sub);
                const size_t cur_off = off + sub;
                uint8_t* s_dsts[4]{};
                const uint8_t* s_ptrs[4]{};
                uint8_t* sub_out[4]{};
                for (uint32_t d = 0u; d < out_cnt; ++d) sub_out[d] = out_dsts[d] + sub;
                for (uint32_t k = 0u; k < e; ++k) {
                    if (use_stag) {
                        s_dsts[k] = stag_base + size_t{64u} + static_cast<size_t>(k) * (len + size_t{128u});
                    } else if (tile_128) {
                        s_dsts[k] = local_s[k];
                    } else {
                        s_dsts[k] = sub_out[k];
                    }
                    s_ptrs[k] = s_dsts[k];
                }
                uint32_t cnt16 = 0u;
                uint32_t cnt32 = 0u;
                bool first_batch = true;

                for (uint32_t slot = slot_begin; slot < slot_end; ++slot) {
                    if (ctx.erased_mask[slot] != 0u) continue;
                    const uint32_t pidx = (slot < K) ? data_parent_idx(slot) : parity_parent_idx(slot - K);
                    const uint8_t* sp = ctx.shards[slot] + cur_off;
                    if (pidx < 65536u) {
                        if (wire_tail > 0u) [[unlikely]] {
                            pad_tail_to_128(in_pkts_a[cnt16], sp, wire_tail);
                            sp = in_pkts_a[cnt16];
                        }
                        const uint16_t x1 = static_cast<uint16_t>(point(pidx));
                        srcs16[cnt16] = sp;
                        tw16[1][cnt16] = make_tw16_fast(x1);
                        if (e >= 3u) {
                            const uint16_t x2 = tower_square_fast(x1);
                            tw16[2][cnt16] = make_tw16_fast(x2);
                            if (e >= 4u) {
                                tw16[3][cnt16] = make_tw16_fast(tower_mul_fast(x2, x1));
                            }
                        }
                        ++cnt16;
                        if (cnt16 == b_cap) {
                            accum_fewloss_gf16sub(e, s_dsts, srcs16, tw16_ptrs, cnt16, slen, first_batch, false);
                            first_batch = false;
                            cnt16 = 0u;
                        }
                    } else {
                        if (wire_tail > 0u) [[unlikely]] {
                            pad_tail_to_128(in_pkts_b[cnt32], sp, wire_tail);
                            sp = in_pkts_b[cnt32];
                        }
                        const uint32_t x1 = point(pidx);
                        srcs32[cnt32] = sp;
                        w32[0][cnt32] = x1;
                        if (e >= 3u) {
                            const uint32_t x2 = gf_mul(x1, x1);
                            w32[1][cnt32] = x2;
                            if (e >= 4u) w32[2][cnt32] = gf_mul(x2, x1);
                        }
                        ++cnt32;
                        if (cnt32 == b_cap) {
                            accum_xor_batch(s_dsts[0], srcs32, cnt32, slen, first_batch);
                            accum_fewloss_weights(e - 1u, s_dsts + 1, srcs32, w32, cnt32, slen, first_batch);
                            first_batch = false;
                            cnt32 = 0u;
                        }
                    }
                }
                if (cnt16 > 0u) {
                    accum_fewloss_gf16sub(e, s_dsts, srcs16, tw16_ptrs, cnt16, slen, first_batch, false);
                    first_batch = false;
                }
                if (cnt32 > 0u) {
                    accum_xor_batch(s_dsts[0], srcs32, cnt32, slen, first_batch);
                    accum_fewloss_weights(e - 1u, s_dsts + 1, srcs32, w32, cnt32, slen, first_batch);
                    first_batch = false;
                }
                if (first_batch) {
                    for (uint32_t d = 0u; d < out_cnt; ++d) std::memset(sub_out[d], 0, slen);
                } else if (use_stag || tile_128) {
                    apply_gf32_matrix_tile(out_cnt, e, sub_out, s_ptrs, ctx.inv_v, slen);
                } else {
                    apply_gf32_matrix_inplace_4(out_cnt, e, sub_out, s_ptrs, ctx.inv_v, slen);
                }
            }
            return;
        }
    }

    CHEETAH_NOINLINE void dual_lagrange_run_slice_e1(const DualLagCtx& ctx,
                                                     uint32_t slot_begin,
                                                     uint32_t slot_end,
                                                     size_t off,
                                                     size_t len,
                                                     uint8_t* const* out_dsts) const noexcept {
        constexpr uint32_t kBatch = 32u;
        const uint8_t* srcs[kBatch]{};
        bool first_batch = true;
        uint32_t cnt = 0u;
        for (uint32_t slot = slot_begin; slot < slot_end; ++slot) {
            if (ctx.erased_mask[slot] != 0u) continue;
            srcs[cnt++] = ctx.shards[slot] + off;
            if (cnt == kBatch) {
                accum_xor_batch(out_dsts[0], srcs, cnt, len, first_batch);
                first_batch = false;
                cnt = 0u;
            }
        }
        if (cnt > 0u) {
            accum_xor_batch(out_dsts[0], srcs, cnt, len, first_batch);
            first_batch = false;
        }
        if (first_batch) std::memset(out_dsts[0], 0, len);
    }

    CHEETAH_NOINLINE void dual_lagrange_run_slice_gf32(const DualLagCtx& ctx,
                                                       uint32_t slot_begin,
                                                       uint32_t slot_end,
                                                       size_t off,
                                                       size_t len,
                                                       uint8_t* const* out_dsts,
                                                       size_t wire_tail,
                                                       uint8_t (*in_pkts_a)[128]) const noexcept {
        const uint32_t e = ctx.e;
        const uint32_t out_cnt = ctx.out_cnt;
        // General GF(2^32) Lagrange fallback
        constexpr uint32_t kBatch = 16u;
        const uint32_t b_cap = (wire_tail > 0u) ? uint32_t{2u} : kBatch;
        const uint8_t* srcs[kBatch]{};
        uint32_t pts[kBatch]{};
        uint32_t diff_x[4][kBatch]{};
        uint32_t w_u32[4][kBatch]{};
        bool first_batch = true;
        uint32_t cnt = 0u;

        auto flush_batch = [&]() noexcept {
            if (cnt == 0u) return;
            for (uint32_t j = 0u; j < e; ++j) {
                const uint32_t xj = ctx.unk_pts[j];
                for (uint32_t c_i = 0u; c_i < cnt; ++c_i) diff_x[j][c_i] = pts[c_i] ^ xj;
            }
            for (uint32_t mi = 0u; mi < ctx.w_cnt; ++mi) {
                bool init_w = false;
                for (uint32_t mj = 0u; mj < e; ++mj) {
                    if (mj == mi) continue;
                    if (!init_w) {
                        std::memcpy(w_u32[mi], diff_x[mj], static_cast<size_t>(cnt) * sizeof(uint32_t));
                        init_w = true;
                    } else {
                        mul_u32_batch(w_u32[mi], diff_x[mj], cnt);
                    }
                }
                const Tower32Twiddle& td = ctx.tw_inv_den[mi];
                for (uint32_t c_i = 0u; c_i < cnt; ++c_i) {
                    w_u32[mi][c_i] = gf32_mul_const(w_u32[mi][c_i], td);
                }
            }
            if (ctx.use_xor_shortcut) {
                if (kt->loc_ops != nullptr) {
                    alignas(64) r2b32::LinTw32 ltw[3][kBatch];
                    const r2b32::LinTw32* ltw_ptrs[3] = {ltw[0], ltw[1], ltw[2]};
                    for (uint32_t d = 0u; d < ctx.w_cnt; ++d) {
                        for (uint32_t i = 0u; i < cnt; ++i) ltw[d][i] = make_lin_tw32_fast(w_u32[d][i]);
                    }
                    if (e == 2u) {
                        kt->loc_ops->bary32_accum_1_xor_lin(
                            out_dsts[0], out_dsts[1], srcs, ltw[0], cnt, len, first_batch, false);
                    } else if (e == 3u) {
                        kt->loc_ops->bary32_accum_2_lin(
                            out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1], cnt, len, first_batch, false);
                        kt->loc_ops->bary32_xor_accum(out_dsts[2], srcs, cnt, len, first_batch, false);
                    } else {
                        accum_fewloss_lin_precomp(3u, out_dsts, srcs, ltw_ptrs, cnt, len, first_batch, false);
                        kt->loc_ops->bary32_xor_accum(out_dsts[3], srcs, cnt, len, first_batch, false);
                    }
                } else {
                    accum_fewloss_weights(ctx.w_cnt, out_dsts, srcs, w_u32, cnt, len, first_batch);
                    accum_xor_batch(out_dsts[e - 1u], srcs, cnt, len, first_batch);
                }
            } else {
                accum_fewloss_weights(out_cnt, out_dsts, srcs, w_u32, cnt, len, first_batch);
            }
            first_batch = false;
            cnt = 0u;
        };

        for (uint32_t slot = slot_begin; slot < slot_end; ++slot) {
            if (ctx.erased_mask[slot] != 0u) continue;
            const uint32_t pidx = (slot < K) ? data_parent_idx(slot) : parity_parent_idx(slot - K);
            const uint8_t* sp = ctx.shards[slot] + off;
            if (wire_tail > 0u) [[unlikely]] {
                pad_tail_to_128(in_pkts_a[cnt], sp, wire_tail);
                sp = in_pkts_a[cnt];
            }
            srcs[cnt] = sp;
            pts[cnt] = point(pidx);
            ++cnt;
            if (cnt == b_cap) flush_batch();
        }
        flush_batch();
        if (first_batch) {
            for (uint32_t d = 0u; d < out_cnt; ++d) std::memset(out_dsts[d], 0, len);
        } else if (ctx.use_xor_shortcut && e >= 2u) {
            for (uint32_t d = 0u; d < e - 1u; ++d) {
                kt->xor_mem(out_dsts[e - 1u], out_dsts[d], len);
            }
        }
    }

    inline void dual_lagrange_run_slice(const DualLagCtx& ctx,
                                        uint32_t slot_begin,
                                        uint32_t slot_end,
                                        size_t off,
                                        size_t len,
                                        uint8_t* const* out_dsts,
                                        uint8_t* stag_base,
                                        size_t wire_tail = 0u,
                                        uint8_t (*in_pkts_a)[128] = nullptr,
                                        uint8_t (*in_pkts_b)[128] = nullptr) const noexcept {
        if (ctx.e == 1u) {
            dual_lagrange_run_slice_e1(ctx, slot_begin, slot_end, off, len, out_dsts);
        } else if (ctx.use_gf16_vander) {
            dual_lagrange_run_slice_gf16(ctx, slot_begin, slot_end, off, len, out_dsts, stag_base,
                                         wire_tail, in_pkts_a, in_pkts_b);
        } else {
            dual_lagrange_run_slice_gf32(ctx, slot_begin, slot_end, off, len, out_dsts,
                                         wire_tail, in_pkts_a);
        }
    }

    CHEETAH_NOINLINE void dual_lagrange_run_tail(const DualLagCtx& ctx,
                                                 size_t bulk_bytes,
                                                 size_t tail_rem,
                                                 uint8_t* ws_tail_1024) const noexcept {
        if (tail_rem == 0u || ws_tail_1024 == nullptr) return;
        std::memset(ws_tail_1024, 0, size_t{512u});
        auto* out_pkts = reinterpret_cast<uint8_t(*)[128]>(ws_tail_1024);
        auto* in_pkts_a = reinterpret_cast<uint8_t(*)[128]>(ws_tail_1024 + size_t{512u});
        auto* in_pkts_b = reinterpret_cast<uint8_t(*)[128]>(ws_tail_1024 + size_t{768u});
        uint8_t* dst_t[4]{out_pkts[0], out_pkts[1], out_pkts[2], out_pkts[3]};
        dual_lagrange_run_slice(ctx, 0u, N, bulk_bytes, size_t{128u}, dst_t, nullptr,
                                tail_rem, in_pkts_a, in_pkts_b);
        for (uint32_t d = 0u; d < ctx.out_cnt; ++d) {
            unpad_128_to_tail(ctx.shards[ctx.unk_slots[d]] + bulk_bytes, out_pkts[d], tail_rem);
        }
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_dual_lagrange(uint8_t* const* shards,
                                                             const uint8_t* erased_mask,
                                                             DecodeMode mode,
                                                             uint32_t erased_data,
                                                             uint32_t total_erased,
                                                             size_t shard_bytes,
                                                             const WsLayout& ws,
                                                             PinnedThreadPool* pool) const noexcept {
        static_assert(sizeof(DualLagCtx) <= 256u * sizeof(uint32_t), "DualLagCtx fits in loc_scratch");
        uint32_t* scr_mem = (ws.loc_scratch != nullptr) ? ws.loc_scratch : ws.loc_aux;
        if (scr_mem == nullptr) return false;
        DualLagCtx& ctx = *new (static_cast<void*>(scr_mem)) DualLagCtx{};
        dual_lagrange_setup(ctx, shards, erased_mask, mode, erased_data, total_erased);
        if (ctx.out_cnt == 0u) return true;

        uint8_t* tail_scr =
            (ws.loc_roots != nullptr && ws.loc_roots != scr_mem)
                ? reinterpret_cast<uint8_t*>(ws.loc_roots)
                : ws.slabs_base;

        const uint32_t e = ctx.e;
        const uint32_t out_cnt = ctx.out_cnt;
        const uint32_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        const bool direct_s_accum = (e == 1u) || (ctx.use_gf16_vander && out_cnt == e);
        const size_t bulk_bytes =
            (e == 1u || (shard_bytes & size_t{63u}) == 0u) ? shard_bytes : (shard_bytes & ~size_t{127u});
        const size_t tail_rem = shard_bytes - bulk_bytes;
        size_t tile_bytes = direct_s_accum ? size_t{65536u} : size_t{1024u};
        if (n_threads > 1u && bulk_bytes >= size_t{4096u}) {
            const size_t par_tile = std::max<size_t>(
                size_t{4096u}, ((bulk_bytes / static_cast<size_t>(n_threads)) & ~size_t(127u)));
            tile_bytes = std::min<size_t>(tile_bytes, par_tile);
        }
        tile_bytes = (bulk_bytes > 0u) ? std::min<size_t>(tile_bytes, bulk_bytes) : size_t{128u};
        const size_t n_tiles = (bulk_bytes > 0u) ? ceil_div_sz(bulk_bytes, tile_bytes) : size_t{0u};
        const size_t ws_slab_total = ws.num_slabs * size_t{2u} * ws.slab_bytes;

        if (n_threads > 1u && n_tiles >= n_threads) {
            const size_t stag_per_t = size_t{64u} + static_cast<size_t>(e) * (tile_bytes + size_t{128u});
            const bool can_stag_mt = ctx.use_gf16_vander && ws.slabs_base != nullptr &&
                                     static_cast<size_t>(n_threads) * stag_per_t <= ws_slab_total;
            if (!r2b32_pool_dispatch_chunks(
                    pool, n_tiles, [&](const ThreadContext& tctx, size_t tb, size_t te) noexcept {
                        uint8_t* stag = can_stag_mt
                                            ? (ws.slabs_base + static_cast<size_t>(tctx.global_tid) * stag_per_t)
                                            : nullptr;
                        for (size_t ti = tb; ti < te; ++ti) {
                            const size_t off = ti * tile_bytes;
                            const size_t len = std::min<size_t>(tile_bytes, bulk_bytes - off);
                            uint8_t* dst_t[4]{};
                            for (uint32_t d = 0u; d < out_cnt; ++d) dst_t[d] = shards[ctx.unk_slots[d]] + off;
                            dual_lagrange_run_slice(ctx, 0u, N, off, len, dst_t, stag);
                        }
                    })) {
                return false;
            }
            dual_lagrange_run_tail(ctx, bulk_bytes, tail_rem, tail_scr);
            return true;
        }

        if (!decode_dual_lagrange_worker_tiles(ctx, shards, bulk_bytes, tile_bytes, n_tiles,
                                               ws.slabs_base, ws_slab_total, n_threads, pool)) {
            return false;
        }
        dual_lagrange_run_tail(ctx, bulk_bytes, tail_rem, tail_scr);
        return true;
    }

    struct DualLagWorkArgs {
        const Impl* self;
        const DualLagCtx* ctx;
        uint8_t* slabs_base;
        size_t off;
        size_t len;
        size_t slot_stride;
        size_t per_worker;
        size_t workers;
    };

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_dual_lag_workers_mt(const DualLagCtx& ctx,
                                                                     uint8_t* slabs_base,
                                                                     size_t off,
                                                                     size_t len,
                                                                     size_t slot_stride,
                                                                     size_t per_worker,
                                                                     size_t workers,
                                                                     PinnedThreadPool* pool) const noexcept {
        const DualLagWorkArgs dw{this, &ctx, slabs_base, off, len, slot_stride, per_worker, workers};
        return r2b32_pool_dispatch_chunks(
            pool, workers, [&dw](const ThreadContext&, size_t wb, size_t we) noexcept {
                const uint32_t N_tot = dw.self->N;
                const uint32_t out_cnt = dw.ctx->out_cnt;
                for (size_t wid = wb; wid < we; ++wid) {
                    const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(N_tot) * wid) / dw.workers);
                    const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(N_tot) * (wid + 1u)) / dw.workers);
                    uint8_t* priv = dw.slabs_base + wid * dw.per_worker;
                    uint8_t* pdst[4]{};
                    for (uint32_t d = 0u; d < out_cnt; ++d) pdst[d] = priv + d * dw.slot_stride;
                    dw.self->dual_lagrange_run_slice(*dw.ctx, sb, se, dw.off, dw.len, pdst, nullptr);
                }
            });
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_dual_lagrange_worker_tiles(const DualLagCtx& ctx,
                                                                          uint8_t* const* shards,
                                                                          size_t bulk_bytes,
                                                                          size_t tile_bytes,
                                                                          size_t n_tiles,
                                                                          uint8_t* slabs_base,
                                                                          size_t ws_slab_total,
                                                                          uint32_t n_threads,
                                                                          PinnedThreadPool* pool) const noexcept {
        const uint32_t e = ctx.e;
        const uint32_t out_cnt = ctx.out_cnt;
        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * tile_bytes;
            const size_t len = std::min<size_t>(tile_bytes, bulk_bytes - off);
            const size_t slot_stride = (len + 63u) & ~size_t(63u);
            const size_t per_worker = static_cast<size_t>(out_cnt) * slot_stride;
            size_t workers = 1u;
            if (n_threads > 1u && per_worker > 0u && slabs_base != nullptr) {
                workers = std::min<size_t>({
                    static_cast<size_t>(n_threads),
                    ws_slab_total / per_worker,
                    static_cast<size_t>(N / 256u)
                });
            }
            if (workers <= 1u) {
                uint8_t* dst_t[4]{};
                for (uint32_t d = 0u; d < out_cnt; ++d) dst_t[d] = shards[ctx.unk_slots[d]] + off;
                const size_t stag_need = size_t{64u} + static_cast<size_t>(e) * (len + size_t{128u});
                uint8_t* stag = (ctx.use_gf16_vander && slabs_base != nullptr && stag_need <= ws_slab_total)
                                    ? slabs_base
                                    : nullptr;
                dual_lagrange_run_slice(ctx, 0u, N, off, len, dst_t, stag);
            } else {
                if (!dispatch_dual_lag_workers_mt(ctx, slabs_base, off, len, slot_stride, per_worker,
                                                  workers, pool)) {
                    return false;
                }
                for (uint32_t d = 0u; d < out_cnt; ++d) {
                    uint8_t* dst = shards[ctx.unk_slots[d]] + off;
                    kt->copy_mem(dst, slabs_base + d * slot_stride, len);
                    for (size_t wid = 1u; wid < workers; ++wid) {
                        kt->xor_mem(dst, slabs_base + wid * per_worker + d * slot_stride, len);
                    }
                }
            }
        }
        return true;
    }

    struct BarySubCtx {
        uint8_t* const* shards = nullptr;
        const uint8_t* erased_mask = nullptr;
        const uint32_t* erased_data_slots = nullptr;
        uint32_t e = 0u;
        uint32_t k_sub = 0u;
        uint32_t c_t = 0u;
        uint16_t y16[4]{};
        uint32_t q_slots[4]{};
        uint32_t q_pts[4]{};
        uint32_t inv_b[4][16]{};
    };

    struct BaryGenCtx {
        uint8_t* const* shards = nullptr;
        const uint8_t* erased_mask = nullptr;
        const uint32_t* erased_data_slots = nullptr;
        uint32_t e = 0u;
        uint32_t q_slots[4]{};
        uint32_t m_pts[4]{};
        uint32_t q_pts[4]{};
        Tower32Twiddle tw_wi[4]{};
    };

    CHEETAH_NOINLINE void bary_sub_run_slice(const BarySubCtx& ctx,
                                             uint32_t kb,
                                             uint32_t ke,
                                             bool include_q,
                                             size_t off,
                                             size_t len,
                                             uint8_t* const* out_dsts,
                                             uint8_t* stag_base,
                                             size_t wire_tail = 0u,
                                             uint8_t (*in_pkts)[128] = nullptr) const noexcept {
        const uint32_t e = ctx.e;
        const bool use_stag = (stag_base != nullptr);
        uint8_t* h_dsts[4]{};
        const uint8_t* h_ptrs[4]{};
        for (uint32_t r = 0u; r < e; ++r) {
            h_dsts[r] = use_stag
                            ? (stag_base + size_t{64u} + static_cast<size_t>(r) * (len + size_t{128u}))
                            : out_dsts[r];
            h_ptrs[r] = h_dsts[r];
        }
        constexpr uint32_t kBatch = 16u;
        const uint32_t b_cap = (wire_tail > 0u) ? uint32_t{2u} : kBatch;
        const uint8_t* srcs[kBatch]{};
        uint16_t z16[kBatch]{};
        uint16_t st16[kBatch]{};
        TowerTwiddle tw16[4][kBatch];
        const TowerTwiddle* tw16_ptrs[4] = {tw16[0], tw16[1], tw16[2], tw16[3]};
        bool first_batch = true;
        uint32_t cnt = 0u;

        auto flush_gf16 = [&]() noexcept {
            if (cnt == 0u) return;
            for (uint32_t r = 0u; r < e; ++r) {
                const uint16_t yr = ctx.y16[r];
                for (uint32_t i = 0u; i < cnt; ++i) {
                    const uint16_t inv_d = tower_inv_fast(static_cast<uint16_t>(yr ^ z16[i]));
                    tw16[r][i] = make_tw16_fast(tower_mul_fast(st16[i], inv_d));
                }
            }
            accum_fewloss_gf16sub(e, h_dsts, srcs, tw16_ptrs, cnt, len, first_batch, false);
            first_batch = false;
            cnt = 0u;
        };

        const uint32_t ke_sub = std::min<uint32_t>(ke, ctx.k_sub);
        uint32_t cached_blk = UINT32_MAX;
        uint16_t cached_st16 = 0u;
        for (uint32_t j = kb; j < ke_sub; ++j) {
            if (ctx.erased_mask[j] != 0u) continue;
            const uint32_t pidx = T + j;
            const uint32_t blk = pidx >> t_dim;
            if (blk != cached_blk) {
                cached_blk = blk;
                cached_st16 = static_cast<uint16_t>(eval_s_subspace(t_dim, pidx));
            }
            const uint8_t* sp = ctx.shards[j] + off;
            if (wire_tail > 0u) [[unlikely]] {
                pad_tail_to_128(in_pkts[cnt], sp, wire_tail);
                sp = in_pkts[cnt];
            }
            srcs[cnt] = sp;
            z16[cnt] = static_cast<uint16_t>(point(pidx));
            st16[cnt] = cached_st16;
            ++cnt;
            if (cnt == b_cap) flush_gf16();
        }
        flush_gf16();

        const uint32_t kb_hi = std::max<uint32_t>(kb, ctx.k_sub);
        if (kb_hi < ke) {
            uint32_t z32[kBatch]{};
            uint32_t st32[kBatch]{};
            uint32_t den32[4 * kBatch]{};
            uint32_t inv32[4 * kBatch]{};
            uint32_t w32[4][kBatch]{};
            uint32_t cached_blk32 = UINT32_MAX;
            uint32_t cached_st32 = 0u;
            auto flush_gf32 = [&]() noexcept {
                if (cnt == 0u) return;
                for (uint32_t r = 0u; r < e; ++r) {
                    const uint32_t yr = ctx.q_pts[r];
                    uint32_t* dr = den32 + static_cast<size_t>(r) * cnt;
                    for (uint32_t i = 0u; i < cnt; ++i) dr[i] = yr ^ z32[i];
                }
                montgomery_batch_inv(den32, inv32, e * cnt);
                for (uint32_t r = 0u; r < e; ++r) {
                    const uint32_t* ir = inv32 + static_cast<size_t>(r) * cnt;
                    std::memcpy(w32[r], ir, static_cast<size_t>(cnt) * sizeof(uint32_t));
                    mul_u32_batch(w32[r], st32, cnt);
                }
                accum_fewloss_weights(e, h_dsts, srcs, w32, cnt, len, first_batch);
                first_batch = false;
                cnt = 0u;
            };
            for (uint32_t j = kb_hi; j < ke; ++j) {
                if (ctx.erased_mask[j] != 0u) continue;
                const uint32_t pidx = T + j;
                const uint32_t blk = pidx >> t_dim;
                if (blk != cached_blk32) {
                    cached_blk32 = blk;
                    cached_st32 = eval_s_subspace(t_dim, pidx);
                }
                const uint8_t* sp = ctx.shards[j] + off;
                if (wire_tail > 0u) [[unlikely]] {
                    pad_tail_to_128(in_pkts[cnt], sp, wire_tail);
                    sp = in_pkts[cnt];
                }
                srcs[cnt] = sp;
                z32[cnt] = point(pidx);
                st32[cnt] = cached_st32;
                ++cnt;
                if (cnt == b_cap) flush_gf32();
            }
            flush_gf32();
        }

        if (include_q) {
            if (first_batch) {
                for (uint32_t r = 0u; r < e; ++r) std::memset(h_dsts[r], 0, len);
                first_batch = false;
            }
            const Tower32Twiddle tw_ct = make_tower32_twiddle(ctx.c_t, alpha, beta);
            for (uint32_t r = 0u; r < e; ++r) {
                const uint8_t* p_ptr = ctx.shards[K + ctx.q_slots[r]] + off;
                if (wire_tail > 0u) [[unlikely]] {
                    pad_tail_to_128(in_pkts[0], p_ptr, wire_tail);
                    p_ptr = in_pkts[0];
                }
                if (ctx.c_t == 1u) {
                    kt->xor_mem(h_dsts[r], p_ptr, len);
                } else {
                    kt->tower32_r2_fwd_lo_only(h_dsts[r], p_ptr, tw_ct, len);
                }
            }
        }
        if (first_batch) {
            for (uint32_t d = 0u; d < e; ++d) std::memset(out_dsts[d], 0, len);
        } else if (use_stag) {
            apply_gf32_matrix_tile(e, e, out_dsts, h_ptrs, ctx.inv_b, len);
        } else {
            apply_gf32_matrix_inplace_4(e, e, out_dsts, h_ptrs, ctx.inv_b, len);
        }
    }

    CHEETAH_NOINLINE void bary_sub_run_tail(const BarySubCtx& ctx,
                                            size_t bulk_bytes,
                                            size_t tail_rem,
                                            uint8_t* ws_tail_768) const noexcept {
        if (tail_rem == 0u || ws_tail_768 == nullptr) return;
        std::memset(ws_tail_768, 0, size_t{512u});
        auto* out_pkts = reinterpret_cast<uint8_t(*)[128]>(ws_tail_768);
        auto* in_pkts = reinterpret_cast<uint8_t(*)[128]>(ws_tail_768 + size_t{512u});
        uint8_t* dst_t[4]{out_pkts[0], out_pkts[1], out_pkts[2], out_pkts[3]};
        bary_sub_run_slice(ctx, 0u, K, true, bulk_bytes, size_t{128u}, dst_t, nullptr,
                           tail_rem, in_pkts);
        for (uint32_t d = 0u; d < ctx.e; ++d) {
            unpad_128_to_tail(ctx.shards[ctx.erased_data_slots[d]] + bulk_bytes, out_pkts[d], tail_rem);
        }
    }

    CHEETAH_NOINLINE void bary_gen_run_slice(const BaryGenCtx& ctx,
                                             uint32_t kb,
                                             uint32_t ke,
                                             bool include_q,
                                             size_t off,
                                             size_t len,
                                             uint8_t* const* out_dsts,
                                             uint8_t (*in_pkts)[128] = nullptr,
                                             size_t wire_tail = 0u) const noexcept {
        const uint32_t e = ctx.e;
        constexpr uint32_t kBatch = 16u;
        const uint32_t b_cap = (wire_tail > 0u) ? uint32_t{8u} : kBatch;
        const uint8_t* srcs[kBatch]{};
        uint32_t pts[kBatch]{};
        uint32_t dens[kBatch]{};
        uint32_t inv_dens[kBatch]{};
        uint32_t tmp_q[kBatch]{};
        uint32_t w_u32[4][kBatch]{};
        bool first_batch = true;
        uint32_t cnt = 0u;
        uint32_t cached_blk = UINT32_MAX;
        uint32_t cached_wb = 0u;

        auto flush_batch = [&]() noexcept {
            if (cnt == 0u) return;
            montgomery_batch_inv(dens, inv_dens, cnt);
            for (uint32_t mi = 0u; mi < e; ++mi) {
                const Tower32Twiddle& twi = ctx.tw_wi[mi];
                for (uint32_t c_i = 0u; c_i < cnt; ++c_i) {
                    w_u32[mi][c_i] = gf32_mul_const(inv_dens[c_i], twi);
                }
                for (uint32_t mj = 0u; mj < e; ++mj) {
                    if (mj == mi) continue;
                    const uint32_t xm = ctx.m_pts[mj];
                    for (uint32_t c_i = 0u; c_i < cnt; ++c_i) tmp_q[c_i] = pts[c_i] ^ xm;
                    mul_u32_batch(w_u32[mi], tmp_q, cnt);
                }
            }
            accum_fewloss_weights(e, out_dsts, srcs, w_u32, cnt, len, first_batch);
            first_batch = false;
            cnt = 0u;
        };

        auto flush_data_batch = [&]() noexcept {
            if (cnt == 0u) return;
            for (uint32_t ql = 0u; ql < e; ++ql) {
                const uint32_t xq = ctx.q_pts[ql];
                for (uint32_t c_i = 0u; c_i < cnt; ++c_i) tmp_q[c_i] = pts[c_i] ^ xq;
                mul_u32_batch(dens, tmp_q, cnt);
            }
            flush_batch();
        };

        for (uint32_t j = kb; j < ke; ++j) {
            if (ctx.erased_mask[j] != 0u) continue;
            const uint32_t pidx = data_parent_idx(j);
            const uint32_t xj = point(pidx);
            uint32_t wb = 0u;
            if (profile == PhiLCH32Profile::LowRate) {
                wb = c[t_dim];
            } else {
                const uint32_t blk = pidx >> t_dim;
                if (blk != cached_blk) {
                    cached_blk = blk;
                    cached_wb = closed_form_wb_deriv_data(pidx);
                }
                wb = cached_wb;
            }
            const uint8_t* sp = ctx.shards[j] + off;
            if (wire_tail > 0u) [[unlikely]] {
                pad_tail_to_128(in_pkts[cnt], sp, wire_tail);
                sp = in_pkts[cnt];
            }
            srcs[cnt] = sp;
            pts[cnt] = xj;
            dens[cnt] = wb;
            ++cnt;
            if (cnt == b_cap) flush_data_batch();
        }
        flush_data_batch();

        if (include_q) {
            for (uint32_t ql = 0u; ql < e; ++ql) {
                const uint32_t pj = ctx.q_slots[ql];
                const uint32_t pidx = parity_parent_idx(pj);
                const uint32_t xq = ctx.q_pts[ql];
                uint32_t dval = closed_form_wb_val_parity(pidx);
                for (uint32_t qo = 0u; qo < e; ++qo) {
                    if (qo != ql) dval = gf_mul(dval, xq ^ ctx.q_pts[qo]);
                }
                const uint8_t* sp = ctx.shards[K + pj] + off;
                if (wire_tail > 0u) [[unlikely]] {
                    pad_tail_to_128(in_pkts[cnt], sp, wire_tail);
                    sp = in_pkts[cnt];
                }
                srcs[cnt] = sp;
                pts[cnt] = xq;
                dens[cnt] = dval;
                ++cnt;
            }
            flush_batch();
        }
        if (first_batch) {
            for (uint32_t d = 0u; d < e; ++d) std::memset(out_dsts[d], 0, len);
        }
    }

    CHEETAH_NOINLINE void bary_gen_run_tail(const BaryGenCtx& ctx,
                                            size_t bulk_bytes,
                                            size_t tr_bytes) const noexcept {
        if (tr_bytes == 0u) return;
        alignas(64) uint8_t out_pkts[4][128]{};
        alignas(64) uint8_t in_pkts[8][128];
        uint8_t* dst_t[4]{out_pkts[0], out_pkts[1], out_pkts[2], out_pkts[3]};
        bary_gen_run_slice(ctx, 0u, K, true, bulk_bytes, size_t{128u}, dst_t, in_pkts, tr_bytes);
        for (uint32_t d = 0u; d < ctx.e; ++d) {
            unpad_128_to_tail(ctx.shards[ctx.erased_data_slots[d]] + bulk_bytes, out_pkts[d], tr_bytes);
        }
    }

    CHEETAH_NOINLINE void bary_sub_setup(BarySubCtx& ctx,
                                         uint8_t* const* shards,
                                         const uint8_t* erased_mask,
                                         const uint32_t* erased_data_slots,
                                         uint32_t e) const noexcept {
        ctx.shards = shards;
        ctx.erased_mask = erased_mask;
        ctx.erased_data_slots = erased_data_slots;
        ctx.e = e;
        ctx.k_sub = std::min<uint32_t>(K, 65536u - T);
        ctx.c_t = c[t_dim];
        uint32_t q_found = 0u;
        for (uint32_t j = 0u; j < M && q_found < e; ++j) {
            if (erased_mask[K + j] == 0u) ctx.q_slots[q_found++] = j;
        }
        uint32_t m_pts[4]{};
        uint32_t st_m[4]{};
        for (uint32_t mi = 0u; mi < e; ++mi) {
            const uint32_t pidx = data_parent_idx(erased_data_slots[mi]);
            m_pts[mi] = point(pidx);
            st_m[mi] = eval_s_subspace(t_dim, pidx);
        }
        for (uint32_t ql = 0u; ql < e; ++ql) {
            ctx.q_pts[ql] = point(parity_parent_idx(ctx.q_slots[ql]));
            ctx.y16[ql] = static_cast<uint16_t>(ctx.q_pts[ql]);
        }
        uint32_t full_inv[16][16]{};
        invert_scaled_cauchy_gf32(e, ctx.q_pts, m_pts, st_m, full_inv);
        for (uint32_t r = 0u; r < e; ++r) {
            std::memcpy(ctx.inv_b[r], full_inv[r], sizeof(ctx.inv_b[r]));
        }
    }

    CHEETAH_NOINLINE void bary_gen_setup(BaryGenCtx& ctx,
                                         uint8_t* const* shards,
                                         const uint8_t* erased_mask,
                                         const uint32_t* erased_data_slots,
                                         uint32_t e) const noexcept {
        ctx.shards = shards;
        ctx.erased_mask = erased_mask;
        ctx.erased_data_slots = erased_data_slots;
        ctx.e = e;
        uint32_t q_found = 0u;
        for (uint32_t j = 0u; j < M && q_found < e; ++j) {
            if (erased_mask[K + j] == 0u) ctx.q_slots[q_found++] = j;
        }
        for (uint32_t mi = 0u; mi < e; ++mi) {
            ctx.m_pts[mi] = point(data_parent_idx(erased_data_slots[mi]));
        }
        for (uint32_t ql = 0u; ql < e; ++ql) {
            ctx.q_pts[ql] = point(parity_parent_idx(ctx.q_slots[ql]));
        }
        for (uint32_t mi = 0u; mi < e; ++mi) {
            const uint32_t pidx = data_parent_idx(erased_data_slots[mi]);
            const uint32_t xm = ctx.m_pts[mi];
            uint32_t num = closed_form_wb_deriv_data(pidx);
            for (uint32_t ql = 0u; ql < e; ++ql) num = gf_mul(num, xm ^ ctx.q_pts[ql]);
            uint32_t den = 1u;
            for (uint32_t mj = 0u; mj < e; ++mj) {
                if (mj != mi) den = gf_mul(den, xm ^ ctx.m_pts[mj]);
            }
            ctx.tw_wi[mi] = make_tower32_twiddle(gf_div(num, den), alpha, beta);
        }
    }

    struct BarySubDispArgs {
        const Impl* self;
        const BarySubCtx* ctx;
        uint8_t* const* shards;
        const uint32_t* erased_data_slots;
        uint8_t* slabs_base;
        size_t bulk_or_off;
        size_t tile_or_len;
        size_t stride_or_stag;
        size_t per_w_or_workers;
        uint32_t e;
        bool can_stag;
    };

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_bary_sub16_tiles_mt(const BarySubCtx& ctx,
                                                                     uint8_t* const* shards,
                                                                     const uint32_t* erased_data_slots,
                                                                     uint32_t e,
                                                                     size_t bulk_bytes,
                                                                     size_t tile_bytes,
                                                                     size_t n_tiles,
                                                                     uint8_t* slabs_base,
                                                                     size_t ws_slab_total,
                                                                     uint32_t n_threads,
                                                                     PinnedThreadPool* pool) const noexcept {
        const size_t stag_per_t = size_t{64u} + static_cast<size_t>(e) * (tile_bytes + size_t{128u});
        const bool can_stag_mt = (slabs_base != nullptr) &&
                                 static_cast<size_t>(n_threads) * stag_per_t <= ws_slab_total;
        const BarySubDispArgs ba{
            this, &ctx, shards, erased_data_slots, slabs_base,
            bulk_bytes, tile_bytes, stag_per_t, 0u, e, can_stag_mt
        };
        return r2b32_pool_dispatch_chunks(
            pool, n_tiles, [&ba](const ThreadContext& tctx, size_t tb, size_t te) noexcept {
                uint8_t* stag = ba.can_stag
                                    ? (ba.slabs_base + static_cast<size_t>(tctx.global_tid) * ba.stride_or_stag)
                                    : nullptr;
                for (size_t ti = tb; ti < te; ++ti) {
                    const size_t off = ti * ba.tile_or_len;
                    const size_t len = std::min<size_t>(ba.tile_or_len, ba.bulk_or_off - off);
                    uint8_t* dst_t[4]{};
                    for (uint32_t d = 0u; d < ba.e; ++d) dst_t[d] = ba.shards[ba.erased_data_slots[d]] + off;
                    ba.self->bary_sub_run_slice(*ba.ctx, 0u, ba.self->K, true, off, len, dst_t, stag);
                }
            });
    }

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_bary_sub16_workers_mt(const BarySubCtx& ctx,
                                                                       uint32_t e,
                                                                       uint8_t* slabs_base,
                                                                       size_t off,
                                                                       size_t len,
                                                                       size_t slot_stride,
                                                                       size_t per_worker,
                                                                       size_t workers,
                                                                       PinnedThreadPool* pool) const noexcept {
        const BarySubDispArgs ba{
            this, &ctx, nullptr, nullptr, slabs_base,
            off, len, slot_stride, per_worker, e, false
        };
        return r2b32_pool_dispatch_chunks(
            pool, workers, [&ba, workers](const ThreadContext&, size_t wb, size_t we) noexcept {
                const uint32_t K_tot = ba.self->K;
                for (size_t wid = wb; wid < we; ++wid) {
                    const uint32_t kb = static_cast<uint32_t>((static_cast<uint64_t>(K_tot) * wid) / workers);
                    const uint32_t ke = static_cast<uint32_t>((static_cast<uint64_t>(K_tot) * (wid + 1u)) / workers);
                    uint8_t* priv = ba.slabs_base + wid * ba.per_w_or_workers;
                    uint8_t* pdst[4]{};
                    for (uint32_t d = 0u; d < ba.e; ++d) pdst[d] = priv + d * ba.stride_or_stag;
                    ba.self->bary_sub_run_slice(*ba.ctx, kb, ke, wid == 0u, ba.bulk_or_off,
                                                ba.tile_or_len, pdst, nullptr);
                }
            });
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_barycentric_sub16(uint8_t* const* shards,
                                                                 const uint8_t* erased_mask,
                                                                 const uint32_t* erased_data_slots,
                                                                 uint32_t e,
                                                                 size_t bulk_bytes,
                                                                 size_t tail_rem,
                                                                 const WsLayout& ws,
                                                                 PinnedThreadPool* pool) const noexcept {
        const uint32_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        const size_t ws_slab_total = ws.num_slabs * size_t{2u} * ws.slab_bytes;
        static_assert(sizeof(BarySubCtx) <= 256u * sizeof(uint32_t), "BarySubCtx fits in loc_scratch");
        if (ws.loc_scratch == nullptr) return false;
        BarySubCtx& ctx = *new (static_cast<void*>(ws.loc_scratch)) BarySubCtx{};
        bary_sub_setup(ctx, shards, erased_mask, erased_data_slots, e);
        uint8_t* tail_scr =
            (ws.loc_roots != nullptr && ws.loc_roots != ws.loc_scratch)
                ? reinterpret_cast<uint8_t*>(ws.loc_roots)
                : ws.slabs_base;

        size_t tile_bytes = size_t{65536u};
        if (n_threads > 1u && bulk_bytes >= size_t{4096u}) {
            const size_t par_tile = std::max<size_t>(
                size_t{4096u}, ((bulk_bytes / static_cast<size_t>(n_threads)) & ~size_t(127u)));
            tile_bytes = std::min<size_t>(tile_bytes, par_tile);
        }
        tile_bytes = (bulk_bytes > 0u) ? std::min<size_t>(tile_bytes, bulk_bytes) : size_t{128u};
        const size_t n_tiles = (bulk_bytes > 0u) ? ceil_div_sz(bulk_bytes, tile_bytes) : size_t{0u};

        if (n_threads > 1u && n_tiles >= n_threads) {
            if (!dispatch_bary_sub16_tiles_mt(ctx, shards, erased_data_slots, e, bulk_bytes,
                                              tile_bytes, n_tiles, ws.slabs_base, ws_slab_total,
                                              n_threads, pool)) {
                return false;
            }
            bary_sub_run_tail(ctx, bulk_bytes, tail_rem, tail_scr);
            return true;
        }
        if (!run_bary_sub16_tiles_loop(ctx, shards, erased_data_slots, e, bulk_bytes,
                                       tile_bytes, n_tiles, ws.slabs_base, ws_slab_total,
                                       n_threads, pool)) {
            return false;
        }
        bary_sub_run_tail(ctx, bulk_bytes, tail_rem, tail_scr);
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_bary_sub16_tiles_loop(const BarySubCtx& ctx,
                                                                  uint8_t* const* shards,
                                                                  const uint32_t* erased_data_slots,
                                                                  uint32_t e,
                                                                  size_t bulk_bytes,
                                                                  size_t tile_bytes,
                                                                  size_t n_tiles,
                                                                  uint8_t* slabs_base,
                                                                  size_t ws_slab_total,
                                                                  uint32_t n_threads,
                                                                  PinnedThreadPool* pool) const noexcept {
        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * tile_bytes;
            const size_t len = std::min<size_t>(tile_bytes, bulk_bytes - off);
            const size_t slot_stride = (len + 63u) & ~size_t(63u);
            const size_t per_worker = static_cast<size_t>(e) * slot_stride;
            size_t workers = 1u;
            if (n_threads > 1u && per_worker > 0u && slabs_base != nullptr) {
                workers = std::min<size_t>({
                    static_cast<size_t>(n_threads),
                    ws_slab_total / per_worker,
                    static_cast<size_t>(K / 256u)
                });
            }
            if (workers <= 1u) {
                uint8_t* dst_t[4]{};
                for (uint32_t d = 0u; d < e; ++d) dst_t[d] = shards[erased_data_slots[d]] + off;
                const size_t stag_need = size_t{64u} + static_cast<size_t>(e) * (len + size_t{128u});
                uint8_t* stag = (slabs_base != nullptr && stag_need <= ws_slab_total)
                                    ? slabs_base
                                    : nullptr;
                bary_sub_run_slice(ctx, 0u, K, true, off, len, dst_t, stag);
            } else {
                if (!dispatch_bary_sub16_workers_mt(ctx, e, slabs_base, off, len, slot_stride,
                                                    per_worker, workers, pool)) {
                    return false;
                }
                for (uint32_t d = 0u; d < e; ++d) {
                    uint8_t* dst = shards[erased_data_slots[d]] + off;
                    kt->copy_mem(dst, slabs_base + d * slot_stride, len);
                    for (size_t wid = 1u; wid < workers; ++wid) {
                        kt->xor_mem(dst, slabs_base + wid * per_worker + d * slot_stride, len);
                    }
                }
            }
        }
        return true;
    }

    struct BaryGenDispArgs {
        const Impl* self;
        const BaryGenCtx* gctx;
        uint8_t* const* shards;
        const uint32_t* erased_data_slots;
        uint8_t* slabs_base;
        size_t bulk_or_off;
        size_t len;
        size_t slot_stride;
        size_t per_worker;
        size_t workers;
        uint32_t e;
    };

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_bary_gen32_tiles_mt(const BaryGenCtx& gctx,
                                                                     uint8_t* const* shards,
                                                                     const uint32_t* erased_data_slots,
                                                                     uint32_t e,
                                                                     size_t bulk_bytes,
                                                                     size_t n_tiles,
                                                                     PinnedThreadPool* pool) const noexcept {
        const BaryGenDispArgs ga{
            this, &gctx, shards, erased_data_slots, nullptr, bulk_bytes, 4096u, 0u, 0u, 0u, e
        };
        return r2b32_pool_dispatch_chunks(
            pool, n_tiles, [&ga](const ThreadContext&, size_t tb, size_t te) noexcept {
                for (size_t ti = tb; ti < te; ++ti) {
                    const size_t off = ti * size_t{4096u};
                    const size_t len = std::min<size_t>(size_t{4096u}, ga.bulk_or_off - off);
                    uint8_t* dst_t[4]{};
                    for (uint32_t d = 0u; d < ga.e; ++d) dst_t[d] = ga.shards[ga.erased_data_slots[d]] + off;
                    ga.self->bary_gen_run_slice(*ga.gctx, 0u, ga.self->K, true, off, len, dst_t);
                }
            });
    }

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_bary_gen32_workers_mt(const BaryGenCtx& gctx,
                                                                       uint32_t e,
                                                                       uint8_t* slabs_base,
                                                                       size_t off,
                                                                       size_t len,
                                                                       size_t slot_stride,
                                                                       size_t per_worker,
                                                                       size_t workers,
                                                                       PinnedThreadPool* pool) const noexcept {
        const BaryGenDispArgs ga{
            this, &gctx, nullptr, nullptr, slabs_base, off, len, slot_stride, per_worker, workers, e
        };
        return r2b32_pool_dispatch_chunks(
            pool, workers, [&ga](const ThreadContext&, size_t wb, size_t we) noexcept {
                const uint32_t K_tot = ga.self->K;
                for (size_t wid = wb; wid < we; ++wid) {
                    const uint32_t kb = static_cast<uint32_t>((static_cast<uint64_t>(K_tot) * wid) / ga.workers);
                    const uint32_t ke = static_cast<uint32_t>((static_cast<uint64_t>(K_tot) * (wid + 1u)) / ga.workers);
                    uint8_t* priv = ga.slabs_base + wid * ga.per_worker;
                    uint8_t* pdst[4]{};
                    for (uint32_t d = 0u; d < ga.e; ++d) pdst[d] = priv + d * ga.slot_stride;
                    ga.self->bary_gen_run_slice(*ga.gctx, kb, ke, wid == 0u, ga.bulk_or_off,
                                                ga.len, pdst);
                }
            });
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_barycentric_gen32(uint8_t* const* shards,
                                                                 const uint8_t* erased_mask,
                                                                 const uint32_t* erased_data_slots,
                                                                 uint32_t e,
                                                                 size_t bulk_bytes,
                                                                 size_t tail_rem,
                                                                 const WsLayout& ws,
                                                                 PinnedThreadPool* pool) const noexcept {
        const uint32_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        const size_t ws_slab_total = ws.num_slabs * size_t{2u} * ws.slab_bytes;
        static_assert(sizeof(BaryGenCtx) <= 256u * sizeof(uint32_t), "BaryGenCtx fits in loc_roots");
        if (ws.loc_roots == nullptr) return false;
        BaryGenCtx& gctx = *new (static_cast<void*>(ws.loc_roots)) BaryGenCtx{};
        bary_gen_setup(gctx, shards, erased_mask, erased_data_slots, e);

        constexpr size_t kBaryTile = 4096u;
        const size_t n_tiles = (bulk_bytes > 0u) ? ceil_div_sz(bulk_bytes, kBaryTile) : size_t{0u};
        if (n_threads > 1u && n_tiles >= n_threads) {
            if (!dispatch_bary_gen32_tiles_mt(gctx, shards, erased_data_slots, e, bulk_bytes, n_tiles, pool)) {
                return false;
            }
            bary_gen_run_tail(gctx, bulk_bytes, tail_rem);
            return true;
        }

        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * kBaryTile;
            const size_t len = std::min<size_t>(kBaryTile, bulk_bytes - off);
            const size_t slot_stride = (len + 63u) & ~size_t(63u);
            const size_t per_worker = static_cast<size_t>(e) * slot_stride;
            size_t workers = 1u;
            if (n_threads > 1u && per_worker > 0u && ws.slabs_base != nullptr) {
                workers = std::min<size_t>({
                    static_cast<size_t>(n_threads),
                    ws_slab_total / per_worker,
                    static_cast<size_t>(K / 256u)
                });
            }
            if (workers <= 1u) {
                uint8_t* dst_t[4]{};
                for (uint32_t d = 0u; d < e; ++d) dst_t[d] = shards[erased_data_slots[d]] + off;
                bary_gen_run_slice(gctx, 0u, K, true, off, len, dst_t);
            } else {
                if (!dispatch_bary_gen32_workers_mt(gctx, e, ws.slabs_base, off, len, slot_stride,
                                                    per_worker, workers, pool)) {
                    return false;
                }
                for (uint32_t d = 0u; d < e; ++d) {
                    uint8_t* dst = shards[erased_data_slots[d]] + off;
                    kt->copy_mem(dst, ws.slabs_base + d * slot_stride, len);
                    for (size_t wid = 1u; wid < workers; ++wid) {
                        kt->xor_mem(dst, ws.slabs_base + wid * per_worker + d * slot_stride, len);
                    }
                }
            }
        }
        bary_gen_run_tail(gctx, bulk_bytes, tail_rem);
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_barycentric(uint8_t* const* shards,
                                                           const uint8_t* erased_mask,
                                                           const uint32_t* erased_data_slots,
                                                           uint32_t e,
                                                           size_t shard_bytes,
                                                           const WsLayout& ws,
                                                           PinnedThreadPool* pool) const noexcept {
        const size_t bulk_bytes =
            ((shard_bytes & size_t{63u}) == 0u) ? shard_bytes : (shard_bytes & ~size_t{127u});
        const size_t tail_rem = shard_bytes - bulk_bytes;
        if (!has_spillover && profile == PhiLCH32Profile::HighRate && subfield_gf16_ok) {
            return decode_barycentric_sub16(shards, erased_mask, erased_data_slots, e, bulk_bytes,
                                            tail_rem, ws, pool);
        }
        return decode_barycentric_gen32(shards, erased_mask, erased_data_slots, e, bulk_bytes,
                                        tail_rem, ws, pool);
    }

    // ------------------------------------------------------------------------
    // Fastpath B: Single-Block Coset Parity Recovery (HighRate, R == T, 0 par loss)
    // ------------------------------------------------------------------------

    bool find_single_erased_data_block(const uint8_t* erased_mask,
                                       uint32_t& out_blk,
                                       uint32_t& out_lim) const noexcept {
        if (profile != PhiLCH32Profile::HighRate || has_spillover || M != T || M < 2u) {
            return false;
        }
        for (uint32_t j = 0u; j < M; ++j) {
            if (erased_mask[K + j] != 0u) return false;
        }
        uint32_t found_blk = 0u;
        uint32_t lim = 0u;
        for (uint32_t j = 0u; j < K; ++j) {
            if (erased_mask[j] != 0u) {
                const uint32_t b_idx = 1u + (j >> t_dim);
                if (found_blk == 0u) {
                    found_blk = b_idx;
                } else if (found_blk != b_idx) {
                    return false;
                }
                lim = (j - (b_idx - 1u) * T) + 1u;
            }
        }
        if (found_blk == 0u) return false;
        out_blk = found_blk;
        out_lim = lim;
        return true;
    }

    [[nodiscard]] bool decode_single_block_chunk(uint8_t* const* shards,
                                   const uint8_t* erased_mask,
                                   uint32_t erased_blk,
                                   uint32_t out_lim,
                                   size_t off,
                                   size_t len,
                                   uint8_t* slab_a,
                                   uint8_t* slab_b,
                                   bool eff_nt,
                                   uint32_t lt,
                                   uint32_t ts,
                                   SpinBarrier* bar,
                                   StageCtx stg) const noexcept {
        const size_t stride = (len < 128u) ? size_t{128u} : len;
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };
        uint32_t rb = 0u, re = 0u;
        auto can_zc_blk = [&](uint32_t shift) noexcept {
            return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                   stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
        };

        // acc = IFFT_0(P_0)
        if (can_zc_blk(0u)) {
            if (!ifft_slab_from_ptrs(slab_a, T, 0u, stride, shards + K, off, lt, ts, bar, stg)) return false;
        } else {
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride, shards[K + i], off, len);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg)) return false;
        }

        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            if (blk == erased_blk) continue;
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= K) break;
            const uint32_t take = std::min<uint32_t>(T, K - pos);
            if (can_zc_blk(blk * T) && take == T) {
                if (!ifft_slab_xor_acc_from_ptrs(slab_a, slab_b, T, blk * T, stride, shards + pos, off, lt, ts, bar, stg)) return false;
            } else {
                row_range(take, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_row_slice(slab_b + static_cast<size_t>(i) * stride, shards[pos + i], off, len);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar, stg)) return false;
            }
        }

        const uint32_t erased_pos = (erased_blk - 1u) * T;
        bool all_erased = can_zc_blk(erased_blk * T);
        if (all_erased) {
            for (uint32_t i = 0u; i < out_lim; ++i) {
                if (erased_mask[erased_pos + i] == 0u) { all_erased = false; break; }
            }
        }
        if (all_erased) {
            if (!fft_slab_to_ptrs(slab_a, T, erased_blk * T, stride, shards + erased_pos, off, out_lim,
                             /*allow_nt=*/true, eff_nt, lt, ts, bar, stg)) return false;
            return true;
        }
        if (!fft_slab(slab_a, T, erased_blk * T, stride, out_lim, lt, ts, bar, stg)) return false;
        row_range(out_lim, rb, re);
        for (uint32_t i = rb; i < re; ++i) {
            if (erased_mask[erased_pos + i] != 0u) {
                store_row_slice(shards[erased_pos + i],
                                slab_a + static_cast<size_t>(i) * stride, off, len, eff_nt);
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    // ------------------------------------------------------------------------
    // Fastpath C: LowRate Clean-Block Parity Recovery (K <= T, 1 clean T-block)
    //   ZERO locator, ZERO formal derivative, ZERO re-encode: IFFT_blk -> FFT_0!
    // ------------------------------------------------------------------------

    bool find_lowrate_clean_parity_block(const uint8_t* erased_mask,
                                         uint32_t& out_blk) const noexcept {
        if (profile != PhiLCH32Profile::LowRate || K > T || T == 0u) {
            return false;
        }
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t p_base = (blk - 1u) * T;
            if (p_base + T > mapped_bulk) break;  // Strict full T-aligned mapped coset only!
            bool clean = true;
            for (uint32_t i = 0u; i < T; ++i) {
                if (erased_mask[K + p_base + i] != 0u) {
                    clean = false;
                    break;
                }
            }
            if (clean) {
                out_blk = blk;
                return true;
            }
        }
        return false;
    }

    [[nodiscard]] bool decode_low_clean_block_chunk(uint8_t* const* shards,
                                      const uint8_t* erased_mask,
                                      DecodeMode mode,
                                      uint32_t clean_blk,
                                      size_t off,
                                      size_t len,
                                      uint8_t* slab_a,
                                      uint8_t* slab_b,
                                      bool eff_nt,
                                      uint32_t lt,
                                      uint32_t ts,
                                      SpinBarrier* bar,
                                      StageCtx stg) const noexcept {
        const size_t stride = (len < 128u) ? size_t{128u} : len;
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };
        uint32_t rb = 0u, re = 0u;

        // 1. Interpolate exact LCH polynomial coeffs[0..T-1] directly from clean parity block
        auto can_zc_blk = [&](uint32_t shift) noexcept {
            return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                   stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
        };
        const uint32_t clean_pbase = (clean_blk - 1u) * T;
        if (can_zc_blk(clean_blk * T)) {
            if (!ifft_slab_from_ptrs(slab_a, T, clean_blk * T, stride, shards + K + clean_pbase, off, lt, ts, bar, stg)) return false;
        } else {
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride,
                               shards[K + clean_pbase + i], off, len);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (!ifft_slab(slab_a, T, clean_blk * T, stride, T, lt, ts, bar, stg)) return false;
        }

        if (mode == DecodeMode::RecoverDataOnly) {
            // 2a. DataOnly: in-place FFT_0 -> write erased data [0..K)
            bool all_data_erased = can_zc_blk(0u);
            if (all_data_erased) {
                for (uint32_t i = 0u; i < K; ++i) {
                    if (erased_mask[i] == 0u) { all_data_erased = false; break; }
                }
            }
            if (all_data_erased) {
                if (!fft_slab_to_ptrs(slab_a, T, 0u, stride, shards, off, K,
                                 /*allow_nt=*/true, eff_nt, lt, ts, bar, stg)) return false;
                return true;
            }
            if (!fft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg)) return false;
            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (erased_mask[i] != 0u) {
                    store_row_slice(shards[i], slab_a + static_cast<size_t>(i) * stride, off, len,
                                    eff_nt);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }

        // 2b. RecoverAllErased: preserve coeffs in slab_a, evaluate Block 0 into slab_b
        const uint32_t blk0_lim = has_spillover ? (K + spillover_count) : K;
        if (!fft_slab_from_src(slab_b, slab_a, T, 0u, stride, blk0_lim, lt, ts, bar, stg)) return false;
        row_range(blk0_lim, rb, re);
        for (uint32_t i = rb; i < re; ++i) {
            if (i < K) {
                if (erased_mask[i] != 0u) {
                    store_row_slice(shards[i], slab_b + static_cast<size_t>(i) * stride, off, len,
                                    eff_nt);
                }
            } else {
                const uint32_t p_slot = bulk_r + (i - K);
                if (erased_mask[K + p_slot] != 0u) {
                    store_row_slice(shards[K + p_slot], slab_b + static_cast<size_t>(i) * stride,
                                    off, len, eff_nt);
                }
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

        // 3. Emit any erased bulk parity blocks directly from preserved slab_a coeffs!
        const uint32_t mapped_bulk = has_spillover ? bulk_r : M;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            if (blk == clean_blk) continue;
            const uint32_t pb = (blk - 1u) * T;
            if (pb >= mapped_bulk) break;
            const uint32_t take = std::min<uint32_t>(T, mapped_bulk - pb);
            uint32_t out_lim = 0u;
            for (uint32_t i = take; i > 0u; --i) {
                if (erased_mask[K + pb + i - 1u] != 0u) { out_lim = i; break; }
            }
            if (out_lim == 0u) continue;
            if (!fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, out_lim, lt, ts, bar, stg)) return false;
            row_range(out_lim, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (erased_mask[K + pb + i] != 0u) {
                    store_row_slice(shards[K + pb + i], slab_b + static_cast<size_t>(i) * stride,
                                    off, len, eff_nt);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // ALGO-02: Cropped Shifted Bulk IFFT I(T, q) on Aligned Subcoset omega_v + V_l
    //   Exact when gamma == 0 and q = 2^l < T (disabled under Spillover where Q_{B-1} != 0).
    //   At leaf size q, runs standard IFFT_q at shift ((blk_shift + base) ^ v);
    //   at every merge stage st in [l .. t_dim - 1], combines L and R via exact
    //   shifted twiddle w = eval_s_bar_point(st, (blk_shift + base) ^ v) (including
    //   bit st of v for displaced subcosets v != 0!), keeping only L' = L ^ w*(L ^ R).
    // ------------------------------------------------------------------------

    // Fill exact scalar leaf weights alpha[0 .. n_leaves - 1] for a power-of-2 subtree
    // [base .. base + (n_leaves << l)) of cropped shifted IFFT I(T, q) (gamma == 0).
    // Precondition: n_leaves >= 1 is power of 2.
    void fill_cropped_leaf_alphas(uint32_t* alpha_out,
                                  uint32_t n_leaves,
                                  uint32_t l,
                                  uint32_t blk_shift,
                                  uint32_t base,
                                  uint32_t v,
                                  uint32_t root_alpha) const noexcept {
        alpha_out[0] = root_alpha;
        if (n_leaves <= 1u || root_alpha == 0u) {
            if (n_leaves > 1u) {
                std::memset(alpha_out, 0, static_cast<size_t>(n_leaves) * sizeof(uint32_t));
            }
            return;
        }
        const uint32_t depth = log2_pow2_u32(n_leaves);
        for (uint32_t d = 0u; d < depth; ++d) {
            const uint32_t st = l + depth - 1u - d;
            const uint32_t stride_leaves = n_leaves >> (d + 1u);
            const uint32_t step_leaves = stride_leaves << 1u;
            const uint32_t nodes = uint32_t{1} << d;
            for (uint32_t ni = 0u; ni < nodes; ++ni) {
                const uint32_t li = ni * step_leaves;
                const uint32_t a_par = alpha_out[li];
                if (a_par == 0u) {
                    alpha_out[li + stride_leaves] = 0u;
                    continue;
                }
                const uint32_t node_base = base + (li << l);
                const uint32_t w = eval_s_bar_point(st, (blk_shift + node_base) ^ v);
                if (w == 0u) {
                    alpha_out[li + stride_leaves] = 0u;
                } else if (w == 1u) {
                    alpha_out[li] = 0u;
                    alpha_out[li + stride_leaves] = a_par;
                } else if (((a_par | w) >> 16u) == 0u) {
                    const uint16_t aw = tower_mul(static_cast<uint16_t>(a_par),
                                                  static_cast<uint16_t>(w), alpha);
                    alpha_out[li] = a_par ^ static_cast<uint32_t>(aw);
                    alpha_out[li + stride_leaves] = static_cast<uint32_t>(aw);
                } else {
                    const uint32_t aw = gf_mul(a_par, w);
                    alpha_out[li] = a_par ^ aw;
                    alpha_out[li + stride_leaves] = aw;
                }
            }
        }
    }

    // Pure-GF(2^8) stages `st_begin .. l - 1` of an inverse LCH transform at bounded local shift `lo`
    // (guarded by init-time exact subfield checks `pure_gf8_st{0,1}_lo{256,512}`).
    void apply_gf8_stages(uint8_t* leaf_buf,
                          uint32_t st_begin,
                          uint32_t l,
                          uint32_t lo,
                          size_t slen) const noexcept {
        const uint32_t q = uint32_t{1} << l;
        uint32_t st = st_begin;
        while (st < l) {
            const uint32_t rem = l - st;
            if (rem == 1u) {
                const uint32_t half = uint32_t{1} << st;
                const uint32_t step = half << 1u;
                const size_t half_bytes = static_cast<size_t>(half) * slen;
                for (uint32_t g = 0u; g < q; g += step) {
                    const uint32_t w = twiddle_raw(st, lo + g);
                    uint8_t* x = leaf_buf + static_cast<size_t>(g) * slen;
                    uint8_t* y = x + half_bytes;
                    if (w == 0u) {
                        kt->xor_mem(y, x, half_bytes);
                    } else {
                        kt->tower16_r2_inv(x, y, make_tw16_fast(static_cast<uint16_t>(w)), half_bytes);
                    }
                }
                st += 1u;
            } else if (rem >= 3u && rem != 4u) {
                const uint32_t eighth = uint32_t{1} << st;
                const uint32_t grp_sz = eighth << 3u;
                const size_t row_step = static_cast<size_t>(eighth) * slen;
                for (uint32_t g = 0u; g < q; g += grp_sz) {
                    const uint32_t gshift = lo + g;
                    const uint8_t tw7[7] = {
                        static_cast<uint8_t>(twiddle_raw(st + 2u, gshift)),
                        static_cast<uint8_t>(twiddle_raw(st + 1u, gshift)),
                        static_cast<uint8_t>(twiddle_raw(st + 1u, gshift + 4u * eighth)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift + 2u * eighth)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift + 4u * eighth)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift + 6u * eighth)),
                    };
                    uint8_t* base = leaf_buf + static_cast<size_t>(g) * slen;
                    if (eighth > 1u && slen == size_t{64u}) {
                        kt->sub_r8_inv(base, row_step, tw7, row_step);
                    } else if (const r2b32::R2B32LocatorOps* ds_ops = active_ds_ops()) {
                        ds_ops->sub_r8_rows(base, row_step, eighth, slen, tw7, false);
                    } else {
                        for (uint32_t i = 0u; i < eighth; ++i) {
                            kt->sub_r8_inv(base + static_cast<size_t>(i) * slen, row_step, tw7, slen);
                        }
                    }
                }
                st += 3u;
            } else {
                const uint32_t quarter = uint32_t{1} << st;
                const uint32_t grp_sz = quarter << 2u;
                const size_t q_bytes = static_cast<size_t>(quarter) * slen;
                for (uint32_t g = 0u; g < q; g += grp_sz) {
                    const uint32_t gshift = lo + g;
                    const uint8_t w02 = static_cast<uint8_t>(twiddle_raw(st + 1u, gshift));
                    const uint8_t w01 = static_cast<uint8_t>(twiddle_raw(st, gshift));
                    const uint8_t w23 = static_cast<uint8_t>(twiddle_raw(st, gshift + 2u * quarter));
                    uint8_t* p0 = leaf_buf + static_cast<size_t>(g) * slen;
                    kt->sub_r4_inv(p0, p0 + q_bytes, p0 + 2u * q_bytes, p0 + 3u * q_bytes,
                                   w02, w01, w23, q_bytes);
                }
                st += 2u;
            }
        }
    }

    // Pure-GF(2^8) stages `st_begin .. l - 1` fusing the final stage block into `hi_buf ^= I(leaf_buf)`
    // (eliminates 1 full slab write + 1 full `xor_mem` pass per deferred-shear block!).
    void apply_gf8_stages_xor_acc(uint8_t* hi_buf,
                                  uint8_t* leaf_buf,
                                  uint32_t st_begin,
                                  uint32_t l,
                                  uint32_t lo,
                                  size_t slen) const noexcept {
        const uint32_t q = uint32_t{1} << l;
        if (st_begin >= l) {
            kt->xor_mem(hi_buf, leaf_buf, static_cast<size_t>(q) * slen);
            return;
        }
        uint32_t st = st_begin;
        while (st < l) {
            const uint32_t rem = l - st;
            if (rem == 1u) {
                const uint32_t half = uint32_t{1} << st;
                const size_t half_bytes = static_cast<size_t>(half) * slen;
                const uint32_t w = twiddle_raw(st, lo);
                kt->tower16_r2_inv_xor_acc(hi_buf, hi_buf + half_bytes,
                                           leaf_buf, leaf_buf + half_bytes,
                                           make_tw16_fast(static_cast<uint16_t>(w)), half_bytes);
                return;
            }
            if (rem == 2u) {
                const uint32_t quarter = uint32_t{1} << st;
                const size_t row_step = static_cast<size_t>(quarter) * slen;
                const uint8_t w02 = static_cast<uint8_t>(twiddle_raw(st + 1u, lo));
                const uint8_t w01 = static_cast<uint8_t>(twiddle_raw(st, lo));
                const uint8_t w23 = static_cast<uint8_t>(twiddle_raw(st, lo + 2u * quarter));
                kt->sub_r4_inv_xor_acc(hi_buf, leaf_buf, row_step, w02, w01, w23, row_step);
                return;
            }
            if (rem == 3u) {
                const uint32_t eighth = uint32_t{1} << st;
                const size_t row_step = static_cast<size_t>(eighth) * slen;
                const uint8_t tw7[7] = {
                    static_cast<uint8_t>(twiddle_raw(st + 2u, lo)),
                    static_cast<uint8_t>(twiddle_raw(st + 1u, lo)),
                    static_cast<uint8_t>(twiddle_raw(st + 1u, lo + 4u * eighth)),
                    static_cast<uint8_t>(twiddle_raw(st, lo)),
                    static_cast<uint8_t>(twiddle_raw(st, lo + 2u * eighth)),
                    static_cast<uint8_t>(twiddle_raw(st, lo + 4u * eighth)),
                    static_cast<uint8_t>(twiddle_raw(st, lo + 6u * eighth)),
                };
                kt->sub_r8_inv_xor_acc(hi_buf, leaf_buf, row_step, tw7, row_step);
                return;
            }
            if (rem >= 6u) {
                const uint32_t eighth = uint32_t{1} << st;
                const uint32_t grp_sz = eighth << 3u;
                const size_t row_step = static_cast<size_t>(eighth) * slen;
                for (uint32_t g = 0u; g < q; g += grp_sz) {
                    const uint32_t gshift = lo + g;
                    const uint8_t tw7[7] = {
                        static_cast<uint8_t>(twiddle_raw(st + 2u, gshift)),
                        static_cast<uint8_t>(twiddle_raw(st + 1u, gshift)),
                        static_cast<uint8_t>(twiddle_raw(st + 1u, gshift + 4u * eighth)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift + 2u * eighth)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift + 4u * eighth)),
                        static_cast<uint8_t>(twiddle_raw(st, gshift + 6u * eighth)),
                    };
                    uint8_t* base = leaf_buf + static_cast<size_t>(g) * slen;
                    if (const r2b32::R2B32LocatorOps* ds_ops = active_ds_ops()) {
                        ds_ops->sub_r8_rows(base, row_step, eighth, slen, tw7, false);
                    } else {
                        kt->sub_r8_inv(base, row_step, tw7, row_step);
                    }
                }
                st += 3u;
            } else {
                const uint32_t quarter = uint32_t{1} << st;
                const uint32_t grp_sz = quarter << 2u;
                const size_t q_bytes = static_cast<size_t>(quarter) * slen;
                for (uint32_t g = 0u; g < q; g += grp_sz) {
                    const uint32_t gshift = lo + g;
                    const uint8_t w02 = static_cast<uint8_t>(twiddle_raw(st + 1u, gshift));
                    const uint8_t w01 = static_cast<uint8_t>(twiddle_raw(st, gshift));
                    const uint8_t w23 = static_cast<uint8_t>(twiddle_raw(st, gshift + 2u * quarter));
                    uint8_t* p0 = leaf_buf + static_cast<size_t>(g) * slen;
                    kt->sub_r4_inv(p0, p0 + q_bytes, p0 + 2u * q_bytes, p0 + 3u * q_bytes,
                                   w02, w01, w23, q_bytes);
                }
                st += 2u;
            }
        }
    }

    // Pure-GF(2^8) 256-shard-group block IFFT (st=0..l-1) directly from source pointers (null-safe
    // for partial/erased rows), writing directly to `hi_buf` if `!hi_init` or fusing XOR-acc into
    // `hi_buf` via `leaf_buf` if `hi_init` (non-GFNI 256-shard DS: 100% GF(2^8), 2 passes, 0 spills!).
    void apply_gf8_block_from_ptrs(uint8_t* hi_buf,
                                   uint8_t* leaf_buf,
                                   bool hi_init,
                                   uint32_t l,
                                   uint32_t lo,
                                   const uint8_t* const* block_ptrs,
                                   const uint8_t* block_erased,
                                   uint32_t take,
                                   size_t cur_off,
                                   size_t slen) const noexcept {
        const uint32_t q = uint32_t{1} << l;
        uint8_t* work = hi_init ? leaf_buf : hi_buf;
        if (block_erased == nullptr && take == q) {
            for (uint32_t g = 0u; g < q; g += 4u) {
                const uint32_t gshift = lo + g;
                const uint8_t w02 = static_cast<uint8_t>(twiddle_raw(1u, gshift));
                const uint8_t w01 = static_cast<uint8_t>(twiddle_raw(0u, gshift));
                const uint8_t w23 = static_cast<uint8_t>(twiddle_raw(0u, gshift + 2u));
                kt->sub_r4_inv_from_ptrs(work + static_cast<size_t>(g) * slen, slen,
                                         block_ptrs + g, cur_off, slen, w02, w01, w23);
            }
        } else {
            for (uint32_t g = 0u; g < q; g += 4u) {
                const uint8_t* s4[4] = {nullptr, nullptr, nullptr, nullptr};
                bool any = false;
                for (uint32_t j = 0u; j < 4u; ++j) {
                    const uint32_t idx = g + j;
                    if (idx < take && (block_erased == nullptr || block_erased[idx] == 0u)) {
                        s4[j] = block_ptrs[idx];
                        any = true;
                    }
                }
                uint8_t* dst = work + static_cast<size_t>(g) * slen;
                if (!any) {
                    std::memset(dst, 0, size_t{4u} * slen);
                } else {
                    const uint32_t gshift = lo + g;
                    const uint8_t w02 = static_cast<uint8_t>(twiddle_raw(1u, gshift));
                    const uint8_t w01 = static_cast<uint8_t>(twiddle_raw(0u, gshift));
                    const uint8_t w23 = static_cast<uint8_t>(twiddle_raw(0u, gshift + 2u));
                    kt->sub_r4_inv_from_ptrs(dst, slen, s4, cur_off, slen, w02, w01, w23);
                }
            }
        }
        if (l == 2u) {
            if (hi_init) kt->xor_mem(hi_buf, leaf_buf, static_cast<size_t>(q) * slen);
        } else if (!hi_init) {
            apply_gf8_stages(hi_buf, 2u, l, lo, slen);
        } else {
            apply_gf8_stages_xor_acc(hi_buf, leaf_buf, 2u, l, lo, slen);
        }
    }

    // Apply single exact inverse stage `st` on `q` rows at aligned shift `shift`.
    void apply_inv_stage_exact(uint8_t* buf,
                               uint32_t st,
                               uint32_t q,
                               uint32_t shift,
                               size_t slen) const noexcept {
        const uint32_t half = uint32_t{1} << st;
        const uint32_t step = half << 1u;
        const size_t half_bytes = static_cast<size_t>(half) * slen;
        for (uint32_t g = 0u; g < q; g += step) {
            const uint32_t w = twiddle_raw(st, shift + g);
            uint8_t* x = buf + static_cast<size_t>(g) * slen;
            uint8_t* y = x + half_bytes;
            if (w == 0u) {
                kt->xor_mem(y, x, half_bytes);
            } else if ((w >> 16u) == 0u) {
                kt->tower16_r2_inv(x, y, make_tw16_fast(static_cast<uint16_t>(w)), half_bytes);
            } else {
                kt->tower32_r2_inv(x, y, make_tower32_twiddle(w, alpha, beta), half_bytes);
            }
        }
    }

    // Apply deferred upper-shift shears U_st(twiddle_raw(st, hi_shift)) for st = st_begin .. l - 1
    // ONCE per aligned coset group (R2-3A Eq. 179: I_l(hi ^ lo) = U_l(hi) * I_l(lo), commuting with scalar alpha!).
    void apply_deferred_shear(uint8_t* hi_acc,
                              uint32_t st_begin,
                              uint32_t l,
                              uint32_t hi_shift,
                              size_t slen) const noexcept {
        if (hi_shift == 0u) return;
        const uint32_t q = uint32_t{1} << l;
        for (uint32_t st = st_begin; st < l; ++st) {
            const uint32_t hj = twiddle_raw(st, hi_shift);
            if (hj == 0u) continue;
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const size_t half_bytes = static_cast<size_t>(half) * slen;
            if (hj == 1u) {
                for (uint32_t g = 0u; g < q; g += step) {
                    kt->xor_mem(hi_acc + static_cast<size_t>(g) * slen,
                                hi_acc + static_cast<size_t>(g + half) * slen,
                                half_bytes);
                }
            } else if ((hj >> 16u) == 0u) {
                const TowerTwiddle tw16 = make_tw16_fast(static_cast<uint16_t>(hj));
                for (uint32_t g = 0u; g < q; g += step) {
                    kt->tower16_r2_fwd_lo_only(hi_acc + static_cast<size_t>(g) * slen,
                                               hi_acc + static_cast<size_t>(g + half) * slen,
                                               tw16, half_bytes);
                }
            } else {
                const Tower32Twiddle tw32 = make_tower32_twiddle(hj, alpha, beta);
                for (uint32_t g = 0u; g < q; g += step) {
                    kt->tower32_r2_fwd_lo_only(hi_acc + static_cast<size_t>(g) * slen,
                                               hi_acc + static_cast<size_t>(g + half) * slen,
                                               tw32, half_bytes);
                }
            }
        }
    }

    // Choose L2-resident conflict-free (non-4KiB-aliased) sub-strip size for `rows` rows of `len` bytes
    // fitting inside `budget_bytes` (with `len % 128 == 0`, returns `sub_step % 128 == 0`).
    static inline size_t choose_conflict_free_sub(size_t len, uint32_t rows, size_t budget_bytes) noexcept {
        size_t max_sub = (budget_bytes / static_cast<size_t>(rows)) & ~size_t(127u);
        if (max_sub < 128u) max_sub = 128u;
        if (max_sub >= len) return len;
        const size_t n_strips = size_t{1u} + (len - size_t{1u}) / max_sub;
        size_t sub_step = ((len / n_strips) + 127u) & ~size_t(127u);
        if (sub_step < 128u) sub_step = 128u;
        if (sub_step > max_sub) sub_step = max_sub;
        if (n_strips > 1u && (sub_step & size_t(4095u)) == 0u) {
            if (sub_step + 128u <= max_sub) {
                sub_step += 128u;
            } else if (sub_step >= 256u && (size_t{1u} + (len - size_t{1u}) / (sub_step - 128u)) == n_strips) {
                sub_step -= 128u;
            }
        }
        return sub_step;
    }

    // Collapsed scalar-weight leaf accumulation for cropped shifted IFFT I(T, q) on [base .. base + (n_leaves << l)).
    // Splits terminal <=1024-leaf body into CHEETAH_NOINLINE leaf helper so recursive frames stay ~160 B!
    void cropped_ifft_leaves_acc_st(uint8_t* acc_q,
                                    uint8_t* leaf_buf,
                                    size_t scratch_bytes,
                                    uint32_t k,
                                    uint32_t l,
                                    uint32_t blk_shift,
                                    uint32_t base,
                                    uint32_t v,
                                    uint32_t root_alpha,
                                    uint32_t take,
                                    uint8_t* const* block_shards,
                                    const uint8_t* block_erased,
                                    size_t off,
                                    size_t len,
                                    size_t stride,
                                    bool& acc_init) const noexcept {
        if (root_alpha == 0u || base >= take) return;
        constexpr uint32_t kMaxAlphaChunk = 256u;
        struct Frame { uint32_t k; uint32_t base; uint32_t alpha; };
        Frame stack[32];
        uint32_t sp = 0u;
        stack[sp++] = Frame{k, base, root_alpha};
        while (sp > 0u) {
            const Frame fr = stack[--sp];
            if (fr.alpha == 0u || fr.base >= take) continue;
            const uint32_t n_leaves = uint32_t{1} << (fr.k - l);
            if (n_leaves > kMaxAlphaChunk) {
                const uint32_t st = fr.k - 1u;
                const uint32_t half = uint32_t{1} << st;
                const uint32_t w = eval_s_bar_point(st, (blk_shift + fr.base) ^ v);
                const uint32_t a_r = (w == 0u) ? 0u : ((w == 1u) ? fr.alpha : gf_mul(fr.alpha, w));
                const uint32_t a_l = fr.alpha ^ a_r;
                stack[sp++] = Frame{st, fr.base + half, a_r};
                stack[sp++] = Frame{st, fr.base, a_l};
                continue;
            }
            cropped_ifft_leaves_acc_leaf(acc_q, leaf_buf, scratch_bytes, n_leaves, l, blk_shift,
                                         fr.base, v, fr.alpha, take, block_shards, block_erased,
                                         off, len, stride, acc_init);
        }
    }

    CHEETAH_NOINLINE void cropped_ifft_leaves_acc_leaf(uint8_t* acc_q,
                                                       uint8_t* leaf_buf,
                                                       size_t scratch_bytes,
                                                       uint32_t n_leaves,
                                                       uint32_t l,
                                                       uint32_t blk_shift,
                                                       uint32_t base,
                                                       uint32_t v,
                                                       uint32_t root_alpha,
                                                       uint32_t take,
                                                       uint8_t* const* block_shards,
                                                       const uint8_t* block_erased,
                                                       size_t off,
                                                       size_t len,
                                                       size_t stride,
                                                       bool& acc_init) const noexcept {
        constexpr uint32_t kMaxAlphaChunk = 256u;
        const uint32_t q = uint32_t{1} << l;
        uint32_t alphas[kMaxAlphaChunk];
        fill_cropped_leaf_alphas(alphas, n_leaves, l, blk_shift, base, v, root_alpha);

        // Fastpath: Group-outer conflict-free L2 sub-tiling + 256/512/1024-shard pure-GF(2^8) deferred shear!
        //   - l == 2     (q=4):      256-shard groups (64x shear amortization!), pure-GF(2^8) St 0..l-1
        //   - l in [3..6](q=8..64):  512-shard groups (8x..64x shear amortization!), St0 + GF8 St 1..l-1
        //   - l == 7     (q=128):    1024-shard groups (8x shear amortization!), St0..1 + GF8 St 2..l-1
        //   - l >= 8     (q>=256):   bounded strictly to q <= 128 per RECONCILED_SPEC C-3c (Tier 3 deferred).
        const r2b32::R2B32LocatorOps* ds_ops = active_ds_ops();
        const bool use_pure_gf8_256 =
            (kt->loc_ops == nullptr && ds_ops != nullptr &&
             l >= 2u && l <= 7u && pure_gf8_st0_lo256 && kt->sub_r4_inv_from_ptrs != nullptr);
        uint32_t st_begin = UINT32_MAX;
        uint32_t grp_bits = 0u;
        if (len >= 128u && ds_ops != nullptr &&
            scratch_bytes >= static_cast<size_t>(2u) * static_cast<size_t>(q) * size_t{128u}) {
            if (use_pure_gf8_256 || (l == 2u && pure_gf8_st0_lo256)) {
                st_begin = 0u;
                grp_bits = 8u;
            } else if (l >= 3u && l <= 6u && pure_gf8_st1_lo512) {
                st_begin = 1u;
                grp_bits = 9u;
            } else if (l == 7u && pure_gf8_st2_lo1024) {
                st_begin = 2u;
                grp_bits = 10u;
            }
        }

        if (st_begin != UINT32_MAX) {
            const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
            // Budget per buffer: keep full slice in 1 DRAM pass (up to 360 KiB L2 per buffer).
            const size_t half_scratch = std::min<size_t>(scratch_bytes >> 1u, size_t{368640u});
            const size_t sub_step = choose_conflict_free_sub(len, q, half_scratch);

            uint32_t g_beg = 0u;
            while (g_beg < n_leaves) {
                const uint32_t lbase0 = base + (g_beg << l);
                if (lbase0 >= take) break;
                const uint32_t cur_hi = ((blk_shift + lbase0) ^ v) >> grp_bits;
                uint32_t g_end = g_beg + 1u;
                while (g_end < n_leaves) {
                    const uint32_t lb = base + (g_end << l);
                    if (lb >= take) break;
                    if ((((blk_shift + lb) ^ v) >> grp_bits) != cur_hi) break;
                    ++g_end;
                }

                // Pre-scan group for active leaves (typically 100% active, O(<=64) scalar ops).
                bool any_active = false;
                uint32_t leaf_in_lims[64];
                bool leaf_cleans[64];
                const uint32_t g_cnt = g_end - g_beg;
                for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                    const uint32_t m = g_beg + gi;
                    if (alphas[m] == 0u) {
                        leaf_in_lims[gi] = 0u;
                        leaf_cleans[gi] = false;
                        continue;
                    }
                    const uint32_t lbase = base + (m << l);
                    const uint32_t leaf_take = std::min<uint32_t>(q, take - lbase);
                    uint32_t in_lim = leaf_take;
                    bool clean = (leaf_take == q);
                    if (block_erased != nullptr) {
                        in_lim = 0u;
                        for (uint32_t i = 0u; i < leaf_take; ++i) {
                            if (block_erased[lbase + i] == 0u) in_lim = i + 1u;
                            else clean = false;
                        }
                    }
                    leaf_in_lims[gi] = in_lim;
                    leaf_cleans[gi] = clean;
                    if (in_lim > 0u) any_active = true;
                }

                if (any_active) {
                    for (size_t sub = 0u; sub < len; sub += sub_step) {
                        const size_t slen = std::min<size_t>(sub_step, len - sub);
                        const size_t q_slen = static_cast<size_t>(q) * slen;
                        uint8_t* hi_buf = leaf_buf + q_slen;
                        bool hi_init = false;
                        for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                            const uint32_t in_lim = leaf_in_lims[gi];
                            if (in_lim == 0u) continue;
                            const uint32_t m = g_beg + gi;
                            const uint32_t am = alphas[m];
                            const uint32_t lbase = base + (m << l);
                            const uint32_t leaf_shift = (blk_shift + lbase) ^ v;
                            const uint32_t lo = leaf_shift & lo_mask;
                            if (use_pure_gf8_256) {
                                const uint32_t leaf_take = std::min<uint32_t>(q, take - lbase);
                                const uint8_t* const* lptrs =
                                    reinterpret_cast<const uint8_t* const*>(block_shards + lbase);
                                const uint8_t* ler =
                                    leaf_cleans[gi] ? nullptr
                                                    : (block_erased ? (block_erased + lbase) : nullptr);
                                if (am == 1u) {
                                    apply_gf8_block_from_ptrs(hi_buf, leaf_buf, hi_init, l, lo,
                                                              lptrs, ler, leaf_take, off + sub, slen);
                                    hi_init = true;
                                    continue;
                                }
                                apply_gf8_block_from_ptrs(leaf_buf, leaf_buf, false, l, lo,
                                                          lptrs, ler, leaf_take, off + sub, slen);
                            } else if (leaf_cleans[gi]) {
                                const uint32_t st0_shift = (st_begin == 0u) ? lo : leaf_shift;
                                const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, st0_shift));
                                if (am == 1u) {
                                    uint8_t* st0_dst = hi_init ? leaf_buf : hi_buf;
                                    ds_ops->tower32_st0_inv_from_ptrs(
                                        st0_dst, q, slen,
                                        reinterpret_cast<const uint8_t* const*>(block_shards + lbase),
                                        off + sub, tw0, tw32_diff_lin[0]);
                                    for (uint32_t st = 1u; st < st_begin; ++st) {
                                        apply_inv_stage_exact(st0_dst, st, q, leaf_shift, slen);
                                    }
                                    if (!hi_init) {
                                        apply_gf8_stages(hi_buf, std::max<uint32_t>(1u, st_begin), l, lo, slen);
                                        hi_init = true;
                                    } else {
                                        apply_gf8_stages_xor_acc(hi_buf, leaf_buf, std::max<uint32_t>(1u, st_begin), l, lo, slen);
                                    }
                                    continue;
                                }
                                ds_ops->tower32_st0_inv_from_ptrs(
                                    leaf_buf, q, slen,
                                    reinterpret_cast<const uint8_t* const*>(block_shards + lbase),
                                    off + sub, tw0, tw32_diff_lin[0]);
                                for (uint32_t st = 1u; st < st_begin; ++st) {
                                    apply_inv_stage_exact(leaf_buf, st, q, leaf_shift, slen);
                                }
                                apply_gf8_stages(leaf_buf, std::max<uint32_t>(1u, st_begin), l, lo, slen);
                            } else {
                                for (uint32_t i = 0u; i < in_lim; ++i) {
                                    uint8_t* row = leaf_buf + static_cast<size_t>(i) * slen;
                                    if (block_erased != nullptr && block_erased[lbase + i] != 0u) {
                                        std::memset(row, 0, slen);
                                    } else {
                                        kt->copy_mem(row, block_shards[lbase + i] + off + sub, slen);
                                    }
                                }
                                if (st_begin == 0u) {
                                    ifft_rec_st(leaf_buf, l, lo, slen, in_lim);
                                } else {
                                    if (in_lim < q) {
                                        std::memset(leaf_buf + static_cast<size_t>(in_lim) * slen, 0,
                                                    static_cast<size_t>(q - in_lim) * slen);
                                    }
                                    for (uint32_t st = 0u; st < st_begin; ++st) {
                                        apply_inv_stage_exact(leaf_buf, st, q, leaf_shift, slen);
                                    }
                                    apply_gf8_stages(leaf_buf, st_begin, l, lo, slen);
                                }
                            }
                            if (!hi_init) {
                                if (am == 1u) {
                                    kt->copy_mem(hi_buf, leaf_buf, q_slen);
                                } else {
                                    kt->tower32_scale(hi_buf, leaf_buf,
                                                      make_tower32_twiddle(am, alpha, beta), q_slen);
                                }
                                hi_init = true;
                            } else {
                                if (am == 1u) {
                                    kt->xor_mem(hi_buf, leaf_buf, q_slen);
                                } else if ((am >> 16u) == 0u) {
                                    kt->tower16_r2_fwd_lo_only(
                                        hi_buf, leaf_buf,
                                        make_tw16_fast(static_cast<uint16_t>(am)), q_slen);
                                } else {
                                    kt->tower32_r2_fwd_lo_only(
                                        hi_buf, leaf_buf,
                                        make_tower32_twiddle(am, alpha, beta), q_slen);
                                }
                            }
                        }
                        apply_deferred_shear(hi_buf, st_begin, l, cur_hi << grp_bits, slen);
                        if (slen == stride) {
                            if (!acc_init) {
                                kt->copy_mem(acc_q, hi_buf, q_slen);
                            } else {
                                kt->xor_mem(acc_q, hi_buf, q_slen);
                            }
                        } else {
                            for (uint32_t r = 0u; r < q; ++r) {
                                uint8_t* dst_r = acc_q + static_cast<size_t>(r) * stride + sub;
                                const uint8_t* src_r = hi_buf + static_cast<size_t>(r) * slen;
                                if (!acc_init) kt->copy_mem(dst_r, src_r, slen);
                                else kt->xor_mem(dst_r, src_r, slen);
                            }
                        }
                    }
                    acc_init = true;
                }
                g_beg = g_end;
            }
            return;
        }

        // Generic fallback (l == 0, 1, len == 64, custom non-GF8 basis, or portable/no-loc_ops backend).
        size_t sub_stride = stride;
        const size_t leaf_budget = (q >= 2048u) ? size_t{524288u} : size_t{262144u};
        const size_t leaf_cap = std::min<size_t>(leaf_budget, scratch_bytes);
        if (len >= 128u && static_cast<size_t>(q) * stride > leaf_cap) {
            sub_stride = (leaf_cap / static_cast<size_t>(q)) & ~size_t(127u);
            if (sub_stride < 128u) sub_stride = 128u;
            if (sub_stride > stride) sub_stride = stride;
        }

        for (uint32_t m = 0u; m < n_leaves; ++m) {
            const uint32_t am = alphas[m];
            if (am == 0u) continue;
            const uint32_t lbase = base + (m << l);
            if (lbase >= take) break;
            const uint32_t leaf_take = std::min<uint32_t>(q, take - lbase);
            uint32_t leaf_in_lim = leaf_take;
            bool leaf_clean = (leaf_take == q);
            if (block_erased != nullptr) {
                leaf_in_lim = 0u;
                for (uint32_t i = 0u; i < leaf_take; ++i) {
                    if (block_erased[lbase + i] == 0u) {
                        leaf_in_lim = i + 1u;
                    } else {
                        leaf_clean = false;
                    }
                }
            }
            if (leaf_in_lim == 0u) continue;

            const uint32_t leaf_shift = (blk_shift + lbase) ^ v;
            const bool is_gf16 = ((am >> 16u) == 0u);

            // Direct 1-pass GF16 MAC when l == 0 (q == 1): zero copies, zero leaf_buf!
            if (l == 0u && leaf_clean && is_gf16 && len >= 128u && sub_stride == stride) {
                const uint8_t* sp0 = block_shards[lbase] + off;
                if (!acc_init) {
                    if (am == 1u) {
                        kt->copy_mem(acc_q, sp0, stride);
                    } else if (kt->bary32_accum_1_gf16sub != nullptr) {
                        const TowerTwiddle tw_a = make_tower_twiddle(static_cast<uint16_t>(am), alpha);
                        kt->bary32_accum_1_gf16sub(acc_q, &sp0, &tw_a, 1u, stride, true, false);
                    } else {
                        std::memset(acc_q, 0, stride);
                        kt->tower16_r2_fwd_lo_only(acc_q, sp0,
                                                   make_tower_twiddle(static_cast<uint16_t>(am), alpha),
                                                   stride);
                    }
                    acc_init = true;
                } else {
                    if (am == 1u) {
                        kt->xor_mem(acc_q, sp0, stride);
                    } else {
                        kt->tower16_r2_fwd_lo_only(acc_q, sp0,
                                                   make_tower_twiddle(static_cast<uint16_t>(am), alpha),
                                                   stride);
                    }
                }
                continue;
            }

            const bool can_zc =
                leaf_clean && l >= 1u && len >= 128u && kt->loc_ops != nullptr &&
                stage_tier_in_block(0u, leaf_shift, l) == StageTier::GF2p32;
            const TowerTwiddle tw16 =
                (is_gf16 && am > 1u) ? make_tower_twiddle(static_cast<uint16_t>(am), alpha) : TowerTwiddle{};
            const Tower32Twiddle tw32 =
                (!is_gf16) ? make_tower32_twiddle(am, alpha, beta) : Tower32Twiddle{};

            if (!acc_init) {
                std::memset(acc_q, 0, static_cast<size_t>(q) * stride);
                acc_init = true;
            }

            if (len < 128u) {
                for (uint32_t i = 0u; i < leaf_in_lim; ++i) {
                    uint8_t* row = leaf_buf + static_cast<size_t>(i) * size_t{128u};
                    if (block_erased != nullptr && block_erased[lbase + i] != 0u) {
                        std::memset(row, 0, size_t{128u});
                    } else {
                        load_row_slice(row, block_shards[lbase + i], off, len);
                    }
                }
                if (l > 0u) ifft_rec_st(leaf_buf, l, leaf_shift, size_t{128u}, leaf_in_lim);
                const size_t q_bytes = static_cast<size_t>(q) * size_t{128u};
                if (am == 1u) {
                    kt->xor_mem(acc_q, leaf_buf, q_bytes);
                } else if (is_gf16) {
                    kt->tower16_r2_fwd_lo_only(acc_q, leaf_buf, tw16, q_bytes);
                } else {
                    kt->tower32_r2_fwd_lo_only(acc_q, leaf_buf, tw32, q_bytes);
                }
                continue;
            }

            for (size_t sub = 0u; sub < len; sub += sub_stride) {
                const size_t slen = std::min<size_t>(sub_stride, len - sub);
                if (can_zc) {
                    if (l == 3u && slen <= size_t{65536u} &&
                        stage_tier_in_block(1u, leaf_shift, 3u) != StageTier::GF2p32 &&
                        stage_tier_in_block(2u, leaf_shift, 3u) != StageTier::GF2p32) {
                        const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, leaf_shift));
                        kt->loc_ops->tower32_st0_inv_from_ptrs(
                            leaf_buf, 8u, slen,
                            reinterpret_cast<const uint8_t* const*>(block_shards + lbase),
                            off + sub, tw0, tw32_diff_lin[0]);
                        const uint32_t w02 = twiddle_raw(2u, leaf_shift);
                        const uint32_t w01 = twiddle_raw(1u, leaf_shift);
                        const uint32_t w23 = twiddle_raw(1u, leaf_shift + 4u);
                        if (((w02 | w01 | w23) >> 8u) == 0u) {
                            kt->sub_r4_inv(leaf_buf, leaf_buf + size_t{2u} * slen,
                                           leaf_buf + size_t{4u} * slen, leaf_buf + size_t{6u} * slen,
                                           static_cast<uint8_t>(w02), static_cast<uint8_t>(w01),
                                           static_cast<uint8_t>(w23), slen);
                            kt->sub_r4_inv(leaf_buf + slen, leaf_buf + size_t{3u} * slen,
                                           leaf_buf + size_t{5u} * slen, leaf_buf + size_t{7u} * slen,
                                           static_cast<uint8_t>(w02), static_cast<uint8_t>(w01),
                                           static_cast<uint8_t>(w23), slen);
                        } else {
                            const TowerTwiddle tw02 = make_tower_twiddle(static_cast<uint16_t>(w02), alpha);
                            const TowerTwiddle tw01 = make_tower_twiddle(static_cast<uint16_t>(w01), alpha);
                            const TowerTwiddle tw23 = make_tower_twiddle(static_cast<uint16_t>(w23), alpha);
                            kt->tower16_r4_inv(leaf_buf, leaf_buf + size_t{2u} * slen,
                                               leaf_buf + size_t{4u} * slen, leaf_buf + size_t{6u} * slen,
                                               tw02, tw01, tw23, slen);
                            kt->tower16_r4_inv(leaf_buf + slen, leaf_buf + size_t{3u} * slen,
                                               leaf_buf + size_t{5u} * slen, leaf_buf + size_t{7u} * slen,
                                               tw02, tw01, tw23, slen);
                        }
                    } else {
                        ifft_rec_st_from_ptrs(
                            leaf_buf, l, leaf_shift, slen,
                            R2b32PtrSlice{reinterpret_cast<const uint8_t* const*>(block_shards + lbase),
                                          nullptr, 0u},
                            off + sub);
                    }
                } else {
                    for (uint32_t i = 0u; i < leaf_in_lim; ++i) {
                        uint8_t* row = leaf_buf + static_cast<size_t>(i) * slen;
                        if (block_erased != nullptr && block_erased[lbase + i] != 0u) {
                            std::memset(row, 0, slen);
                        } else {
                            kt->copy_mem(row, block_shards[lbase + i] + off + sub, slen);
                        }
                    }
                    if (l > 0u) ifft_rec_st(leaf_buf, l, leaf_shift, slen, leaf_in_lim);
                }
                if (slen == stride) {
                    const size_t q_bytes = static_cast<size_t>(q) * stride;
                    if (am == 1u) {
                        kt->xor_mem(acc_q, leaf_buf, q_bytes);
                    } else if (is_gf16) {
                        kt->tower16_r2_fwd_lo_only(acc_q, leaf_buf, tw16, q_bytes);
                    } else {
                        kt->tower32_r2_fwd_lo_only(acc_q, leaf_buf, tw32, q_bytes);
                    }
                } else {
                    for (uint32_t r = 0u; r < q; ++r) {
                        uint8_t* dst_r = acc_q + static_cast<size_t>(r) * stride + sub;
                        const uint8_t* src_r = leaf_buf + static_cast<size_t>(r) * slen;
                        if (am == 1u) {
                            kt->xor_mem(dst_r, src_r, slen);
                        } else if (is_gf16) {
                            kt->tower16_r2_fwd_lo_only(dst_r, src_r, tw16, slen);
                        } else {
                            kt->tower32_r2_fwd_lo_only(dst_r, src_r, tw32, slen);
                        }
                    }
                }
            }
        }
    }

    // Compute h_0[v .. v + q - 1] into slab_a[0 .. q - 1] via collapsed-alpha cropped bulk IFFT I(T, q)
    // followed by size-q FFT_q at shift 0 (exact for gamma == 0, !has_spillover, q < T).
    // If `use_erased_mask` is false, all bulk data shards [0 .. bulk_k) are treated as intact.
    [[nodiscard]] bool compute_cropped_h0_on_subcoset(uint8_t* const* shards,
                                        const uint8_t* erased_mask,
                                        bool use_erased_mask,
                                        const uint8_t* blk_erased_flag,
                                        uint32_t q,
                                        uint32_t l,
                                        uint32_t v,
                                        size_t off,
                                        size_t len,
                                        size_t stride,
                                        uint8_t* slab_a,
                                        uint8_t* slab_b,
                                        size_t slab_bytes,
                                        uint32_t lt,
                                        uint32_t ts,
                                        SpinBarrier* bar,
                                        StageCtx stg) const noexcept {
        const size_t q_bytes = static_cast<size_t>(q) * stride;

        if (ts <= 1u || !bar) {
            bool acc_init = false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t pos = (blk - 1u) * T;
                if (pos >= bulk_k) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const uint8_t* blk_em =
                    (use_erased_mask && blk_erased_flag[blk] != 0u) ? (erased_mask + pos) : nullptr;
                cropped_ifft_leaves_acc_st(
                    slab_a, slab_b, slab_bytes, t_dim, l, blk * T, 0u, v, 1u, take,
                    shards + pos, blk_em, off, len, stride, acc_init);
            }
            if (!acc_init) {
                std::memset(slab_a, 0, q_bytes);
            } else if (q > 1u) {
                if (!fft_slab(slab_a, q, 0u, stride, q, 0u, 1u, nullptr, stg)) return false;
            }
            return true;
        }

        // Cooperative multi-thread Mode 1: Block-parallel (needs ONLY ts * q rows in slab_a & slab_b!)
        if (num_blocks > 2u && ts <= (T / q)) {
            uint8_t* my_acc = slab_a + static_cast<size_t>(lt) * q_bytes;
            const size_t my_scratch = (slab_bytes / static_cast<size_t>(ts)) & ~size_t(63u);
            uint8_t* my_leaf = slab_b + static_cast<size_t>(lt) * my_scratch;
            bool my_init = false;
            for (uint32_t blk = 1u + lt; blk < num_blocks; blk += ts) {
                const uint32_t pos = (blk - 1u) * T;
                if (pos >= bulk_k) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const uint8_t* blk_em =
                    (use_erased_mask && blk_erased_flag[blk] != 0u) ? (erased_mask + pos) : nullptr;
                cropped_ifft_leaves_acc_st(
                    my_acc, my_leaf, my_scratch, t_dim, l, blk * T, 0u, v, 1u, take,
                    shards + pos, blk_em, off, len, stride, my_init);
            }
            if (!my_init) {
                std::memset(my_acc, 0, q_bytes);
            }
            if (!barrier_sync_r2b32(bar)) return false;
            const size_t total_64 = q_bytes >> 6u;
            const size_t cb = mul_div_size_safe(total_64, lt, ts);
            const size_t ce = mul_div_size_safe(total_64, lt + 1u, ts);
            if (cb < ce) {
                const size_t boff = cb << 6u;
                const size_t blen = (ce - cb) << 6u;
                for (uint32_t t = 1u; t < ts; ++t) {
                    kt->xor_mem(slab_a + boff,
                                slab_a + static_cast<size_t>(t) * q_bytes + boff,
                                blen);
                }
            }
            if (!barrier_sync_r2b32(bar)) return false;
            if (q > 1u) {
                if (!fft_slab(slab_a, q, 0u, stride, q, lt, ts, bar, stg)) return false;
            }
            return true;
        }

        // Cooperative multi-thread Mode 2: Subtree-parallel within each bulk block
        uint32_t sub_p = 1u;
        const uint32_t max_sub_p = std::min<uint32_t>(ts, T / q);
        while ((sub_p << 1u) <= max_sub_p) sub_p <<= 1u;
        const uint32_t log_p = log2_pow2_u32(sub_p);
        const uint32_t sub_k = t_dim - log_p;
        const uint32_t sub_T = uint32_t{1} << sub_k;
        const size_t q_64 = q_bytes >> 6u;

        bool acc_init = false;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            const uint8_t* blk_em =
                (use_erased_mask && blk_erased_flag[blk] != 0u) ? (erased_mask + pos) : nullptr;
            if (lt < sub_p) {
                // Compute top root_alpha for subtree lt in [0 .. sub_p - 1]
                uint32_t root_alpha = 1u;
                uint32_t cur_base = 0u;
                for (uint32_t d = 0u; d < log_p && root_alpha != 0u; ++d) {
                    const uint32_t st = t_dim - 1u - d;
                    const uint32_t w = eval_s_bar_point(st, (blk * T + cur_base) ^ v);
                    const bool go_right = ((lt >> (log_p - 1u - d)) & 1u) != 0u;
                    const uint32_t factor = go_right ? w : (w ^ 1u);
                    root_alpha = (factor == 0u) ? 0u : ((factor == 1u) ? root_alpha : gf_mul(root_alpha, factor));
                    if (go_right) cur_base += (uint32_t{1} << st);
                }
                const uint32_t base = lt * sub_T;
                uint8_t* my_acc = slab_b + static_cast<size_t>(base) * stride;
                uint8_t* my_leaf = (sub_T > q) ? (my_acc + q_bytes) : my_acc;
                const size_t my_scratch =
                    (sub_T > q) ? (static_cast<size_t>(sub_T - q) * stride) : size_t{0u};
                if (sub_T == q) {
                    const uint32_t leaf_take = (base < take) ? std::min<uint32_t>(q, take - base) : 0u;
                    uint32_t leaf_in_lim = leaf_take;
                    if (blk_em != nullptr) {
                        leaf_in_lim = 0u;
                        for (uint32_t i = 0u; i < leaf_take; ++i) {
                            if (blk_em[base + i] == 0u) leaf_in_lim = i + 1u;
                        }
                    }
                    if (leaf_in_lim == 0u || root_alpha == 0u) {
                        std::memset(my_acc, 0, q_bytes);
                    } else {
                        for (uint32_t i = 0u; i < leaf_in_lim; ++i) {
                            uint8_t* row = my_acc + static_cast<size_t>(i) * stride;
                            if (blk_em != nullptr && blk_em[base + i] != 0u) std::memset(row, 0, stride);
                            else load_row_slice(row, shards[pos + base + i], off, len);
                        }
                        if (l > 0u) ifft_rec_st(my_acc, l, (blk * T + base) ^ v, stride, leaf_in_lim);
                        if (root_alpha != 1u) {
                            kt->tower32_scale(my_acc, my_acc,
                                              make_tower32_twiddle(root_alpha, alpha, beta), q_bytes);
                        }
                    }
                } else {
                    bool sub_init = false;
                    cropped_ifft_leaves_acc_st(
                        my_acc, my_leaf, my_scratch, sub_k, l, blk * T, base, v, root_alpha, take,
                        shards + pos, blk_em, off, len, stride, sub_init);
                    if (!sub_init) std::memset(my_acc, 0, q_bytes);
                }
            }
            if (!barrier_sync_r2b32(bar)) return false;
            const size_t cb = mul_div_size_safe(q_64, lt, ts);
            const size_t ce = mul_div_size_safe(q_64, lt + 1u, ts);
            if (cb < ce) {
                const size_t boff = cb << 6u;
                const size_t blen = (ce - cb) << 6u;
                if (!acc_init) kt->copy_mem(slab_a + boff, slab_b + boff, blen);
                else kt->xor_mem(slab_a + boff, slab_b + boff, blen);
                for (uint32_t s = 1u; s < sub_p; ++s) {
                    kt->xor_mem(slab_a + boff,
                                slab_b + static_cast<size_t>(s) * static_cast<size_t>(sub_T) * stride + boff,
                                blen);
                }
            }
            acc_init = true;
            if (!barrier_sync_r2b32(bar)) return false;
        }
        if (!acc_init) {
            const size_t cb = (q_64 * lt) / ts;
            const size_t ce = (q_64 * (lt + 1u)) / ts;
            if (cb < ce) std::memset(slab_a + (cb << 6u), 0, (ce - cb) << 6u);
            if (!barrier_sync_r2b32(bar)) return false;
        } else if (q > 1u) {
            if (!fft_slab(slab_a, q, 0u, stride, q, lt, ts, bar, stg)) return false;
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // NW-6: HighRate Transposed Product-Tree Inverse Cauchy Solver +
    //       1-Column Characteristic-2 Derivative Normalization (Zero Heap, +0 B WS!)
    //   Replaces O(#dirty_subcosets * q log q) dirty-bulk forward FFTs and derivative
    //   FFTs with O(b log^2 b) transposed tree descent + 4-root SIMD barycentric leaves!
    // ------------------------------------------------------------------------

    static constexpr uint32_t kNw6MaxQ = 2048u;
    static constexpr uint32_t kNw6MaxStackNodes = 512u;
    static constexpr uint32_t kNw6MaxWsNodes = 1024u;
    static constexpr uint32_t kNw6StackPolyWords = 2048u;
    static constexpr uint32_t kNw6WidePolyWords = 18432u;
    static constexpr uint32_t kNw6MaxRecomputeG = 128u;
    static constexpr uint16_t kNw6RecomputePoly = 0xFFFFu;

    struct Nw6Node {
        uint16_t e_off = 0u;
        uint16_t e_cnt = 0u;
        uint16_t poly_off = 0u;      // [0..ws_pool_cap): ws_poly_pool; [+..+2048): stack_poly_pool; 0xFFFF: recompute
        uint16_t right_and_g = 0u;   // bits [0..10]: right child index (0 => leaf); bits [11..15]: log2(g)

        inline uint32_t g() const noexcept { return uint32_t{1} << (right_and_g >> 11u); }
        inline bool is_leaf() const noexcept { return (right_and_g & 0x7FFu) == 0u; }
        inline int16_t right() const noexcept {
            const uint16_t r = right_and_g & 0x7FFu;
            return (r == 0u) ? int16_t{-1} : static_cast<int16_t>(r);
        }
        inline uint32_t fL() const noexcept { return next_pow2_u32(static_cast<uint32_t>(e_cnt) >> 1u); }
        inline uint32_t fR() const noexcept {
            const uint32_t ec = static_cast<uint32_t>(e_cnt);
            return next_pow2_u32(ec - (ec >> 1u));
        }
        inline void set_g_and_right(uint32_t g_val, int16_t r_id) noexcept {
            const uint16_t gl = static_cast<uint16_t>(log2_pow2_u32(g_val));
            const uint16_t rv = (r_id > 0) ? static_cast<uint16_t>(r_id) : uint16_t{0u};
            right_and_g = static_cast<uint16_t>((gl << 11u) | (rv & 0x7FFu));
        }
    };
    static_assert(sizeof(Nw6Node) == 8u, "Nw6Node must remain 8 bytes");

    // Compact ~12.4 KiB NW-6 plan: scalar vectors, upper poly_pool & >512-node trees live in dead ws.loc_*
    // (+0 B WS!), while g <= 128 sub-evals that spill past ws+stack pools are recomputed on the fly in < 2 us!
    struct Nw6Tree {
        uint32_t q = 0u;
        uint32_t v = 0u;
        uint32_t b_cnt = 0u;
        uint32_t cache_min_g = 8u;
        uint32_t ws_pool_cap = 0u;
        uint32_t stack_poly_cap = kNw6StackPolyWords;
        uint32_t ws_poly_used = 0u;
        uint32_t stack_poly_used = 0u;
        uint32_t node_cnt = 0u;
        uint32_t node_cap = kNw6MaxStackNodes;
        int16_t root = -1;
        uint32_t* erased_slot = nullptr;   // ws.loc_lam_poly [0..b_cnt); erased_coord == erased_slot + T!
        uint32_t* inv_scale = nullptr;     // ws.loc_aux [0..b_cnt)
        uint32_t* c_vals = nullptr;        // ws.loc_aux + T [0..q)
        uint32_t* p_root = nullptr;        // ws.loc_scratch [0..q)
        uint32_t* ws_poly_pool = nullptr;   // ws.loc_scratch + q [0..5*T+128-q)
        uint32_t* stack_poly_pool = nullptr; // ws.nw6_poly_ws [0..stack_poly_cap) (0 stack!)
        uint32_t* nodes_u32 = nullptr;      // ws.nw6_nodes_ws (<=512) or ws.loc_lam_poly+2048 (<=1024 when T>=4096)
        uint64_t is_obs_bits[kNw6MaxQ / 64u]{};

        inline Nw6Node load_node(int16_t idx) const noexcept {
            const size_t base = static_cast<size_t>(idx) * 2u;
            const uint32_t w0 = nodes_u32[base];
            const uint32_t w1 = nodes_u32[base + 1u];
            Nw6Node nd;
            nd.e_off = static_cast<uint16_t>(w0 & 0xFFFFu);
            nd.e_cnt = static_cast<uint16_t>(w0 >> 16u);
            nd.poly_off = static_cast<uint16_t>(w1 & 0xFFFFu);
            nd.right_and_g = static_cast<uint16_t>(w1 >> 16u);
            return nd;
        }
        inline void store_node(int16_t idx, const Nw6Node& nd) noexcept {
            const size_t base = static_cast<size_t>(idx) * 2u;
            nodes_u32[base] =
                static_cast<uint32_t>(nd.e_off) | (static_cast<uint32_t>(nd.e_cnt) << 16u);
            nodes_u32[base + 1u] =
                static_cast<uint32_t>(nd.poly_off) | (static_cast<uint32_t>(nd.right_and_g) << 16u);
        }
        inline bool is_obs(uint32_t r) const noexcept {
            return ((is_obs_bits[r >> 6u] >> (r & 63u)) & uint64_t{1u}) != 0u;
        }
        inline void set_obs(uint32_t r) noexcept {
            is_obs_bits[r >> 6u] |= (uint64_t{1u} << (r & 63u));
        }
    };

    static inline const uint32_t* nw6_poly_ptr_const(const Nw6Tree& tr, uint16_t off) noexcept {
        return (off < tr.ws_pool_cap)
                   ? (tr.ws_poly_pool + off)
                   : (tr.stack_poly_pool + (static_cast<uint32_t>(off) - tr.ws_pool_cap));
    }

    void nw6_extend_monic(uint32_t* p_buf,
                          uint32_t deg_m,
                          uint32_t f,
                          uint32_t g,
                          uint32_t v_shift,
                          uint32_t* tmp_c) const noexcept {
        if (f >= g) return;
        std::memcpy(tmp_c, p_buf, static_cast<size_t>(f) * sizeof(uint32_t));
        if (f > 1u) lch_ifft_u32(tmp_c, f, v_shift);
        const uint32_t k_f = log2_pow2_u32(f);
        for (uint32_t delta = f; delta < g; delta += f) {
            uint32_t* dst = p_buf + delta;
            std::memcpy(dst, tmp_c, static_cast<size_t>(f) * sizeof(uint32_t));
            if (f > 1u) lch_fft_u32(dst, f, v_shift ^ delta);
            if (deg_m == f) {
                const uint32_t lead = eval_s_subspace(k_f, delta);
                for (uint32_t i = 0u; i < f; ++i) dst[i] ^= lead;
            }
        }
    }

    void nw6_extend_monic_small(uint32_t* p_buf,
                                uint32_t deg_m,
                                uint32_t f,
                                uint32_t g,
                                uint32_t v_shift,
                                uint32_t* tmp_c) const noexcept {
        if (f >= g) return;
        std::memcpy(tmp_c, p_buf, static_cast<size_t>(f) * sizeof(uint32_t));
        if (f > 1u) lch_ifft_scalar(tmp_c, f, v_shift);
        const uint32_t k_f = log2_pow2_u32(f);
        for (uint32_t delta = f; delta < g; delta += f) {
            uint32_t* dst = p_buf + delta;
            std::memcpy(dst, tmp_c, static_cast<size_t>(f) * sizeof(uint32_t));
            if (f > 1u) lch_fft_scalar(dst, f, v_shift ^ delta);
            if (deg_m == f) {
                const uint32_t lead = eval_s_subspace(k_f, delta);
                for (uint32_t i = 0u; i < f; ++i) dst[i] ^= lead;
            }
        }
    }

    void nw6_eval_subprod_leaf16(const Nw6Tree& tr,
                                 uint32_t e_off,
                                 uint32_t e_cnt,
                                 uint32_t g,
                                 uint32_t* out) const noexcept {
        uint32_t xpts[16];
        for (uint32_t j = 0u; j < e_cnt; ++j) {
            xpts[j] = point(tr.erased_slot[e_off + j] + T);
        }
        for (uint32_t r = 0u; r < g; ++r) {
            const uint32_t u = point(tr.v ^ r);
            uint32_t prod = 1u;
            for (uint32_t j = 0u; j < e_cnt; ++j) {
                prod = gf_mul(prod, u ^ xpts[j]);
            }
            out[r] = prod;
        }
    }

    void nw6_eval_subprod_le32(const Nw6Tree& tr,
                               uint32_t e_off,
                               uint32_t e_cnt,
                               uint32_t g,
                               uint32_t* out,
                               uint32_t* tmp_c) const noexcept {
        if (e_cnt <= 16u) {
            nw6_eval_subprod_leaf16(tr, e_off, e_cnt, g, out);
            return;
        }
        const uint32_t mid = e_cnt >> 1u;
        const uint32_t r_cnt = e_cnt - mid;
        const uint32_t fL = next_pow2_u32(mid);
        const uint32_t fR = next_pow2_u32(r_cnt);
        uint32_t buf_l[64];
        uint32_t buf_r[64];
        nw6_eval_subprod_leaf16(tr, e_off, mid, fL, buf_l);
        nw6_eval_subprod_leaf16(tr, e_off + mid, r_cnt, fR, buf_r);
        nw6_extend_monic_small(buf_l, mid, fL, g, tr.v, tmp_c);
        nw6_extend_monic_small(buf_r, r_cnt, fR, g, tr.v, tmp_c);
        for (uint32_t r = 0u; r < g; ++r) out[r] = gf_mul(buf_l[r], buf_r[r]);
    }

    CHEETAH_NOINLINE void nw6_eval_subprod_small(const Nw6Tree& tr,
                                                 uint32_t e_off,
                                                 uint32_t e_cnt,
                                                 uint32_t g,
                                                 uint32_t* out,
                                                 uint32_t* tmp_c) const noexcept {
        if (e_cnt <= 32u) {
            nw6_eval_subprod_le32(tr, e_off, e_cnt, g, out, tmp_c);
            return;
        }
        const uint32_t mid = e_cnt >> 1u;
        const uint32_t r_cnt = e_cnt - mid;
        const uint32_t fL = next_pow2_u32(mid);
        const uint32_t fR = next_pow2_u32(r_cnt);
        uint32_t buf_l[kNw6MaxRecomputeG];
        uint32_t buf_r[kNw6MaxRecomputeG];
        nw6_eval_subprod_le32(tr, e_off, mid, fL, buf_l, tmp_c);
        nw6_eval_subprod_le32(tr, e_off + mid, r_cnt, fR, buf_r, tmp_c);
        nw6_extend_monic_small(buf_l, mid, fL, g, tr.v, tmp_c);
        nw6_extend_monic_small(buf_r, r_cnt, fR, g, tr.v, tmp_c);
        for (uint32_t r = 0u; r < g; ++r) out[r] = gf_mul(buf_l[r], buf_r[r]);
    }

    CHEETAH_NOINLINE void nw6_recompute_children(const Nw6Tree& tr,
                                                 const Nw6Node& nd,
                                                 uint32_t* pl_g,
                                                 uint32_t* pr_g) const noexcept {
        const uint32_t g = nd.g();
        const uint32_t mid = nd.e_cnt >> 1u;
        const uint32_t r_cnt = nd.e_cnt - mid;
        const uint32_t fL = nd.fL();
        const uint32_t fR = nd.fR();
        uint32_t tmp_c[kNw6MaxRecomputeG];
        nw6_eval_subprod_small(tr, nd.e_off, mid, fL, pl_g, tmp_c);
        nw6_extend_monic_small(pl_g, mid, fL, g, tr.v, tmp_c);
        nw6_eval_subprod_small(tr, nd.e_off + mid, r_cnt, fR, pr_g, tmp_c);
        nw6_extend_monic_small(pr_g, r_cnt, fR, g, tr.v, tmp_c);
    }

    CHEETAH_NOINLINE int16_t nw6_build_node(Nw6Tree& tr,
                                            uint32_t root_e_off,
                                            uint32_t root_e_cnt,
                                            uint32_t root_g,
                                            uint32_t* root_eval_out,
                                            uint32_t* tmp_c,
                                            uint32_t* build_scratch,
                                            uint32_t root_scratch_off,
                                            bool& ok) const noexcept {
        struct BuildFrame {
            uint32_t* p_eval_out;
            uint32_t* pl_g;
            uint32_t e_off;
            uint32_t e_cnt;
            uint32_t g;
            uint32_t scratch_off;
            int16_t my_id;
            uint16_t p_off;
            uint8_t stage;
        };
        static constexpr uint32_t kMaxBuildDepth = kMaxPhiLCH32Dim + 3u;
        BuildFrame stk[kMaxBuildDepth];
        uint32_t sp = 0u;
        stk[sp++] = BuildFrame{root_eval_out, nullptr, root_e_off, root_e_cnt,
                               root_g, root_scratch_off, -1, kNw6RecomputePoly, 0u};
        int16_t last_id = -1;

        while (sp > 0u) {
            BuildFrame& fr = stk[sp - 1u];
            if (fr.stage == 0u) {
                if (!ok || tr.node_cnt >= tr.node_cap) {
                    ok = false;
                    return -1;
                }
                const int16_t my_id = static_cast<int16_t>(tr.node_cnt++);
                fr.my_id = my_id;
                Nw6Node nd;
                nd.e_off = static_cast<uint16_t>(fr.e_off);
                nd.e_cnt = static_cast<uint16_t>(fr.e_cnt);
                nd.poly_off = kNw6RecomputePoly;
                nd.set_g_and_right(fr.g, -1);
                tr.store_node(my_id, nd);

                if (fr.e_cnt <= 4u) {
                    uint32_t xpts[4];
                    for (uint32_t j = 0u; j < fr.e_cnt; ++j) {
                        xpts[j] = point(tr.erased_slot[fr.e_off + j] + T);
                    }
                    for (uint32_t r = 0u; r < fr.g; ++r) {
                        const uint32_t u = point(tr.v ^ r);
                        uint32_t prod = 1u;
                        for (uint32_t j = 0u; j < fr.e_cnt; ++j) prod = gf_mul(prod, u ^ xpts[j]);
                        fr.p_eval_out[r] = prod;
                    }
                    last_id = my_id;
                    --sp;
                    continue;
                }

                const uint32_t g = fr.g;
                const uint32_t mid = fr.e_cnt >> 1u;
                const uint32_t fL = next_pow2_u32(mid);
                uint16_t p_off = kNw6RecomputePoly;
                uint32_t* pl_g = nullptr;
                uint32_t next_scratch = fr.scratch_off;
                if (g >= tr.cache_min_g && tr.ws_poly_used + 2u * g <= tr.ws_pool_cap) {
                    p_off = static_cast<uint16_t>(tr.ws_poly_used);
                    pl_g = tr.ws_poly_pool + tr.ws_poly_used;
                    tr.ws_poly_used += 2u * g;
                } else if (g >= tr.cache_min_g && tr.stack_poly_used + 2u * g <= tr.stack_poly_cap) {
                    p_off = static_cast<uint16_t>(tr.ws_pool_cap + tr.stack_poly_used);
                    pl_g = tr.stack_poly_pool + tr.stack_poly_used;
                    tr.stack_poly_used += 2u * g;
                } else if (g <= kNw6MaxRecomputeG) {
                    pl_g = build_scratch + fr.scratch_off;
                    next_scratch = fr.scratch_off + 2u * g;
                } else {
                    ok = false;
                    return -1;
                }
                if (sp >= kMaxBuildDepth) {
                    ok = false;
                    return -1;
                }
                fr.p_off = p_off;
                fr.pl_g = pl_g;
                fr.scratch_off = next_scratch;
                fr.stage = 1u;
                stk[sp++] = BuildFrame{pl_g, nullptr, fr.e_off, mid,
                                       fL, next_scratch, -1, kNw6RecomputePoly, 0u};
            } else if (fr.stage == 1u) {
                if (!ok || last_id != fr.my_id + 1 || sp >= kMaxBuildDepth) {
                    ok = false;
                    return -1;
                }
                const uint32_t mid = fr.e_cnt >> 1u;
                const uint32_t r_cnt = fr.e_cnt - mid;
                const uint32_t fR = next_pow2_u32(r_cnt);
                fr.stage = 2u;
                stk[sp++] = BuildFrame{fr.pl_g + fr.g, nullptr, fr.e_off + mid, r_cnt,
                                       fR, fr.scratch_off, -1, kNw6RecomputePoly, 0u};
            } else {
                const int16_t r_id = last_id;
                if (!ok || r_id <= 0) {
                    ok = false;
                    return -1;
                }
                const uint32_t g = fr.g;
                const uint32_t mid = fr.e_cnt >> 1u;
                const uint32_t r_cnt = fr.e_cnt - mid;
                const uint32_t fL = next_pow2_u32(mid);
                const uint32_t fR = next_pow2_u32(r_cnt);
                uint32_t* const pl_g = fr.pl_g;
                uint32_t* const pr_g = pl_g + g;
                nw6_extend_monic(pl_g, mid, fL, g, tr.v, tmp_c);
                nw6_extend_monic(pr_g, r_cnt, fR, g, tr.v, tmp_c);
                for (uint32_t r = 0u; r < g; ++r) {
                    fr.p_eval_out[r] = gf_mul(pl_g[r], pr_g[r]);
                }
                Nw6Node nd;
                nd.e_off = static_cast<uint16_t>(fr.e_off);
                nd.e_cnt = static_cast<uint16_t>(fr.e_cnt);
                nd.poly_off = fr.p_off;
                nd.set_g_and_right(g, r_id);
                tr.store_node(fr.my_id, nd);
                last_id = fr.my_id;
                --sp;
            }
        }
        return last_id;
    }

    CHEETAH_NOINLINE void nw6_eval_ut_scalar(const Nw6Tree& tr,
                                             int16_t root_idx,
                                             const uint32_t* root_eta,
                                             uint32_t* stack_buf,
                                             uint32_t root_stack_off,
                                             uint32_t* recomp_buf,
                                             uint32_t /*recomp_off*/,
                                             uint32_t* z_out) const noexcept {
        struct DfsFrame {
            const uint32_t* eta;
            uint32_t stack_off;
            int16_t node_idx;
            uint8_t stage;
        };
        DfsFrame dfs[24];
        uint32_t sp = 0u;
        dfs[sp++] = DfsFrame{root_eta, root_stack_off, root_idx, 0u};

        auto restrict_scalar = [&](const uint32_t* eta_in, uint32_t g, const uint32_t* sib_p,
                                   uint32_t f, uint32_t* dst, uint32_t* tmp) noexcept {
            if (f == g) {
                for (uint32_t r = 0u; r < g; ++r) dst[r] = gf_mul(eta_in[r], sib_p[r]);
                return;
            }
            bool acc_any = false;
            for (uint32_t delta = f; delta < g; delta += f) {
                uint32_t* work = acc_any ? tmp : dst;
                bool any_nz = false;
                for (uint32_t r = 0u; r < f; ++r) {
                    const uint32_t val = gf_mul(eta_in[delta + r], sib_p[delta + r]);
                    work[r] = val;
                    if (val != 0u) any_nz = true;
                }
                if (!any_nz) continue;
                if (f > 1u) lch_ifft_u32(work, f, tr.v ^ delta);
                if (!acc_any) {
                    acc_any = true;
                } else {
                    for (uint32_t r = 0u; r < f; ++r) dst[r] ^= tmp[r];
                }
            }
            if (acc_any) {
                if (f > 1u) lch_fft_u32(dst, f, tr.v);
                for (uint32_t r = 0u; r < f; ++r) dst[r] ^= gf_mul(eta_in[r], sib_p[r]);
            } else {
                for (uint32_t r = 0u; r < f; ++r) dst[r] = gf_mul(eta_in[r], sib_p[r]);
            }
        };

        while (sp > 0u) {
            DfsFrame& fr = dfs[sp - 1u];
            const Nw6Node nd = tr.load_node(fr.node_idx);
            const uint32_t g = nd.g();
            if (nd.is_leaf()) {
                const uint32_t* eta_leaf = fr.eta;
                --sp;
                uint32_t xpts[4];
                for (uint32_t j = 0u; j < nd.e_cnt; ++j) xpts[j] = point(tr.erased_slot[nd.e_off + j] + T);
                for (uint32_t d = 0u; d < nd.e_cnt; ++d) {
                    uint32_t acc = 0u;
                    for (uint32_t r = 0u; r < g; ++r) {
                        const uint32_t er = eta_leaf[r];
                        if (er == 0u) continue;
                        const uint32_t u = point(tr.v ^ r);
                        uint32_t prod = 1u;
                        for (uint32_t j = 0u; j < nd.e_cnt; ++j) {
                            if (j != d) prod = gf_mul(prod, u ^ xpts[j]);
                        }
                        acc ^= gf_mul(er, prod);
                    }
                    z_out[nd.e_off + d] = acc;
                }
                continue;
            }

            if (fr.stage == 0u) {
                fr.stage = 1u;
                const uint32_t* pr_g = nullptr;
                if (nd.poly_off != kNw6RecomputePoly) {
                    pr_g = nw6_poly_ptr_const(tr, nd.poly_off) + g;
                } else {
                    nw6_recompute_single_child(tr, nd, /*want_right=*/true, recomp_buf);
                    pr_g = recomp_buf;
                }
                const uint32_t fL = nd.fL();
                uint32_t* dst_l = stack_buf + fr.stack_off;
                restrict_scalar(fr.eta, g, pr_g, fL, dst_l, dst_l + fL);
                dfs[sp++] = DfsFrame{dst_l, fr.stack_off + fL, static_cast<int16_t>(fr.node_idx + 1), 0u};
            } else {
                const uint32_t* cur_eta = fr.eta;
                const uint32_t cur_off = fr.stack_off;
                const uint32_t* pl_g = nullptr;
                if (nd.poly_off != kNw6RecomputePoly) {
                    pl_g = nw6_poly_ptr_const(tr, nd.poly_off);
                } else {
                    nw6_recompute_single_child(tr, nd, /*want_right=*/false, recomp_buf);
                    pl_g = recomp_buf;
                }
                const uint32_t fR = nd.fR();
                uint32_t* dst_r = stack_buf + cur_off;
                restrict_scalar(cur_eta, g, pl_g, fR, dst_r, dst_r + fR);
                fr = DfsFrame{dst_r, cur_off + fR, nd.right(), 0u};
            }
        }
    }

    // Precompute NW-6 complement polynomial C(u) into ws.loc_aux + T BEFORE allocating Nw6Tree on stack
    // so lch_subproduct_tree_batch32_leaf never shares stack space with Nw6Tree!
    [[nodiscard]] CHEETAH_NOINLINE bool precompute_nw6_complement(const uint8_t* erased_mask,
                                                                  const WsLayout& ws,
                                                                  uint32_t q,
                                                                  uint32_t v,
                                                                  PinnedThreadPool* pool) const noexcept {
        uint32_t* comp_roots = ws.loc_aux;          // [0 .. T)
        uint32_t* c_vals_out = ws.loc_aux + T;      // [T .. 2*T)
        uint32_t comp_cnt = 0u;
        for (uint32_t r = 0u; r < q; ++r) {
            const uint32_t i = v + r;
            const bool unk = (i >= M) || (erased_mask[K + i] != 0u);
            if (unk) comp_roots[comp_cnt++] = i;
        }
        if (comp_cnt == 0u) {
            for (uint32_t r = 0u; r < q; ++r) c_vals_out[r] = 1u;
        } else if (comp_cnt <= 32u) {
            precompute_nw6_complement_small(comp_roots, comp_cnt, erased_mask, q, v, c_vals_out);
        } else {
            if (!lch_subproduct_tree_idx_par(comp_roots, comp_cnt, ws.loc_lam_poly, ws.loc_scratch, pool)) {
                return false;
            }
            if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, comp_cnt + 1u, v, q, c_vals_out, pool)) {
                return false;
            }
        }
        return true;
    }

    CHEETAH_NOINLINE void precompute_nw6_complement_small(const uint32_t* comp_roots,
                                                          uint32_t comp_cnt,
                                                          const uint8_t* erased_mask,
                                                          uint32_t q,
                                                          uint32_t v,
                                                          uint32_t* c_vals_out) const noexcept {
        uint32_t cpts[32];
        for (uint32_t j = 0u; j < comp_cnt; ++j) cpts[j] = point(comp_roots[j]);
        for (uint32_t r = 0u; r < q; ++r) {
            const uint32_t i = v + r;
            if (i >= M || erased_mask[K + i] != 0u) {
                c_vals_out[r] = 0u;
                continue;
            }
            const uint32_t u = point(v ^ r);
            uint32_t prod = 1u;
            for (uint32_t j = 0u; j < comp_cnt; ++j) prod = gf_mul(prod, u ^ cpts[j]);
            c_vals_out[r] = prod;
        }
    }

    CHEETAH_NOINLINE bool build_nw6_plan(Nw6Tree& tr,
                                         const uint8_t* erased_mask,
                                         const WsLayout& ws,
                                         uint32_t num_dirty_bulk,
                                         uint32_t b_cnt,
                                         uint32_t q,
                                         uint32_t v,
                                         PinnedThreadPool* pool) const noexcept {
        // Requires idle ws.slabs_base (>= 2 * T * 128 B = 64 * T u32 words) for build temporaries.
        if (ws.nw6_nodes_ws == nullptr || ws.nw6_poly_ws == nullptr ||
            static_cast<size_t>(2u) * ws.slab_bytes < static_cast<size_t>(24u) * static_cast<size_t>(T) * sizeof(uint32_t)) {
            return false;
        }
        tr.q = q;
        tr.v = v;
        tr.b_cnt = b_cnt;
        tr.ws_pool_cap = static_cast<uint32_t>(
            std::min<uint64_t>(uint64_t{5u} * static_cast<uint64_t>(T) + 128u - q, uint64_t{32768u}));
        tr.stack_poly_cap = (T >= 4096u) ? kNw6WidePolyWords : kNw6StackPolyWords;
        {
            uint32_t min_g = 256u;
            if (q <= 256u) {
                min_g = 8u;
            } else {
                const uint32_t avail_words = tr.ws_pool_cap + tr.stack_poly_cap;
                uint32_t cand = q;
                uint32_t need = 2u * q;
                while (cand > 8u && need + 2u * q <= avail_words) {
                    cand >>= 1u;
                    need += 2u * q;
                }
                min_g = cand;
            }
            tr.cache_min_g = min_g;
        }
        tr.ws_poly_used = 0u;
        tr.stack_poly_used = 0u;
        tr.node_cnt = 0u;
        tr.root = -1;
        tr.erased_slot = ws.loc_lam_poly;      // [0 .. b_cnt <= 2048)
        tr.inv_scale = ws.loc_aux;             // [0 .. b_cnt)
        tr.c_vals = ws.loc_aux + T;            // [T .. T + q), precomputed by precompute_nw6_complement!
        tr.p_root = ws.loc_scratch;            // [0 .. q)
        tr.ws_poly_pool = ws.loc_scratch + q;  // [q .. 5*T + 128)
        tr.stack_poly_pool = ws.nw6_poly_ws;   // [0 .. tr.stack_poly_cap) in workspace (0 stack!)
        if (b_cnt > 1024u) {
            if (T < 4096u) return false;
            tr.nodes_u32 = ws.loc_lam_poly + 2048u;
            tr.node_cap = kNw6MaxWsNodes;
        } else {
            tr.nodes_u32 = ws.nw6_nodes_ws;
            tr.node_cap = kNw6MaxStackNodes;
        }

        std::memset(tr.is_obs_bits, 0, sizeof(tr.is_obs_bits));
        for (uint32_t r = 0u; r < q; ++r) {
            const uint32_t i = v + r;
            if (i < M && erased_mask[K + i] == 0u) tr.set_obs(r);
        }

        uint32_t e_idx = 0u;
        for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
            const uint32_t blk = ws.dirty_blk_list[di];
            const uint32_t pos = (blk - 1u) * T;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) {
                    tr.erased_slot[e_idx++] = pos + i;
                }
            }
        }

        // All build-time temporaries live in idle ws.slabs_base (64B-aligned, >= 64*T u32 words -> 0 stack!).
        uint32_t* sb_u32 = reinterpret_cast<uint32_t*>(ws.slabs_base);
        uint32_t* tmp_c = sb_u32;                                         // [0 .. T)
        uint32_t* obs_p = sb_u32 + T;                                     // [T .. 2*T)
        uint32_t* obs_inv_p = sb_u32 + static_cast<size_t>(2u) * T;       // [2*T .. 3*T)
        uint32_t* eta_norm = sb_u32 + static_cast<size_t>(3u) * T;        // [3*T .. 4*T)
        uint32_t* z0 = sb_u32 + static_cast<size_t>(4u) * T;              // [4*T .. 5*T)
        uint32_t* scalar_stack = sb_u32 + static_cast<size_t>(5u) * T;    // [5*T .. 7*T)
        uint32_t* denom = sb_u32 + static_cast<size_t>(7u) * T;           // [7*T .. 8*T)
        uint32_t* build_scratch = sb_u32 + static_cast<size_t>(8u) * T;   // [8*T .. 24*T), >= 512 words

        // 1. Build binary subproduct tree on erased data coordinates E.
        bool ok = true;
        tr.root = nw6_build_node(tr, 0u, b_cnt, q, tr.p_root, tmp_c, build_scratch, 0u, ok);
        if (!ok || tr.root < 0) return false;

        // 2. 1-Column Char-2 Derivative Normalization: eta_norm[r] = sqrt(C(r) / P(r)) on observed r!
        uint32_t obs_cnt = 0u;
        for (uint32_t r = 0u; r < q; ++r) {
            if (tr.is_obs(r)) obs_p[obs_cnt++] = tr.p_root[r];
        }
        if (!montgomery_batch_inv_par(obs_p, obs_inv_p, obs_cnt, pool)) return false;

        uint32_t oc = 0u;
        for (uint32_t r = 0u; r < q; ++r) {
            if (tr.is_obs(r)) {
                eta_norm[r] = gf32_sqrt(gf_mul(tr.c_vals[r], obs_inv_p[oc++]));
            } else {
                eta_norm[r] = 0u;
            }
        }

        nw6_eval_ut_scalar(tr, tr.root, eta_norm, scalar_stack, 0u, build_scratch, 0u, z0);

        for (uint32_t i = 0u; i < b_cnt; ++i) {
            const uint32_t st_x = eval_s_subspace(t_dim, tr.erased_slot[i] + T);
            const uint32_t z0_sq = gf_mul(z0[i], z0[i]);
            denom[i] = gf_mul(st_x, z0_sq);
        }
        if (!montgomery_batch_inv_par(denom, tr.inv_scale, b_cnt, pool)) return false;
        const uint32_t c_t = c[t_dim];
        if (c_t != 1u) {
            for (uint32_t i = 0u; i < b_cnt; ++i) tr.inv_scale[i] = gf_mul(tr.inv_scale[i], c_t);
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool exec_nw6_leaf(const Nw6Tree& tr,
                                        const Nw6Node& nd,
                                        const uint8_t* eta_ptr,
                                        uint8_t* const* shards,
                                        size_t off,
                                        size_t len,
                                        size_t stride,
                                        uint32_t lt,
                                        uint32_t ts,
                                        SpinBarrier* bar) const noexcept {
        const uint32_t g = nd.g();
        const uint32_t k_out = nd.e_cnt;
        uint32_t xpts[4];
        for (uint32_t j = 0u; j < k_out; ++j) xpts[j] = point(tr.erased_slot[nd.e_off + j] + T);
        // Leaf nodes always have e_cnt <= 4 and g = next_pow2(e_cnt) <= 4; keep weights tiny on stack (< 1 KiB).
        uint32_t w_u32[4][4]{};
        for (uint32_t d = 0u; d < k_out; ++d) {
            const uint32_t sc = tr.inv_scale[nd.e_off + d];
            for (uint32_t r = 0u; r < g; ++r) {
                const uint32_t u = point(tr.v ^ r);
                uint32_t prod = 1u;
                for (uint32_t j = 0u; j < k_out; ++j) {
                    if (j != d) prod = gf_mul(prod, u ^ xpts[j]);
                }
                w_u32[d][r] = gf_mul(sc, prod);
            }
        }
        auto emit_leaf_slice = [&](uint8_t* const* dsts, const uint8_t* const* srcs, size_t slen) noexcept {
            if (kt->loc_ops != nullptr) {
                alignas(64) r2b32::LinTw32 ltw[4][4];
                const r2b32::LinTw32* ltw_ptrs[4]{};
                for (uint32_t d = 0u; d < k_out; ++d) {
                    for (uint32_t r = 0u; r < g; ++r) ltw[d][r] = make_lin_tw32_fast(w_u32[d][r]);
                    ltw_ptrs[d] = ltw[d];
                }
                accum_fewloss_lin_precomp(k_out, dsts, srcs, ltw_ptrs, g, slen, true, false);
                return;
            }
            Tower32Twiddle tw_batch[4][4];
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (uint32_t r = 0u; r < g; ++r) {
                    tw_batch[d][r] = make_tower32_twiddle(w_u32[d][r], alpha, beta);
                }
            }
            if (k_out == 1u) {
                kt->bary32_accum_1(dsts[0], srcs, tw_batch[0], g, 0u, slen, true, false);
            } else if (k_out == 2u) {
                kt->bary32_accum_2(dsts[0], dsts[1], srcs, tw_batch[0], tw_batch[1], g, 0u, slen, true, false);
            } else if (k_out == 3u) {
                kt->bary32_accum_3(dsts, srcs, tw_batch[0], tw_batch[1], tw_batch[2], g, 0u, slen, true, false);
            } else {
                kt->bary32_accum_4(dsts, srcs, tw_batch[0], tw_batch[1], tw_batch[2], tw_batch[3],
                                   g, 0u, slen, true, false);
            }
        };
        if (len < 128u) {
            if (lt == 0u) {
                const uint8_t* srcs[4]{};
                for (uint32_t r = 0u; r < g; ++r) srcs[r] = eta_ptr + static_cast<size_t>(r) * size_t{128u};
                alignas(64) uint8_t tmp128[4][128];
                uint8_t* dsts[4]{};
                for (uint32_t d = 0u; d < k_out; ++d) dsts[d] = tmp128[d];
                emit_leaf_slice(dsts, srcs, size_t{128u});
                for (uint32_t d = 0u; d < k_out; ++d) {
                    store_row_slice(shards[tr.erased_slot[nd.e_off + d]], tmp128[d], off, len, false);
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        // Split len (multiple of 128B) across ts threads in 128B-aligned column blocks (0 divergence!)
        const size_t n128 = len >> 7u;
        const size_t cb = ((n128 * lt) / ts) << 7u;
        const size_t ce = ((n128 * (lt + 1u)) / ts) << 7u;
        if (cb < ce) {
            const uint8_t* srcs[4]{};
            for (uint32_t r = 0u; r < g; ++r) srcs[r] = eta_ptr + static_cast<size_t>(r) * stride + cb;
            uint8_t* dsts[4]{};
            for (uint32_t d = 0u; d < k_out; ++d) dsts[d] = shards[tr.erased_slot[nd.e_off + d]] + off + cb;
            emit_leaf_slice(dsts, srcs, ce - cb);
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    CHEETAH_NOINLINE void nw6_recompute_single_child(const Nw6Tree& tr,
                                                     const Nw6Node& nd,
                                                     bool want_right,
                                                     uint32_t* out_g) const noexcept {
        const uint32_t g = nd.g();
        const uint32_t mid = nd.e_cnt >> 1u;
        const uint32_t r_cnt = nd.e_cnt - mid;
        uint32_t tmp_c[kNw6MaxRecomputeG];
        if (!want_right) {
            const uint32_t fL = nd.fL();
            nw6_eval_subprod_small(tr, nd.e_off, mid, fL, out_g, tmp_c);
            nw6_extend_monic_small(out_g, mid, fL, g, tr.v, tmp_c);
        } else {
            const uint32_t fR = nd.fR();
            nw6_eval_subprod_small(tr, nd.e_off + mid, r_cnt, fR, out_g, tmp_c);
            nw6_extend_monic_small(out_g, r_cnt, fR, g, tr.v, tmp_c);
        }
    }

    [[nodiscard]] CHEETAH_NOINLINE bool exec_nw6_restrict_child(const Nw6Tree& tr,
                                                  int16_t cur_node_idx,
                                                  uint32_t g,
                                                  const uint32_t* sib_p,
                                                  uint32_t f,
                                                  const uint8_t* cur_eta,
                                                  uint8_t* dst,
                                                  uint8_t* tmp_f,
                                                  size_t stride,
                                                  uint32_t lt,
                                                  uint32_t ts,
                                                  SpinBarrier* bar,
                                                  StageCtx stg) const noexcept {
        const uint32_t rb_g = static_cast<uint32_t>((static_cast<uint64_t>(g) * lt) / ts);
        const uint32_t re_g = static_cast<uint32_t>((static_cast<uint64_t>(g) * (lt + 1u)) / ts);
        const uint32_t rb_f = static_cast<uint32_t>((static_cast<uint64_t>(f) * lt) / ts);
        const uint32_t re_f = static_cast<uint32_t>((static_cast<uint64_t>(f) * (lt + 1u)) / ts);
        if (f == g) {
            for (uint32_t r = rb_g; r < re_g; ++r) {
                const uint32_t sp = sib_p[r];
                uint8_t* dr = dst + static_cast<size_t>(r) * stride;
                const uint8_t* sr = cur_eta + static_cast<size_t>(r) * stride;
                if (sp == 0u) std::memset(dr, 0, stride);
                else if (sp == 1u) kt->copy_mem(dr, sr, stride);
                else kt->tower32_scale(dr, sr, make_tower32_twiddle(sp, alpha, beta), stride);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            return true;
        }
        bool acc_any = false;
        for (uint32_t delta = f; delta < g; delta += f) {
            if (cur_node_idx == tr.root) {
                bool any_obs = false;
                for (uint32_t r = 0u; r < f; ++r) {
                    if (tr.is_obs(delta + r)) { any_obs = true; break; }
                }
                if (!any_obs) continue;
            }
            uint8_t* work = acc_any ? tmp_f : dst;
            for (uint32_t r = rb_f; r < re_f; ++r) {
                const uint32_t sp = sib_p[delta + r];
                uint8_t* wr = work + static_cast<size_t>(r) * stride;
                const uint8_t* sr = cur_eta + static_cast<size_t>(delta + r) * stride;
                if (sp == 0u) std::memset(wr, 0, stride);
                else if (sp == 1u) kt->copy_mem(wr, sr, stride);
                else kt->tower32_scale(wr, sr, make_tower32_twiddle(sp, alpha, beta), stride);
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            if (f > 1u && !ifft_slab(work, f, tr.v ^ delta, stride, f, lt, ts, bar, stg)) return false;
            if (!acc_any) {
                acc_any = true;
            } else {
                if (rb_f < re_f) {
                    kt->xor_mem(dst + static_cast<size_t>(rb_f) * stride,
                                tmp_f + static_cast<size_t>(rb_f) * stride,
                                static_cast<size_t>(re_f - rb_f) * stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }
        }
        if (acc_any && f > 1u) {
            if (!fft_slab(dst, f, tr.v, stride, f, lt, ts, bar, stg)) return false;
        }
        for (uint32_t r = rb_f; r < re_f; ++r) {
            const uint32_t sp = sib_p[r];
            uint8_t* dr = dst + static_cast<size_t>(r) * stride;
            const uint8_t* sr = cur_eta + static_cast<size_t>(r) * stride;
            if (!acc_any) {
                if (sp == 0u) std::memset(dr, 0, stride);
                else if (sp == 1u) kt->copy_mem(dr, sr, stride);
                else kt->tower32_scale(dr, sr, make_tower32_twiddle(sp, alpha, beta), stride);
            } else {
                if (sp == 1u) kt->xor_mem(dr, sr, stride);
                else if (sp != 0u) kt->tower32_scale_xor(dr, sr, make_tower32_twiddle(sp, alpha, beta), stride);
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool exec_nw6_payload_dfs(const Nw6Tree& tr,
                                               int16_t root_idx,
                                               const uint8_t* root_eta,
                                               uint8_t* slab_a,
                                               uint8_t* const* shards,
                                               size_t off,
                                               size_t len,
                                               size_t stride,
                                               uint32_t lt,
                                               uint32_t ts,
                                               SpinBarrier* bar,
                                               StageCtx stg) const noexcept {
        struct DfsFrame {
            const uint8_t* eta_ptr;
            uint32_t stack_off;
            int16_t node_idx;
            uint8_t stage;
        };
        DfsFrame dfs[24];
        uint32_t sp = 0u;
        dfs[sp++] = DfsFrame{root_eta, 0u, root_idx, 0u};
        uint32_t local_poly[kNw6MaxRecomputeG];
        while (sp > 0u) {
            DfsFrame& fr = dfs[sp - 1u];
            const Nw6Node nd = tr.load_node(fr.node_idx);
            if (nd.is_leaf()) {
                --sp;
                if (!exec_nw6_leaf(tr, nd, fr.eta_ptr, shards, off, len, stride, lt, ts, bar)) return false;
                continue;
            }
            const uint32_t g = nd.g();
            if (fr.stage == 0u) {
                fr.stage = 1u;
                const uint32_t* pr_g = nullptr;
                if (nd.poly_off != kNw6RecomputePoly) {
                    pr_g = nw6_poly_ptr_const(tr, nd.poly_off) + g;
                } else {
                    nw6_recompute_single_child(tr, nd, /*want_right=*/true, local_poly);
                    pr_g = local_poly;
                }
                const uint32_t fL = nd.fL();
                uint8_t* dst_l = slab_a + static_cast<size_t>(fr.stack_off) * stride;
                if (!exec_nw6_restrict_child(tr, fr.node_idx, g, pr_g, fL, fr.eta_ptr, dst_l,
                                        dst_l + static_cast<size_t>(fL) * stride,
                                        stride, lt, ts, bar, stg)) return false;
                dfs[sp] = DfsFrame{dst_l, fr.stack_off + fL, static_cast<int16_t>(fr.node_idx + 1), 0u};
                ++sp;
            } else {
                const int16_t cur_idx = fr.node_idx;
                const uint8_t* cur_eta = fr.eta_ptr;
                const uint32_t cur_off = fr.stack_off;
                const uint32_t* pl_g = nullptr;
                if (nd.poly_off != kNw6RecomputePoly) {
                    pl_g = nw6_poly_ptr_const(tr, nd.poly_off);
                } else {
                    nw6_recompute_single_child(tr, nd, /*want_right=*/false, local_poly);
                    pl_g = local_poly;
                }
                const uint32_t fR = nd.fR();
                uint8_t* dst_r = slab_a + static_cast<size_t>(cur_off) * stride;
                if (!exec_nw6_restrict_child(tr, cur_idx, g, pl_g, fR, cur_eta, dst_r,
                                        dst_r + static_cast<size_t>(fR) * stride,
                                        stride, lt, ts, bar, stg)) return false;
                // Tail-replace current frame with right child (`sp` bounded by <= log2(kNw6MaxQ) + 1 <= 12!).
                fr = DfsFrame{dst_r, cur_off + fR, nd.right(), 0u};
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Unified HighRate Alg-5 Decoder (ALGO-03 Reduced Quotient Locator +
    // ALGO-02 Cropped Shifted Bulk IFFT + NW-6 Transposed Product Tree; Zero-Spillover & Spillover!)
    // ------------------------------------------------------------------------

    struct HighAlg5Ctx {
        uint32_t b_cnt = 0u;
        uint32_t num_dirty_bulk = 0u;
        uint32_t q = 0u;
        uint32_t l = 0u;
        uint32_t v = 0u;
        uint32_t in_blk0_cnt = 0u;
        uint32_t in_blk0_max_rel = 0u;
        uint32_t out_blk0_cnt = 0u;
        uint32_t outside_par_cnt = 0u;
        uint32_t out_par_q = 0u;
        uint32_t out_par_l = 0u;
        uint32_t out_par_v = 0u;
        bool use_cropped_h0 = false;
        bool recover_outside_inline = true;
        bool is_single_thread = false;
        bool is_shard_chunk = false;
    };

    CHEETAH_NOINLINE bool decode_high_alg5_prepare_ctx(const uint8_t* erased_mask,
                                                       DecodeMode mode,
                                                       const WsLayout& ws,
                                                       PinnedThreadPool* pool,
                                                       HighAlg5Ctx& ctx,
                                                       uint32_t& out_e_red,
                                                       uint32_t& out_total_blk0_targets,
                                                       bool& out_want_nw6) const noexcept {
        // 1. Scan bulk blocks for erasures and count Block-0 output targets
        uint32_t b_cnt = 0u;
        uint32_t num_dirty_bulk = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            uint32_t blk_erased = 0u;
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) ++blk_erased;
            }
            ws.blk_erased_flag[blk] = (blk_erased > 0u) ? uint8_t{1} : uint8_t{0};
            if (blk_erased > 0u) {
                ws.dirty_blk_list[num_dirty_bulk++] = blk;
                b_cnt += blk_erased;
            }
        }

        auto is_blk0_unknown = [&](uint32_t i) noexcept -> bool {
            if (i < M) return erased_mask[K + i] != 0u;
            if (!has_spillover) return true;  // punctured parity
            const uint32_t sj = i - M;
            if (sj < spillover_count) return erased_mask[bulk_k + sj] != 0u;
            return false;  // virtual shortened zero (known = 0)
        };
        auto is_blk0_target = [&](uint32_t i) noexcept -> bool {
            if (i < M) return (mode == DecodeMode::RecoverAllErased) && (erased_mask[K + i] != 0u);
            if (!has_spillover) return false;
            const uint32_t sj = i - M;
            return (sj < spillover_count) && (erased_mask[bulk_k + sj] != 0u);
        };

        uint32_t total_blk0_targets = 0u;
        for (uint32_t i = 0u; i < T; ++i) {
            if (is_blk0_target(i)) ++total_blk0_targets;
        }
        if (b_cnt == 0u && total_blk0_targets == 0u) return false;

        // 2. ALGO-03: Select minimal aligned subcoset W = omega_v + V_l (size q = 2^l <= T)
        //    such that b_cnt + g_cnt + |J(v, q)| <= q, minimizing |J| (preferring v = 0 on ties).
        const uint32_t g_cnt = has_spillover ? (T - M) : 0u;
        const uint32_t min_q = std::max<uint32_t>(1u, b_cnt + g_cnt);
        uint32_t q = T;
        uint32_t l = t_dim;
        uint32_t v = 0u;
        for (uint32_t cand_l = 0u; cand_l <= t_dim; ++cand_l) {
            const uint32_t cand_q = uint32_t{1} << cand_l;
            if (cand_q < min_q) continue;
            uint32_t best_v = T;
            uint32_t best_j = cand_q + 1u;
            for (uint32_t cand_v = 0u; cand_v < T; cand_v += cand_q) {
                uint32_t j_cnt = 0u;
                for (uint32_t r = 0u; r < cand_q; ++r) {
                    if (is_blk0_unknown(cand_v + r)) ++j_cnt;
                }
                if (b_cnt + g_cnt + j_cnt <= cand_q && j_cnt < best_j) {
                    best_j = j_cnt;
                    best_v = cand_v;
                    if (j_cnt == 0u) break;
                }
            }
            if (best_v < T) {
                q = cand_q;
                l = cand_l;
                v = best_v;
                break;
            }
        }

        // Decide whether to use cropped bulk IFFT I(T, q) or full-T h_0:
        //   Disabled under Spillover (Q_{B-1} != 0), gamma != 0, or q == T.
        //   Under !has_spillover && gamma == 0 && RecoverAllErased with erased parities outside [v, v+q),
        //   first check if widening (v, q) to a single covering subcoset cov_q < T satisfies
        //   b_cnt + g_cnt + |J| <= cov_q: ONE cropped bulk DRAM pass beats TWO cropped passes (~2x faster!).
        uint32_t out_par_min = T, out_par_max = 0u, outside_par_cnt = 0u;
        uint32_t all_par_min = T, all_par_max = 0u, all_par_cnt = 0u;
        if (!has_spillover && mode == DecodeMode::RecoverAllErased && q < T) {
            for (uint32_t i = 0u; i < M; ++i) {
                if (erased_mask[K + i] != 0u) {
                    if (i < all_par_min) all_par_min = i;
                    if (i > all_par_max) all_par_max = i;
                    ++all_par_cnt;
                    if (i < v || i >= v + q) {
                        if (i < out_par_min) out_par_min = i;
                        if (i > out_par_max) out_par_max = i;
                        ++outside_par_cnt;
                    }
                }
            }
            if (gamma == 0u && outside_par_cnt > 0u && all_par_cnt > 0u) {
                const uint32_t span = all_par_min ^ all_par_max;
                const uint32_t min_cov_l =
                    (span == 0u) ? 0u : (32u - static_cast<uint32_t>(std::countl_zero(span)));
                for (uint32_t cand_l = std::max<uint32_t>(l, min_cov_l); cand_l < t_dim; ++cand_l) {
                    const uint32_t cand_q = uint32_t{1} << cand_l;
                    if (cand_q < min_q) continue;
                    const uint32_t cand_v = all_par_min & ~(cand_q - 1u);
                    uint32_t j_cnt = 0u;
                    for (uint32_t r = 0u; r < cand_q; ++r) {
                        if (is_blk0_unknown(cand_v + r)) ++j_cnt;
                    }
                    if (b_cnt + g_cnt + j_cnt <= cand_q) {
                        q = cand_q;
                        l = cand_l;
                        v = cand_v;
                        outside_par_cnt = 0u;
                        break;
                    }
                }
            }
        }
        uint32_t out_par_q = 0u, out_par_l = 0u, out_par_v = 0u;
        if (outside_par_cnt > 0u) {
            const uint32_t diff = out_par_min ^ out_par_max;
            out_par_l = (diff == 0u) ? 0u : (32u - static_cast<uint32_t>(std::countl_zero(diff)));
            out_par_q = uint32_t{1} << out_par_l;
            out_par_v = out_par_min & ~(out_par_q - 1u);
        }
        const ChunkDispatchPlan base_plan = select_chunk_dispatch(ws, pool);
        // Under 1T (or ButterflyParallel), full-T h_0 fits inside one 32 MiB CCD L3 and beats
        // sub-tiled cropped I(T, q) at q >= T/4 (e=256, 512); under multi-thread ShardChunk,
        // cropped I(T, q) stays L2-resident per core (8x256 KiB = 2 MiB) vs 8x full-T slabs!
        const bool is_mt_shard_chunk = (base_plan.mode == ChunkDispatchMode::ShardChunk);
        const bool crop_q_ok =
            is_mt_shard_chunk ? (q < T) : (q < T && (T <= 4u || q < (T >> 2u)));
        const bool use_cropped_h0 =
            (!has_spillover && gamma == 0u && crop_q_ok) &&
            (outside_par_cnt == 0u || (out_par_q < (T >> 1u)));
        const bool recover_outside_inline = !use_cropped_h0;

        // Full NW-6 eligibility check BEFORE allocating Nw6Tree on stack!
        const uint32_t nw6_max_q = (T >= 4096u) ? kNw6MaxQ : 1024u;
        uint32_t num_dirty_subcosets = 0u;
        if (!has_spillover && gamma == 0u && all_unit_deriv &&
            b_cnt >= 32u && b_cnt <= nw6_max_q && q <= nw6_max_q) {
            for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
                const uint32_t blk = ws.dirty_blk_list[di];
                const uint32_t pos = (blk - 1u) * T;
                const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
                for (uint32_t u = 0u; u < lim; u += q) {
                    const uint32_t sub_lim = std::min<uint32_t>(q, lim - u);
                    for (uint32_t r = 0u; r < sub_lim; ++r) {
                        if (erased_mask[pos + u + r] != 0u) {
                            ++num_dirty_subcosets;
                            break;
                        }
                    }
                }
            }
        }
        const bool want_nw6 =
            (!has_spillover && gamma == 0u && all_unit_deriv &&
             b_cnt >= 32u && b_cnt <= nw6_max_q && q <= nw6_max_q &&
             num_dirty_subcosets >= 8u);

        // 3. Collect reduced locator roots in strictly ascending order: J (in [v, v+q)) then B (bulk)
        auto fill_loc_roots = [&](uint32_t& out_in_cnt, uint32_t& out_in_max) noexcept -> uint32_t {
            uint32_t er = 0u;
            out_in_cnt = 0u;
            out_in_max = 0u;
            for (uint32_t r = 0u; r < q; ++r) {
                const uint32_t i = v + r;
                if (is_blk0_unknown(i)) ws.loc_roots[er++] = i;
                if (is_blk0_target(i)) {
                    ++out_in_cnt;
                    out_in_max = r + 1u;
                }
            }
            for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
                const uint32_t blk = ws.dirty_blk_list[di];
                const uint32_t pos = (blk - 1u) * T;
                const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
                for (uint32_t i = 0u; i < lim; ++i) {
                    if (erased_mask[pos + i] != 0u) ws.loc_roots[er++] = blk * T + i;
                }
            }
            return er;
        };

        uint32_t in_blk0_cnt = 0u;
        uint32_t in_blk0_max_rel = 0u;
        uint32_t e_red = fill_loc_roots(in_blk0_cnt, in_blk0_max_rel);

        ctx = HighAlg5Ctx{};
        ctx.b_cnt = b_cnt;
        ctx.num_dirty_bulk = num_dirty_bulk;
        ctx.q = q;
        ctx.l = l;
        ctx.v = v;
        ctx.in_blk0_cnt = in_blk0_cnt;
        ctx.in_blk0_max_rel = in_blk0_max_rel;
        ctx.outside_par_cnt = outside_par_cnt;
        ctx.out_par_q = out_par_q;
        ctx.out_par_l = out_par_l;
        ctx.out_par_v = out_par_v;
        ctx.use_cropped_h0 = use_cropped_h0;
        ctx.recover_outside_inline = recover_outside_inline;
        ctx.is_single_thread = (base_plan.mode == ChunkDispatchMode::SingleThread);
        ctx.is_shard_chunk = (base_plan.mode == ChunkDispatchMode::ShardChunk);

        out_e_red = e_red;
        out_total_blk0_targets = total_blk0_targets;
        out_want_nw6 = want_nw6;
        return true;
    }

    CHEETAH_NOINLINE uint32_t decode_high_alg5_refill_roots(const uint8_t* erased_mask,
                                                            DecodeMode mode,
                                                            const WsLayout& ws,
                                                            const HighAlg5Ctx& ctx,
                                                            uint32_t& out_in_cnt,
                                                            uint32_t& out_in_max) const noexcept {
        uint32_t er = 0u;
        out_in_cnt = 0u;
        out_in_max = 0u;
        for (uint32_t r = 0u; r < ctx.q; ++r) {
            const uint32_t i = ctx.v + r;
            const bool is_unk = (i < M)
                                    ? (erased_mask[K + i] != 0u)
                                    : (!has_spillover ||
                                       ((i - M) < spillover_count && erased_mask[bulk_k + (i - M)] != 0u));
            const bool is_tgt = (i < M)
                                    ? ((mode == DecodeMode::RecoverAllErased) && (erased_mask[K + i] != 0u))
                                    : (has_spillover && (i - M) < spillover_count &&
                                       erased_mask[bulk_k + (i - M)] != 0u);
            if (is_unk) ws.loc_roots[er++] = i;
            if (is_tgt) {
                ++out_in_cnt;
                out_in_max = r + 1u;
            }
        }
        for (uint32_t di = 0u; di < ctx.num_dirty_bulk; ++di) {
            const uint32_t blk = ws.dirty_blk_list[di];
            const uint32_t pos = (blk - 1u) * T;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) ws.loc_roots[er++] = blk * T + i;
            }
        }
        return er;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_high_alg5_build_lambda(const uint8_t* erased_mask,
                                                                      DecodeMode mode,
                                                                      const WsLayout& ws,
                                                                      PinnedThreadPool* pool,
                                                                      const HighAlg5Ctx& ctx,
                                                                      uint32_t e_red,
                                                                      bool include_bulk_derivs,
                                                                      uint32_t& out_need_cnt,
                                                                      uint32_t& out_ext_cnt) const noexcept {
        auto is_blk0_target = [&](uint32_t i) noexcept -> bool {
            if (i < M) return (mode == DecodeMode::RecoverAllErased) && (erased_mask[K + i] != 0u);
            if (!has_spillover) return false;
            const uint32_t sj = i - M;
            return (sj < spillover_count) && (erased_mask[bulk_k + sj] != 0u);
        };
        const uint32_t q = ctx.q;
        const uint32_t v = ctx.v;
        const uint32_t in_blk0_cnt = ctx.in_blk0_cnt;
        const uint32_t num_dirty_bulk = ctx.num_dirty_bulk;
        const bool recover_outside_inline = ctx.recover_outside_inline;
        uint32_t* lam_w = ws.loc_aux;
        uint32_t* dlam_poly = ws.loc_aux + T;
        uint32_t* d_blk_tmp = ws.loc_scratch;
        uint32_t* erased_dvals = ws.loc_scratch + T;
        uint32_t* erased_inv_d = ws.loc_scratch + static_cast<size_t>(2u) * T;
        out_need_cnt = 0u;
        out_ext_cnt = 0u;
        if (e_red == 0u) {
            ws.loc_lam_poly[0] = 1u;
            for (uint32_t r = 0u; r < q; ++r) lam_w[r] = 1u;
            std::memset(dlam_poly, 0, static_cast<size_t>(q) * sizeof(uint32_t));
        } else {
            if (!lch_subproduct_tree_idx_par(ws.loc_roots, e_red, ws.loc_lam_poly, ws.loc_scratch, pool)) {
                return false;
            }
            if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, e_red + 1u, v, q, lam_w, pool)) {
                return false;
            }
            const uint32_t d_len = std::min<uint32_t>(q, e_red);
            lch_formal_derivative_scalar(ws.loc_lam_poly, e_red + 1u, dlam_poly, d_len);
            if (d_len < q) {
                std::memset(dlam_poly + d_len, 0, static_cast<size_t>(q - d_len) * sizeof(uint32_t));
            }
        }
        if (in_blk0_cnt > 0u) {
            if (!lch_eval_poly_on_block_par(dlam_poly, q, v, q, d_blk_tmp, pool)) return false;
            for (uint32_t r = 0u; r < q; ++r) {
                if (is_blk0_target(v + r)) erased_dvals[out_need_cnt++] = d_blk_tmp[r];
            }
        }
        if (recover_outside_inline) {
            for (uint32_t u = 0u; u < T; u += q) {
                if (u == v) continue;
                bool has_tgt = false;
                for (uint32_t r = 0u; r < q; ++r) {
                    if (is_blk0_target(u + r)) { has_tgt = true; break; }
                }
                if (!has_tgt) continue;
                if (e_red == 0u) {
                    for (uint32_t r = 0u; r < q; ++r) {
                        if (is_blk0_target(u + r)) {
                            erased_dvals[out_need_cnt++] = 1u;
                            ++out_ext_cnt;
                        }
                    }
                } else {
                    if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, e_red + 1u, u, q, d_blk_tmp, pool)) {
                        return false;
                    }
                    for (uint32_t r = 0u; r < q; ++r) {
                        if (is_blk0_target(u + r)) {
                            erased_dvals[out_need_cnt++] = d_blk_tmp[r];
                            ++out_ext_cnt;
                        }
                    }
                }
            }
        }
        if (include_bulk_derivs) {
            for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
                const uint32_t blk = ws.dirty_blk_list[di];
                const uint32_t pos = (blk - 1u) * T;
                const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
                for (uint32_t u = 0u; u < lim; u += q) {
                    const uint32_t sub_lim = std::min<uint32_t>(q, lim - u);
                    bool has_erased = false;
                    for (uint32_t r = 0u; r < sub_lim; ++r) {
                        if (erased_mask[pos + u + r] != 0u) { has_erased = true; break; }
                    }
                    if (!has_erased) continue;
                    if (!lch_eval_poly_on_block_par(dlam_poly, q, blk * T + u, q, d_blk_tmp, pool)) {
                        return false;
                    }
                    for (uint32_t r = 0u; r < sub_lim; ++r) {
                        if (erased_mask[pos + u + r] != 0u) erased_dvals[out_need_cnt++] = d_blk_tmp[r];
                    }
                }
            }
        }
        if (out_need_cnt > 0u) {
            if (!montgomery_batch_inv_par(erased_dvals, erased_inv_d, out_need_cnt, pool)) return false;
        }
        return true;
    }

    [[nodiscard]] bool decode_high_alg5(uint8_t* const* shards,
                                        const uint8_t* erased_mask,
                                        DecodeMode mode,
                                        size_t shard_bytes,
                                        const WsLayout& ws,
                                        PinnedThreadPool* pool) const noexcept {
        HighAlg5Ctx ctx{};
        uint32_t e_red = 0u;
        uint32_t total_blk0_targets = 0u;
        bool want_nw6 = false;
        if (!decode_high_alg5_prepare_ctx(erased_mask, mode, ws, pool, ctx, e_red,
                                          total_blk0_targets, want_nw6)) {
            return true;
        }
        uint32_t* lam_w = ws.loc_aux;
        uint32_t* erased_inv_d = ws.loc_scratch + static_cast<size_t>(2u) * T;
        if (want_nw6) {
            const bool need_blk0_targets =
                (ctx.in_blk0_cnt > 0u) || (ctx.recover_outside_inline && total_blk0_targets > ctx.in_blk0_cnt);
            if (need_blk0_targets) {
                uint32_t need_cnt = 0u;
                if (!decode_high_alg5_build_lambda(erased_mask, mode, ws, pool, ctx, e_red,
                                                   false, need_cnt, ctx.out_blk0_cnt)) {
                    return false;
                }
                if (need_cnt > 0u) {
                    std::memcpy(ws.loc_roots, erased_inv_d, static_cast<size_t>(need_cnt) * sizeof(uint32_t));
                }
            }
            if (!precompute_nw6_complement(erased_mask, ws, ctx.q, ctx.v, pool)) {
                return false;
            }
            bool nw6_aborted = false;
            if (decode_high_alg5_run_nw6(shards, erased_mask, mode, shard_bytes, ws, pool, ctx, nw6_aborted)) {
                return true;
            }
            if (nw6_aborted) return false;
            e_red = decode_high_alg5_refill_roots(erased_mask, mode, ws, ctx,
                                                  ctx.in_blk0_cnt, ctx.in_blk0_max_rel);
        }
        uint32_t need_cnt = 0u;
        if (!decode_high_alg5_build_lambda(erased_mask, mode, ws, pool, ctx, e_red,
                                           true, need_cnt, ctx.out_blk0_cnt)) {
            return false;
        }
        return decode_high_alg5_dataplane(shards, erased_mask, mode, shard_bytes, ws, pool, ctx,
                                          nullptr, lam_w, erased_inv_d);
    }

    CHEETAH_NOINLINE bool decode_high_alg5_run_nw6(uint8_t* const* shards,
                                                   const uint8_t* erased_mask,
                                                   DecodeMode mode,
                                                   size_t shard_bytes,
                                                   const WsLayout& ws,
                                                   PinnedThreadPool* pool,
                                                   const HighAlg5Ctx& ctx,
                                                   bool& out_aborted) const noexcept {
        out_aborted = false;
        static_assert(sizeof(Nw6Tree) <= 45u * sizeof(uint64_t), "Nw6Tree must fit in ws.nw6_meta_ws[0..45)");
        static_assert(sizeof(WsLayout) <= 19u * sizeof(uint64_t), "WsLayout must fit in ws.nw6_meta_ws[45..64)");
        static_assert(alignof(Nw6Tree) <= alignof(uint64_t), "Nw6Tree alignment");
        if (ws.nw6_meta_ws == nullptr) return false;
        Nw6Tree* tr_ptr = new (ws.nw6_meta_ws) Nw6Tree{};
        if (!build_nw6_plan(*tr_ptr, erased_mask, ws, ctx.num_dirty_bulk, ctx.b_cnt, ctx.q, ctx.v, pool)) {
            if (pool != nullptr && !pool->init_valid()) out_aborted = true;
            return false;
        }
        if (!decode_high_alg5_dataplane(shards, erased_mask, mode, shard_bytes, ws, pool, ctx,
                                        tr_ptr, tr_ptr->c_vals, ws.loc_roots)) {
            out_aborted = true;
            return false;
        }
        return true;
    }

    // Isolated CHEETAH_NOINLINE full-T deferred-shear bulk IFFT accumulator (keeps run_chunk stack tiny).
    // Returns true if handled (writing `acc_init` and `slab_a[0..T*stride)`), false to fall back.
    CHEETAH_NOINLINE bool compute_full_h0_deferred_shear(uint8_t* const* shards,
                                                         const uint8_t* erased_mask,
                                                         const uint8_t* blk_erased_flag,
                                                         size_t off,
                                                         size_t len,
                                                         size_t stride,
                                                         uint8_t* slab_a,
                                                         uint8_t* slab_b,
                                                         size_t slab_bytes,
                                                         bool& acc_init) const noexcept {
        const r2b32::R2B32LocatorOps* ds_ops = active_ds_ops();
        if (len < 128u || ds_ops == nullptr || slab_bytes < static_cast<size_t>(T) * len) {
            return false;
        }
        const bool use_pure_gf8_256 =
            (kt->loc_ops == nullptr && t_dim >= 2u && t_dim <= 7u &&
             pure_gf8_st0_lo256 && kt->sub_r4_inv_from_ptrs != nullptr);
        const bool dec_defer_256 = use_pure_gf8_256 || (t_dim == 2u && pure_gf8_st0_lo256);
        const bool dec_defer_512 = !use_pure_gf8_256 && (t_dim >= 3u && t_dim <= 6u && pure_gf8_st1_lo512);
        const bool dec_defer_1024 = !use_pure_gf8_256 && (t_dim == 7u && pure_gf8_st2_lo1024);
        if (!dec_defer_256 && !dec_defer_512 && !dec_defer_1024) {
            return false;
        }

        const uint32_t st_begin = dec_defer_1024 ? 2u : (dec_defer_512 ? 1u : 0u);
        const uint32_t grp_bits = dec_defer_1024 ? 10u : (dec_defer_512 ? 9u : 8u);
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - t_dim);

        constexpr size_t kStackLeafBytes = 1024u;
        const bool use_stack_hi = (static_cast<size_t>(T) * len <= kStackLeafBytes);
        const bool can_stack_leaf = use_pure_gf8_256
            ? (static_cast<size_t>(T) * size_t{128u} <= kStackLeafBytes)
            : use_stack_hi;
        if (!can_stack_leaf && slab_bytes < static_cast<size_t>(2u) * static_cast<size_t>(T) * size_t{128u}) {
            return false;
        }

        alignas(64) uint8_t stack_buf[kStackLeafBytes * 2u];
        uint8_t* const stack_leaf = stack_buf;
        uint8_t* const hi_base = use_stack_hi ? (stack_buf + kStackLeafBytes) : slab_b;
        const size_t blk_sub = can_stack_leaf
            ? std::min<size_t>(len, (kStackLeafBytes / static_cast<size_t>(T)) & ~size_t{127u})
            : size_t{0u};
        const size_t half_scratch = std::min<size_t>(slab_bytes >> 1u, size_t{368640u});
        const size_t sub_step = can_stack_leaf ? len : choose_conflict_free_sub(len, T, half_scratch);

        acc_init = false;
        uint32_t blk = 1u;
        while (blk < num_blocks) {
            const uint32_t pos0 = (blk - 1u) * T;
            if (pos0 >= bulk_k) break;
            const uint32_t cur_hi = (blk * T) >> grp_bits;
            uint32_t blk_end = blk + 1u;
            while (blk_end < num_blocks && (blk_end - blk) < blks_per_grp) {
                const uint32_t pb = (blk_end - 1u) * T;
                if (pb >= bulk_k) break;
                if (((blk_end * T) >> grp_bits) != cur_hi) break;
                ++blk_end;
            }
            const uint32_t g_cnt = blk_end - blk;
            uint32_t blk_last_pres[64];
            bool blk_clean_arr[64];
            bool grp_active = false;
            for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                const uint32_t b_idx = blk + gi;
                const uint32_t pos = (b_idx - 1u) * T;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const bool clean = (take == T && blk_erased_flag[b_idx] == 0u);
                uint32_t lp = take;
                if (!clean && blk_erased_flag[b_idx] != 0u) {
                    lp = 0u;
                    for (uint32_t i = take; i > 0u; --i) {
                        if (erased_mask[pos + i - 1u] == 0u) { lp = i; break; }
                    }
                }
                blk_last_pres[gi] = lp;
                blk_clean_arr[gi] = clean;
                if (lp > 0u) grp_active = true;
            }
            if (grp_active) {
                if (can_stack_leaf) {
                    bool hi_init = false;
                    for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                        const uint32_t lp = blk_last_pres[gi];
                        if (lp == 0u) continue;
                        const uint32_t b_idx = blk + gi;
                        const uint32_t pos = (b_idx - 1u) * T;
                        const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                        const uint32_t blk_shift = b_idx * T;
                        const uint32_t lo = blk_shift & lo_mask;
                        for (size_t bsub = 0u; bsub < len; bsub += blk_sub) {
                            const size_t slen = std::min<size_t>(blk_sub, len - bsub);
                            const size_t t_slen = static_cast<size_t>(T) * slen;
                            uint8_t* hi_buf = hi_base + static_cast<size_t>(T) * bsub;
                            uint8_t* leaf_buf = stack_leaf;
                            if (use_pure_gf8_256) {
                                apply_gf8_block_from_ptrs(
                                    hi_buf, leaf_buf, hi_init, t_dim, lo,
                                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                                    blk_clean_arr[gi] ? nullptr : (erased_mask + pos),
                                    take, off + bsub, slen);
                            } else if (blk_clean_arr[gi]) {
                                const uint32_t st0_shift = (st_begin == 0u) ? lo : blk_shift;
                                const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, st0_shift));
                                uint8_t* st0_dst = hi_init ? leaf_buf : hi_buf;
                                ds_ops->tower32_st0_inv_from_ptrs(
                                    st0_dst, T, slen,
                                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                                    off + bsub, tw0, tw32_diff_lin[0]);
                                for (uint32_t st = 1u; st < st_begin; ++st) {
                                    apply_inv_stage_exact(st0_dst, st, T, blk_shift, slen);
                                }
                                if (!hi_init) {
                                    apply_gf8_stages(hi_buf, std::max<uint32_t>(1u, st_begin), t_dim, lo, slen);
                                } else {
                                    apply_gf8_stages_xor_acc(hi_buf, leaf_buf, std::max<uint32_t>(1u, st_begin), t_dim, lo, slen);
                                }
                            } else {
                                for (uint32_t i = 0u; i < lp; ++i) {
                                    uint8_t* dst = leaf_buf + static_cast<size_t>(i) * slen;
                                    if (erased_mask[pos + i] != 0u) std::memset(dst, 0, slen);
                                    else kt->copy_mem(dst, shards[pos + i] + off + bsub, slen);
                                }
                                if (st_begin == 0u) {
                                    ifft_rec_st(leaf_buf, t_dim, lo, slen, lp);
                                } else {
                                    if (lp < T) {
                                        std::memset(leaf_buf + static_cast<size_t>(lp) * slen, 0,
                                                    static_cast<size_t>(T - lp) * slen);
                                    }
                                    for (uint32_t st = 0u; st < st_begin; ++st) {
                                        apply_inv_stage_exact(leaf_buf, st, T, blk_shift, slen);
                                    }
                                    apply_gf8_stages(leaf_buf, st_begin, t_dim, lo, slen);
                                }
                                if (!hi_init) kt->copy_mem(hi_buf, leaf_buf, t_slen);
                                else kt->xor_mem(hi_buf, leaf_buf, t_slen);
                            }
                        }
                        hi_init = true;
                    }
                    if (hi_init) {
                        for (size_t bsub = 0u; bsub < len; bsub += blk_sub) {
                            const size_t slen = std::min<size_t>(blk_sub, len - bsub);
                            const size_t t_slen = static_cast<size_t>(T) * slen;
                            uint8_t* hi_buf = hi_base + static_cast<size_t>(T) * bsub;
                            apply_deferred_shear(hi_buf, st_begin, t_dim, cur_hi << grp_bits, slen);
                            if (slen == stride) {
                                if (!acc_init) kt->copy_mem(slab_a, hi_buf, t_slen);
                                else kt->xor_mem(slab_a, hi_buf, t_slen);
                            } else {
                                for (uint32_t r = 0u; r < T; ++r) {
                                    uint8_t* dst_r = slab_a + static_cast<size_t>(r) * stride + bsub;
                                    const uint8_t* src_r = hi_buf + static_cast<size_t>(r) * slen;
                                    if (!acc_init) kt->copy_mem(dst_r, src_r, slen);
                                    else kt->xor_mem(dst_r, src_r, slen);
                                }
                            }
                        }
                    }
                } else {
                    for (size_t sub = 0u; sub < len; sub += sub_step) {
                        const size_t slen = std::min<size_t>(sub_step, len - sub);
                        const size_t t_slen = static_cast<size_t>(T) * slen;
                        uint8_t* leaf_buf = slab_b;
                        uint8_t* hi_buf = slab_b + t_slen;
                        bool hi_init = false;
                        for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                            const uint32_t lp = blk_last_pres[gi];
                            if (lp == 0u) continue;
                            const uint32_t b_idx = blk + gi;
                            const uint32_t pos = (b_idx - 1u) * T;
                            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                            const uint32_t blk_shift = b_idx * T;
                            const uint32_t lo = blk_shift & lo_mask;
                            if (use_pure_gf8_256) {
                                apply_gf8_block_from_ptrs(
                                    hi_buf, leaf_buf, hi_init, t_dim, lo,
                                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                                    blk_clean_arr[gi] ? nullptr : (erased_mask + pos),
                                    take, off + sub, slen);
                                hi_init = true;
                            } else if (blk_clean_arr[gi]) {
                                const uint32_t st0_shift = (st_begin == 0u) ? lo : blk_shift;
                                const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, st0_shift));
                                uint8_t* st0_dst = hi_init ? leaf_buf : hi_buf;
                                ds_ops->tower32_st0_inv_from_ptrs(
                                    st0_dst, T, slen,
                                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                                    off + sub, tw0, tw32_diff_lin[0]);
                                for (uint32_t st = 1u; st < st_begin; ++st) {
                                    apply_inv_stage_exact(st0_dst, st, T, blk_shift, slen);
                                }
                                if (!hi_init) {
                                    apply_gf8_stages(hi_buf, std::max<uint32_t>(1u, st_begin), t_dim, lo, slen);
                                    hi_init = true;
                                } else {
                                    apply_gf8_stages_xor_acc(hi_buf, leaf_buf, std::max<uint32_t>(1u, st_begin), t_dim, lo, slen);
                                }
                            } else {
                                for (uint32_t i = 0u; i < lp; ++i) {
                                    uint8_t* dst = leaf_buf + static_cast<size_t>(i) * slen;
                                    if (erased_mask[pos + i] != 0u) std::memset(dst, 0, slen);
                                    else kt->copy_mem(dst, shards[pos + i] + off + sub, slen);
                                }
                                if (st_begin == 0u) {
                                    ifft_rec_st(leaf_buf, t_dim, lo, slen, lp);
                                } else {
                                    if (lp < T) {
                                        std::memset(leaf_buf + static_cast<size_t>(lp) * slen, 0,
                                                    static_cast<size_t>(T - lp) * slen);
                                    }
                                    for (uint32_t st = 0u; st < st_begin; ++st) {
                                        apply_inv_stage_exact(leaf_buf, st, T, blk_shift, slen);
                                    }
                                    apply_gf8_stages(leaf_buf, st_begin, t_dim, lo, slen);
                                }
                                if (!hi_init) {
                                    kt->copy_mem(hi_buf, leaf_buf, t_slen);
                                    hi_init = true;
                                } else {
                                    kt->xor_mem(hi_buf, leaf_buf, t_slen);
                                }
                            }
                        }
                        if (hi_init) {
                            apply_deferred_shear(hi_buf, st_begin, t_dim, cur_hi << grp_bits, slen);
                            if (slen == stride) {
                                if (!acc_init) kt->copy_mem(slab_a, hi_buf, t_slen);
                                else kt->xor_mem(slab_a, hi_buf, t_slen);
                            } else {
                                for (uint32_t r = 0u; r < T; ++r) {
                                    uint8_t* dst_r = slab_a + static_cast<size_t>(r) * stride + sub;
                                    const uint8_t* src_r = hi_buf + static_cast<size_t>(r) * slen;
                                    if (!acc_init) kt->copy_mem(dst_r, src_r, slen);
                                    else kt->xor_mem(dst_r, src_r, slen);
                                }
                            }
                        }
                    }
                }
                acc_init = true;
            }
            blk = blk_end;
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_high_alg5_chunk(uint8_t* const* shards,
                                                 const uint8_t* erased_mask,
                                                 DecodeMode mode,
                                                 size_t shard_bytes,
                                                 size_t eff_tile_bytes,
                                                 const WsLayout& ws,
                                                 const HighAlg5Ctx& ctx,
                                                 const Nw6Tree* nw6_tree_ptr,
                                                 const uint32_t* step2c_scale,
                                                 const uint32_t* erased_inv_d,
                                                 size_t chunk_idx,
                                                 uint8_t* slab_a,
                                                 uint8_t* slab_b,
                                                 uint32_t lt,
                                                 uint32_t ts,
                                                 SpinBarrier* bar,
                                                 StageCtx stg) const noexcept {
        const uint32_t num_dirty_bulk = ctx.num_dirty_bulk;
        const uint32_t q = ctx.q;
        const uint32_t l = ctx.l;
        const uint32_t v = ctx.v;
        const uint32_t in_blk0_cnt = ctx.in_blk0_cnt;
        const uint32_t in_blk0_max_rel = ctx.in_blk0_max_rel;
        const uint32_t out_blk0_cnt = ctx.out_blk0_cnt;
        const bool use_cropped_h0 = ctx.use_cropped_h0;
        const bool recover_outside_inline = ctx.recover_outside_inline;
        const bool use_nw6 = (nw6_tree_ptr != nullptr);
        auto is_blk0_unknown = [&](uint32_t i) noexcept -> bool {
            if (i < M) return erased_mask[K + i] != 0u;
            if (!has_spillover) return true;
            const uint32_t sj = i - M;
            if (sj < spillover_count) return erased_mask[bulk_k + sj] != 0u;
            return false;
        };
        auto is_blk0_target = [&](uint32_t i) noexcept -> bool {
            if (i < M) return (mode == DecodeMode::RecoverAllErased) && (erased_mask[K + i] != 0u);
            if (!has_spillover) return false;
            const uint32_t sj = i - M;
            return (sj < spillover_count) && (erased_mask[bulk_k + sj] != 0u);
        };
        auto blk0_shard_ptr = [&](uint32_t i) noexcept -> uint8_t* {
            return (i < M) ? shards[K + i] : shards[bulk_k + (i - M)];
        };

            const ChunkDesc cd = chunk_desc(shard_bytes, eff_tile_bytes, chunk_idx);
            const size_t off = cd.off;
            const size_t len = cd.len;
            const size_t stride = (len < 128u) ? size_t{128u} : len;
            auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
                rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
                re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
            };
            uint32_t rb = 0u, re = 0u;

            // Step 2a + 2b: Compute h_0 into slab_a (cropped [0..q) or full [0..T))
            if (use_cropped_h0) {
                if (!compute_cropped_h0_on_subcoset(
                    shards, erased_mask, true, ws.blk_erased_flag,
                    q, l, v, off, len, stride, slab_a, slab_b, ws.slab_bytes, lt, ts, bar, stg)) return false;
            } else {
                bool acc_init = false;
                if (ts > 1u ||
                    !compute_full_h0_deferred_shear(shards, erased_mask, ws.blk_erased_flag,
                                                    off, len, stride, slab_a, slab_b,
                                                    ws.slab_bytes, acc_init)) {
                    auto can_zc_blk = [&](uint32_t shift) noexcept {
                        return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                               stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
                    };
                    for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                        const uint32_t pos = (blk - 1u) * T;
                        if (pos >= bulk_k) break;
                        const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                        if (can_zc_blk(blk * T) && ws.blk_erased_flag[blk] == 0u && take == T) {
                            if (!acc_init) {
                                if (!ifft_slab_from_ptrs(slab_a, T, blk * T, stride, shards + pos, off, lt, ts, bar, stg)) return false;
                                acc_init = true;
                            } else {
                                if (!ifft_slab_xor_acc_from_ptrs(
                                    slab_a, slab_b, T, blk * T, stride, shards + pos, off, lt, ts, bar, stg)) return false;
                            }
                            continue;
                        }
                        uint32_t last_present = take;
                        if (ws.blk_erased_flag[blk] != 0u) {
                            last_present = 0u;
                            for (uint32_t i = take; i > 0u; --i) {
                                if (erased_mask[pos + i - 1u] == 0u) { last_present = i; break; }
                            }
                        }
                        if (last_present == 0u) continue;
                        uint8_t* target = acc_init ? slab_b : slab_a;
                        row_range(last_present, rb, re);
                        for (uint32_t i = rb; i < re; ++i) {
                            uint8_t* dst = target + static_cast<size_t>(i) * stride;
                            if (erased_mask[pos + i] != 0u) {
                                std::memset(dst, 0, stride);
                            } else {
                                load_row_slice(dst, shards[pos + i], off, len);
                            }
                        }
                        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                        if (!acc_init) {
                            if (!ifft_slab(slab_a, T, blk * T, stride, last_present, lt, ts, bar, stg)) return false;
                            acc_init = true;
                        } else {
                            if (!ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, last_present, lt, ts, bar, stg)) return false;
                        }
                    }
                }
                if (!acc_init) {
                    row_range(T, rb, re);
                    if (rb < re) {
                        std::memset(slab_a + static_cast<size_t>(rb) * stride,
                                    0, static_cast<size_t>(re - rb) * stride);
                    }
                    if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                } else {
                    if (!fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg)) return false;
                }
            }

            // Step 2c: Form payload input in slab_b[0..q-1] (eta_pay = R * C under NW-6, or
            // z_eval = R * Lambda under standard Alg-5), AND stash h_0 for Block-0 targets!
            row_range(q, rb, re);
            for (uint32_t r = rb; r < re; ++r) {
                const uint32_t i = v + r;
                uint8_t* z_row = slab_b + static_cast<size_t>(r) * stride;
                const uint8_t* h_row =
                    slab_a + static_cast<size_t>(use_cropped_h0 ? r : i) * stride;
                if (is_blk0_unknown(i)) {
                    std::memset(z_row, 0, stride);
                    if (is_blk0_target(i)) {
                        store_row_slice(blk0_shard_ptr(i), h_row, off, len, false);
                    }
                } else if (has_spillover && i >= M + spillover_count) {
                    // Virtual shortened zero slot: ftilde == 0
                    const Tower32Twiddle tw = make_tower32_twiddle(step2c_scale[r], alpha, beta);
                    kt->tower32_scale(z_row, h_row, tw, stride);
                } else {
                    load_row_slice(z_row, blk0_shard_ptr(i), off, len);
                    const uint32_t sc = step2c_scale[r];
                    if (sc == 1u) {
                        kt->xor_mem(z_row, h_row, stride);
                    } else {
                        const Tower32Twiddle tw = make_tower32_twiddle(sc, alpha, beta);
                        kt->tower32_xor_scale_inplace(z_row, h_row, tw, stride);
                    }
                }
            }
            if (recover_outside_inline && out_blk0_cnt > 0u) {
                uint32_t out_idx = 0u;
                for (uint32_t u = 0u; u < T; u += q) {
                    if (u == v) continue;
                    for (uint32_t r = 0u; r < q; ++r) {
                        const uint32_t i = u + r;
                        if (!is_blk0_target(i)) continue;
                        if (out_idx % ts == lt) {
                            store_row_slice(blk0_shard_ptr(i),
                                            slab_a + static_cast<size_t>(i) * stride,
                                            off, len, false);
                        }
                        ++out_idx;
                    }
                }
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

            // Step 2d + Step 3a: Recover bulk erased data blocks!
            if (use_nw6) {
                // NW-6 Transposed Product Tree DFS: reads slab_b[0..q-1] immutably, uses slab_a[0..q-1]
                // as stack workspace (+0 B WS!), writes recovered bulk shards directly with inv_scale!
                // Thread-local 2 KiB recompute stack holds on-the-fly g<=128 sub-evals (2*248=496<=512 u32s).
                if (!exec_nw6_payload_dfs(*nw6_tree_ptr, nw6_tree_ptr->root, slab_b, slab_a,
                                     shards, off, len, stride, lt, ts, bar, stg)) return false;
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;

                // If RecoverAllErased also has Block-0 parity targets, lift eta_pay = R*C -> z_eval = R*C*P
                // in-place in slab_b and interpolate Z_0 for Step 3b-out / Step 3b-in!
                if ((recover_outside_inline && out_blk0_cnt > 0u) || in_blk0_cnt > 0u) {
                    row_range(q, rb, re);
                    for (uint32_t r = rb; r < re; ++r) {
                        if (nw6_tree_ptr->is_obs(r)) {
                            uint8_t* z_row = slab_b + static_cast<size_t>(r) * stride;
                            const Tower32Twiddle tw = make_tower32_twiddle(nw6_tree_ptr->p_root[r], alpha, beta);
                            kt->tower32_scale(z_row, z_row, tw, stride);
                        }
                    }
                    if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                    if (q > 1u) {
                        if (!ifft_slab(slab_b, q, v, stride, q, lt, ts, bar, stg)) return false;
                    }
                }
            } else {
                // Step 2d: Interpolate Z_0 (deg < q) in standard novel basis: z_coeffs = IFFT_q(z_eval, shift=v)
                if (q > 1u) {
                    if (!ifft_slab(slab_b, q, v, stride, q, lt, ts, bar, stg)) return false;
                }

                // Step 3a: Recover bulk erased data blocks using input-pruned q-row sparse FFTs of Z_0!
                uint32_t inv_cursor = in_blk0_cnt + out_blk0_cnt;
                const uint32_t c_t = c[t_dim];
                for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
                    const uint32_t blk = ws.dirty_blk_list[di];
                    const uint32_t pos = (blk - 1u) * T;
                    const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
                    const uint32_t s_t_shift = eval_s_subspace(t_dim, blk * T);
                    const uint32_t block_factor = gf_div(c_t, s_t_shift);

                    for (uint32_t u = 0u; u < lim; u += q) {
                        const uint32_t sub_lim = std::min<uint32_t>(q, lim - u);
                        uint32_t sub_out_lim = 0u;
                        uint32_t sub_ecnt = 0u;
                        for (uint32_t r = 0u; r < sub_lim; ++r) {
                            if (erased_mask[pos + u + r] != 0u) {
                                sub_out_lim = r + 1u;
                                ++sub_ecnt;
                            }
                        }
                        if (sub_out_lim == 0u) continue;
                        if (!fft_slab_from_src(slab_a, slab_b, q, blk * T + u, stride, sub_out_lim, lt, ts, bar, stg)) return false;
                        uint32_t local_idx = 0u;
                        for (uint32_t r = 0u; r < sub_out_lim; ++r) {
                            if (erased_mask[pos + u + r] == 0u) continue;
                            if (local_idx % ts == lt) {
                                const uint32_t rev = gf_mul(block_factor, erased_inv_d[inv_cursor + local_idx]);
                                const Tower32Twiddle tw = make_tower32_twiddle(rev, alpha, beta);
                                store_scaled_row_slice(
                                    shards[pos + u + r], slab_a + static_cast<size_t>(r) * stride, tw, off, len);
                            }
                            ++local_idx;
                        }
                        inv_cursor += sub_ecnt;
                        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                    }
                }
            }

            // Step 3b-out: Recover outside Block-0 targets BEFORE formal_deriv_slab mutates slab_b:
            //   P(omega_i) = h_0(omega_i) ^ Z_0(omega_i) / Lambda(omega_i)
            if (recover_outside_inline && out_blk0_cnt > 0u) {
                uint32_t out_cursor = in_blk0_cnt;
                for (uint32_t u = 0u; u < T; u += q) {
                    if (u == v) continue;
                    uint32_t sub_out_lim = 0u;
                    uint32_t sub_ecnt = 0u;
                    for (uint32_t r = 0u; r < q; ++r) {
                        if (is_blk0_target(u + r)) {
                            sub_out_lim = r + 1u;
                            ++sub_ecnt;
                        }
                    }
                    if (sub_out_lim == 0u) continue;
                    if (!fft_slab_from_src(slab_a, slab_b, q, u, stride, sub_out_lim, lt, ts, bar, stg)) return false;
                    uint32_t local_idx = 0u;
                    for (uint32_t r = 0u; r < sub_out_lim; ++r) {
                        if (!is_blk0_target(u + r)) continue;
                        if (local_idx % ts == lt) {
                            const Tower32Twiddle tw =
                                make_tower32_twiddle(erased_inv_d[out_cursor + local_idx], alpha, beta);
                            xor_scaled_row_into_shard(
                                blk0_shard_ptr(u + r), slab_a + static_cast<size_t>(r) * stride, tw, off, len);
                        }
                        ++local_idx;
                    }
                    out_cursor += sub_ecnt;
                    if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                }
            }

            // Step 3b-in: Recover inside [v, v + q) Block-0 targets via q-row derivative + FFT_q(shift=v):
            //   P(omega_i) = h_0(omega_i) ^ Z_0'(omega_i) / Lambda'(omega_i)
            if (in_blk0_cnt > 0u) {
                if (!formal_deriv_slab(slab_b, q, stride, lt, ts, bar)) return false;
                if (q > 1u) {
                    if (!fft_slab(slab_b, q, v, stride, in_blk0_max_rel, lt, ts, bar, stg)) return false;
                }
                uint32_t local_idx = 0u;
                for (uint32_t r = 0u; r < in_blk0_max_rel; ++r) {
                    const uint32_t i = v + r;
                    if (!is_blk0_target(i)) continue;
                    if (local_idx % ts == lt) {
                        const Tower32Twiddle tw =
                            make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                        xor_scaled_row_into_shard(
                            blk0_shard_ptr(i), slab_b + static_cast<size_t>(r) * stride, tw, off, len);
                    }
                    ++local_idx;
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_high_alg5_outside_chunk(uint8_t* const* shards,
                                                         const uint8_t* erased_mask,
                                                         size_t shard_bytes,
                                                         const WsLayout& ws,
                                                         const HighAlg5Ctx& ctx,
                                                         bool eff_nt,
                                                         size_t chunk_idx,
                                                         uint8_t* slab_a,
                                                         uint8_t* slab_b,
                                                         uint32_t lt,
                                                         uint32_t ts,
                                                         SpinBarrier* bar,
                                                         StageCtx stg) const noexcept {
        const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, chunk_idx);
        const size_t off = cd.off;
        const size_t len = cd.len;
        const size_t stride = (len < 128u) ? size_t{128u} : len;
        if (!compute_cropped_h0_on_subcoset(
            shards, nullptr, false, ws.blk_erased_flag,
            ctx.out_par_q, ctx.out_par_l, ctx.out_par_v, off, len, stride, slab_a, slab_b,
            ws.slab_bytes, lt, ts, bar, stg)) return false;
        uint32_t p_idx = 0u;
        for (uint32_t r = 0u; r < ctx.out_par_q; ++r) {
            const uint32_t i = ctx.out_par_v + r;
            if (i >= M) break;
            if ((i < ctx.v || i >= ctx.v + ctx.q) && erased_mask[K + i] != 0u) {
                if (p_idx % ts == lt) {
                    store_row_slice(shards[K + i], slab_a + static_cast<size_t>(r) * stride,
                                    off, len, eff_nt);
                }
                ++p_idx;
            }
        }
        if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    CHEETAH_NOINLINE size_t decode_high_alg5_pick_eff_tile(size_t shard_bytes,
                                                           const WsLayout& ws,
                                                           PinnedThreadPool* pool,
                                                           const HighAlg5Ctx& ctx) const noexcept {
        size_t eff_tile = ws.tile_bytes;
        if (ctx.use_cropped_h0) {
            const size_t full128 = shard_bytes & ~size_t(127u);
            if (full128 > ws.tile_bytes && (ctx.is_single_thread || ctx.is_shard_chunk)) {
                const bool has_defer_grp =
                    active_ds_ops() != nullptr &&
                    ((ctx.l == 2u && pure_gf8_st0_lo256) ||
                     (ctx.l >= 3u && ctx.l <= 6u && pure_gf8_st1_lo512) ||
                     (ctx.l == 7u && pure_gf8_st2_lo1024));
                size_t cap_tile = (ws.slab_bytes / static_cast<size_t>(ctx.q)) & ~size_t(127u);
                if (!has_defer_grp) {
                    const size_t tile_budget = (ctx.q >= 2048u) ? size_t{524288u} : size_t{262144u};
                    const size_t l2_tile =
                        std::max<size_t>(ws.tile_bytes, (tile_budget / static_cast<size_t>(ctx.q)) & ~size_t(127u));
                    cap_tile = std::min<size_t>(cap_tile, l2_tile);
                }
                cap_tile = std::min<size_t>(cap_tile, full128);
                if (ctx.is_shard_chunk && pool != nullptr) {
                    const size_t pt = static_cast<size_t>(pool->num_threads());
                    const size_t has_tail = ((shard_bytes & size_t(127u)) != 0u) ? 1u : 0u;
                    if (pt > has_tail) {
                        const size_t par_tile = (full128 / (pt - has_tail)) & ~size_t(127u);
                        cap_tile = std::min<size_t>(cap_tile, std::max<size_t>(ws.tile_bytes, par_tile));
                    }
                }
                if (cap_tile > ws.tile_bytes) eff_tile = cap_tile;
            }
        } else if (ctx.is_shard_chunk && pool != nullptr) {
            const uint32_t ccd_team = std::max<uint32_t>(1u, pool->thread_context(0u).ccd_team_size);
            const size_t l3_budget = static_cast<size_t>(std::max<uint64_t>(
                uint64_t{4u} * 1024u * 1024u, hw_l3_bytes_per_ccd >> 1u));
            const size_t denom = static_cast<size_t>(ccd_team) * size_t{2u} * static_cast<size_t>(T);
            if (denom > 0u) {
                const size_t l3_tile = std::max<size_t>(size_t{128u}, (l3_budget / denom) & ~size_t(127u));
                if (l3_tile < ws.tile_bytes) eff_tile = l3_tile;
            }
        }
        return eff_tile;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_high_alg5_dataplane(uint8_t* const* shards,
                                                                   const uint8_t* erased_mask,
                                                                   DecodeMode mode,
                                                                   size_t shard_bytes,
                                                                   const WsLayout& ws,
                                                                   PinnedThreadPool* pool,
                                                                   const HighAlg5Ctx& ctx,
                                                                   const Nw6Tree* nw6_tree_ptr,
                                                                   const uint32_t* step2c_scale,
                                                                   const uint32_t* erased_inv_d) const noexcept {
        const size_t eff_tile = decode_high_alg5_pick_eff_tile(shard_bytes, ws, pool, ctx);
        const size_t eff_chunks =
            (eff_tile != ws.tile_bytes) ? compute_num_chunks(shard_bytes, eff_tile) : ws.num_chunks;
        struct Alg5DpArgs {
            const Impl* self;
            uint8_t* const* shards;
            const uint8_t* erased_mask;
            const WsLayout* ws;
            const HighAlg5Ctx* ctx;
            const Nw6Tree* nw6_tree_ptr;
            const uint32_t* step2c_scale;
            const uint32_t* erased_inv_d;
            size_t shard_bytes;
            size_t eff_tile;
            DecodeMode mode;
            bool eff_nt;
        };
        Alg5DpArgs dp{
            this, shards, erased_mask, &ws, &ctx, nw6_tree_ptr, step2c_scale, erased_inv_d,
            shard_bytes, eff_tile, mode, false
        };
        if (!dispatch_chunks_n(ws, eff_chunks, pool, [&dp](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                                           uint32_t lt, uint32_t ts, SpinBarrier* bar, StageCtx stg) noexcept {
                return dp.self->decode_high_alg5_chunk(dp.shards, dp.erased_mask, dp.mode, dp.shard_bytes, dp.eff_tile,
                                                       *dp.ws, *dp.ctx, dp.nw6_tree_ptr, dp.step2c_scale, dp.erased_inv_d,
                                                       c_idx, slab_a, slab_b, lt, ts, bar, stg);
            })) {
            return false;
        }
        if (ctx.use_cropped_h0 && ctx.outside_par_cnt > 0u) {
            dp.eff_nt = effective_nt_for(shard_bytes, ws, pool);
            if (!dispatch_chunks_n(ws, ws.num_chunks, pool, [&dp](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                                                  uint32_t lt, uint32_t ts, SpinBarrier* bar, StageCtx stg) noexcept {
                    return dp.self->decode_high_alg5_outside_chunk(dp.shards, dp.erased_mask, dp.shard_bytes,
                                                                   *dp.ws, *dp.ctx, dp.eff_nt,
                                                                   c_idx, slab_a, slab_b, lt, ts, bar, stg);
                }, dp.eff_nt)) {
                return false;
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Unified LowRate Alg-4 Decoder (Zero-Spillover AND Spillover!)
    // ------------------------------------------------------------------------

    [[nodiscard]] CHEETAH_NOINLINE bool decode_low_alg4_chunk(uint8_t* const* shards,
                                                const uint8_t* erased_mask,
                                                size_t shard_bytes,
                                                const WsLayout& ws,
                                                const uint32_t* lam_eval,
                                                const uint32_t* erased_inv_d,
                                                size_t chunk_idx,
                                                uint8_t* slab_a,
                                                uint8_t* slab_b,
                                                uint32_t lt,
                                                uint32_t ts,
                                                SpinBarrier* bar,
                                                StageCtx stg) const noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, chunk_idx);
            const size_t off = cd.off;
            const size_t len = cd.len;
            const size_t stride = (len < 128u) ? size_t{128u} : len;
            auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
                rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
                re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
            };
            uint32_t rb = 0u, re = 0u;

            // Block 0: surviving data [0..K-1] + (if spillover) surviving spillover parities [K..K+sc-1]
            const uint32_t blk0_lim = has_spillover ? (K + spillover_count) : K;
            uint32_t blk0_last = 0u;
            for (uint32_t i = 0u; i < blk0_lim; ++i) {
                const bool surv = (i < K) ? (erased_mask[i] == 0u)
                                          : (erased_mask[K + bulk_r + (i - K)] == 0u);
                if (surv) blk0_last = i + 1u;
            }
            if (blk0_last > 0u) {
                row_range(blk0_last, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* dst = slab_a + static_cast<size_t>(i) * stride;
                    const uint32_t slot = (i < K) ? i : (K + bulk_r + (i - K));
                    if (erased_mask[slot] != 0u) {
                        std::memset(dst, 0, stride);
                    } else {
                        load_row_slice(dst, shards[slot], off, len);
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_eval[i], alpha, beta);
                        kt->tower32_scale(dst, dst, tw, stride);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!ifft_slab(slab_a, T, 0u, stride, blk0_last, lt, ts, bar, stg)) return false;
                if (!formal_deriv_slab(slab_a, T, stride, lt, ts, bar)) return false;
            } else {
                row_range(T, rb, re);
                if (rb < re) {
                    std::memset(slab_a + static_cast<size_t>(rb) * stride,
                                0, static_cast<size_t>(re - rb) * stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }

            // Bulk parity blocks blk = 1 .. num_blocks - 1
            const uint32_t c_p = c[t_dim];
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t p_base = (blk - 1u) * T;
                if (p_base >= bulk_r) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_r - p_base);
                uint32_t last_present = 0u;
                for (uint32_t i = 0u; i < take; ++i) {
                    if (erased_mask[K + p_base + i] == 0u) last_present = i + 1u;
                }
                if (last_present == 0u) continue;

                const uint32_t blk_off = blk * T;
                row_range(last_present, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    uint8_t* dst = slab_b + static_cast<size_t>(i) * stride;
                    if (erased_mask[K + p_base + i] != 0u) {
                        std::memset(dst, 0, stride);
                    } else {
                        load_row_slice(dst, shards[K + p_base + i], off, len);
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_eval[blk_off + i], alpha, beta);
                        kt->tower32_scale(dst, dst, tw, stride);
                    }
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
                if (!ifft_slab(slab_b, T, blk_off, stride, last_present, lt, ts, bar, stg)) return false;

                const uint32_t factor = gf_div(c_p, eval_s_subspace(t_dim, blk_off));
                const Tower32Twiddle tw_f = make_tower32_twiddle(factor, alpha, beta);
                row_range(T, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_scale_xor(slab_a + static_cast<size_t>(i) * stride,
                                          slab_b + static_cast<size_t>(i) * stride, tw_f, stride);
                }
                if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
            }

            // g_eval = FFT_0(g) in slab_a, then divide erased data by Lambda'(omega_i)
            if (!fft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg)) return false;
            uint32_t local_idx = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] == 0u) continue;
                if (local_idx % ts == lt) {
                    const Tower32Twiddle tw = make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                    store_scaled_row_slice(
                        shards[i], slab_a + static_cast<size_t>(i) * stride, tw, off, len);
                }
                ++local_idx;
            }
            if (ts > 1u && !barrier_sync_r2b32(bar)) return false;
        return true;
    }

    CHEETAH_NOINLINE bool setup_low_alg4_locator(uint8_t* const* shards,
                                                 const uint8_t* erased_mask,
                                                 DecodeMode mode,
                                                 size_t shard_bytes,
                                                 const WsLayout& ws,
                                                 PinnedThreadPool* pool,
                                                 uint32_t& out_erased_par_cnt,
                                                 bool& out_aborted) const noexcept {
        out_aborted = false;
        // 1. Collect all erased parent coordinates [0..n_par) (e_cnt <= n_par - K < n_par)
        uint32_t e_cnt = 0u;
        uint32_t erased_data_cnt = 0u;
        uint32_t erased_par_cnt = 0u;
        for (uint32_t i = 0u; i < K; ++i) {
            if (erased_mask[i] != 0u) {
                ws.loc_roots[e_cnt++] = i;
                ++erased_data_cnt;
            }
        }
        if (has_spillover) {
            for (uint32_t j = 0u; j < spillover_count; ++j) {
                if (erased_mask[K + bulk_r + j] != 0u) {
                    ws.loc_roots[e_cnt++] = K + j;
                    ++erased_par_cnt;
                }
            }
            for (uint32_t i = K + spillover_count; i < T; ++i) {
                ws.loc_roots[e_cnt++] = i;  // punctured in Block 0
            }
            for (uint32_t j = 0u; j < bulk_r; ++j) {
                if (erased_mask[K + j] != 0u) {
                    ws.loc_roots[e_cnt++] = T + j;
                    ++erased_par_cnt;
                }
            }
        } else {
            for (uint32_t j = 0u; j < M; ++j) {
                if (erased_mask[K + j] != 0u) {
                    ws.loc_roots[e_cnt++] = T + j;
                    ++erased_par_cnt;
                }
            }
            for (uint32_t i = T + M; i < n_par; ++i) {
                ws.loc_roots[e_cnt++] = i;  // punctured bulk parity
            }
        }

        out_erased_par_cnt = erased_par_cnt;
        if (erased_data_cnt == 0u) {
            if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
                if (encode_dispatch(shards, shards + K, erased_mask + K, shard_bytes, ws, pool,
                                    /*allow_nt=*/true, /*from_decode=*/true) != CodecStatus::Ok) {
                    out_aborted = true;
                }
            }
            return false;
        }

        // Reuse ws.loc_scratch: lam_eval[n_par], dlam_blk0[T], erased_dvals[T], erased_inv_d[T]
        uint32_t* lam_eval = ws.loc_scratch;
        uint32_t* dlam_blk0 = ws.loc_scratch + n_par;
        uint32_t* erased_dvals = dlam_blk0 + T;
        uint32_t* erased_inv_d = erased_dvals + T;

        // 2. Complement Locator Fastpath: when |H| = n_par - |E| < |E|, build H(x) over [0..n_par)\E
        //    (MUST include known-zero shortened [K..T) when !has_spillover!), then:
        //      1/E'(e) = H(e) / c[n_dim]  (0 erased inversions!),
        //      E(s)    = c[n_dim] / H'(s) (batch-invert ONLY actual surviving shards!).
        const uint32_t h_cnt = n_par - e_cnt;
        if (h_cnt < e_cnt) {
            uint32_t h_idx = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] == 0u) ws.loc_roots[h_idx++] = i;
            }
            if (!has_spillover) {
                // Shortened zero data coordinates [K..T) are NOT in E, so they MUST be in H!
                for (uint32_t i = K; i < T; ++i) ws.loc_roots[h_idx++] = i;
                for (uint32_t j = 0u; j < M; ++j) {
                    if (erased_mask[K + j] == 0u) ws.loc_roots[h_idx++] = T + j;
                }
            } else {
                for (uint32_t j = 0u; j < spillover_count; ++j) {
                    if (erased_mask[K + bulk_r + j] == 0u) ws.loc_roots[h_idx++] = K + j;
                }
                for (uint32_t j = 0u; j < bulk_r; ++j) {
                    if (erased_mask[K + j] == 0u) ws.loc_roots[h_idx++] = T + j;
                }
            }

            if (!lch_subproduct_tree_idx_par(ws.loc_roots, h_idx, ws.loc_lam_poly, ws.loc_scratch, pool)) {
                out_aborted = true;
                return false;
            }

            // Evaluate H(x) on Block 0 -> 1/E'(e) = H(e) * c[n_dim]^{-1} (0 erased inversions!)
            if (gamma == 0u) {
                const uint32_t trunc_len = std::min<uint32_t>(h_idx + 1u, T);
                if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, trunc_len, 0u, T, dlam_blk0, pool)) {
                    out_aborted = true;
                    return false;
                }
            } else {
                if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, h_idx + 1u, 0u, n_par, ws.loc_roots, pool)) {
                    out_aborted = true;
                    return false;
                }
                std::memcpy(dlam_blk0, ws.loc_roots, static_cast<size_t>(T) * sizeof(uint32_t));
            }
            const uint32_t c_n = c[n_dim];
            const uint32_t c_n_inv = gf_inv(c_n);
            uint32_t ed_idx = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] != 0u) {
                    erased_inv_d[ed_idx++] = gf_mul(dlam_blk0[i], c_n_inv);
                }
            }

            // Compute H'(x) in-place, evaluate on [0..n_par) into ws.loc_roots, invert ONLY surviving shards!
            lch_formal_derivative_scalar(ws.loc_lam_poly, h_idx + 1u, ws.loc_lam_poly, h_idx);
            uint32_t* dH_eval = ws.loc_roots;
            if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, h_idx, 0u, n_par, dH_eval, pool)) {
                out_aborted = true;
                return false;
            }

            // Safe disjoint slices inside ws.loc_scratch (capacity >= 5 * n_par words):
            //   erased_inv_d sits at [n_par + 2*T .. n_par + 3*T) <= 2.5 * n_par < 3 * n_par.
            uint32_t* surv_dvals = ws.loc_scratch + static_cast<size_t>(3u) * n_par;
            uint32_t* surv_inv_d = ws.loc_scratch + static_cast<size_t>(4u) * n_par;
            uint32_t surv_cnt = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] == 0u) surv_dvals[surv_cnt++] = dH_eval[i];
            }
            if (has_spillover) {
                for (uint32_t j = 0u; j < spillover_count; ++j) {
                    if (erased_mask[K + bulk_r + j] == 0u) surv_dvals[surv_cnt++] = dH_eval[K + j];
                }
                for (uint32_t j = 0u; j < bulk_r; ++j) {
                    if (erased_mask[K + j] == 0u) surv_dvals[surv_cnt++] = dH_eval[T + j];
                }
            } else {
                for (uint32_t j = 0u; j < M; ++j) {
                    if (erased_mask[K + j] == 0u) surv_dvals[surv_cnt++] = dH_eval[T + j];
                }
            }
            if (!montgomery_batch_inv_par(surv_dvals, surv_inv_d, surv_cnt, pool)) {
                out_aborted = true;
                return false;
            }

            uint32_t sc = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] == 0u) lam_eval[i] = gf_mul(c_n, surv_inv_d[sc++]);
            }
            if (has_spillover) {
                for (uint32_t j = 0u; j < spillover_count; ++j) {
                    if (erased_mask[K + bulk_r + j] == 0u) lam_eval[K + j] = gf_mul(c_n, surv_inv_d[sc++]);
                }
                for (uint32_t j = 0u; j < bulk_r; ++j) {
                    if (erased_mask[K + j] == 0u) lam_eval[T + j] = gf_mul(c_n, surv_inv_d[sc++]);
                }
            } else {
                for (uint32_t j = 0u; j < M; ++j) {
                    if (erased_mask[K + j] == 0u) lam_eval[T + j] = gf_mul(c_n, surv_inv_d[sc++]);
                }
            }
        } else {
            // Direct E path: build Lambda(x) via zero-alloc Parallel Coset-Collapsed SIMD Subproduct Tree
            if (!lch_subproduct_tree_idx_par(ws.loc_roots, e_cnt, ws.loc_lam_poly, ws.loc_scratch, pool)) {
                out_aborted = true;
                return false;
            }

            if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt + 1u, 0u, n_par, lam_eval, pool)) {
                out_aborted = true;
                return false;
            }
            // Formal derivative in-place in ws.loc_lam_poly (length e_cnt < n_par)
            lch_formal_derivative_scalar(ws.loc_lam_poly, e_cnt + 1u, ws.loc_lam_poly, e_cnt);
            if (gamma == 0u) {
                const uint32_t trunc_len = std::min<uint32_t>(e_cnt, T);
                if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, trunc_len, 0u, T, dlam_blk0, pool)) {
                    out_aborted = true;
                    return false;
                }
            } else {
                if (!lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt, 0u, n_par, ws.loc_roots, pool)) {
                    out_aborted = true;
                    return false;
                }
                std::memcpy(dlam_blk0, ws.loc_roots, static_cast<size_t>(T) * sizeof(uint32_t));
            }

            uint32_t ed_idx = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] != 0u) {
                    erased_dvals[ed_idx++] = dlam_blk0[i];
                }
            }
            if (!montgomery_batch_inv_par(erased_dvals, erased_inv_d, ed_idx, pool)) {
                out_aborted = true;
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool decode_low_alg4(uint8_t* const* shards,
                                                        const uint8_t* erased_mask,
                                                        DecodeMode mode,
                                                        size_t shard_bytes,
                                                        const WsLayout& ws,
                                                        PinnedThreadPool* pool) const noexcept {
        uint32_t erased_par_cnt = 0u;
        bool aborted = false;
        if (!setup_low_alg4_locator(shards, erased_mask, mode, shard_bytes, ws, pool, erased_par_cnt, aborted)) {
            return !aborted;
        }
        uint32_t* lam_eval = ws.loc_scratch;
        uint32_t* erased_inv_d = ws.loc_scratch + n_par + (T << 1u);

        struct Alg4DpArgs {
            const Impl* self;
            uint8_t* const* shards;
            const uint8_t* erased_mask;
            const WsLayout* ws;
            const uint32_t* lam_eval;
            const uint32_t* erased_inv_d;
            size_t shard_bytes;
        };
        const Alg4DpArgs a4{this, shards, erased_mask, &ws, lam_eval, erased_inv_d, shard_bytes};
        if (!dispatch_chunks(ws, pool, [&a4](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                             uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                             StageCtx stg) noexcept {
                return a4.self->decode_low_alg4_chunk(a4.shards, a4.erased_mask, a4.shard_bytes, *a4.ws,
                                                      a4.lam_eval, a4.erased_inv_d,
                                                      c_idx, slab_a, slab_b, lt, ts, bar, stg);
            })) {
            return false;
        }

        // 4. If RecoverAllErased and any parity was erased, re-encode ONLY erased parity slots!
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            if (encode_dispatch(shards, shards + K, erased_mask + K, shard_bytes, ws, pool,
                                /*allow_nt=*/true, /*from_decode=*/true) != CodecStatus::Ok) {
                return false;
            }
        }
        return true;
    }

    // ------------------------------------------------------------------------
    // Unified Chunk / Cooperative ButterflyParallel Dispatcher + NT Selector
    // ------------------------------------------------------------------------

    enum class ChunkDispatchMode : uint8_t {
        SingleThread = 0,
        ShardChunk = 1,
        Hybrid2DCCD = 2,
        ButterflySingleCCD = 3,
        ButterflyAllCCD = 4,
    };

    struct ChunkDispatchPlan {
        ChunkDispatchMode mode = ChunkDispatchMode::SingleThread;
        uint32_t active_ccds = 1u;
    };

    ChunkDispatchPlan select_chunk_dispatch(const WsLayout& ws,
                                            PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u) {
            return {ChunkDispatchMode::SingleThread, 1u};
        }
        const uint32_t p_threads = pool->num_threads();
        const uint32_t pool_ccds = std::max<uint32_t>(1u, pool->num_active_ccds());
        if (ws.use_chunk_parallel && p_threads <= ws.num_slabs) {
            const uint32_t used_ccds = static_cast<uint32_t>(
                std::max<size_t>(1u, std::min<size_t>(ws.num_chunks, static_cast<size_t>(pool_ccds))));
            return {ChunkDispatchMode::ShardChunk, used_ccds};
        }
        const uint32_t ccd0_team = pool->thread_context(0u).ccd_team_size;
        const bool hybrid_util_ok =
            (ws.num_chunks >= static_cast<size_t>(pool_ccds)) ||
            (ws.num_chunks * static_cast<size_t>(ccd0_team) >=
             static_cast<size_t>((p_threads + 1u) / 2u));
        if (ws.use_hybrid_ccd && pool_ccds > 1u && ws.num_chunks >= 2u && hybrid_util_ok &&
            ws.num_slabs >= std::min<size_t>(ws.num_chunks, static_cast<size_t>(pool_ccds))) {
            uint32_t used_ccds = static_cast<uint32_t>(
                std::min<size_t>(ws.num_chunks, static_cast<size_t>(pool_ccds)));
            if (pool_ccds <= 64u) {
                uint32_t ccd_teams[64]{};
                for (uint32_t tid = 0u; tid < p_threads; ++tid) {
                    const ThreadContext& tc = pool->thread_context(tid);
                    if (tc.ccd_index < pool_ccds) ccd_teams[tc.ccd_index] = tc.ccd_team_size;
                }
                uint32_t active = 0u;
                uint32_t prefix = 0u;
                for (uint32_t ccd_i = 0u; ccd_i < pool_ccds; ++ccd_i) {
                    const uint32_t team = ccd_teams[ccd_i];
                    const size_t cb_i = mul_div_size_safe(ws.num_chunks, prefix, p_threads);
                    const size_t ce_i = mul_div_size_safe(ws.num_chunks, prefix + team, p_threads);
                    if (cb_i < ce_i) ++active;
                    prefix += team;
                }
                used_ccds = active;
            }
            return {ChunkDispatchMode::Hybrid2DCCD, std::max<uint32_t>(1u, used_ccds)};
        }
        // Cooperative ButterflyParallel on shared slab 0:
        // Cap team width to 1 CCD when 2*slab_bytes fits inside a single 32 MiB CCD L3
        // AND CCD 0 has >= 4 threads (avoids collapsing 2T..16T PhysicalSpreadAcrossCcds pools!).
        const size_t group_bytes = size_t{2u} * ws.slab_bytes;
        const bool single_ccd_team =
            (pool_ccds > 1u && ccd0_team >= 4u && group_bytes <= size_t{32u} * 1024u * 1024u);
        if (single_ccd_team) {
            return {ChunkDispatchMode::ButterflySingleCCD, 1u};
        }
        return {ChunkDispatchMode::ButterflyAllCCD, pool_ccds};
    }

    inline bool effective_nt_for(size_t shard_bytes,
                                 const WsLayout& ws,
                                 PinnedThreadPool* pool) const noexcept {
        if (!can_use_nt_stores()) {
            return false;
        }
        if (use_nt_stores) return true;
        if (shard_bytes < 256u || N == 0u) return false;
        const ChunkDispatchPlan plan = select_chunk_dispatch(ws, pool);
        const uint64_t per_ccd = hw_l3_bytes_per_ccd;
        const uint64_t ccd_cnt = static_cast<uint64_t>(std::max<uint32_t>(1u, plan.active_ccds));
        if (per_ccd == 0u || ccd_cnt > std::numeric_limits<uint64_t>::max() / per_ccd) {
            return false;
        }
        const uint64_t l3_total = ccd_cnt * per_ccd;
        const uint64_t min_shard = (l3_total - 1u) / static_cast<uint64_t>(N) + 1u;
        return static_cast<uint64_t>(shard_bytes) >= min_shard;
    }

    template <typename FnT>
    struct ChunkLoopCtx {
        const Impl* self;
        const WsLayout* ws;
        FnT* fn;
        std::atomic<bool>* ok;
        size_t num_chunks;
        size_t group_bytes;
        uint64_t bp_team_l3;
        uint32_t pool_ccds;
        uint32_t target_ccd;
        bool team_stg;
        bool eff_nt;
    };

    template <typename FnT>
    struct ChunkShardWorker {
        const ChunkLoopCtx<FnT>* p;
        void operator()(const ThreadContext& ctx, size_t cb, size_t ce) const noexcept {
            if (cb >= ce) return;
            uint8_t* slab_a = p->ws->slabs_base + static_cast<size_t>(ctx.global_tid) * p->group_bytes;
            uint8_t* slab_b = slab_a + p->ws->slab_bytes;
            for (size_t c_idx = cb; c_idx < ce; ++c_idx) {
                if (!(*p->fn)(c_idx, slab_a, slab_b, 0u, 1u, nullptr, StageCtx{})) {
                    p->ok->store(false, std::memory_order_relaxed);
                    break;
                }
            }
            if (p->eff_nt && p->self->kt->sfence) p->self->kt->sfence();
        }
    };

    template <typename FnT>
    struct ChunkHybridWorker {
        const ChunkLoopCtx<FnT>* p;
        void operator()(const ThreadContext& ctx, size_t cb, size_t ce) const noexcept {
            if (cb >= ce) return;
            const size_t slot = (p->num_chunks < static_cast<size_t>(p->pool_ccds))
                                    ? cb
                                    : static_cast<size_t>(ctx.ccd_index);
            uint8_t* slab_a = p->ws->slabs_base + slot * p->group_bytes;
            uint8_t* slab_b = slab_a + p->ws->slab_bytes;
            for (size_t c_idx = cb; c_idx < ce; ++c_idx) {
                if (!(*p->fn)(c_idx, slab_a, slab_b, ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier, StageCtx{})) {
                    p->ok->store(false, std::memory_order_relaxed);
                    break;
                }
            }
            if (p->eff_nt && p->self->kt->sfence) p->self->kt->sfence();
        }
    };

    template <typename FnT>
    struct ChunkCcd0Worker {
        const ChunkLoopCtx<FnT>* p;
        void operator()(const ThreadContext& ctx) const noexcept {
            if (ctx.ccd_index != p->target_ccd) return;
            uint8_t* slab_a = p->ws->slabs_base;
            uint8_t* slab_b = slab_a + p->ws->slab_bytes;
            const StageCtx stg{
                p->team_stg ? (p->ws->stage_base + static_cast<size_t>(ctx.global_tid) * p->ws->stage_tile_bytes)
                            : nullptr,
                p->team_stg ? p->ws->stage_tile_bytes : 0u,
                p->bp_team_l3
            };
            for (size_t c_idx = 0u; c_idx < p->num_chunks; ++c_idx) {
                if (!(*p->fn)(c_idx, slab_a, slab_b, ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier, stg)) {
                    p->ok->store(false, std::memory_order_relaxed);
                    break;
                }
            }
            if (p->eff_nt && p->self->kt->sfence) p->self->kt->sfence();
        }
    };

    template <typename FnT>
    struct ChunkBflyWorker {
        const ChunkLoopCtx<FnT>* p;
        void operator()(const ThreadContext& ctx) const noexcept {
            uint8_t* slab_a = p->ws->slabs_base;
            uint8_t* slab_b = slab_a + p->ws->slab_bytes;
            const StageCtx stg{
                p->team_stg ? (p->ws->stage_base + static_cast<size_t>(ctx.global_tid) * p->ws->stage_tile_bytes)
                            : nullptr,
                p->team_stg ? p->ws->stage_tile_bytes : 0u,
                p->bp_team_l3
            };
            for (size_t c_idx = 0u; c_idx < p->num_chunks; ++c_idx) {
                if (!(*p->fn)(c_idx, slab_a, slab_b, ctx.global_tid, ctx.num_threads, ctx.global_barrier, stg)) {
                    p->ok->store(false, std::memory_order_relaxed);
                    break;
                }
            }
            if (p->eff_nt && p->self->kt->sfence) p->self->kt->sfence();
        }
    };

    template <typename ChunkFn>
    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_chunks_n(const WsLayout& ws,
                                                          size_t num_chunks,
                                                          PinnedThreadPool* pool,
                                                          ChunkFn&& fn,
                                                          bool eff_nt = false) const noexcept {
        using FnT = std::remove_reference_t<ChunkFn>;
        ChunkDispatchMode mode = select_chunk_dispatch(ws, pool).mode;
        if (mode == ChunkDispatchMode::ShardChunk && num_chunks > ws.num_slabs && pool != nullptr) {
            // If caller overrode num_chunks (e.g. decode_high_alg5_dataplane), dispatch_shard_chunk_parallel
            // indexes by ctx.global_tid < pool->num_threads(); select_chunk_dispatch already checked num_slabs >= pt.
        }
        if (mode == ChunkDispatchMode::SingleThread) {
            if (pool != nullptr && !pool->init_valid()) return false;
            uint8_t* slab_a = ws.slabs_base;
            uint8_t* slab_b = ws.slabs_base + ws.slab_bytes;
            bool ok_1t = true;
            for (size_t c_idx = 0u; c_idx < num_chunks; ++c_idx) {
                if (!fn(c_idx, slab_a, slab_b, 0u, 1u, nullptr, StageCtx{})) {
                    ok_1t = false;
                    break;
                }
            }
            if (eff_nt && kt->sfence) kt->sfence();
            return ok_1t;
        }
        const uint32_t pool_ccds = pool->num_active_ccds();
        const uint32_t p_threads = pool->num_threads();
        const bool team_stg = (ws.stage_base != nullptr && ws.stage_slots >= p_threads);
        const bool single_ccd_team = (mode == ChunkDispatchMode::ButterflySingleCCD);
        const uint64_t team_ccds =
            static_cast<uint64_t>(single_ccd_team ? 1u : std::max<uint32_t>(1u, pool_ccds));
        const uint64_t bp_team_l3 =
            (hw_l3_bytes_per_ccd > std::numeric_limits<uint64_t>::max() / team_ccds)
                ? std::numeric_limits<uint64_t>::max()
                : (team_ccds * hw_l3_bytes_per_ccd);
        std::atomic<bool> ok{true};
        ChunkLoopCtx<FnT> lc{
            this, &ws, &fn, &ok, num_chunks, size_t{2u} * ws.slab_bytes, bp_team_l3, pool_ccds,
            single_ccd_team ? pool->thread_context(0u).ccd_index : 0u, team_stg, eff_nt
        };
        if (mode == ChunkDispatchMode::ShardChunk) {
            const bool disp_ok = pool->dispatch_shard_chunk_parallel(num_chunks, ChunkShardWorker<FnT>{&lc});
            return disp_ok && ok.load(std::memory_order_acquire);
        }
        if (mode == ChunkDispatchMode::Hybrid2DCCD) {
            const bool disp_ok = pool->dispatch_2d_ccd_hybrid(num_chunks, ChunkHybridWorker<FnT>{&lc});
            return disp_ok && ok.load(std::memory_order_acquire);
        }
        if (single_ccd_team) {
            const bool disp_ok = pool->dispatch_ccd0_team(ChunkCcd0Worker<FnT>{&lc});
            return disp_ok && ok.load(std::memory_order_acquire);
        }
        const bool disp_ok = pool->dispatch_butterfly_parallel(ChunkBflyWorker<FnT>{&lc});
        return disp_ok && ok.load(std::memory_order_acquire);
    }

    template <typename ChunkFn>
    [[nodiscard]] inline bool dispatch_chunks(const WsLayout& ws,
                                              PinnedThreadPool* pool,
                                              ChunkFn&& fn,
                                              bool eff_nt = false) const noexcept {
        return dispatch_chunks_n(ws, ws.num_chunks, pool, static_cast<ChunkFn&&>(fn), eff_nt);
    }

    // S=64 B 256-shard pure-GF(2^8) deferred-shear block-range accumulator (+0 B workspace!):
    // Pure-GF(2^8) stages 0..t_dim-1 are byte-independent and commute with pad_64_to_128, so
    // all <= (256/T) blocks in each aligned 256-shard coset execute natively at stride=64 B inside
    // tmp_w (hi64 = tmp_w[0..T*64), leaf64 = tmp_w[T*64..T*128)), followed by ONE in-place pad and
    // ONE deferred GF(2^32) shear per 256-shard coset group!
    void encode_s64_defer256_range(R2b32PtrSlice data_shards,
                                   size_t data_base_off,
                                   size_t bi_begin,
                                   size_t bi_end,
                                   uint8_t* acc_w,
                                   uint8_t* tmp_w) const noexcept {
        const size_t slab64 = static_cast<size_t>(T) * size_t{64u};
        const size_t slab128 = static_cast<size_t>(T) * size_t{128u};
        uint8_t* const hi64 = tmp_w;
        uint8_t* const leaf64 = tmp_w + slab64;
        bool acc_init = false;

        for (size_t bi = bi_begin; bi < bi_end; ) {
            const uint32_t blk0 = static_cast<uint32_t>(bi + 1u);
            const uint32_t cur_hi = (blk0 * T) >> 8u;
            size_t bi_grp_end = bi + 1u;
            while (bi_grp_end < bi_end) {
                const uint32_t bn = static_cast<uint32_t>(bi_grp_end + 1u);
                if (((bn * T) >> 8u) != cur_hi) break;
                ++bi_grp_end;
            }
            bool hi_init = false;
            for (size_t b = bi; b < bi_grp_end; ++b) {
                const uint32_t pos = static_cast<uint32_t>(b * static_cast<size_t>(T));
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const uint32_t lo = (static_cast<uint32_t>(b + 1u) * T) & 255u;
                uint8_t* dst64 = hi_init ? leaf64 : hi64;
                if (data_shards.u8 != nullptr) {
                    const uint8_t* const* sp = data_shards.u8 + data_shards.offset + pos;
                    for (uint32_t i = 0u; i < take; ++i) {
                        std::memcpy(dst64 + static_cast<size_t>(i) * size_t{64u},
                                    sp[i] + data_base_off, size_t{64u});
                    }
                } else {
                    const void* const* sp = data_shards.vp + data_shards.offset + pos;
                    for (uint32_t i = 0u; i < take; ++i) {
                        std::memcpy(dst64 + static_cast<size_t>(i) * size_t{64u},
                                    static_cast<const uint8_t*>(sp[i]) + data_base_off, size_t{64u});
                    }
                }
                if (take < T) {
                    std::memset(dst64 + static_cast<size_t>(take) * size_t{64u}, 0,
                                static_cast<size_t>(T - take) * size_t{64u});
                }
                if (!hi_init) {
                    apply_gf8_stages(hi64, 0u, t_dim, lo, size_t{64u});
                    hi_init = true;
                } else {
                    apply_gf8_stages_xor_acc(hi64, leaf64, 0u, t_dim, lo, size_t{64u});
                }
            }
            if (hi_init) {
                if (cur_hi == 0u && !acc_init) {
                    for (uint32_t r = 0u; r < T; ++r) {
                        pad_64_to_128(acc_w + static_cast<size_t>(r) * size_t{128u},
                                      hi64 + static_cast<size_t>(r) * size_t{64u});
                    }
                    acc_init = true;
                } else {
                    // Pad T*64 B in-place into T*128 B (reverse order avoids overlap for r >= 1).
                    for (uint32_t r = T - 1u; r > 0u; --r) {
                        pad_64_to_128(tmp_w + static_cast<size_t>(r) * size_t{128u},
                                      hi64 + static_cast<size_t>(r) * size_t{64u});
                    }
                    alignas(64) uint8_t row0_64[64];
                    std::memcpy(row0_64, hi64, size_t{64u});
                    pad_64_to_128(tmp_w, row0_64);
                    if (cur_hi != 0u) {
                        apply_deferred_shear(tmp_w, 0u, t_dim, cur_hi << 8u, size_t{128u});
                    }
                    if (!acc_init) {
                        kt->copy_mem(acc_w, tmp_w, slab128);
                        acc_init = true;
                    } else {
                        kt->xor_mem(acc_w, tmp_w, slab128);
                    }
                }
            }
            bi = bi_grp_end;
        }
        if (!acc_init) {
            std::memset(acc_w, 0, slab128);
        }
    }

    // S=128 B strip 256-shard pure-GF(2^8) deferred-shear block-range accumulator (+0 B WS,
    // isolated 8 KiB stack leaf buffer for T <= 64).
    CHEETAH_NOINLINE
    void encode_s128_defer256_range(R2b32PtrSlice data_shards,
                                    size_t data_base_off,
                                    size_t bi_begin,
                                    size_t bi_end,
                                    uint8_t* acc_w,
                                    uint8_t* tmp_w,
                                    uint8_t* opt_leaf128) const noexcept {
        const size_t slab128 = static_cast<size_t>(T) * size_t{128u};
        uint8_t* const hi128 = tmp_w;
        uint8_t raw_leaf128[2048 + 63];
        uint8_t* const leaf128 = (opt_leaf128 != nullptr)
            ? opt_leaf128
            : reinterpret_cast<uint8_t*>(
                  (reinterpret_cast<uintptr_t>(raw_leaf128) + uintptr_t{63u}) & ~uintptr_t{63u});
        bool acc_init = false;

        for (size_t bi = bi_begin; bi < bi_end; ) {
            const uint32_t blk0 = static_cast<uint32_t>(bi + 1u);
            const uint32_t cur_hi = (blk0 * T) >> 8u;
            size_t bi_grp_end = bi + 1u;
            while (bi_grp_end < bi_end) {
                const uint32_t bn = static_cast<uint32_t>(bi_grp_end + 1u);
                if (((bn * T) >> 8u) != cur_hi) break;
                ++bi_grp_end;
            }
            bool hi_init = false;
            for (size_t b = bi; b < bi_grp_end; ++b) {
                const uint32_t pos = static_cast<uint32_t>(b * static_cast<size_t>(T));
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const uint32_t lo = (static_cast<uint32_t>(b + 1u) * T) & 255u;
                uint8_t* dst128 = hi_init ? leaf128 : hi128;
                if (data_shards.u8 != nullptr) {
                    const uint8_t* const* sp = data_shards.u8 + data_shards.offset + pos;
                    for (uint32_t i = 0u; i < take; ++i) {
                        std::memcpy(dst128 + static_cast<size_t>(i) * size_t{128u},
                                    sp[i] + data_base_off, size_t{128u});
                    }
                } else {
                    const void* const* sp = data_shards.vp + data_shards.offset + pos;
                    for (uint32_t i = 0u; i < take; ++i) {
                        std::memcpy(dst128 + static_cast<size_t>(i) * size_t{128u},
                                    static_cast<const uint8_t*>(sp[i]) + data_base_off, size_t{128u});
                    }
                }
                if (take < T) {
                    std::memset(dst128 + static_cast<size_t>(take) * size_t{128u}, 0,
                                static_cast<size_t>(T - take) * size_t{128u});
                }
                if (!hi_init) {
                    apply_gf8_stages(hi128, 0u, t_dim, lo, size_t{128u});
                    hi_init = true;
                } else {
                    apply_gf8_stages_xor_acc(hi128, leaf128, 0u, t_dim, lo, size_t{128u});
                }
            }
            if (hi_init) {
                if (cur_hi != 0u) {
                    apply_deferred_shear(hi128, 0u, t_dim, cur_hi << 8u, size_t{128u});
                }
                if (!acc_init) {
                    kt->copy_mem(acc_w, hi128, slab128);
                    acc_init = true;
                } else {
                    kt->xor_mem(acc_w, hi128, slab128);
                }
            }
            bi = bi_grp_end;
        }
        if (!acc_init) {
            std::memset(acc_w, 0, slab128);
        }
    }

    // C-3b: Private transform-buffer HighRate encoder for small/odd-64B stripes (e.g. 16.7M+64
    // @ S=64..1024 and any odd-64B tail) with +0 B workspace growth by reusing the tail of
    // `dirty_blk_list` (or an explicit caller-supplied private scratch buffer for Driver B).
    // Loops across all 128B strips + optional 64B quarter-lane tail inside ONE `dispatch_subset`.
    struct PrivReduceCtx {
        R2b32PtrSlice data_shards;
        size_t data_base_off;
        uint8_t* const* parity_shards;
        size_t parity_base_off;
        const WsLayout* ws;
        uint8_t* priv_buf;
        size_t worker_bytes;
        size_t slab_b;
        size_t slab64_b;
        size_t full_128;
        size_t tail_64;
        size_t total_data_blks;
        size_t W;
        size_t blks_per_grp;
        SpinBarrier* reduce_bar;
        bool s64_only;
        bool can_s64_defer;
        bool can_s64_native;
        bool can_s128_defer;
        bool align_grp_cuts;
        bool can_zc_in;
        bool can_zc_out;
        bool allow_nt;
        bool eff_nt;
    };

    CHEETAH_NOINLINE void encode_priv_s128_general(const PrivReduceCtx& c,
                                                   size_t src_off,
                                                   size_t blk_b,
                                                   size_t blk_e,
                                                   uint8_t* acc_w,
                                                   uint8_t* tmp_w) const noexcept {
        constexpr size_t stride = size_t{128u};
        bool acc_init = false;
        for (size_t bi = blk_b; bi < blk_e; ++bi) {
            const uint32_t blk = static_cast<uint32_t>(bi + 1u);
            const uint32_t pos = static_cast<uint32_t>(bi * static_cast<size_t>(T));
            const uint32_t shift = blk * T;
            if (c.can_zc_in && stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32) {
                const R2b32PtrSlice slice = c.data_shards.sub(pos);
                if (!acc_init) {
                    (void)ifft_slab_from_ptrs(acc_w, T, shift, stride, slice, src_off,
                                              0u, 1u, nullptr, StageCtx{});
                    acc_init = true;
                } else {
                    (void)ifft_slab_xor_acc_from_ptrs(acc_w, tmp_w, T, shift, stride, slice, src_off,
                                                      0u, 1u, nullptr, StageCtx{});
                }
            } else {
                uint8_t* target = acc_init ? tmp_w : acc_w;
                for (uint32_t i = 0u; i < T; ++i) {
                    load_row_slice(target + static_cast<size_t>(i) * stride,
                                   c.data_shards.get(pos + i), src_off, size_t{128u});
                }
                if (!acc_init) {
                    (void)ifft_slab(acc_w, T, shift, stride, T, 0u, 1u, nullptr, StageCtx{});
                    acc_init = true;
                } else {
                    (void)ifft_slab_xor_acc(acc_w, tmp_w, T, shift, stride, T, 0u, 1u, nullptr, StageCtx{});
                }
            }
        }
        if (!acc_init) {
            std::memset(acc_w, 0, c.slab_b);
        }
    }

    CHEETAH_NOINLINE void encode_priv_finish_128(const PrivReduceCtx& c,
                                                 size_t slice_off) const noexcept {
        constexpr size_t stride = size_t{128u};
        const size_t dst_off = c.parity_base_off + slice_off;
        uint8_t* base = c.ws->slabs_base;
        if (c.can_zc_out) {
            (void)fft_slab_to_ptrs(base, T, 0u, stride, c.parity_shards, dst_off, M,
                                   c.allow_nt, c.eff_nt, 0u, 1u, nullptr, StageCtx{});
        } else {
            (void)fft_slab(base, T, 0u, stride, M, 0u, 1u, nullptr, StageCtx{});
            for (uint32_t i = 0u; i < M; ++i) {
                store_row_slice(c.parity_shards[i], base + static_cast<size_t>(i) * stride,
                                dst_off, size_t{128u}, c.eff_nt);
            }
        }
    }

    [[nodiscard]] CHEETAH_NOINLINE bool encode_priv_tail64(const PrivReduceCtx& c,
                                                           size_t wid,
                                                           size_t blk_b,
                                                           size_t blk_e,
                                                           uint8_t* acc_w,
                                                           uint8_t* tmp_w) const noexcept {
        constexpr size_t stride = size_t{128u};
        constexpr size_t kPrivPrefixBytes = size_t{16384u};
        const WsLayout& ws = *c.ws;
        auto acc_for = [&](size_t w_i) noexcept -> uint8_t* {
            if (w_i == 0u) return ws.slabs_base;
            return c.priv_buf + kPrivPrefixBytes + (w_i - 1u) * c.worker_bytes;
        };
        const size_t src_off = c.data_base_off + c.full_128;
        if (c.can_s64_native) {
            const size_t slab64 = static_cast<size_t>(T) * size_t{64u};
            const uint8_t* const* u8_base =
                (c.data_shards.u8 != nullptr) ? (c.data_shards.u8 + c.data_shards.offset) : nullptr;
            const void* const* vp_base =
                (c.data_shards.vp != nullptr) ? (c.data_shards.vp + c.data_shards.offset) : nullptr;
            kt->encode_s64_range(u8_base, vp_base, src_off, bulk_k, blk_b, blk_e,
                                 acc_w, tmp_w, &s64_tbl, /*pf_dist=*/16u);
            if (!barrier_sync_r2b32(c.reduce_bar)) return false;
            for (size_t step = 1u; step < c.W; step <<= 1u) {
                if ((wid % (size_t{2u} * step)) == 0u && (wid + step) < c.W) {
                    kt->xor_mem(acc_w, acc_for(wid + step), slab64);
                }
                if (!barrier_sync_r2b32(c.reduce_bar)) return false;
            }
            if (wid == 0u) {
                for (uint32_t r = 0u; r < T; ++r) {
                    pad_64_to_128(tmp_w + static_cast<size_t>(r) * size_t{128u},
                                  ws.slabs_base + static_cast<size_t>(r) * size_t{64u});
                }
                const size_t dst_off = c.parity_base_off + c.full_128;
                (void)fft_slab(tmp_w, T, 0u, stride, M, 0u, 1u, nullptr, StageCtx{});
                for (uint32_t i = 0u; i < M; ++i) {
                    store_row_slice(c.parity_shards[i], tmp_w + static_cast<size_t>(i) * stride,
                                    dst_off, size_t{64u}, c.eff_nt);
                }
            }
        } else {
            if (c.can_s64_defer) {
                encode_s64_defer256_range(c.data_shards, src_off, blk_b, blk_e, acc_w, tmp_w);
            } else {
                bool acc_init = false;
                for (size_t bi = blk_b; bi < blk_e; ++bi) {
                    const uint32_t blk = static_cast<uint32_t>(bi + 1u);
                    const uint32_t pos = static_cast<uint32_t>(bi * static_cast<size_t>(T));
                    const uint32_t shift = blk * T;
                    uint8_t* target = acc_init ? tmp_w : acc_w;
                    for (uint32_t i = 0u; i < T; ++i) {
                        load_row_slice(target + static_cast<size_t>(i) * stride,
                                       c.data_shards.get(pos + i), src_off, size_t{64u});
                    }
                    if (!acc_init) {
                        (void)ifft_slab(acc_w, T, shift, stride, T, 0u, 1u, nullptr, StageCtx{});
                        acc_init = true;
                    } else {
                        (void)ifft_slab_xor_acc(acc_w, tmp_w, T, shift, stride, T, 0u, 1u, nullptr, StageCtx{});
                    }
                }
                if (!acc_init) {
                    std::memset(acc_w, 0, c.slab_b);
                }
            }
            if (!barrier_sync_r2b32(c.reduce_bar)) return false;
            for (size_t step = 1u; step < c.W; step <<= 1u) {
                if ((wid % (size_t{2u} * step)) == 0u && (wid + step) < c.W) {
                    kt->xor_mem(acc_w, acc_for(wid + step), c.slab_b);
                }
                if (!barrier_sync_r2b32(c.reduce_bar)) return false;
            }
            if (wid == 0u) {
                const size_t dst_off = c.parity_base_off + c.full_128;
                (void)fft_slab(ws.slabs_base, T, 0u, stride, M, 0u, 1u, nullptr, StageCtx{});
                for (uint32_t i = 0u; i < M; ++i) {
                    store_row_slice(c.parity_shards[i],
                                    ws.slabs_base + static_cast<size_t>(i) * stride,
                                    dst_off, size_t{64u}, c.eff_nt);
                }
            }
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool encode_high_private_reduce_worker(const PrivReduceCtx& c,
                                                                          uint32_t rank) const noexcept {
        constexpr size_t kPrivPrefixBytes = size_t{16384u};
        const WsLayout& ws = *c.ws;
        auto acc_for = [&](size_t w_i) noexcept -> uint8_t* {
            if (w_i == 0u) return ws.slabs_base;
            return c.priv_buf + kPrivPrefixBytes + (w_i - 1u) * c.worker_bytes;
        };
        auto tmp_for = [&](size_t w_i) noexcept -> uint8_t* {
            if (w_i == 0u) return ws.slabs_base + ws.slab_bytes;
            return c.priv_buf + kPrivPrefixBytes + (w_i - 1u) * c.worker_bytes +
                   (c.s64_only ? c.slab64_b : c.slab_b);
        };

        const size_t wid = static_cast<size_t>(rank);
        uint8_t* acc_w = acc_for(wid);
        uint8_t* tmp_w = tmp_for(wid);
        size_t blk_b = mul_div_size_safe(c.total_data_blks, wid, c.W);
        size_t blk_e = mul_div_size_safe(c.total_data_blks, wid + 1u, c.W);
        if (c.align_grp_cuts) {
            if (wid > 0u) {
                const size_t aligned_blk = ((blk_b + size_t{1u}) / c.blks_per_grp) * c.blks_per_grp;
                blk_b = (aligned_blk > 0u) ? (aligned_blk - size_t{1u}) : size_t{0u};
            }
            if (wid + 1u < c.W) {
                const size_t aligned_blk = ((blk_e + size_t{1u}) / c.blks_per_grp) * c.blks_per_grp;
                blk_e = (aligned_blk > 0u) ? (aligned_blk - size_t{1u}) : size_t{0u};
            }
        }

        // 1. All full 128 B packet strips.
        bool ok_worker = true;
        for (size_t slice_off = 0u; slice_off < c.full_128; slice_off += size_t{128u}) {
            const size_t src_off = c.data_base_off + slice_off;
            if (c.can_s128_defer) {
                uint8_t* const opt_leaf = (T > 16u)
                    ? ((wid == 0u) ? (c.priv_buf + size_t{4096u}) : (tmp_w + c.slab_b))
                    : nullptr;
                encode_s128_defer256_range(c.data_shards, src_off, blk_b, blk_e, acc_w, tmp_w, opt_leaf);
            } else {
                encode_priv_s128_general(c, src_off, blk_b, blk_e, acc_w, tmp_w);
            }
            if (!barrier_sync_r2b32(c.reduce_bar)) {
                ok_worker = false;
                break;
            }
            for (size_t step = 1u; step < c.W; step <<= 1u) {
                if ((wid % (size_t{2u} * step)) == 0u && (wid + step) < c.W) {
                    kt->xor_mem(acc_w, acc_for(wid + step), c.slab_b);
                }
                if (!barrier_sync_r2b32(c.reduce_bar)) {
                    ok_worker = false;
                    break;
                }
            }
            if (!ok_worker) break;
            if (wid == 0u) {
                encode_priv_finish_128(c, slice_off);
            }
        }

        // 2. Optional trailing 64 B quarter-lane tail (e.g. S = 64, 192, 320, ...).
        if (ok_worker && c.tail_64 != 0u) {
            if (!encode_priv_tail64(c, wid, blk_b, blk_e, acc_w, tmp_w)) {
                ok_worker = false;
            }
        }
        if (wid == 0u && c.eff_nt && kt->sfence != nullptr) kt->sfence();
        return ok_worker;
    }

    bool encode_high_private_reduce(R2b32PtrSlice data_shards,
                                    size_t data_base_off,
                                    uint8_t* const* parity_shards,
                                    size_t shard_bytes,
                                    const WsLayout& ws,
                                    uint8_t* priv_buf,
                                    size_t priv_bytes,
                                    PinnedThreadPool* pool,
                                    bool allow_nt,
                                    bool eff_nt,
                                    bool& out_aborted,
                                    size_t parity_base_off = 0u) const noexcept {
        out_aborted = false;
        if (profile != PhiLCH32Profile::HighRate || has_spillover ||
            data_shards.allow_null ||
            (data_shards.u8 == nullptr && data_shards.vp == nullptr) ||
            !parity_shards || !pool || pool->num_threads() <= 1u) {
            return false;
        }
        if ((bulk_k % T) != 0u || bulk_k < 2u * T ||
            shard_bytes == 0u || (shard_bytes & size_t{63u}) != 0u ||
            !ws.slabs_base || !priv_buf || !is_aligned64(priv_buf)) {
            return false;
        }
        constexpr size_t stride = size_t{128u};
        size_t slab_b = 0u, pair_bytes = 0u;
        if (!checked_mul_sz(static_cast<size_t>(T), stride, slab_b) ||
            !checked_mul_sz(size_t{2u}, slab_b, pair_bytes) ||
            ws.slab_bytes < slab_b) {
            return false;
        }
        const size_t full_128 = shard_bytes & ~size_t{127u};
        const size_t tail_64 = shard_bytes & size_t{64u};
        const bool can_s64_defer =
            (M == T && t_dim >= 2u && t_dim <= 7u && pure_gf8_st0_lo256);
        const bool can_s64_native =
            (can_s64_defer && pure_gf16_st0_lo65536 && t_dim <= 6u &&
             kt->encode_s64_range != nullptr);
        const size_t slab64_b = static_cast<size_t>(T) * size_t{64u};
        const bool s64_only = (can_s64_native && full_128 == 0u);
        constexpr size_t kPrivPrefixBytes = size_t{16384u};
        const size_t base_worker_bytes = s64_only ? (size_t{3u} * slab64_b) : pair_bytes;
        if (priv_bytes <= kPrivPrefixBytes || (priv_bytes - kPrivPrefixBytes) < base_worker_bytes) {
            return false;
        }
        const size_t avail_priv = priv_bytes - kPrivPrefixBytes;
        const size_t extra_workers = avail_priv / base_worker_bytes;
        const size_t total_data_blks = static_cast<size_t>(bulk_k / T);
        const size_t W = std::min<size_t>({static_cast<size_t>(pool->num_threads()),
                                           size_t{1u} + extra_workers,
                                           total_data_blks});
        if (W < 2u) return false;

        const bool fit_t32_leaf = (!s64_only && can_s64_defer && T == 32u &&
                                   avail_priv >= (W - size_t{1u}) * (size_t{3u} * slab_b));
        const size_t worker_bytes = fit_t32_leaf ? (size_t{3u} * slab_b) : base_worker_bytes;
        const bool can_s128_defer = can_s64_defer && (T <= 16u || fit_t32_leaf);
        const size_t blks_per_grp = can_s64_defer ? (size_t{256u} >> t_dim) : size_t{1u};
        const bool align_grp_cuts = can_s64_defer && (total_data_blks >= size_t{2u} * W * blks_per_grp);
        const bool can_zc_in = (T >= 2u && kt->loc_ops != nullptr);
        const bool can_zc_out = (T >= 2u && active_ds_ops() != nullptr &&
                                 stage_tier_in_block(0u, 0u, t_dim) == StageTier::GF2p32);
        static_assert(alignof(SpinBarrier) <= 128u && sizeof(SpinBarrier) <= 512u &&
                      alignof(PrivReduceCtx) <= 128u && sizeof(PrivReduceCtx) <= 512u &&
                      (alignof(SpinBarrier) + sizeof(SpinBarrier) +
                       alignof(PrivReduceCtx) + sizeof(PrivReduceCtx)) <= kPrivPrefixBytes,
                      "Aligned SpinBarrier + PrivReduceCtx fit inside 16 KiB priv_buf prefix");
        constexpr uintptr_t kBarAlign = alignof(SpinBarrier);
        constexpr uintptr_t kCtxAlign = alignof(PrivReduceCtx);
        const uintptr_t bar_addr =
            (reinterpret_cast<uintptr_t>(priv_buf) + (kBarAlign - 1u)) & ~(kBarAlign - 1u);
        const uintptr_t ctx_addr =
            (bar_addr + sizeof(SpinBarrier) + (kCtxAlign - 1u)) & ~(kCtxAlign - 1u);
        auto* reduce_bar = new (reinterpret_cast<void*>(bar_addr))
            SpinBarrier(static_cast<uint32_t>(W));
        auto* pctx = new (reinterpret_cast<void*>(ctx_addr)) PrivReduceCtx{
            data_shards, data_base_off, parity_shards, parity_base_off, &ws, priv_buf,
            worker_bytes, slab_b, slab64_b, full_128, tail_64, total_data_blks, W, blks_per_grp,
            reduce_bar, s64_only, can_s64_defer, can_s64_native, can_s128_defer,
            align_grp_cuts, can_zc_in, can_zc_out, allow_nt, eff_nt
        };
        const Impl* self = this;
        std::atomic<bool> ok{true};
        const bool disp_ok = pool->dispatch_subset(
            static_cast<uint32_t>(W),
            [self, pctx, &ok](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                if (!self->encode_high_private_reduce_worker(*pctx, rank)) {
                    ok.store(false, std::memory_order_relaxed);
                }
            });
        reduce_bar->~SpinBarrier();
        if (!disp_ok || !ok.load(std::memory_order_acquire)) {
            out_aborted = true;
            return false;
        }
        return true;
    }

    CHEETAH_NOINLINE void encode_nw7a_slice_worker(R2b32PtrSlice data_shards,
                                                   size_t data_base_off,
                                                   uint8_t* const* parity_shards,
                                                   const r2b32::R2B32LocatorOps* ds_ops,
                                                   bool use_pure_gf8_256,
                                                   uint32_t st_begin,
                                                   uint32_t grp_bits,
                                                   uint32_t lo_mask,
                                                   uint32_t blks_per_grp,
                                                   size_t half_ws,
                                                   bool allow_nt,
                                                   bool eff_nt,
                                                   size_t slice_off,
                                                   size_t slice_len,
                                                   uint8_t* leaf_buf,
                                                   uint8_t* hi_buf) const noexcept {
                        const size_t buf_cap = std::min<size_t>(half_ws, size_t{368640u});
                        const size_t sub_step = choose_conflict_free_sub(slice_len, T, buf_cap);
                        bool acc_init = false;
                        uint32_t blk = 1u;
                        while (blk < num_blocks) {
                            const uint32_t pos0 = (blk - 1u) * T;
                            if (pos0 >= bulk_k) break;
                            const uint32_t cur_hi = (blk * T) >> grp_bits;
                            uint32_t blk_end = blk + 1u;
                            while (blk_end < num_blocks && (blk_end - blk) < blks_per_grp) {
                                const uint32_t pb = (blk_end - 1u) * T;
                                if (pb >= bulk_k) break;
                                if (((blk_end * T) >> grp_bits) != cur_hi) break;
                                ++blk_end;
                            }
                            for (size_t sub = 0u; sub < slice_len; sub += sub_step) {
                                const size_t slen = std::min<size_t>(sub_step, slice_len - sub);
                                const size_t t_slen = static_cast<size_t>(T) * slen;
                                const size_t cur_off = slice_off + sub;
                                bool hi_init = false;
                                for (uint32_t b_idx = blk; b_idx < blk_end; ++b_idx) {
                                    const uint32_t pos = (b_idx - 1u) * T;
                                    const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                                    const uint32_t blk_shift = b_idx * T;
                                    const uint32_t lo = blk_shift & lo_mask;
                                    const uint8_t* stk_ptrs[128];
                                    const uint8_t* const* blk_u8 = nullptr;
                                    if (data_shards.u8 != nullptr) {
                                        blk_u8 = data_shards.u8 + data_shards.offset + pos;
                                    } else {
                                        for (uint32_t r = 0u; r < take; ++r) {
                                            stk_ptrs[r] = data_shards.get(pos + r);
                                        }
                                        blk_u8 = stk_ptrs;
                                    }
                                    if (use_pure_gf8_256) {
                                        apply_gf8_block_from_ptrs(
                                            hi_buf, leaf_buf, hi_init, t_dim, lo,
                                            blk_u8, nullptr, take,
                                            data_base_off + cur_off, slen);
                                        hi_init = true;
                                    } else if (take == T) {
                                        const uint32_t st0_shift = (st_begin == 0u) ? lo : blk_shift;
                                        const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, st0_shift));
                                        uint8_t* st0_dst = hi_init ? leaf_buf : hi_buf;
                                        ds_ops->tower32_st0_inv_from_ptrs(
                                            st0_dst, T, slen, blk_u8,
                                            data_base_off + cur_off, tw0, tw32_diff_lin[0]);
                                        for (uint32_t st = 1u; st < st_begin; ++st) {
                                            apply_inv_stage_exact(st0_dst, st, T, blk_shift, slen);
                                        }
                                        if (!hi_init) {
                                            apply_gf8_stages(hi_buf, std::max<uint32_t>(1u, st_begin), t_dim, lo, slen);
                                            hi_init = true;
                                        } else {
                                            apply_gf8_stages_xor_acc(hi_buf, leaf_buf, std::max<uint32_t>(1u, st_begin), t_dim, lo, slen);
                                        }
                                    } else {
                                        for (uint32_t r = 0u; r < take; ++r) {
                                            kt->copy_mem(leaf_buf + static_cast<size_t>(r) * slen,
                                                         blk_u8[r] + data_base_off + cur_off, slen);
                                        }
                                        if (st_begin == 0u) {
                                            ifft_rec_st(leaf_buf, t_dim, lo, slen, take);
                                        } else {
                                            if (take < T) {
                                                std::memset(leaf_buf + static_cast<size_t>(take) * slen, 0,
                                                            static_cast<size_t>(T - take) * slen);
                                            }
                                            for (uint32_t st = 0u; st < st_begin; ++st) {
                                                apply_inv_stage_exact(leaf_buf, st, T, blk_shift, slen);
                                            }
                                            apply_gf8_stages(leaf_buf, st_begin, t_dim, lo, slen);
                                        }
                                        if (!hi_init) {
                                            kt->copy_mem(hi_buf, leaf_buf, t_slen);
                                            hi_init = true;
                                        } else {
                                            kt->xor_mem(hi_buf, leaf_buf, t_slen);
                                        }
                                    }
                                }
                                if (hi_init) {
                                    apply_deferred_shear(hi_buf, st_begin, t_dim, cur_hi << grp_bits, slen);
                                    for (uint32_t r = 0u; r < T; ++r) {
                                        uint8_t* dst_r = parity_shards[r] + cur_off;
                                        const uint8_t* src_r = hi_buf + static_cast<size_t>(r) * slen;
                                        if (!acc_init) kt->copy_mem(dst_r, src_r, slen);
                                        else kt->xor_mem(dst_r, src_r, slen);
                                    }
                                }
                            }
                            acc_init = true;
                            blk = blk_end;
                        }
                        if (!acc_init) {
                            for (uint32_t r = 0u; r < M; ++r) std::memset(parity_shards[r] + slice_off, 0, slice_len);
                        } else {
                            const StageCtx stg{};
                            for (size_t sub = 0u; sub < slice_len; sub += sub_step) {
                                const size_t slen = std::min<size_t>(sub_step, slice_len - sub);
                                const size_t cur_off = slice_off + sub;
                                for (uint32_t r = 0u; r < T; ++r) {
                                    kt->copy_mem(leaf_buf + static_cast<size_t>(r) * slen,
                                                 parity_shards[r] + cur_off, slen);
                                }
                                (void)fft_slab_to_ptrs(leaf_buf, T, 0u, slen, parity_shards, cur_off, M,
                                                       allow_nt, eff_nt, 0u, 1u, nullptr, stg);
                            }
                        }
                        if (eff_nt && kt->sfence != nullptr) kt->sfence();

    }

    struct Nw7aDispCtx {
        const Impl* self;
        R2b32PtrSlice data_shards;
        size_t data_base_off;
        uint8_t* const* parity_shards;
        const r2b32::R2B32LocatorOps* ds_ops;
        uint8_t* slabs_base;
        size_t total_128_pkts;
        size_t nw;
        size_t per_worker_ws;
        size_t half_ws;
        uint32_t st_begin;
        uint32_t grp_bits;
        uint32_t lo_mask;
        uint32_t blks_per_grp;
        bool use_pure_gf8_256;
        bool allow_nt;
        bool eff_nt;
    };

    [[nodiscard]] static CHEETAH_NOINLINE bool dispatch_nw7a_mt_r2b32(PinnedThreadPool* pool,
                                                                      uint32_t nw,
                                                                      const Nw7aDispCtx* nctx_p) noexcept {
        return r2b32_pool_dispatch_subset(
            pool, nw,
            [nctx_p](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                const size_t w = static_cast<size_t>(rank);
                const size_t pb = mul_div_size_safe(nctx_p->total_128_pkts, w, nctx_p->nw);
                const size_t pe = mul_div_size_safe(nctx_p->total_128_pkts, w + 1u, nctx_p->nw);
                if (pb >= pe) return;
                uint8_t* wbase = nctx_p->slabs_base + w * nctx_p->per_worker_ws;
                nctx_p->self->encode_nw7a_slice_worker(
                    nctx_p->data_shards, nctx_p->data_base_off, nctx_p->parity_shards, nctx_p->ds_ops,
                    nctx_p->use_pure_gf8_256, nctx_p->st_begin, nctx_p->grp_bits, nctx_p->lo_mask,
                    nctx_p->blks_per_grp, nctx_p->half_ws, nctx_p->allow_nt, nctx_p->eff_nt,
                    pb << 7u, (pe - pb) << 7u, wbase, wbase + nctx_p->half_ws);
            });
    }

    CHEETAH_NOINLINE bool try_encode_nw7a_fastpath(R2b32PtrSlice data_shards,
                                                   size_t data_base_off,
                                                   uint8_t* const* parity_shards,
                                                   size_t shard_bytes,
                                                   const WsLayout& ws,
                                                   PinnedThreadPool* pool,
                                                   bool c3b_base_ok,
                                                   size_t c3b_dirty_bytes,
                                                   bool allow_nt,
                                                   bool eff_nt,
                                                   bool& out_aborted) const noexcept {
        out_aborted = false;
        if (profile != PhiLCH32Profile::HighRate || has_spillover || M != T) return false;
        const r2b32::R2B32LocatorOps* ds_ops = active_ds_ops();
        if (ds_ops == nullptr) return false;
        const bool use_pure_gf8_256 =
            (kt->loc_ops == nullptr && t_dim >= 2u && t_dim <= 7u && pure_gf8_st0_lo256 &&
             kt->sub_r4_inv_from_ptrs != nullptr);
        const bool enc_defer_256 = use_pure_gf8_256 || (t_dim == 2u && pure_gf8_st0_lo256);
        const bool enc_defer_512 = !use_pure_gf8_256 && (t_dim >= 3u && t_dim <= 6u && pure_gf8_st1_lo512);
        const bool enc_defer_1024 = !use_pure_gf8_256 && (t_dim == 7u && pure_gf8_st2_lo1024);
        if (!(enc_defer_1024 || enc_defer_512 || enc_defer_256)) return false;
        size_t slabs_cap = 0u;
        size_t min_worker_ws = 0u;
        if (!checked_mul_sz(static_cast<size_t>(2u) * static_cast<size_t>(ws.num_slabs), ws.slab_bytes, slabs_cap) ||
            !checked_mul_sz(static_cast<size_t>(2u) * static_cast<size_t>(T), size_t{128u}, min_worker_ws) ||
            slabs_cap < min_worker_ws) {
            return false;
        }
        for (uint32_t i = 0u; i < T; ++i) {
            const uintptr_t ai = reinterpret_cast<uintptr_t>(parity_shards[i]);
            for (uint32_t j = i + 1u; j < T; ++j) {
                const uintptr_t aj = reinterpret_cast<uintptr_t>(parity_shards[j]);
                const uintptr_t diff = (ai >= aj) ? (ai - aj) : (aj - ai);
                if (diff < shard_bytes) return false;
            }
        }
        const size_t full_128 = shard_bytes & ~size_t{127u};
        const size_t tail_len = shard_bytes & size_t{127u};
        const uint32_t st_begin = enc_defer_1024 ? 2u : (enc_defer_512 ? 1u : 0u);
        const uint32_t grp_bits = enc_defer_1024 ? 10u : (enc_defer_512 ? 9u : 8u);
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - t_dim);
        const size_t total_128_pkts = full_128 >> 7u;
        size_t nw = 1u;
        if (pool != nullptr && pool->num_threads() > 1u && total_128_pkts > 1u) {
            const size_t max_by_ws = slabs_cap / min_worker_ws;
            size_t total_work = 0u;
            size_t max_by_work = static_cast<size_t>(pool->num_threads());
            if (checked_mul_sz(static_cast<size_t>(N), full_128, total_work)) {
                max_by_work = std::max<size_t>(size_t{1u}, total_work / (size_t{64u} * 1024u));
            }
            nw = std::min<size_t>({static_cast<size_t>(pool->num_threads()),
                                   total_128_pkts, max_by_ws, max_by_work});
            if (nw < 1u) nw = 1u;
        }
        const size_t per_worker_ws = (slabs_cap / nw) & ~size_t{63u};
        const size_t half_ws = (per_worker_ws >> 1u) & ~size_t{63u};
        if (half_ws < static_cast<size_t>(T) * size_t{128u}) return false;
        if (nw <= 1u) {
            if (pool != nullptr && !pool->init_valid()) {
                out_aborted = true;
                return false;
            }
            encode_nw7a_slice_worker(data_shards, data_base_off, parity_shards, ds_ops,
                                     use_pure_gf8_256, st_begin, grp_bits, lo_mask,
                                     blks_per_grp, half_ws, allow_nt, eff_nt,
                                     0u, full_128, ws.slabs_base, ws.slabs_base + half_ws);
        } else {
            if (!run_nw7a_mt_box(data_shards, data_base_off, parity_shards, ds_ops, ws.slabs_base,
                                 total_128_pkts, nw, per_worker_ws, half_ws, st_begin, grp_bits, lo_mask,
                                 blks_per_grp, use_pure_gf8_256, allow_nt, eff_nt, pool)) {
                out_aborted = true;
                return false;
            }
        }
        if (tail_len != 0u) {
            if (!encode_nw7a_tail_chunk(data_shards, data_base_off, parity_shards, full_128, tail_len,
                                        ws, c3b_base_ok, c3b_dirty_bytes, pool, allow_nt, eff_nt)) {
                out_aborted = true;
                return false;
            }
        }
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool run_nw7a_mt_box(R2b32PtrSlice data_shards,
                                                        size_t data_base_off,
                                                        uint8_t* const* parity_shards,
                                                        const r2b32::R2B32LocatorOps* ds_ops,
                                                        uint8_t* slabs_base,
                                                        size_t total_128_pkts,
                                                        size_t nw,
                                                        size_t per_worker_ws,
                                                        size_t half_ws,
                                                        uint32_t st_begin,
                                                        uint32_t grp_bits,
                                                        uint32_t lo_mask,
                                                        uint32_t blks_per_grp,
                                                        bool use_pure_gf8_256,
                                                        bool allow_nt,
                                                        bool eff_nt,
                                                        PinnedThreadPool* pool) const noexcept {
        const Nw7aDispCtx nctx{
            this, data_shards, data_base_off, parity_shards, ds_ops, slabs_base,
            total_128_pkts, nw, per_worker_ws, half_ws, st_begin, grp_bits, lo_mask,
            blks_per_grp, use_pure_gf8_256, allow_nt, eff_nt
        };
        return dispatch_nw7a_mt_r2b32(pool, static_cast<uint32_t>(nw), &nctx);
    }

    [[nodiscard]] CHEETAH_NOINLINE bool encode_nw7a_tail_chunk(R2b32PtrSlice data_shards,
                                                               size_t data_base_off,
                                                               uint8_t* const* parity_shards,
                                                               size_t full_128,
                                                               size_t tail_len,
                                                               const WsLayout& ws,
                                                               bool c3b_base_ok,
                                                               size_t c3b_dirty_bytes,
                                                               PinnedThreadPool* pool,
                                                               bool allow_nt,
                                                               bool eff_nt) const noexcept {
        bool c3b_aborted = false;
        if (tail_len == size_t{64u} && c3b_base_ok) {
            if (encode_high_private_reduce(data_shards, data_base_off + full_128,
                                           parity_shards, size_t{64u}, ws,
                                           reinterpret_cast<uint8_t*>(ws.dirty_blk_list),
                                           c3b_dirty_bytes, pool, allow_nt, eff_nt,
                                           c3b_aborted, full_128)) {
                return true;
            }
            if (c3b_aborted) return false;
        }
        (void)encode_chunk(data_shards, data_base_off, parity_shards, nullptr,
                           full_128, tail_len, ws.slabs_base,
                           ws.slabs_base + ws.slab_bytes,
                           allow_nt, eff_nt, 0u, 1u, nullptr, StageCtx{});
        if (eff_nt && kt->sfence != nullptr) kt->sfence();
        return true;
    }

    [[nodiscard]] CHEETAH_NOINLINE CodecStatus encode_dispatch(R2b32PtrSlice data_shards,
                                                               size_t data_base_off,
                                                               uint8_t* const* parity_shards,
                                                               const uint8_t* write_parity_mask,
                                                               size_t shard_bytes,
                                                               const WsLayout& ws,
                                                               PinnedThreadPool* pool,
                                                               bool allow_nt = true,
                                                               bool from_decode = false) const noexcept {
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, ws, pool);

        // Pre-check C-3b eligibility so small-S and odd-64B MT stripes on large-K (e.g. 16.7M+64
        // @ S=64..2048) saturate all pool workers instead of starving on 1..8 NW-7a packet slices.
        size_t c3b_dirty_bytes = 0u;
        size_t c3b_pair_bytes = 0u;
        const size_t full_128 = shard_bytes & ~size_t{127u};
        const size_t total_128_pkts = full_128 >> 7u;
        const bool has_data_ptrs =
            !data_shards.allow_null && (data_shards.u8 != nullptr || data_shards.vp != nullptr);
        const bool c3b_s64_native =
            (shard_bytes == size_t{64u} && M == T && t_dim >= 2u && t_dim <= 6u &&
             pure_gf8_st0_lo256 && pure_gf16_st0_lo65536 && kt->encode_s64_range != nullptr);
        const size_t c3b_row_factor = c3b_s64_native ? size_t{192u} : size_t{256u};
        size_t c3b_dirty_words = static_cast<size_t>(num_blocks);
        if (!has_spillover && max_threads > 1u && T <= 64u &&
            bulk_k >= 2u * T && (bulk_k % T) == 0u) {
            const size_t c3b_need_words =
                size_t{4096u} +
                static_cast<size_t>(max_threads - 1u) * static_cast<size_t>(T) * size_t{64u};
            c3b_dirty_words = std::max<size_t>(c3b_dirty_words, c3b_need_words);
        }
        const bool c3b_base_ok =
            profile == PhiLCH32Profile::HighRate && !from_decode &&
            has_data_ptrs && !has_spillover &&
            (bulk_k % T) == 0u && bulk_k >= 2u * T &&
            write_parity_mask == nullptr &&
            pool != nullptr && pool->num_threads() > 1u &&
            ws.slabs_base != nullptr && ws.dirty_blk_list != nullptr &&
            ws.slab_bytes >= static_cast<size_t>(T) * size_t{128u} &&
            checked_mul_sz(static_cast<size_t>(T), c3b_row_factor, c3b_pair_bytes) &&
            checked_mul_sz(c3b_dirty_words, sizeof(uint32_t), c3b_dirty_bytes) &&
            c3b_dirty_bytes > size_t{16384u} &&
            (c3b_dirty_bytes - size_t{16384u}) >= c3b_pair_bytes;
        const size_t c3b_extra_workers =
            c3b_base_ok ? ((c3b_dirty_bytes - size_t{16384u}) / c3b_pair_bytes) : size_t{0u};
        const size_t c3b_W =
            c3b_base_ok
                ? std::min<size_t>({static_cast<size_t>(pool->num_threads()),
                                    size_t{1u} + c3b_extra_workers,
                                    static_cast<size_t>(bulk_k / T)})
                : size_t{0u};
        const bool c3b_eligible =
            c3b_base_ok && c3b_W >= size_t{2u} && ((shard_bytes & size_t{63u}) == 0u) &&
            (shard_bytes == size_t{64u} ||
             total_128_pkts <= size_t{1u} ||
             (bulk_k >= 4096u && total_128_pkts <= size_t{8u} &&
              c3b_W >= total_128_pkts * size_t{2u}));

        if (!c3b_eligible && !from_decode && write_parity_mask == nullptr && has_data_ptrs &&
            full_128 >= size_t{128u}) {
            bool nw7a_aborted = false;
            if (try_encode_nw7a_fastpath(data_shards, data_base_off, parity_shards, shard_bytes,
                                         ws, pool, c3b_base_ok, c3b_dirty_bytes, allow_nt, eff_nt,
                                         nw7a_aborted)) {
                return CodecStatus::Ok;
            }
            if (nw7a_aborted) return CodecStatus::InternalError;
        }

        // C-3b: Private transform-buffer HighRate reductions strictly after NW-7a (mutually exclusive).
        if (c3b_eligible) {
            bool c3b_aborted = false;
            if (encode_high_private_reduce(data_shards, data_base_off, parity_shards, shard_bytes,
                                           ws, reinterpret_cast<uint8_t*>(ws.dirty_blk_list),
                                           c3b_dirty_bytes, pool, allow_nt, eff_nt, c3b_aborted)) {
                return CodecStatus::Ok;
            }
            if (c3b_aborted) return CodecStatus::InternalError;
        }

        if (profile == PhiLCH32Profile::HighRate && !from_decode && !has_spillover &&
            M == T && write_parity_mask == nullptr && has_data_ptrs &&
            shard_bytes == size_t{64u} && t_dim >= 2u && t_dim <= 7u && pure_gf8_st0_lo256 &&
            ws.num_chunks == 1u && ws.slabs_base != nullptr &&
            ws.slab_bytes >= static_cast<size_t>(T) * size_t{128u}) {
            if (pool != nullptr && !pool->init_valid()) return CodecStatus::InternalError;
            encode_s64_1t_fastpath(data_shards, data_base_off, parity_shards, ws, eff_nt);
            return CodecStatus::Ok;
        }

        return dispatch_encode_chunks_r2b32(data_shards, data_base_off, parity_shards, write_parity_mask,
                                            shard_bytes, ws, pool, allow_nt, eff_nt)
                   ? CodecStatus::Ok
                   : CodecStatus::InternalError;
    }

    [[nodiscard]] CHEETAH_NOINLINE bool dispatch_encode_chunks_r2b32(R2b32PtrSlice data_shards,
                                                                     size_t data_base_off,
                                                                     uint8_t* const* parity_shards,
                                                                     const uint8_t* write_parity_mask,
                                                                     size_t shard_bytes,
                                                                     const WsLayout& ws,
                                                                     PinnedThreadPool* pool,
                                                                     bool allow_nt,
                                                                     bool eff_nt) const noexcept {
        struct EncChunkArgs {
            const Impl* self;
            R2b32PtrSlice data_shards;
            size_t data_base_off;
            uint8_t* const* parity_shards;
            const uint8_t* write_parity_mask;
            size_t shard_bytes;
            size_t tile_bytes;
            bool allow_nt;
            bool eff_nt;
        };
        const EncChunkArgs eargs_v{
            this, data_shards, data_base_off, parity_shards, write_parity_mask,
            shard_bytes, ws.tile_bytes, allow_nt, eff_nt
        };
        const EncChunkArgs* eargs = &eargs_v;
        return dispatch_chunks(ws, pool, [eargs](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                                 uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                                 StageCtx stg) noexcept {
            const ChunkDesc cd = eargs->self->chunk_desc(eargs->shard_bytes, eargs->tile_bytes, c_idx);
            return eargs->self->encode_chunk(eargs->data_shards, eargs->data_base_off, eargs->parity_shards,
                                             eargs->write_parity_mask, cd.off, cd.len, slab_a, slab_b,
                                             eargs->allow_nt, eargs->eff_nt, lt, ts, bar, stg);
        }, eff_nt);
    }

    CHEETAH_NOINLINE void encode_s64_1t_fastpath(R2b32PtrSlice data_shards,
                                                 size_t data_base_off,
                                                 uint8_t* const* parity_shards,
                                                 const WsLayout& ws,
                                                 bool eff_nt) const noexcept {
        const size_t total_data_blks = ceil_div_sz(static_cast<size_t>(bulk_k), static_cast<size_t>(T));
        if (pure_gf16_st0_lo65536 && t_dim <= 6u && kt->encode_s64_range != nullptr) {
            const uint8_t* const* u8_base =
                (data_shards.u8 != nullptr) ? (data_shards.u8 + data_shards.offset) : nullptr;
            const void* const* vp_base =
                (data_shards.vp != nullptr) ? (data_shards.vp + data_shards.offset) : nullptr;
            uint8_t* tmp128 = ws.slabs_base + ws.slab_bytes;
            kt->encode_s64_range(u8_base, vp_base, data_base_off, bulk_k, 0u, total_data_blks,
                                 ws.slabs_base, tmp128, &s64_tbl, /*pf_dist=*/16u);
            for (uint32_t r = 0u; r < T; ++r) {
                pad_64_to_128(tmp128 + static_cast<size_t>(r) * size_t{128u},
                              ws.slabs_base + static_cast<size_t>(r) * size_t{64u});
            }
            (void)fft_slab(tmp128, T, 0u, size_t{128u}, M, 0u, 1u, nullptr, StageCtx{});
            for (uint32_t i = 0u; i < M; ++i) {
                store_row_slice(parity_shards[i],
                                tmp128 + static_cast<size_t>(i) * size_t{128u},
                                0u, size_t{64u}, eff_nt);
            }
        } else {
            encode_s64_defer256_range(data_shards, data_base_off, 0u, total_data_blks,
                                      ws.slabs_base, ws.slabs_base + ws.slab_bytes);
            (void)fft_slab(ws.slabs_base, T, 0u, size_t{128u}, M, 0u, 1u, nullptr, StageCtx{});
            for (uint32_t i = 0u; i < M; ++i) {
                store_row_slice(parity_shards[i],
                                ws.slabs_base + static_cast<size_t>(i) * size_t{128u},
                                0u, size_t{64u}, eff_nt);
            }
        }
        if (eff_nt && kt->sfence != nullptr) kt->sfence();
    }

    [[nodiscard]] inline CodecStatus encode_dispatch(const uint8_t* const* data_shards,
                                                     uint8_t* const* parity_shards,
                                                     const uint8_t* write_parity_mask,
                                                     size_t shard_bytes,
                                                     const WsLayout& ws,
                                                     PinnedThreadPool* pool,
                                                     bool allow_nt = true,
                                                     bool from_decode = false) const noexcept {
        return encode_dispatch(R2b32PtrSlice{data_shards, nullptr, 0u}, 0u, parity_shards,
                               write_parity_mask, shard_bytes, ws, pool, allow_nt, from_decode);
    }
    size_t verify_workspace_bytes_impl(size_t shard_bytes, bool include_staging) const noexcept {
        if (M == 0u || shard_bytes == 0u) return 0u;
        if ((shard_bytes & size_t(3u)) != 0u) return kWorkspaceOverflow;
        if (profile == PhiLCH32Profile::HighRate && M == 1u) return 0u;
        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M), size_t{128u}, static_cast<size_t>(T));
        const size_t v_tile = std::min(shard_bytes, v_tile_cap);
        const size_t enc_ws = required_workspace_bytes_monotone(v_tile, include_staging);
        if (enc_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
        size_t aligned = 0u;
        if (!checked_align64_sz(enc_ws, aligned)) return kWorkspaceOverflow;
        return aligned;
    }

    // ========================================================================
    // ALGO-01: Prepared GF(2^32) Repair Plans (Track 0 RepairPlanVtable + 7.5a SharedDecodePlan)
    // ========================================================================

    static constexpr size_t kMaxPreparedCoeffBytes = size_t{32u} * 1024u * 1024u;

    struct PreparedPayload final : public IPreparedRepairPayload {
        enum class Mode : uint8_t {
            ZeroLoss = 0,
            SingleXor = 1,
            SubfieldBarycentric = 2,
            DualVandermonde = 3,
            DenseLinear = 4,
            FallbackDecode = 5,
            StackLchDeferred = 6
        };

        Mode mode = Mode::FallbackDecode;
        uint32_t e = 0u;        // Syndrome / unknown dimension (1..16, or up to T for single_blk)
        uint32_t out_cnt = 0u;  // Targets written (1..e)
        uint32_t out_slots[32]{};

        std::vector<uint32_t> xor_slots;

        std::vector<uint32_t> sub16_slots;
        std::vector<TowerTwiddle> sub16_tw;     // row-major [e][sub16_slots.size()] (when sub16_packed empty)
        std::vector<uint8_t> sub16_packed;      // [num_rblk16][3][n16][8] (C-3d W2 hoisted 3-plane GF16)
        std::vector<uint32_t> hi32_slots;
        std::vector<r2b32::LinTw32> hi32_ltw;   // row-major [hi32_rows][hi32_slots.size()] when loc_ops != nullptr
        std::vector<Tower32Twiddle> hi32_tw;    // row-major [hi32_rows][hi32_slots.size()] when loc_ops == nullptr
        std::vector<uint8_t> hi32_toom7_packed; // [num_rblk32][7][n32][8] (C-3d W2 hoisted 7-pt Toom-2.5)

        uint32_t q_slots[16]{};
        uint32_t c_t = 1u;
        uint32_t inv_mat[16][16]{};

        // M-CH-1 StackLchDeferred compact descriptor (< 6 KiB total, 0 B caller workspace).
        bool stack_lch_single_blk = false;
        uint32_t stack_lch_erased_blk = 0u;
        uint32_t stack_lch_out_lim = 0u;
        uint32_t stack_lch_ed = 0u;
        uint32_t stack_lch_ep = 0u;
        uint32_t stack_lch_erased_data[32]{};
        uint32_t stack_lch_erased_par[16]{};
        uint32_t stack_lch_surv_par[16]{};
        uint32_t stack_lch_g_ep_u[16][16]{};
        std::vector<uint8_t> stack_lch_blk_dirty;
    };

    // NW-5 Toom-2.5 multi-output prepared GF(2^32) accumulator (nr <= 16, 0 stack twiddle copies!):
    // routes AVX512_GFNI (nr >= 5, len >= 16384) -> loc_ops->bary32_accum_many_lin
    // and portable AVX512/AVX2 (nr >= 5) -> kt->bary32_accum_many; keeps nr <= 4 untouched (0% regression!).
    // For nr >= 9 && len > 16384, tiles sub_off in 16 KiB strips so cnt <= 48/64 sources stay 100% L2-resident
    // across both r0=0..7 and r0=8..nr-1 passes!
    static CHEETAH_NOINLINE void accum_many_lin_rows(const Impl* impl,
                                                     const PreparedPayload* p,
                                                     uint32_t nr,
                                                     uint32_t row_base,
                                                     size_t n32,
                                                     size_t b0,
                                                     uint32_t cnt,
                                                     uint8_t* const* dsts,
                                                     const uint8_t* const* srcs,
                                                     size_t len,
                                                     bool first_batch) noexcept {
        if (nr > 8u && len > size_t{16384u} && cnt <= 64u) {
            constexpr size_t kSubStrip = 16384u;
            const uint8_t* sub_srcs[16]{};
            uint8_t* sub_dsts[16]{};
            const r2b32::LinTw32* sub_ptrs[16]{};
            for (size_t so = 0u; so < len; so += kSubStrip) {
                const size_t sl = std::min<size_t>(kSubStrip, len - so);
                for (uint32_t r = 0u; r < nr; ++r) sub_dsts[r] = dsts[r] + so;
                for (uint32_t j0 = 0u; j0 < cnt; j0 += 16u) {
                    const uint32_t jc = std::min<uint32_t>(16u, cnt - j0);
                    for (uint32_t i = 0u; i < jc; ++i) sub_srcs[i] = srcs[j0 + i] + so;
                    for (uint32_t r = 0u; r < nr; ++r) {
                        sub_ptrs[r] = p->hi32_ltw.data() + static_cast<size_t>(row_base + r) * n32 + b0 + j0;
                    }
                    impl->kt->loc_ops->bary32_accum_many_lin(
                        nr, sub_dsts, sub_srcs, sub_ptrs, jc, sl, first_batch && (j0 == 0u), false);
                }
            }
        } else {
            const r2b32::LinTw32* ptrs[16]{};
            for (uint32_t r = 0u; r < nr; ++r) {
                ptrs[r] = p->hi32_ltw.data() + static_cast<size_t>(row_base + r) * n32 + b0;
            }
            impl->kt->loc_ops->bary32_accum_many_lin(
                nr, dsts, srcs, ptrs, cnt, len, first_batch, false);
        }
    }

    static inline void accum_prepared_gf32_rows(const Impl* impl,
                                                const PreparedPayload* p,
                                                uint32_t nr,
                                                uint32_t row_base,
                                                size_t n32,
                                                size_t b0,
                                                uint32_t cnt,
                                                uint8_t* const* dsts,
                                                const uint8_t* const* srcs,
                                                size_t len,
                                                bool first_batch) noexcept {
        if (cnt == 0u) {
            if (first_batch && len > 0u) {
                for (uint32_t r = 0u; r < nr; ++r) std::memset(dsts[r], 0, len);
            }
            return;
        }
        if (!p->hi32_toom7_packed.empty() && row_base == 0u &&
            impl->kt->bary32_accum_toom7_precomp != nullptr) {
            const size_t sub_strip = (nr > 8u && len > size_t{8192u}) ? size_t{8192u} : len;
            for (size_t so = 0u; so < len; so += sub_strip) {
                const size_t sl = std::min<size_t>(sub_strip, len - so);
                for (uint32_t r0 = 0u, rb = 0u; r0 < nr; r0 += 8u, ++rb) {
                    const uint32_t sub_nr = std::min<uint32_t>(8u, nr - r0);
                    const uint8_t* w7[7]{};
                    for (uint32_t pl = 0u; pl < 7u; ++pl) {
                        w7[pl] = p->hi32_toom7_packed.data() +
                                 ((static_cast<size_t>(rb) * 7u + pl) * n32 + b0) * size_t{8u};
                    }
                    impl->kt->bary32_accum_toom7_precomp(
                        sub_nr, dsts + r0, srcs, w7, cnt, so, sl, first_batch, false);
                }
            }
            return;
        }
        const bool default_tower =
            (impl->alpha == kDefaultTowerAlpha && impl->beta == kDefaultTower32Beta);
        if (impl->kt->loc_ops != nullptr) {
            if (default_tower && impl->kt->loc_ops->bary32_accum_many_lin != nullptr &&
                nr >= 5u && nr <= 16u && len >= size_t{16384u}) {
                accum_many_lin_rows(impl, p, nr, row_base, n32, b0, cnt, dsts, srcs, len, first_batch);
                return;
            }
            for (uint32_t r0 = 0u; r0 < nr; r0 += 4u) {
                const uint32_t sub_nr = std::min<uint32_t>(4u, nr - r0);
                const r2b32::LinTw32* ptrs[4]{};
                for (uint32_t r = 0u; r < sub_nr; ++r) {
                    ptrs[r] = p->hi32_ltw.data() + static_cast<size_t>(row_base + r0 + r) * n32 + b0;
                }
                impl->accum_fewloss_lin_precomp(sub_nr, dsts + r0, srcs, ptrs, cnt, len, first_batch, false);
            }
            return;
        }
        if (default_tower && impl->kt->bary32_accum_many != nullptr && nr >= 5u && nr <= 16u) {
            const Tower32Twiddle* ptrs[16]{};
            for (uint32_t r = 0u; r < nr; ++r) {
                ptrs[r] = p->hi32_tw.data() + static_cast<size_t>(row_base + r) * n32 + b0;
            }
            if (nr > 8u && len > size_t{16384u}) {
                constexpr size_t kSubStrip = 16384u;
                for (size_t so = 0u; so < len; so += kSubStrip) {
                    const size_t sl = std::min<size_t>(kSubStrip, len - so);
                    impl->kt->bary32_accum_many(nr, dsts, srcs, ptrs, cnt, so, sl, first_batch, false);
                }
            } else {
                impl->kt->bary32_accum_many(nr, dsts, srcs, ptrs, cnt, 0u, len, first_batch, false);
            }
            return;
        }
        for (uint32_t r0 = 0u; r0 < nr; r0 += 4u) {
            const uint32_t sub_nr = std::min<uint32_t>(4u, nr - r0);
            const Tower32Twiddle* tw0 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0) * n32 + b0;
            if (sub_nr == 1u) {
                impl->kt->bary32_accum_1(dsts[r0], srcs, tw0, cnt, 0u, len, first_batch, false);
            } else if (sub_nr == 2u) {
                const Tower32Twiddle* tw1 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0 + 1u) * n32 + b0;
                impl->kt->bary32_accum_2(dsts[r0], dsts[r0 + 1u], srcs, tw0, tw1, cnt, 0u, len, first_batch, false);
            } else if (sub_nr == 3u) {
                const Tower32Twiddle* tw1 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0 + 1u) * n32 + b0;
                const Tower32Twiddle* tw2 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0 + 2u) * n32 + b0;
                impl->kt->bary32_accum_3(dsts + r0, srcs, tw0, tw1, tw2, cnt, 0u, len, first_batch, false);
            } else {
                const Tower32Twiddle* tw1 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0 + 1u) * n32 + b0;
                const Tower32Twiddle* tw2 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0 + 2u) * n32 + b0;
                const Tower32Twiddle* tw3 = p->hi32_tw.data() + static_cast<size_t>(row_base + r0 + 3u) * n32 + b0;
                impl->kt->bary32_accum_4(dsts + r0, srcs, tw0, tw1, tw2, tw3, cnt, 0u, len, first_batch, false);
            }
        }
    }

    // C-3d W2: Hoisted 3-plane GF(2^16)-subfield multi-output prepared accumulator (ALL valid alpha,
    // ZERO stack twiddle lift, ZERO per-call decode, up to 8 outputs/pass!).
    static inline void accum_prepared_sub16_precomp(const Impl* impl,
                                                    const PreparedPayload* p,
                                                    uint32_t e,
                                                    size_t n16,
                                                    size_t pos,
                                                    uint32_t cnt,
                                                    uint8_t* const* dsts,
                                                    const uint8_t* const* srcs,
                                                    size_t len,
                                                    bool first_batch) noexcept {
        const bool is_vander = (p->mode == PreparedPayload::Mode::DualVandermonde);
        uint32_t e_sub = e;
        uint8_t* const* sub_dsts = dsts;
        if (is_vander) {
            // DualVandermonde row 0 is identically w == 1 (pure XOR, 0 GF16 muls!); running it
            // first warms all `cnt <= 48` sources sequentially into L2 for the remaining e-1 rows!
            impl->accum_xor_batch(dsts[0], srcs, cnt, len, first_batch);
            if (e <= 1u) return;
            e_sub = e - 1u;
            sub_dsts = dsts + 1;
        } else if (len >= size_t{512u} && cnt >= 4u) {
            // Non-blocking software L2 prefetches on the initial 512 B window of each source
            // shard (bounded rolling lookahead continues inside sub16_eval_strip256 when >= 768 B remain).
#if defined(__GNUC__) || defined(__clang__)
            const size_t pf_init = std::min<size_t>(len, size_t{512u});
            for (uint32_t j = 0u; j < cnt; ++j) {
                const uint8_t* pj = srcs[j];
                for (size_t po = 0u; po < pf_init; po += size_t{128u}) {
                    __builtin_prefetch(pj + po, 0, 2);
                }
            }
#endif
        }
        const size_t sub_strip = (e_sub > 8u && len > size_t{8192u}) ? size_t{8192u} : len;
        for (size_t so = 0u; so < len; so += sub_strip) {
            const size_t sl = std::min<size_t>(sub_strip, len - so);
            if (e_sub > 8u && e_sub <= 16u &&
                impl->kt->bary32_accum_sub16_precomp_dual != nullptr) {
                const uint8_t* w3_0[3] = {
                    p->sub16_packed.data() + ((size_t{0u} * 3u + 0u) * n16 + pos) * size_t{8u},
                    p->sub16_packed.data() + ((size_t{0u} * 3u + 1u) * n16 + pos) * size_t{8u},
                    p->sub16_packed.data() + ((size_t{0u} * 3u + 2u) * n16 + pos) * size_t{8u},
                };
                const uint8_t* w3_1[3] = {
                    p->sub16_packed.data() + ((size_t{1u} * 3u + 0u) * n16 + pos) * size_t{8u},
                    p->sub16_packed.data() + ((size_t{1u} * 3u + 1u) * n16 + pos) * size_t{8u},
                    p->sub16_packed.data() + ((size_t{1u} * 3u + 2u) * n16 + pos) * size_t{8u},
                };
                impl->kt->bary32_accum_sub16_precomp_dual(
                    e_sub - 8u, sub_dsts, srcs, w3_0, w3_1, cnt, so, sl, first_batch, false);
                continue;
            }
            for (uint32_t r0 = 0u, rb = 0u; r0 < e_sub; r0 += 8u, ++rb) {
                const uint32_t nr = std::min<uint32_t>(8u, e_sub - r0);
                const uint8_t* w3[3] = {
                    p->sub16_packed.data() +
                        ((static_cast<size_t>(rb) * 3u + 0u) * n16 + pos) * size_t{8u},
                    p->sub16_packed.data() +
                        ((static_cast<size_t>(rb) * 3u + 1u) * n16 + pos) * size_t{8u},
                    p->sub16_packed.data() +
                        ((static_cast<size_t>(rb) * 3u + 2u) * n16 + pos) * size_t{8u},
                };
                impl->kt->bary32_accum_sub16_precomp(
                    nr, sub_dsts + r0, srcs, w3, cnt, so, sl, first_batch, false);
            }
        }
    }

    // Out-of-line c_t != 1 parity-q helper (avoids 4 KiB w_ct stack on common c_t == 1 path).
    static CHEETAH_NOINLINE void accum_prepared_q_scaled(const Impl* impl,
                                                         const PreparedPayload* p,
                                                         uint32_t e,
                                                         uint8_t* const* shards,
                                                         uint8_t* const* s_dsts,
                                                         size_t off,
                                                         size_t len) noexcept {
        if (impl->kt->loc_ops != nullptr) {
            alignas(16) const r2b32::LinTw32 ltw = impl->make_lin_tw32_fast(p->c_t);
            const r2b32::LinTw32* ltw_ptr = &ltw;
            for (uint32_t r = 0u; r < e; ++r) {
                const uint8_t* p_ptr = shards[impl->K + p->q_slots[r]] + off;
                uint8_t* sr = s_dsts[r];
                impl->accum_fewloss_lin_precomp(1u, &sr, &p_ptr, &ltw_ptr, 1u, len, false, false);
            }
            return;
        }
        const Tower32Twiddle tw = make_tower32_twiddle(p->c_t, impl->alpha, impl->beta);
        for (uint32_t r = 0u; r < e; ++r) {
            const uint8_t* p_ptr = shards[impl->K + p->q_slots[r]] + off;
            impl->kt->bary32_accum_1(s_dsts[r], &p_ptr, &tw, 1u, 0u, len, false, false);
        }
    }

    // Core slice runner for PreparedRepairPlan (compact ~3 KiB stack; extra_buf only allocated by
    // run_prepared_slice_with_extra when out_cnt < e && stag_base == nullptr!).
    static CHEETAH_NOINLINE bool run_prepared_slice_core(const Impl* impl,
                                                         const PreparedPayload* p,
                                                         uint8_t* const* shards,
                                                         uint32_t n_threads,
                                                         size_t b16,
                                                         size_t e16,
                                                         size_t b32,
                                                         size_t e32,
                                                         bool include_q,
                                                         size_t off,
                                                         size_t len,
                                                         uint8_t* const* out_dsts,
                                                         uint8_t* stag_base,
                                                         uint8_t* extra_buf) noexcept {
        const uint32_t e = p->e;
        const uint32_t out_cnt = p->out_cnt;
        const bool is_sub = (p->mode == PreparedPayload::Mode::SubfieldBarycentric);
        const bool is_vander = (p->mode == PreparedPayload::Mode::DualVandermonde);
        const size_t n16 = p->sub16_slots.size();
        const size_t n32 = p->hi32_slots.size();

        const bool use_stag = (stag_base != nullptr);
        const bool tight_stag = (use_stag && stag_base == extra_buf);
        uint8_t* s_dsts[16]{};
        for (uint32_t r = 0u; r < e; ++r) {
            if (tight_stag) {
                s_dsts[r] = stag_base + static_cast<size_t>(r) * len;
            } else if (use_stag) {
                s_dsts[r] = stag_base + size_t{64u} + static_cast<size_t>(r) * (len + size_t{128u});
            } else if (r < out_cnt) {
                s_dsts[r] = out_dsts[r];
            } else {
                s_dsts[r] = extra_buf + static_cast<size_t>(r - out_cnt) * len;
            }
        }
        const uint8_t* const* s_ptrs = reinterpret_cast<const uint8_t* const*>(s_dsts);

        // Use Toom-2.5 multi-output (up to 8 outputs/pass!) on default tower:
        //   - sub16: AVX512_GFNI only (e >= 5); portable AVX512/AVX2 keep fast GF(2^16)-subfield kernels!
        //   - hi32:  AVX512_GFNI (e_hi >= 5, len >= 16384) & portable AVX512/AVX2 (e_hi >= 5).
        // TLB-friendly batches (48 = 2*kToom7GfniJB on GFNI; 64 on 1T / 32 on MT portable) fit inside
        // the 64-entry L1 DTLB and pair with 16 KiB inner sub-striping for e >= 9 (100% L2-resident!).
        const bool default_tower =
            (impl->alpha == kDefaultTowerAlpha && impl->beta == kDefaultTower32Beta);
        const uint32_t e_hi = is_vander ? (e - 1u) : e;
        const bool use_sub16_precomp =
            !p->sub16_packed.empty() && (impl->kt->bary32_accum_sub16_precomp != nullptr);
        const bool use_hi32_precomp =
            !p->hi32_toom7_packed.empty() && (impl->kt->bary32_accum_toom7_precomp != nullptr);
        const bool toom_hi32 =
            use_hi32_precomp ||
            (default_tower && (e_hi >= 5u) &&
             ((impl->kt->loc_ops != nullptr && impl->kt->loc_ops->bary32_accum_many_lin != nullptr &&
               len >= size_t{16384u}) ||
              (impl->kt->loc_ops == nullptr && impl->kt->bary32_accum_many != nullptr)));
        const size_t fallback_batch_cap =
            (e <= 4u)
                ? size_t{64u}
                : ((len > size_t{8192u})
                       ? size_t{4u}
                       : std::max<size_t>(size_t{4u},
                             std::min<size_t>(size_t{32u},
                                 size_t{65536u} / std::max<size_t>(len, size_t{1024u}))));
        const bool split_vander_fallback =
            !use_sub16_precomp && is_vander && (e == 2u || impl->kt->loc_ops != nullptr);
        const size_t batch_cap_16 =
            use_sub16_precomp
                ? ((impl->kt->loc_ops == nullptr && e_hi > 8u) ? size_t{32u} : size_t{48u})
                : (split_vander_fallback ? std::min<size_t>(fallback_batch_cap, size_t{64u})
                                         : fallback_batch_cap);
        const size_t batch_cap_32 =
            use_hi32_precomp
                ? size_t{48u}
                : (toom_hi32 ? ((impl->kt->loc_ops != nullptr)
                                    ? size_t{48u}
                                    : ((n_threads > 1u) ? size_t{32u} : size_t{64u}))
                             : fallback_batch_cap);
        const uint8_t* srcs[64]{};
        const uint32_t active_phases =
            (b16 < e16 ? 1u : 0u) + (b32 < e32 ? 1u : 0u) + ((is_sub && include_q) ? 1u : 0u);
        // C-19 coupled main (sub16) + side (hi32 / q_slots) projection in 16 KiB L2-resident strips
        // so destination syndrome lines stay hot in L2 across main+side accumulation!
        const size_t coupled_strip = (active_phases >= 2u && len > size_t{16384u})
                                         ? size_t{16384u}
                                         : len;
        bool have_data = false;
        uint8_t* c_dsts[16]{};

        for (size_t c_off = 0u; c_off < len; c_off += coupled_strip) {
            const size_t c_len = std::min<size_t>(coupled_strip, len - c_off);
            const size_t abs_off = off + c_off;
            for (uint32_t r = 0u; r < e; ++r) c_dsts[r] = s_dsts[r] + c_off;
            bool strip_have_data = false;

            if (b16 < e16) {
                for (size_t pos = b16; pos < e16; ) {
                    const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(batch_cap_16, e16 - pos));
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        srcs[i] = shards[p->sub16_slots[pos + i]] + abs_off;
                    }
                    const bool fb = !strip_have_data;
                    if (use_sub16_precomp) {
                        accum_prepared_sub16_precomp(impl, p, e, n16, pos, cnt, c_dsts, srcs, c_len, fb);
                    } else if (split_vander_fallback) {
                        impl->accum_xor_batch(c_dsts[0], srcs, cnt, c_len, fb);
                        for (uint32_t r0 = 1u; r0 < e; r0 += 4u) {
                            const uint32_t nr = std::min<uint32_t>(4u, e - r0);
                            const TowerTwiddle* tw_ptrs[4]{};
                            for (uint32_t d = 0u; d < nr; ++d) {
                                tw_ptrs[d] = p->sub16_tw.data() + static_cast<size_t>(r0 + d) * n16 + pos;
                            }
                            impl->accum_fewloss_gf16sub(nr, c_dsts + r0, srcs, tw_ptrs, cnt, c_len, fb, false);
                        }
                    } else {
                        for (uint32_t r0 = 0u; r0 < e; r0 += 4u) {
                            const uint32_t nr = std::min<uint32_t>(4u, e - r0);
                            const TowerTwiddle* tw_ptrs[4]{};
                            for (uint32_t d = 0u; d < nr; ++d) {
                                tw_ptrs[d] = p->sub16_tw.data() + static_cast<size_t>(r0 + d) * n16 + pos;
                            }
                            impl->accum_fewloss_gf16sub(nr, c_dsts + r0, srcs, tw_ptrs, cnt, c_len, fb, false);
                        }
                    }
                    strip_have_data = true;
                    pos += cnt;
                }
            }

            if (b32 < e32) {
                for (size_t pos = b32; pos < e32; ) {
                    const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(batch_cap_32, e32 - pos));
                    for (uint32_t i = 0u; i < cnt; ++i) {
                        srcs[i] = shards[p->hi32_slots[pos + i]] + abs_off;
                    }
                    const bool fb = !strip_have_data;
                    if (is_vander) {
                        impl->accum_xor_batch(c_dsts[0], srcs, cnt, c_len, fb);
                        if (e > 1u) {
                            accum_prepared_gf32_rows(
                                impl, p, e - 1u, 0u, n32, pos, cnt, c_dsts + 1u, srcs, c_len, fb);
                        }
                    } else {
                        accum_prepared_gf32_rows(impl, p, e, 0u, n32, pos, cnt, c_dsts, srcs, c_len, fb);
                    }
                    strip_have_data = true;
                    pos += cnt;
                }
            }

            if (is_sub && include_q) {
                if (p->c_t == 1u) {
                    if (!strip_have_data) {
                        for (uint32_t r = 0u; r < e; ++r) {
                            const uint8_t* p_ptr = shards[impl->K + p->q_slots[r]] + abs_off;
                            impl->kt->copy_mem(c_dsts[r], p_ptr, c_len);
                        }
                        strip_have_data = true;
                    } else {
                        for (uint32_t r = 0u; r < e; ++r) {
                            const uint8_t* p_ptr = shards[impl->K + p->q_slots[r]] + abs_off;
                            impl->kt->xor_mem(c_dsts[r], p_ptr, c_len);
                        }
                    }
                } else {
                    if (!strip_have_data) {
                        for (uint32_t r = 0u; r < e; ++r) std::memset(c_dsts[r], 0, c_len);
                        strip_have_data = true;
                    }
                    accum_prepared_q_scaled(impl, p, e, shards, c_dsts, abs_off, c_len);
                }
            }

            have_data |= strip_have_data;
        }

        if (!have_data) {
            for (uint32_t d = 0u; d < out_cnt; ++d) std::memset(out_dsts[d], 0, len);
            return false;
        }
        (void)s_ptrs;
        if (is_sub || is_vander) {
            return true;
        }
        if (use_stag) {
            for (uint32_t d = 0u; d < out_cnt; ++d) impl->kt->copy_mem(out_dsts[d], s_dsts[d], len);
        }
        return false;
    }

    // Out-of-line trampoline for rare out_cnt < e unstaged path (len <= 1024!).
    static CHEETAH_NOINLINE void run_prepared_slice_with_extra(const Impl* impl,
                                                               const PreparedPayload* p,
                                                               uint8_t* const* shards,
                                                               uint32_t n_threads,
                                                               size_t b16,
                                                               size_t e16,
                                                               size_t b32,
                                                               size_t e32,
                                                               bool include_q,
                                                               size_t off,
                                                               size_t len,
                                                               uint8_t* priv_base,
                                                               size_t slot_stride) noexcept {
        alignas(64) uint8_t tight_stag[size_t{16u} * size_t{128u}];
        for (size_t s = 0u; s < len; s += 128u) {
            const size_t sl = std::min<size_t>(128u, len - s);
            uint8_t* sub_dsts[16]{};
            if (priv_base != nullptr) {
                for (uint32_t d = 0u; d < p->out_cnt; ++d) {
                    sub_dsts[d] = priv_base + d * slot_stride + s;
                }
            } else {
                for (uint32_t d = 0u; d < p->out_cnt; ++d) {
                    sub_dsts[d] = shards[p->out_slots[d]] + off + s;
                }
            }
            if (run_prepared_slice_core(impl, p, shards, n_threads, b16, e16, b32, e32, include_q,
                                        off + s, sl, sub_dsts, tight_stag, tight_stag)) {
                const uint8_t* stag_ptrs[16]{};
                for (uint32_t r = 0u; r < p->e; ++r) {
                    stag_ptrs[r] = tight_stag + static_cast<size_t>(r) * sl;
                }
                impl->apply_gf32_matrix_tile(p->out_cnt, p->e, sub_dsts, stag_ptrs, p->inv_mat, sl);
            }
        }
    }

    static CHEETAH_NOINLINE void run_prepared_tail_gen(const Impl* impl,
                                                       const PreparedPayload* p,
                                                       uint8_t* const* shards,
                                                       size_t n16,
                                                       size_t n32,
                                                       size_t tail_off,
                                                       size_t wire_tail) noexcept {
        const uint32_t e = p->e;
        const uint32_t out_cnt = p->out_cnt;
        const bool is_sub = (p->mode == PreparedPayload::Mode::SubfieldBarycentric);
        const bool is_vander = (p->mode == PreparedPayload::Mode::DualVandermonde);
        const bool use_sub16_precomp =
            !p->sub16_packed.empty() && (impl->kt->bary32_accum_sub16_precomp != nullptr);
        const bool split_vander_fallback =
            !use_sub16_precomp && is_vander && (e == 2u || impl->kt->loc_ops != nullptr);

        alignas(64) uint8_t s_pkts[16][128]{};
        alignas(64) uint8_t in_pkts[4][128];
        uint8_t* s_dsts[16]{};
        const uint8_t* s_ptrs[16]{};
        for (uint32_t r = 0u; r < e; ++r) {
            s_dsts[r] = s_pkts[r];
            s_ptrs[r] = s_pkts[r];
        }

        const uint8_t* srcs[16]{};
        bool have_data = false;

        for (size_t pos = 0u; pos < n16; ) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(size_t{4u}, n16 - pos));
            for (uint32_t i = 0u; i < cnt; ++i) {
                pad_tail_to_128(in_pkts[i], shards[p->sub16_slots[pos + i]] + tail_off, wire_tail);
                srcs[i] = in_pkts[i];
            }
            const bool fb = !have_data;
            if (use_sub16_precomp) {
                accum_prepared_sub16_precomp(impl, p, e, n16, pos, cnt, s_dsts, srcs, size_t{128u}, fb);
            } else if (split_vander_fallback) {
                impl->accum_xor_batch(s_dsts[0], srcs, cnt, size_t{128u}, fb);
                for (uint32_t r0 = 1u; r0 < e; r0 += 4u) {
                    const uint32_t nr = std::min<uint32_t>(4u, e - r0);
                    const TowerTwiddle* tw_ptrs[4]{};
                    for (uint32_t d = 0u; d < nr; ++d) {
                        tw_ptrs[d] = p->sub16_tw.data() + static_cast<size_t>(r0 + d) * n16 + pos;
                    }
                    impl->accum_fewloss_gf16sub(nr, s_dsts + r0, srcs, tw_ptrs, cnt, size_t{128u}, fb, false);
                }
            } else {
                for (uint32_t r0 = 0u; r0 < e; r0 += 4u) {
                    const uint32_t nr = std::min<uint32_t>(4u, e - r0);
                    const TowerTwiddle* tw_ptrs[4]{};
                    for (uint32_t d = 0u; d < nr; ++d) {
                        tw_ptrs[d] = p->sub16_tw.data() + static_cast<size_t>(r0 + d) * n16 + pos;
                    }
                    impl->accum_fewloss_gf16sub(nr, s_dsts + r0, srcs, tw_ptrs, cnt, size_t{128u}, fb, false);
                }
            }
            have_data = true;
            pos += cnt;
        }

        for (size_t pos = 0u; pos < n32; ) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(size_t{4u}, n32 - pos));
            for (uint32_t i = 0u; i < cnt; ++i) {
                pad_tail_to_128(in_pkts[i], shards[p->hi32_slots[pos + i]] + tail_off, wire_tail);
                srcs[i] = in_pkts[i];
            }
            const bool fb = !have_data;
            if (is_vander) {
                impl->accum_xor_batch(s_dsts[0], srcs, cnt, size_t{128u}, fb);
                if (e > 1u) {
                    accum_prepared_gf32_rows(impl, p, e - 1u, 0u, n32, pos, cnt, s_dsts + 1u, srcs, size_t{128u}, fb);
                }
            } else {
                accum_prepared_gf32_rows(impl, p, e, 0u, n32, pos, cnt, s_dsts, srcs, size_t{128u}, fb);
            }
            have_data = true;
            pos += cnt;
        }

        if (is_sub) {
            if (!have_data) {
                for (uint32_t r = 0u; r < e; ++r) std::memset(s_dsts[r], 0, size_t{128u});
                have_data = true;
            }
            const Tower32Twiddle tw_ct = make_tower32_twiddle(p->c_t, impl->alpha, impl->beta);
            for (uint32_t r = 0u; r < e; ++r) {
                pad_tail_to_128(in_pkts[0], shards[impl->K + p->q_slots[r]] + tail_off, wire_tail);
                const uint8_t* p_ptr = in_pkts[0];
                if (p->c_t == 1u) {
                    impl->kt->xor_mem(s_dsts[r], p_ptr, size_t{128u});
                } else {
                    impl->kt->tower32_r2_fwd_lo_only(s_dsts[r], p_ptr, tw_ct, size_t{128u});
                }
            }
        }

        if (!have_data) {
            for (uint32_t d = 0u; d < out_cnt; ++d) {
                std::memset(shards[p->out_slots[d]] + tail_off, 0, wire_tail);
            }
            return;
        }
        if (is_sub || is_vander) {
            uint8_t* one_dst[1] = {in_pkts[0]};
            for (uint32_t d = 0u; d < out_cnt; ++d) {
                impl->apply_gf32_matrix_tile(1u, e, one_dst, s_ptrs, p->inv_mat + d, size_t{128u});
                unpad_128_to_tail(shards[p->out_slots[d]] + tail_off, in_pkts[0], wire_tail);
            }
        } else {
            for (uint32_t d = 0u; d < out_cnt; ++d) {
                unpad_128_to_tail(shards[p->out_slots[d]] + tail_off, s_pkts[d], wire_tail);
            }
        }
    }

    static size_t prepared_workspace_bytes_hook(const IErasureCodec* codec,
                                                const void* ctx,
                                                const PreparedRepairPlan& plan,
                                                size_t shard_bytes) noexcept {
        if (!codec || !ctx) return kWorkspaceOverflow;
        if ((shard_bytes & size_t(3u)) != 0u) return kWorkspaceOverflow;
        if (shard_bytes == 0u) return 0u;
        const auto* p = plan.payload_as<PreparedPayload>();
        if (!p || p->mode == PreparedPayload::Mode::FallbackDecode) {
            return codec->workspace_bytes(shard_bytes);
        }
        if (p->mode == PreparedPayload::Mode::ZeroLoss ||
            p->mode == PreparedPayload::Mode::StackLchDeferred) {
            return 0u;
        }
        const auto* impl = static_cast<const Impl*>(ctx);
        if (impl->max_threads <= 1u) {
            return 0u;
        }
        const size_t tile = std::min<size_t>(shard_bytes, size_t{4096u});
        const size_t slot_stride = (tile + size_t{63u}) & ~size_t(63u);
        size_t per_w = 0u;
        size_t need = 0u;
        size_t aligned = 0u;
        if (!checked_mul_sz(static_cast<size_t>(p->out_cnt), slot_stride, per_w) ||
            !checked_mul_sz(static_cast<size_t>(impl->max_threads), per_w, need) ||
            !checked_align64_sz(need, aligned)) {
            return kWorkspaceOverflow;
        }
        const size_t full_ws = codec->workspace_bytes(shard_bytes);
        if (full_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
        return std::min<size_t>(aligned, full_ws);
    }

    static CodecStatus prepare_repair_plan_hook(const IErasureCodec* codec,
                                                const void* ctx,
                                                const uint8_t* erased_mask,
                                                DecodeMode mode,
                                                PreparedRepairPlan& out_plan) {
        if (!codec || !ctx) return CodecStatus::InvalidArguments;
        const auto* impl = static_cast<const Impl*>(ctx);
        const CodecStatus dst = build_repair_descriptor(
            impl->K, impl->M, 32u, 128u, true, erased_mask, mode, out_plan.desc);
        if (dst != CodecStatus::Ok) {
            out_plan = PreparedRepairPlan{};
            return dst;
        }
        out_plan.owner_codec = static_cast<const void*>(codec);
        out_plan.codec_tag = static_cast<uint64_t>(codec->family());
        out_plan.desc.immutable_shared_safe = true;

        auto payload = std::make_shared<PreparedPayload>();
        const uint32_t ed = out_plan.desc.erased_data_count;
        const uint32_t ep = out_plan.desc.erased_parity_count;
        const uint32_t te = out_plan.desc.total_erased_count;
        const uint8_t* em = out_plan.desc.erased_mask.data();
        const bool use_lin32 = (impl->kt->loc_ops != nullptr);
        const size_t hi32_item = use_lin32 ? sizeof(r2b32::LinTw32) : sizeof(Tower32Twiddle);
        const bool default_tower =
            (impl->alpha == kDefaultTowerAlpha && impl->beta == kDefaultTower32Beta);
        const bool can_sub16_pack = (impl->kt->bary32_accum_sub16_precomp != nullptr);
        const bool can_hi32_pack =
            default_tower && (impl->kt->bary32_accum_toom7_precomp != nullptr);
        auto pack_sub16_entry = [](uint8_t* base, size_t n16, uint32_t row, size_t col,
                                   const TowerTwiddle& tw) noexcept {
            const size_t rb = static_cast<size_t>(row >> 3);
            const size_t rl = static_cast<size_t>(row & 7u);
            base[((rb * 3u + 0u) * n16 + col) * size_t{8u} + rl] = tw.k0;
            base[((rb * 3u + 1u) * n16 + col) * size_t{8u} + rl] = tw.k1;
            base[((rb * 3u + 2u) * n16 + col) * size_t{8u} + rl] = tw.k2;
        };
        auto pack_toom7_entry = [](uint8_t* base, size_t n32, uint32_t row, size_t col,
                                   uint32_t w) noexcept {
            uint8_t e7[7];
            r2b32::toom7_eval_u32_bytes(
                static_cast<uint8_t>(w & 0xFFu),
                static_cast<uint8_t>((w >> 8) & 0xFFu),
                static_cast<uint8_t>((w >> 16) & 0xFFu),
                static_cast<uint8_t>((w >> 24) & 0xFFu), e7);
            const size_t rb = static_cast<size_t>(row >> 3);
            const size_t rl = static_cast<size_t>(row & 7u);
            for (size_t pl = 0u; pl < 7u; ++pl) {
                base[((rb * 7u + pl) * n32 + col) * size_t{8u} + rl] = e7[pl];
            }
        };

        if (te == 0u || (mode == DecodeMode::RecoverDataOnly && ed == 0u)) {
            payload->mode = PreparedPayload::Mode::ZeroLoss;
            out_plan.desc.strategy = RepairStrategy::ZeroLoss;
            out_plan.desc.selected_survivor_indices.clear();
            out_plan.desc.survivor_count = 0u;
            out_plan.desc.coeff_bytes = 0u;
            out_plan.payload = std::move(payload);
            return CodecStatus::Ok;
        }

        const bool dual_domain = (impl->profile == PhiLCH32Profile::HighRate) &&
                                 (impl->has_spillover || impl->M == impl->T);
        if (dual_domain && te == 1u &&
            static_cast<size_t>(impl->N - 1u) * sizeof(uint32_t) <= kMaxPreparedCoeffBytes) {
            payload->mode = PreparedPayload::Mode::SingleXor;
            payload->e = 1u;
            payload->out_cnt = 1u;
            payload->out_slots[0] = (ed == 1u) ? out_plan.desc.erased_data_indices[0]
                                               : (impl->K + out_plan.desc.erased_parity_indices[0]);
            payload->xor_slots.reserve(impl->N - 1u);
            for (uint32_t s = 0u; s < impl->N; ++s) {
                if (em[s] == 0u) payload->xor_slots.push_back(s);
            }
            out_plan.desc.selected_survivor_indices = payload->xor_slots;
            out_plan.desc.survivor_count = static_cast<uint32_t>(payload->xor_slots.size());
            out_plan.desc.coeff_bytes = payload->xor_slots.size() * sizeof(uint32_t);
            out_plan.desc.strategy = RepairStrategy::SingleXor;
            out_plan.payload = std::move(payload);
            return CodecStatus::Ok;
        }

        // M-CH-1: Zero-workspace strip-mined 256/512-shard deferred-shear LCH for R2B prepdec!
        // Replaces 3.15 MiB DualVandermonde (~45 GF8 muls/B) with ~2.7 GF8 muls/B and < 6 KiB plan RAM.
        if (impl->profile == PhiLCH32Profile::HighRate && !impl->has_spillover &&
            impl->M == impl->T && impl->t_dim >= 2u && impl->t_dim <= 5u &&
            impl->K >= 8u * impl->T && impl->pure_gf8_st0_lo256) {
            uint32_t sblk = 0u;
            uint32_t slim = 0u;
            const bool is_single_blk = impl->find_single_erased_data_block(em, sblk, slim);
            const bool is_512b_tier = (impl->kt->bary32_accum_sub16_precomp_dual != nullptr) ||
                                      (impl->kt->loc_ops != nullptr);
            const uint32_t min_stack_lch_e = is_512b_tier ? 5u : 4u;
            const bool can_dims = is_single_blk ? (te <= impl->T)
                                                : (te <= std::min<uint32_t>(16u, impl->M));
            if (te >= min_stack_lch_e && can_dims && impl->T <= 16u) {
                payload->mode = PreparedPayload::Mode::StackLchDeferred;
                payload->e = te;
                payload->out_cnt = (mode == DecodeMode::RecoverDataOnly) ? ed : te;
                payload->c_t = impl->c[impl->t_dim];
                payload->stack_lch_single_blk = is_single_blk;
                payload->stack_lch_erased_blk = sblk;
                payload->stack_lch_out_lim = slim;
                payload->stack_lch_ed = ed;
                payload->stack_lch_ep = ep;

                uint32_t oc = 0u;
                for (uint32_t di = 0u; di < ed; ++di) {
                    const uint32_t idx = out_plan.desc.erased_data_indices[di];
                    payload->stack_lch_erased_data[di] = idx;
                    payload->out_slots[oc++] = idx;
                }
                for (uint32_t pi = 0u; pi < ep; ++pi) {
                    const uint32_t pj = out_plan.desc.erased_parity_indices[pi];
                    payload->stack_lch_erased_par[pi] = pj;
                    if (mode == DecodeMode::RecoverAllErased) {
                        payload->out_slots[oc++] = impl->K + pj;
                    }
                }
                const size_t active_blks =
                    size_t{1u} + ceil_div_sz(static_cast<size_t>(impl->bulk_k),
                                             static_cast<size_t>(impl->T));
                payload->stack_lch_blk_dirty.assign(active_blks, 0u);
                for (uint32_t di = 0u; di < ed; ++di) {
                    const uint32_t idx = payload->stack_lch_erased_data[di];
                    payload->stack_lch_blk_dirty[1u + (idx >> impl->t_dim)] = 1u;
                }
                if ((impl->bulk_k & (impl->T - 1u)) != 0u && impl->bulk_k > 0u) {
                    payload->stack_lch_blk_dirty[1u + ((impl->bulk_k - 1u) >> impl->t_dim)] = 1u;
                }

                if (!is_single_blk && ed > 0u) {
                    uint32_t q_pts[16]{};
                    uint32_t qf = 0u;
                    for (uint32_t pj = 0u; pj < impl->M && qf < ed; ++pj) {
                        if (em[impl->K + pj] == 0u) {
                            payload->stack_lch_surv_par[qf] = pj;
                            q_pts[qf] = impl->point(impl->parity_parent_idx(pj));
                            ++qf;
                        }
                    }
                    uint32_t m_pts[16]{};
                    uint32_t st_m[16]{};
                    for (uint32_t mi = 0u; mi < ed; ++mi) {
                        const uint32_t pidx = impl->data_parent_idx(payload->stack_lch_erased_data[mi]);
                        m_pts[mi] = impl->point(pidx);
                        st_m[mi] = impl->eval_s_subspace(impl->t_dim, pidx);
                    }
                    impl->invert_scaled_cauchy_gf32(ed, q_pts, m_pts, st_m, payload->inv_mat);
                    if (payload->c_t != 1u) {
                        for (uint32_t r = 0u; r < ed; ++r) {
                            for (uint32_t c = 0u; c < ed; ++c) {
                                payload->inv_mat[r][c] = impl->gf_mul(payload->inv_mat[r][c], payload->c_t);
                            }
                        }
                    }
                    if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
                        for (uint32_t pi = 0u; pi < ep; ++pi) {
                            const uint32_t xp = impl->point(impl->parity_parent_idx(payload->stack_lch_erased_par[pi]));
                            for (uint32_t mi = 0u; mi < ed; ++mi) {
                                const uint32_t den = impl->gf_mul(payload->c_t, xp ^ m_pts[mi]);
                                payload->stack_lch_g_ep_u[pi][mi] = impl->gf_div(st_m[mi], den);
                            }
                        }
                    }
                }

                // Reuse build_repair_descriptor's selected_survivor_indices (already holds all
                // surviving data + ed parities) instead of re-scanning all K shards (~120 us saved!).
                if (is_single_blk && ed < impl->M) {
                    out_plan.desc.selected_survivor_indices.reserve(impl->N - te);
                    for (uint32_t pj = ed; pj < impl->M; ++pj) {
                        out_plan.desc.selected_survivor_indices.push_back(impl->K + pj);
                    }
                    out_plan.desc.survivor_count =
                        static_cast<uint32_t>(out_plan.desc.selected_survivor_indices.size());
                }
                out_plan.desc.coeff_bytes =
                    payload->stack_lch_blk_dirty.size() + sizeof(payload->inv_mat) +
                    sizeof(payload->stack_lch_g_ep_u);
                out_plan.desc.strategy = RepairStrategy::SubfieldBarycentric;
                out_plan.payload = std::move(payload);
                return CodecStatus::Ok;
            }
        }

        if (dual_domain && te >= 2u && te <= std::min<uint32_t>(16u, impl->M)) {
            size_t n16 = 0u;
            size_t n32 = 0u;
            for (uint32_t s = 0u; s < impl->N; ++s) {
                if (em[s] != 0u) continue;
                const uint32_t pidx = (s < impl->K) ? impl->data_parent_idx(s)
                                                    : impl->parity_parent_idx(s - impl->K);
                if (impl->pts_gf16_ok && pidx < 65536u) ++n16;
                else ++n32;
            }
            const uint32_t hi32_rows = te - 1u;
            const uint32_t min_sub16_e = (impl->kt->loc_ops == nullptr) ? 3u : 5u;
            bool pack_sub16 = (n16 > 0u) && (te >= min_sub16_e) && can_sub16_pack;
            bool pack_hi32 = (n32 > 0u) && (hi32_rows >= min_sub16_e) && can_hi32_pack;
            auto calc_est = [&](bool p16, bool p32) noexcept -> size_t {
                // DualVandermonde row 0 is w == 1 (pure XOR) so packed sub16 stores only hi32_rows = te - 1.
                const size_t s16_tbl = p16
                                           ? (static_cast<size_t>((hi32_rows + 7u) >> 3) * size_t{24u} * n16)
                                           : (n16 * static_cast<size_t>(te) * sizeof(TowerTwiddle));
                const size_t h32_tbl = p32
                                           ? (static_cast<size_t>((hi32_rows + 7u) >> 3) * size_t{56u} * n32)
                                           : (n32 * static_cast<size_t>(hi32_rows) * hi32_item);
                return n16 * sizeof(uint32_t) + s16_tbl +
                       n32 * sizeof(uint32_t) + h32_tbl +
                       sizeof(payload->inv_mat);
            };
            const bool orig_hi32 = pack_hi32;
            size_t est_bytes = calc_est(pack_sub16, pack_hi32);
            if (est_bytes > kMaxPreparedCoeffBytes && pack_hi32) {
                pack_hi32 = false;
                est_bytes = calc_est(pack_sub16, false);
            }
            if (est_bytes > kMaxPreparedCoeffBytes && pack_sub16) {
                pack_sub16 = false;
                est_bytes = calc_est(false, false);
            }
            if (est_bytes > kMaxPreparedCoeffBytes && orig_hi32) {
                const size_t alt_bytes = calc_est(false, true);
                if (alt_bytes <= kMaxPreparedCoeffBytes) {
                    pack_hi32 = true;
                    est_bytes = alt_bytes;
                }
            }
            if (est_bytes <= kMaxPreparedCoeffBytes) {
                payload->mode = PreparedPayload::Mode::DualVandermonde;
                payload->e = te;
                payload->out_cnt = (mode == DecodeMode::RecoverDataOnly) ? ed : te;
                uint32_t unk_pts[16]{};
                uint32_t uc = 0u;
                for (uint32_t idx : out_plan.desc.erased_data_indices) {
                    payload->out_slots[uc] = idx;
                    unk_pts[uc] = impl->point(impl->data_parent_idx(idx));
                    ++uc;
                }
                for (uint32_t pj : out_plan.desc.erased_parity_indices) {
                    payload->out_slots[uc] = impl->K + pj;
                    unk_pts[uc] = impl->point(impl->parity_parent_idx(pj));
                    ++uc;
                }
                impl->invert_vandermonde_gf32(te, unk_pts, payload->inv_mat);

                payload->sub16_slots.reserve(n16);
                payload->hi32_slots.reserve(n32);
                out_plan.desc.selected_survivor_indices.clear();
                out_plan.desc.selected_survivor_indices.reserve(n16 + n32);
                for (uint32_t s = 0u; s < impl->N; ++s) {
                    if (em[s] != 0u) continue;
                    out_plan.desc.selected_survivor_indices.push_back(s);
                    const uint32_t pidx = (s < impl->K) ? impl->data_parent_idx(s)
                                                        : impl->parity_parent_idx(s - impl->K);
                    if (impl->pts_gf16_ok && pidx < 65536u) payload->sub16_slots.push_back(s);
                    else payload->hi32_slots.push_back(s);
                }
                out_plan.desc.survivor_count =
                    static_cast<uint32_t>(out_plan.desc.selected_survivor_indices.size());

                if (n16 > 0u) {
                    const TowerTwiddle tw_one = impl->make_tw16_fast(1u);
                    if (pack_sub16) {
                        payload->sub16_packed.assign(
                            static_cast<size_t>((hi32_rows + 7u) >> 3) * size_t{24u} * n16, 0u);
                        uint8_t* p16 = payload->sub16_packed.data();
                        for (size_t i = 0u; i < n16; ++i) {
                            const uint32_t s = payload->sub16_slots[i];
                            const uint32_t pidx = (s < impl->K) ? impl->data_parent_idx(s)
                                                                : impl->parity_parent_idx(s - impl->K);
                            const uint16_t x1 = static_cast<uint16_t>(impl->point(pidx));
                            uint16_t cur = x1;
                            for (uint32_t k = 1u; k < te; ++k) {
                                pack_sub16_entry(p16, n16, k - 1u, i, impl->make_tw16_fast(cur));
                                if (k + 1u < te) cur = impl->tower_mul_fast(cur, x1);
                            }
                        }
                    } else {
                        payload->sub16_tw.resize(static_cast<size_t>(te) * n16);
                        for (size_t i = 0u; i < n16; ++i) {
                            const uint32_t s = payload->sub16_slots[i];
                            const uint32_t pidx = (s < impl->K) ? impl->data_parent_idx(s)
                                                                : impl->parity_parent_idx(s - impl->K);
                            const uint16_t x1 = static_cast<uint16_t>(impl->point(pidx));
                            payload->sub16_tw[i] = tw_one;
                            uint16_t cur = x1;
                            for (uint32_t k = 1u; k < te; ++k) {
                                payload->sub16_tw[static_cast<size_t>(k) * n16 + i] = impl->make_tw16_fast(cur);
                                if (k + 1u < te) cur = impl->tower_mul_fast(cur, x1);
                            }
                        }
                    }
                }
                if (n32 > 0u) {
                    const size_t rows = static_cast<size_t>(hi32_rows);
                    if (pack_hi32) {
                        payload->hi32_toom7_packed.assign(
                            static_cast<size_t>((hi32_rows + 7u) >> 3) * size_t{56u} * n32, 0u);
                        uint8_t* p32 = payload->hi32_toom7_packed.data();
                        for (size_t i = 0u; i < n32; ++i) {
                            const uint32_t s = payload->hi32_slots[i];
                            const uint32_t pidx = (s < impl->K) ? impl->data_parent_idx(s)
                                                                : impl->parity_parent_idx(s - impl->K);
                            const uint32_t x1 = impl->point(pidx);
                            uint32_t cur = x1;
                            for (uint32_t k = 0u; k < hi32_rows; ++k) {
                                pack_toom7_entry(p32, n32, k, i, cur);
                                if (k + 1u < hi32_rows) cur = impl->gf_mul(cur, x1);
                            }
                        }
                    } else {
                        if (use_lin32) payload->hi32_ltw.resize(rows * n32);
                        else payload->hi32_tw.resize(rows * n32);
                        for (size_t i = 0u; i < n32; ++i) {
                            const uint32_t s = payload->hi32_slots[i];
                            const uint32_t pidx = (s < impl->K) ? impl->data_parent_idx(s)
                                                                : impl->parity_parent_idx(s - impl->K);
                            const uint32_t x1 = impl->point(pidx);
                            uint32_t cur = x1;
                            for (uint32_t k = 0u; k + 1u < te; ++k) {
                                const size_t pos = static_cast<size_t>(k) * n32 + i;
                                if (use_lin32) payload->hi32_ltw[pos] = impl->make_lin_tw32_fast(cur);
                                else payload->hi32_tw[pos] = make_tower32_twiddle(cur, impl->alpha, impl->beta);
                                if (k + 2u < te) cur = impl->gf_mul(cur, x1);
                            }
                        }
                    }
                }
                out_plan.desc.coeff_bytes = est_bytes;
                out_plan.desc.strategy =
                    (n16 > 0u) ? RepairStrategy::SubfieldBarycentric : RepairStrategy::ScaledCauchy;
                out_plan.payload = std::move(payload);
                return CodecStatus::Ok;
            }
        }

        if (!impl->has_spillover && impl->profile == PhiLCH32Profile::HighRate &&
            impl->subfield_gf16_ok && ed >= 1u && ed <= 16u &&
            (mode == DecodeMode::RecoverDataOnly || ep == 0u)) {
            const uint32_t k_sub = std::min<uint32_t>(impl->K, uint32_t{65536u} - impl->T);
            size_t n16 = 0u;
            size_t n32 = 0u;
            for (uint32_t j = 0u; j < impl->K; ++j) {
                if (em[j] != 0u) continue;
                if (j < k_sub) ++n16;
                else ++n32;
            }
            const uint32_t min_sub16_e = (impl->kt->loc_ops == nullptr) ? 3u : 5u;
            bool pack_sub16 = (n16 > 0u) && (ed >= min_sub16_e) && can_sub16_pack;
            const bool pack_hi32 = (n32 > 0u) && (ed >= min_sub16_e) && can_hi32_pack;
            auto calc_est_sub = [&](bool p16) noexcept -> size_t {
                const size_t s16_tbl = p16
                                           ? (static_cast<size_t>((ed + 7u) >> 3) * size_t{24u} * n16)
                                           : (n16 * static_cast<size_t>(ed) * sizeof(TowerTwiddle));
                const size_t h32_tbl = pack_hi32
                                           ? (static_cast<size_t>((ed + 7u) >> 3) * size_t{56u} * n32)
                                           : (n32 * static_cast<size_t>(ed) * hi32_item);
                return n16 * sizeof(uint32_t) + s16_tbl +
                       n32 * sizeof(uint32_t) + h32_tbl +
                       sizeof(payload->inv_mat);
            };
            size_t est_bytes = calc_est_sub(pack_sub16);
            if (est_bytes > kMaxPreparedCoeffBytes && pack_sub16) {
                pack_sub16 = false;
                est_bytes = calc_est_sub(false);
            }
            if (est_bytes <= kMaxPreparedCoeffBytes &&
                n32 * static_cast<size_t>(ed) <= size_t{262144u}) {
                payload->mode = PreparedPayload::Mode::SubfieldBarycentric;
                payload->e = ed;
                payload->out_cnt = ed;
                payload->c_t = impl->c[impl->t_dim];
                uint32_t m_pts[16]{};
                uint32_t q_pts[16]{};
                uint32_t st_m[16]{};
                uint16_t y16[16]{};
                for (uint32_t mi = 0u; mi < ed; ++mi) {
                    const uint32_t slot = out_plan.desc.erased_data_indices[mi];
                    payload->out_slots[mi] = slot;
                    const uint32_t pidx = impl->data_parent_idx(slot);
                    m_pts[mi] = impl->point(pidx);
                    st_m[mi] = impl->eval_s_subspace(impl->t_dim, pidx);
                }
                uint32_t qf = 0u;
                for (uint32_t pj = 0u; pj < impl->M && qf < ed; ++pj) {
                    if (em[impl->K + pj] == 0u) {
                        payload->q_slots[qf] = pj;
                        q_pts[qf] = impl->point(impl->parity_parent_idx(pj));
                        y16[qf] = static_cast<uint16_t>(q_pts[qf]);
                        ++qf;
                    }
                }
                impl->invert_scaled_cauchy_gf32(ed, q_pts, m_pts, st_m, payload->inv_mat);

                payload->sub16_slots.reserve(n16);
                payload->hi32_slots.reserve(n32);
                for (uint32_t j = 0u; j < impl->K; ++j) {
                    if (em[j] != 0u) continue;
                    if (j < k_sub) payload->sub16_slots.push_back(j);
                    else payload->hi32_slots.push_back(j);
                }
                if (n16 > 0u) {
                    uint32_t cached_blk = UINT32_MAX;
                    uint16_t cached_st16 = 0u;
                    if (pack_sub16) {
                        payload->sub16_packed.assign(
                            static_cast<size_t>((ed + 7u) >> 3) * size_t{24u} * n16, 0u);
                        uint8_t* p16 = payload->sub16_packed.data();
                        for (size_t i = 0u; i < n16; ++i) {
                            const uint32_t j = payload->sub16_slots[i];
                            const uint32_t pidx = impl->T + j;
                            const uint32_t blk = pidx >> impl->t_dim;
                            if (blk != cached_blk) {
                                cached_blk = blk;
                                cached_st16 = static_cast<uint16_t>(impl->eval_s_subspace(impl->t_dim, pidx));
                            }
                            const uint16_t z = static_cast<uint16_t>(impl->point(pidx));
                            for (uint32_t r = 0u; r < ed; ++r) {
                                const uint16_t inv_d = impl->tower_inv_fast(static_cast<uint16_t>(y16[r] ^ z));
                                pack_sub16_entry(p16, n16, r, i,
                                                 impl->make_tw16_fast(impl->tower_mul_fast(cached_st16, inv_d)));
                            }
                        }
                    } else {
                        payload->sub16_tw.resize(static_cast<size_t>(ed) * n16);
                        for (size_t i = 0u; i < n16; ++i) {
                            const uint32_t j = payload->sub16_slots[i];
                            const uint32_t pidx = impl->T + j;
                            const uint32_t blk = pidx >> impl->t_dim;
                            if (blk != cached_blk) {
                                cached_blk = blk;
                                cached_st16 = static_cast<uint16_t>(impl->eval_s_subspace(impl->t_dim, pidx));
                            }
                            const uint16_t z = static_cast<uint16_t>(impl->point(pidx));
                            for (uint32_t r = 0u; r < ed; ++r) {
                                const uint16_t inv_d = impl->tower_inv_fast(static_cast<uint16_t>(y16[r] ^ z));
                                payload->sub16_tw[static_cast<size_t>(r) * n16 + i] =
                                    impl->make_tw16_fast(impl->tower_mul_fast(cached_st16, inv_d));
                            }
                        }
                    }
                }
                if (n32 > 0u) {
                    const size_t total32 = static_cast<size_t>(ed) * n32;
                    std::vector<uint32_t> den32(total32);
                    std::vector<uint32_t> inv32(total32);
                    std::vector<uint32_t> st32(n32);
                    uint32_t cached_blk = UINT32_MAX;
                    uint32_t cached_st = 0u;
                    for (size_t i = 0u; i < n32; ++i) {
                        const uint32_t pidx = impl->T + payload->hi32_slots[i];
                        const uint32_t blk = pidx >> impl->t_dim;
                        if (blk != cached_blk) {
                            cached_blk = blk;
                            cached_st = impl->eval_s_subspace(impl->t_dim, pidx);
                        }
                        st32[i] = cached_st;
                        const uint32_t z = impl->point(pidx);
                        for (uint32_t r = 0u; r < ed; ++r) {
                            den32[static_cast<size_t>(r) * n32 + i] = q_pts[r] ^ z;
                        }
                    }
                    impl->montgomery_batch_inv(den32.data(), inv32.data(), static_cast<uint32_t>(total32));
                    if (pack_hi32) {
                        payload->hi32_toom7_packed.assign(
                            static_cast<size_t>((ed + 7u) >> 3) * size_t{56u} * n32, 0u);
                        uint8_t* p32 = payload->hi32_toom7_packed.data();
                        for (uint32_t r = 0u; r < ed; ++r) {
                            for (size_t i = 0u; i < n32; ++i) {
                                const size_t pos = static_cast<size_t>(r) * n32 + i;
                                const uint32_t w = impl->gf_mul(st32[i], inv32[pos]);
                                pack_toom7_entry(p32, n32, r, i, w);
                            }
                        }
                    } else {
                        if (use_lin32) payload->hi32_ltw.resize(total32);
                        else payload->hi32_tw.resize(total32);
                        for (uint32_t r = 0u; r < ed; ++r) {
                            for (size_t i = 0u; i < n32; ++i) {
                                const size_t pos = static_cast<size_t>(r) * n32 + i;
                                const uint32_t w = impl->gf_mul(st32[i], inv32[pos]);
                                if (use_lin32) payload->hi32_ltw[pos] = impl->make_lin_tw32_fast(w);
                                else payload->hi32_tw[pos] = make_tower32_twiddle(w, impl->alpha, impl->beta);
                            }
                        }
                    }
                }
                out_plan.desc.coeff_bytes = est_bytes;
                out_plan.desc.strategy = RepairStrategy::SubfieldBarycentric;
                out_plan.payload = std::move(payload);
                return CodecStatus::Ok;
            }
        }

        if (!impl->has_spillover && ed >= 1u && ed <= 16u &&
            (mode == DecodeMode::RecoverDataOnly || ep == 0u)) {
            const size_t n_surv = out_plan.desc.selected_survivor_indices.size();
            const size_t total32 = static_cast<size_t>(ed) * n_surv;
            const bool pack_hi32 = (n_surv > 0u) && (ed >= 5u) && can_hi32_pack;
            const size_t h32_tbl = pack_hi32
                                       ? (static_cast<size_t>((ed + 7u) >> 3) * size_t{56u} * n_surv)
                                       : (total32 * hi32_item);
            const size_t est_bytes = n_surv * sizeof(uint32_t) + h32_tbl;
            if (n_surv > 0u && total32 <= size_t{262144u} &&
                est_bytes <= kMaxPreparedCoeffBytes) {
                payload->mode = PreparedPayload::Mode::DenseLinear;
                payload->e = ed;
                payload->out_cnt = ed;
                uint32_t m_pts[16]{};
                uint32_t q_pts[16]{};
                uint32_t q_slots_local[16]{};
                for (uint32_t mi = 0u; mi < ed; ++mi) {
                    const uint32_t slot = out_plan.desc.erased_data_indices[mi];
                    payload->out_slots[mi] = slot;
                    m_pts[mi] = impl->point(impl->data_parent_idx(slot));
                }
                uint32_t qf = 0u;
                for (uint32_t pj = 0u; pj < impl->M && qf < ed; ++pj) {
                    if (em[impl->K + pj] == 0u) {
                        q_slots_local[qf] = pj;
                        q_pts[qf] = impl->point(impl->parity_parent_idx(pj));
                        ++qf;
                    }
                }
                uint32_t wi_at_m[16]{};
                for (uint32_t mi = 0u; mi < ed; ++mi) {
                    const uint32_t pidx = impl->data_parent_idx(payload->out_slots[mi]);
                    const uint32_t xm = m_pts[mi];
                    uint32_t num = impl->closed_form_wb_deriv_data(pidx);
                    for (uint32_t ql = 0u; ql < ed; ++ql) num = impl->gf_mul(num, xm ^ q_pts[ql]);
                    uint32_t den = 1u;
                    for (uint32_t mj = 0u; mj < ed; ++mj) {
                        if (mj != mi) den = impl->gf_mul(den, xm ^ m_pts[mj]);
                    }
                    wi_at_m[mi] = impl->gf_div(num, den);
                }
                payload->hi32_slots = out_plan.desc.selected_survivor_indices;
                std::vector<uint32_t> s_pts(n_surv);
                std::vector<uint32_t> dens(n_surv);
                std::vector<uint32_t> inv_d(n_surv);
                for (size_t i = 0u; i < n_surv; ++i) {
                    const uint32_t s = payload->hi32_slots[i];
                    if (s < impl->K) {
                        const uint32_t pidx = impl->data_parent_idx(s);
                        const uint32_t xs = impl->point(pidx);
                        s_pts[i] = xs;
                        uint32_t dval = impl->closed_form_wb_deriv_data(pidx);
                        for (uint32_t ql = 0u; ql < ed; ++ql) dval = impl->gf_mul(dval, xs ^ q_pts[ql]);
                        dens[i] = dval;
                    } else {
                        const uint32_t pj = s - impl->K;
                        const uint32_t pidx = impl->parity_parent_idx(pj);
                        const uint32_t xq = impl->point(pidx);
                        s_pts[i] = xq;
                        uint32_t dval = impl->closed_form_wb_val_parity(pidx);
                        for (uint32_t qo = 0u; qo < ed; ++qo) {
                            if (q_slots_local[qo] != pj) dval = impl->gf_mul(dval, xq ^ q_pts[qo]);
                        }
                        dens[i] = dval;
                    }
                }
                impl->montgomery_batch_inv(dens.data(), inv_d.data(), static_cast<uint32_t>(n_surv));
                if (pack_hi32) {
                    payload->hi32_toom7_packed.assign(
                        static_cast<size_t>((ed + 7u) >> 3) * size_t{56u} * n_surv, 0u);
                    uint8_t* p32 = payload->hi32_toom7_packed.data();
                    for (uint32_t mi = 0u; mi < ed; ++mi) {
                        for (size_t i = 0u; i < n_surv; ++i) {
                            uint32_t w = impl->gf_mul(inv_d[i], wi_at_m[mi]);
                            const uint32_t xs = s_pts[i];
                            for (uint32_t mj = 0u; mj < ed; ++mj) {
                                if (mj != mi) w = impl->gf_mul(w, xs ^ m_pts[mj]);
                            }
                            pack_toom7_entry(p32, n_surv, mi, i, w);
                        }
                    }
                } else {
                    if (use_lin32) payload->hi32_ltw.resize(total32);
                    else payload->hi32_tw.resize(total32);
                    for (uint32_t mi = 0u; mi < ed; ++mi) {
                        for (size_t i = 0u; i < n_surv; ++i) {
                            uint32_t w = impl->gf_mul(inv_d[i], wi_at_m[mi]);
                            const uint32_t xs = s_pts[i];
                            for (uint32_t mj = 0u; mj < ed; ++mj) {
                                if (mj != mi) w = impl->gf_mul(w, xs ^ m_pts[mj]);
                            }
                            const size_t pos = static_cast<size_t>(mi) * n_surv + i;
                            if (use_lin32) payload->hi32_ltw[pos] = impl->make_lin_tw32_fast(w);
                            else payload->hi32_tw[pos] = make_tower32_twiddle(w, impl->alpha, impl->beta);
                        }
                    }
                }
                out_plan.desc.coeff_bytes = est_bytes;
                out_plan.desc.strategy = RepairStrategy::ScaledCauchy;
                out_plan.payload = std::move(payload);
                return CodecStatus::Ok;
            }
        }

        payload->mode = PreparedPayload::Mode::FallbackDecode;
        out_plan.desc.strategy = RepairStrategy::FallbackDecode;
        out_plan.desc.coeff_bytes = 0u;
        out_plan.payload = std::move(payload);
        return CodecStatus::Ok;
    }

    // M-CH-1 StackLchDeferred helpers (0 B caller workspace, <= 12 KiB worker stack).
    static CHEETAH_NOINLINE void finish_stack_lch_single_blk(const Impl* impl,
                                                             const PreparedPayload* p,
                                                             const uint8_t* em,
                                                             uint8_t* const* shards,
                                                             uint8_t* acc_buf,
                                                             uint8_t* opt_tmp_buf,
                                                             size_t off,
                                                             size_t len,
                                                             size_t stride) noexcept {
        alignas(64) uint8_t local_tmp[2048];
        uint8_t* tmp_buf = (opt_tmp_buf != nullptr) ? opt_tmp_buf : local_tmp;
        const uint32_t T = impl->T;
        const uint32_t K = impl->K;
        const StageCtx stg{};
        const bool can_zc_in = (len >= 128u && impl->kt->loc_ops != nullptr &&
                                impl->stage_tier_in_block(0u, 0u, impl->t_dim) == StageTier::GF2p32);
        if (can_zc_in) {
            (void)impl->ifft_slab_xor_acc_from_ptrs(acc_buf, tmp_buf, T, 0u, stride,
                                                    shards + K, off, 0u, 1u, nullptr, stg);
        } else {
            for (uint32_t i = 0u; i < T; ++i) {
                impl->load_row_slice(tmp_buf + static_cast<size_t>(i) * stride,
                                     shards[K + i], off, len);
            }
            (void)impl->ifft_slab_xor_acc_full(acc_buf, tmp_buf, T, 0u, stride, 0u, 1u, nullptr, stg);
        }
        const uint32_t blk_shift = p->stack_lch_erased_blk * T;
        const uint32_t erased_pos = (p->stack_lch_erased_blk - 1u) * T;
        bool all_erased = (len >= 128u && impl->active_ds_ops() != nullptr &&
                           impl->stage_tier_in_block(0u, blk_shift, impl->t_dim) == StageTier::GF2p32);
        if (all_erased) {
            for (uint32_t i = 0u; i < p->stack_lch_out_lim; ++i) {
                if (em[erased_pos + i] == 0u) { all_erased = false; break; }
            }
        }
        if (all_erased) {
            (void)impl->fft_slab_to_ptrs(acc_buf, T, blk_shift, stride, shards + erased_pos,
                                         off, p->stack_lch_out_lim, false, false, 0u, 1u, nullptr, stg);
            return;
        }
        if (T > 1u && p->stack_lch_out_lim > 0u) {
            impl->fft_rec_st(acc_buf, impl->t_dim, blk_shift, stride,
                             std::min<uint32_t>(p->stack_lch_out_lim, T));
        }
        for (uint32_t d = 0u; d < p->stack_lch_ed; ++d) {
            const uint32_t u = p->stack_lch_erased_data[d];
            const uint32_t rel = u - erased_pos;
            impl->store_row_slice(shards[u], acc_buf + static_cast<size_t>(rel) * stride,
                                  off, len, false);
        }
    }

    static CHEETAH_NOINLINE void finish_stack_lch_tail_ep(const Impl* impl,
                                                         const PreparedPayload* p,
                                                         uint8_t* const* shards,
                                                         const uint8_t* acc_buf,
                                                         size_t off,
                                                         size_t len) noexcept {
        const uint32_t K = impl->K;
        const uint32_t ed = p->stack_lch_ed;
        const uint32_t ep = p->stack_lch_ep;
        alignas(16) uint8_t u128_buf2[2][128];
        alignas(16) uint8_t row_delta[128];
        alignas(16) uint8_t row_part[128];
        for (uint32_t k = 0u; k < ep; ++k) {
            const uint32_t pj = p->stack_lch_erased_par[k];
            impl->kt->copy_mem(row_delta, acc_buf + static_cast<size_t>(pj) * size_t{128u},
                               size_t{128u});
            for (uint32_t c0 = 0u; c0 < ed; c0 += 2u) {
                const uint32_t cb = std::min<uint32_t>(2u, ed - c0);
                const uint8_t* u128_ptrs[2]{};
                uint32_t row_mat[1][16]{};
                for (uint32_t ci = 0u; ci < cb; ++ci) {
                    pad_tail_to_128(u128_buf2[ci],
                                    shards[p->stack_lch_erased_data[c0 + ci]] + off, len);
                    u128_ptrs[ci] = u128_buf2[ci];
                    row_mat[0][ci] = p->stack_lch_g_ep_u[k][c0 + ci];
                }
                uint8_t* rp_ptr[1] = {row_part};
                impl->apply_gf32_matrix_tile(1u, cb, rp_ptr, u128_ptrs, row_mat, size_t{128u});
                impl->kt->xor_mem(row_delta, row_part, size_t{128u});
            }
            unpad_128_to_tail(shards[K + pj] + off, row_delta, len);
        }
    }

    static CHEETAH_NOINLINE void finish_stack_lch_multi_blk(const Impl* impl,
                                                            const PreparedPayload* p,
                                                            DecodeMode mode,
                                                            uint8_t* const* shards,
                                                            uint8_t* acc_buf,
                                                            uint8_t* opt_tmp_buf,
                                                            size_t off,
                                                            size_t len) noexcept {
        const uint32_t T = impl->T;
        const uint32_t K = impl->K;
        const StageCtx stg{};
        (void)impl->fft_slab(acc_buf, T, 0u, len, T, 0u, 1u, nullptr, stg);
        const uint32_t ed = p->stack_lch_ed;
        const uint32_t ep = p->stack_lch_ep;
        if (ed > 0u) {
            const uint8_t* syn_ptrs[16]{};
            for (uint32_t r = 0u; r < ed; ++r) {
                const uint32_t pj = p->stack_lch_surv_par[r];
                uint8_t* row = acc_buf + static_cast<size_t>(pj) * len;
                impl->kt->xor_mem(row, shards[K + pj] + off, len);
                syn_ptrs[r] = row;
            }
            uint8_t* data_dsts[16]{};
            for (uint32_t c = 0u; c < ed; ++c) {
                data_dsts[c] = shards[p->stack_lch_erased_data[c]] + off;
            }
            impl->apply_gf32_matrix_tile(ed, ed, data_dsts, syn_ptrs, p->inv_mat, len);
        }
        if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
            if (ed == 0u) {
                for (uint32_t k = 0u; k < ep; ++k) {
                    const uint32_t pj = p->stack_lch_erased_par[k];
                    impl->store_row_slice(shards[K + pj],
                                          acc_buf + static_cast<size_t>(pj) * len,
                                          off, len, false);
                }
            } else if (opt_tmp_buf != nullptr) {
                const uint8_t* u_ptrs[16]{};
                for (uint32_t c = 0u; c < ed; ++c) {
                    u_ptrs[c] = shards[p->stack_lch_erased_data[c]] + off;
                }
                uint8_t* ep_tmp[16]{};
                for (uint32_t k = 0u; k < ep; ++k) {
                    ep_tmp[k] = opt_tmp_buf + static_cast<size_t>(k) * len;
                }
                impl->apply_gf32_matrix_tile(ep, ed, ep_tmp, u_ptrs, p->stack_lch_g_ep_u, len);
                for (uint32_t k = 0u; k < ep; ++k) {
                    const uint32_t pj = p->stack_lch_erased_par[k];
                    impl->kt->xor_mem(ep_tmp[k], acc_buf + static_cast<size_t>(pj) * len, len);
                    impl->kt->copy_mem(shards[K + pj] + off, ep_tmp[k], len);
                }
            } else {
                alignas(64) uint8_t row_delta[128];
                for (size_t s = 0u; s < len; s += size_t{128u}) {
                    const size_t sl = std::min<size_t>(size_t{128u}, len - s);
                    const uint8_t* u_ptrs[16]{};
                    for (uint32_t c = 0u; c < ed; ++c) {
                        u_ptrs[c] = shards[p->stack_lch_erased_data[c]] + off + s;
                    }
                    uint8_t* rd_ptr[1] = {row_delta};
                    for (uint32_t k = 0u; k < ep; ++k) {
                        const uint32_t pj = p->stack_lch_erased_par[k];
                        impl->apply_gf32_matrix_tile(1u, ed, rd_ptr, u_ptrs,
                                                     p->stack_lch_g_ep_u + k, sl);
                        impl->kt->xor_mem(row_delta, acc_buf + static_cast<size_t>(pj) * len + s, sl);
                        impl->kt->copy_mem(shards[K + pj] + off + s, row_delta, sl);
                    }
                }
            }
        }
    }

    static CHEETAH_NOINLINE void finish_stack_lch_strip_tail_multi(const Impl* impl,
                                                                   const PreparedPayload* p,
                                                                   DecodeMode mode,
                                                                   uint8_t* const* shards,
                                                                   uint8_t* acc_buf,
                                                                   size_t off,
                                                                   size_t len) noexcept {
        const uint32_t T = impl->T;
        const uint32_t K = impl->K;
        if (T > 1u) impl->fft_rec_st(acc_buf, impl->t_dim, 0u, size_t{128u}, T);
        const uint32_t ed = p->stack_lch_ed;
        const uint32_t ep = p->stack_lch_ep;
        alignas(64) uint8_t row_delta[128];
        if (ed > 0u) {
            const uint8_t* syn_ptrs[16]{};
            for (uint32_t r = 0u; r < ed; ++r) {
                const uint32_t pj = p->stack_lch_surv_par[r];
                uint8_t* row = acc_buf + static_cast<size_t>(pj) * size_t{128u};
                pad_tail_to_128(row_delta, shards[K + pj] + off, len);
                impl->kt->xor_mem(row, row_delta, size_t{128u});
                syn_ptrs[r] = row;
            }
            uint8_t* rd_ptr[1] = {row_delta};
            for (uint32_t c = 0u; c < ed; ++c) {
                impl->apply_gf32_matrix_tile(1u, ed, rd_ptr, syn_ptrs, p->inv_mat + c, size_t{128u});
                unpad_128_to_tail(shards[p->stack_lch_erased_data[c]] + off, row_delta, len);
            }
        }
        if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
            if (ed == 0u) {
                for (uint32_t k = 0u; k < ep; ++k) {
                    const uint32_t pj = p->stack_lch_erased_par[k];
                    impl->store_row_slice(shards[K + pj],
                                          acc_buf + static_cast<size_t>(pj) * size_t{128u},
                                          off, len, false);
                }
            } else {
                finish_stack_lch_tail_ep(impl, p, shards, acc_buf, off, len);
            }
        }
    }

    struct StackLchGrpArgs {
        const Impl* impl;
        const uint8_t* em;
        uint8_t* const* shards;
        const uint8_t* blk_last_pres;
        uint64_t blk_clean_mask;
        uint8_t* hi_buf;
        uint8_t* leaf_buf;
        size_t cur_off;
        size_t slen;
        uint32_t blk;
        uint32_t g_cnt;
        uint32_t st_begin;
        uint32_t grp_bits;
        uint32_t cur_hi;
        bool use_pure_gf8_256;
        bool use_gfni_ds;
    };

    static CHEETAH_NOINLINE bool accum_stack_lch_group_packed(const StackLchGrpArgs& ga) noexcept {
        const Impl* impl = ga.impl;
        const uint8_t* em = ga.em;
        uint8_t* const* shards = ga.shards;
        const uint8_t* blk_last_pres = ga.blk_last_pres;
        const uint64_t blk_clean_mask = ga.blk_clean_mask;
        uint8_t* hi_buf = ga.hi_buf;
        uint8_t* leaf_buf = ga.leaf_buf;
        const size_t cur_off = ga.cur_off;
        const size_t slen = ga.slen;
        const uint32_t blk = ga.blk;
        const uint32_t g_cnt = ga.g_cnt;
        const uint32_t st_begin = ga.st_begin;
        const uint32_t grp_bits = ga.grp_bits;
        const uint32_t cur_hi = ga.cur_hi;
        const bool use_pure_gf8_256 = ga.use_pure_gf8_256;
        const bool use_gfni_ds = ga.use_gfni_ds;
        const uint32_t T = impl->T;
        const uint32_t t_dim = impl->t_dim;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const r2b32::R2B32LocatorOps* ds_ops = impl->active_ds_ops();
        bool hi_init = false;
        for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
            const uint32_t lp = blk_last_pres[gi];
            if (lp == 0u) continue;
            const bool gi_clean = ((blk_clean_mask >> gi) & uint64_t{1u}) != 0u;
            const uint32_t b_idx = blk + gi;
            const uint32_t pos = (b_idx - 1u) * T;
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            const uint32_t blk_shift = b_idx * T;
            const uint32_t lo = blk_shift & lo_mask;
            if (use_pure_gf8_256) {
                impl->apply_gf8_block_from_ptrs(
                    hi_buf, leaf_buf, hi_init, t_dim, lo,
                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                    gi_clean ? nullptr : (em + pos),
                    take, cur_off, slen);
                hi_init = true;
            } else if (use_gfni_ds && gi_clean) {
                const uint32_t st0_shift = (st_begin == 0u) ? lo : blk_shift;
                const r2b32::LinTw32 tw0 = impl->make_lin_tw32_fast(impl->twiddle_raw(0u, st0_shift));
                uint8_t* st0_dst = hi_init ? leaf_buf : hi_buf;
                ds_ops->tower32_st0_inv_from_ptrs(
                    st0_dst, T, slen,
                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                    cur_off, tw0, impl->tw32_diff_lin[0]);
                if (!hi_init) {
                    impl->apply_gf8_stages(hi_buf, 1u, t_dim, lo, slen);
                    hi_init = true;
                } else {
                    impl->apply_gf8_stages_xor_acc(hi_buf, leaf_buf, 1u, t_dim, lo, slen);
                }
            } else {
                uint8_t* dst_blk = hi_init ? leaf_buf : hi_buf;
                for (uint32_t i = 0u; i < lp; ++i) {
                    uint8_t* dst = dst_blk + static_cast<size_t>(i) * slen;
                    if (em[pos + i] != 0u) std::memset(dst, 0, slen);
                    else impl->kt->copy_mem(dst, shards[pos + i] + cur_off, slen);
                }
                if (lp < T) {
                    std::memset(dst_blk + static_cast<size_t>(lp) * slen, 0,
                                static_cast<size_t>(T - lp) * slen);
                }
                if (st_begin == 0u) {
                    if (!hi_init) {
                        impl->apply_gf8_stages(hi_buf, 0u, t_dim, lo, slen);
                        hi_init = true;
                    } else {
                        impl->apply_gf8_stages_xor_acc(hi_buf, leaf_buf, 0u, t_dim, lo, slen);
                    }
                } else {
                    impl->apply_inv_stage_exact(dst_blk, 0u, T, blk_shift, slen);
                    if (!hi_init) {
                        impl->apply_gf8_stages(hi_buf, 1u, t_dim, lo, slen);
                        hi_init = true;
                    } else {
                        impl->apply_gf8_stages_xor_acc(hi_buf, leaf_buf, 1u, t_dim, lo, slen);
                    }
                }
            }
        }
        if (hi_init) {
            impl->apply_deferred_shear(hi_buf, st_begin, t_dim, cur_hi << grp_bits, slen);
        }
        return hi_init;
    }

    static inline void finish_stack_lch_strip_tail(const Impl* impl,
                                                   const PreparedPayload* p,
                                                   const uint8_t* em,
                                                   DecodeMode mode,
                                                   uint8_t* const* shards,
                                                   uint8_t* acc_buf,
                                                   size_t off,
                                                   size_t len) noexcept {
        if (p->stack_lch_single_blk) {
            finish_stack_lch_single_blk(impl, p, em, shards, acc_buf, nullptr, off, len, size_t{128u});
        } else {
            finish_stack_lch_strip_tail_multi(impl, p, mode, shards, acc_buf, off, len);
        }
    }

    static inline void finish_stack_lch_strip_bulk(const Impl* impl,
                                                   const PreparedPayload* p,
                                                   const uint8_t* em,
                                                   DecodeMode mode,
                                                   uint8_t* const* shards,
                                                   uint8_t* acc_buf,
                                                   uint8_t* opt_tmp_buf,
                                                   size_t off,
                                                   size_t len) noexcept {
        if (p->stack_lch_single_blk) {
            finish_stack_lch_single_blk(impl, p, em, shards, acc_buf, opt_tmp_buf, off, len, len);
        } else {
            finish_stack_lch_multi_blk(impl, p, mode, shards, acc_buf, opt_tmp_buf, off, len);
        }
    }

    // Opportunistic workspace-backed 1-STLB-pass mode (0 B required workspace; engages only when
    // caller already supplies >= 2 * T * 512 B reusable workspace). Uses `b_leaf = 512 B` sub-slab
    // blocking (`8 KiB` stack `grp_t` + zero-4KiB-aliased `hi_sub`/`acc_sub` sub-slabs in `ws_slice`)
    // with `gi`-outer contiguous `4096 B` streaming per shard and 1 contiguous `xor_mem` per sub-slab!
    static CHEETAH_NOINLINE bool accum_stack_lch_ws_chunk(const Impl* impl,
                                                          const PreparedPayload* p,
                                                          const uint8_t* em,
                                                          uint8_t* const* shards,
                                                          size_t c_off,
                                                          size_t clen,
                                                          size_t b_leaf,
                                                          uint8_t* acc_base,
                                                          uint8_t* hi_base) noexcept {
        const uint32_t T = impl->T;
        const uint32_t t_dim = impl->t_dim;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();
        const r2b32::R2B32LocatorOps* ds_ops = impl->active_ds_ops();
        const bool use_pure_gf8_256 =
            (impl->kt->loc_ops == nullptr && impl->pure_gf8_st0_lo256 &&
             impl->kt->sub_r4_inv_from_ptrs != nullptr);
        const bool use_gfni_ds =
            (!use_pure_gf8_256 && ds_ops != nullptr &&
             ((t_dim == 2u && impl->pure_gf8_st0_lo256) ||
              (t_dim >= 3u && t_dim <= 5u && impl->pure_gf8_st1_lo512)));
        const uint32_t st_begin = (use_gfni_ds && t_dim >= 3u) ? 1u : 0u;
        const uint32_t grp_bits = (st_begin == 1u) ? 9u : 8u;
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - t_dim);

        alignas(64) uint8_t grp_t[2048];
        bool acc_init = false;
        uint32_t blk = 1u;
        while (blk < num_blocks) {
            const uint32_t pos0 = (blk - 1u) * T;
            if (pos0 >= bulk_k) break;
            const uint32_t cur_hi = (blk * T) >> grp_bits;
            uint32_t blk_end = blk + 1u;
            while (blk_end < num_blocks && (blk_end - blk) < blks_per_grp) {
                const uint32_t pb = (blk_end - 1u) * T;
                if (pb >= bulk_k) break;
                if (((blk_end * T) >> grp_bits) != cur_hi) break;
                ++blk_end;
            }
            const uint32_t g_cnt = blk_end - blk;
            uint32_t blk_last_pres[64];
            bool blk_clean_arr[64];
            bool grp_active = false;
            for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                const uint32_t b_idx = blk + gi;
                const uint32_t pos = (b_idx - 1u) * T;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const bool clean = (take == T && dirty[b_idx] == 0u);
                uint32_t lp = take;
                if (!clean) {
                    lp = 0u;
                    for (uint32_t i = take; i > 0u; --i) {
                        if (em[pos + i - 1u] == 0u) { lp = i; break; }
                    }
                }
                blk_last_pres[gi] = lp;
                blk_clean_arr[gi] = clean;
                if (lp > 0u) grp_active = true;
            }
            if (grp_active) {
                bool hi_init = false;
                for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                    const uint32_t lp = blk_last_pres[gi];
                    if (lp == 0u) continue;
                    const uint32_t b_idx = blk + gi;
                    const uint32_t pos = (b_idx - 1u) * T;
                    const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                    const uint32_t blk_shift = b_idx * T;
                    const uint32_t lo = blk_shift & lo_mask;
                    for (size_t bsub = 0u; bsub < clen; bsub += b_leaf) {
                        const size_t slen = std::min<size_t>(b_leaf, clen - bsub);
                        uint8_t* hi_sub = hi_base + static_cast<size_t>(T) * bsub;
                        if (use_pure_gf8_256) {
                            impl->apply_gf8_block_from_ptrs(
                                hi_sub, grp_t, hi_init, t_dim, lo,
                                reinterpret_cast<const uint8_t* const*>(shards + pos),
                                blk_clean_arr[gi] ? nullptr : (em + pos),
                                take, c_off + bsub, slen);
                        } else if (use_gfni_ds && blk_clean_arr[gi]) {
                            const uint32_t st0_shift = (st_begin == 0u) ? lo : blk_shift;
                            const r2b32::LinTw32 tw0 =
                                impl->make_lin_tw32_fast(impl->twiddle_raw(0u, st0_shift));
                            uint8_t* st0_dst = hi_init ? grp_t : hi_sub;
                            ds_ops->tower32_st0_inv_from_ptrs(
                                st0_dst, T, slen,
                                reinterpret_cast<const uint8_t* const*>(shards + pos),
                                c_off + bsub, tw0, impl->tw32_diff_lin[0]);
                            if (!hi_init) impl->apply_gf8_stages(hi_sub, 1u, t_dim, lo, slen);
                            else impl->apply_gf8_stages_xor_acc(hi_sub, grp_t, 1u, t_dim, lo, slen);
                        } else {
                            uint8_t* dst_blk = hi_init ? grp_t : hi_sub;
                            for (uint32_t i = 0u; i < lp; ++i) {
                                uint8_t* dst = dst_blk + static_cast<size_t>(i) * slen;
                                if (em[pos + i] != 0u) std::memset(dst, 0, slen);
                                else impl->kt->copy_mem(dst, shards[pos + i] + c_off + bsub, slen);
                            }
                            if (lp < T) {
                                std::memset(dst_blk + static_cast<size_t>(lp) * slen, 0,
                                            static_cast<size_t>(T - lp) * slen);
                            }
                            if (st_begin == 0u) {
                                if (!hi_init) impl->apply_gf8_stages(hi_sub, 0u, t_dim, lo, slen);
                                else impl->apply_gf8_stages_xor_acc(hi_sub, grp_t, 0u, t_dim, lo, slen);
                            } else {
                                impl->apply_inv_stage_exact(dst_blk, 0u, T, blk_shift, slen);
                                if (!hi_init) impl->apply_gf8_stages(hi_sub, 1u, t_dim, lo, slen);
                                else impl->apply_gf8_stages_xor_acc(hi_sub, grp_t, 1u, t_dim, lo, slen);
                            }
                        }
                    }
                    hi_init = true;
                }
                if (hi_init) {
                    for (size_t bsub = 0u; bsub < clen; bsub += b_leaf) {
                        const size_t slen = std::min<size_t>(b_leaf, clen - bsub);
                        const size_t t_slen = static_cast<size_t>(T) * slen;
                        uint8_t* hi_sub = hi_base + static_cast<size_t>(T) * bsub;
                        uint8_t* acc_sub = acc_base + static_cast<size_t>(T) * bsub;
                        impl->apply_deferred_shear(hi_sub, st_begin, t_dim,
                                                   cur_hi << grp_bits, slen);
                        if (!acc_init) impl->kt->copy_mem(acc_sub, hi_sub, t_slen);
                        else impl->kt->xor_mem(acc_sub, hi_sub, t_slen);
                    }
                    acc_init = true;
                }
            }
            blk = blk_end;
        }
        return acc_init;
    }

    static CHEETAH_NOINLINE void run_stack_lch_ws_1pass(const Impl* impl,
                                                        const PreparedPayload* p,
                                                        const uint8_t* em,
                                                        DecodeMode mode,
                                                        uint8_t* const* shards,
                                                        size_t off_b,
                                                        size_t slice_len,
                                                        uint8_t* ws_slice,
                                                        size_t ws_slice_bytes) noexcept {
        const uint32_t T = impl->T;
        const size_t half_ws = (ws_slice_bytes >> 1u) & ~size_t{63u};
        const size_t max_chunk = std::min<size_t>(
            slice_len, std::min<size_t>(size_t{4096u}, (half_ws / static_cast<size_t>(T)) & ~size_t{127u}));
        const size_t chunk_step = (max_chunk >= size_t{128u}) ? max_chunk : size_t{128u};
        const size_t slab_stride = (static_cast<size_t>(T) * chunk_step + size_t{63u}) & ~size_t{63u};
        uint8_t* const acc_base = ws_slice;
        uint8_t* const hi_base = ws_slice + slab_stride;
        const size_t b_leaf = std::min<size_t>(
            chunk_step, (size_t{2048u} / static_cast<size_t>(T)) & ~size_t{127u});

        for (size_t s_off = 0u; s_off < slice_len; s_off += chunk_step) {
            const size_t clen = std::min<size_t>(chunk_step, slice_len - s_off);
            const size_t c_off = off_b + s_off;
            const bool acc_init = accum_stack_lch_ws_chunk(
                impl, p, em, shards, c_off, clen, b_leaf, acc_base, hi_base);
            for (size_t bsub = 0u; bsub < clen; bsub += b_leaf) {
                const size_t slen = std::min<size_t>(b_leaf, clen - bsub);
                const size_t t_slen = static_cast<size_t>(T) * slen;
                uint8_t* acc_sub = acc_base + static_cast<size_t>(T) * bsub;
                if (!acc_init) std::memset(acc_sub, 0, t_slen);
                finish_stack_lch_strip_bulk(impl, p, em, mode, shards, acc_sub, hi_base,
                                            c_off + bsub, slen);
            }
        }
    }

    static CHEETAH_NOINLINE bool accum_stack_lch_1pass_chunk_le8(const Impl* impl,
                                                                 const PreparedPayload* p,
                                                                 const uint8_t* em,
                                                                 uint8_t* const* shards,
                                                                 size_t c_off,
                                                                 size_t clen,
                                                                 size_t b_leaf) noexcept {
        const uint32_t T = impl->T;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();
        const bool use_pure_gf8_256 =
            (impl->kt->loc_ops == nullptr && impl->pure_gf8_st0_lo256 &&
             impl->kt->sub_r4_inv_from_ptrs != nullptr);
        const bool use_gfni_ds =
            (!use_pure_gf8_256 && impl->active_ds_ops() != nullptr &&
             ((impl->t_dim == 2u && impl->pure_gf8_st0_lo256) ||
              (impl->t_dim >= 3u && impl->t_dim <= 5u && impl->pure_gf8_st1_lo512)));
        const uint32_t st_begin = (use_gfni_ds && impl->t_dim >= 3u) ? 1u : 0u;
        const uint32_t grp_bits = (st_begin == 1u) ? 9u : 8u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - impl->t_dim);

        alignas(16) uint8_t blk_t[1024];
        alignas(16) uint8_t leaf_buf[1024];
        bool acc_init = false;
        uint32_t blk = 1u;
        while (blk < num_blocks) {
            const uint32_t pos0 = (blk - 1u) * T;
            if (pos0 >= bulk_k) break;
            const uint32_t cur_hi = (blk * T) >> grp_bits;
            uint32_t blk_end = blk + 1u;
            while (blk_end < num_blocks && (blk_end - blk) < blks_per_grp) {
                const uint32_t pb = (blk_end - 1u) * T;
                if (pb >= bulk_k) break;
                if (((blk_end * T) >> grp_bits) != cur_hi) break;
                ++blk_end;
            }
            const uint32_t g_cnt = blk_end - blk;
            uint8_t blk_last_pres[64];
            uint64_t blk_clean_mask = 0u;
            bool grp_active = false;
            for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                const uint32_t b_idx = blk + gi;
                const uint32_t pos = (b_idx - 1u) * T;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const bool clean = (take == T && dirty[b_idx] == 0u);
                uint32_t lp = take;
                if (!clean) {
                    lp = 0u;
                    for (uint32_t i = take; i > 0u; --i) {
                        if (em[pos + i - 1u] == 0u) { lp = i; break; }
                    }
                }
                blk_last_pres[gi] = static_cast<uint8_t>(lp);
                if (clean) blk_clean_mask |= (uint64_t{1u} << gi);
                if (lp > 0u) grp_active = true;
            }
            if (grp_active) {
                for (size_t sub = 0u; sub < clen; sub += b_leaf) {
                    const size_t slen = std::min<size_t>(b_leaf, clen - sub);
                    const size_t cur_off = c_off + sub;
                    const StackLchGrpArgs ga{
                        impl, em, shards, blk_last_pres, blk_clean_mask, blk_t, leaf_buf,
                        cur_off, slen, blk, g_cnt, st_begin, grp_bits, cur_hi,
                        use_pure_gf8_256, use_gfni_ds
                    };
                    if (accum_stack_lch_group_packed(ga)) {
                        for (uint32_t r = 0u; r < T; ++r) {
                            uint8_t* dst_r = shards[p->out_slots[r]] + cur_off;
                            const uint8_t* src_r = blk_t + static_cast<size_t>(r) * slen;
                            if (!acc_init) impl->kt->copy_mem(dst_r, src_r, slen);
                            else impl->kt->xor_mem(dst_r, src_r, slen);
                        }
                    }
                }
                acc_init = true;
            }
            blk = blk_end;
        }
        return acc_init;
    }

    static CHEETAH_NOINLINE void apply_deferred_shear_diff_ptrs(const Impl* impl,
                                                                uint8_t* const* out_dsts,
                                                                uint32_t st_begin,
                                                                uint32_t l,
                                                                uint32_t prev_hi_shift,
                                                                uint32_t next_hi_shift,
                                                                size_t clen) noexcept {
        if (prev_hi_shift == next_hi_shift) return;
        const uint32_t q = uint32_t{1} << l;
        for (uint32_t st = st_begin; st < l; ++st) {
            const uint32_t wp = (prev_hi_shift == 0u) ? 0u : impl->twiddle_raw(st, prev_hi_shift);
            const uint32_t wn = (next_hi_shift == 0u) ? 0u : impl->twiddle_raw(st, next_hi_shift);
            const uint32_t hj = wp ^ wn;
            if (hj == 0u) continue;
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            if (hj == 1u) {
                for (uint32_t g = 0u; g < q; g += step) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        impl->kt->xor_mem(out_dsts[g + j], out_dsts[g + half + j], clen);
                    }
                }
            } else if ((hj >> 16u) == 0u) {
                const TowerTwiddle tw16 = impl->make_tw16_fast(static_cast<uint16_t>(hj));
                for (uint32_t g = 0u; g < q; g += step) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        impl->kt->tower16_r2_fwd_lo_only(out_dsts[g + j], out_dsts[g + half + j],
                                                         tw16, clen);
                    }
                }
            } else {
                const Tower32Twiddle tw32 = make_tower32_twiddle(hj, impl->alpha, impl->beta);
                for (uint32_t g = 0u; g < q; g += step) {
                    for (uint32_t j = 0u; j < half; ++j) {
                        impl->kt->tower32_r2_fwd_lo_only(out_dsts[g + j], out_dsts[g + half + j],
                                                         tw32, clen);
                    }
                }
            }
        }
    }

    static CHEETAH_NOINLINE void apply_deferred_shear_diff_slabs16(const Impl* impl,
                                                                   uint8_t* const* tile_slabs,
                                                                   uint32_t st_begin,
                                                                   uint32_t prev_hi_shift,
                                                                   uint32_t next_hi_shift) noexcept {
        if (prev_hi_shift == next_hi_shift) return;
        constexpr uint32_t l = 4u;
        constexpr uint32_t q = 16u;
        constexpr size_t slen = 256u;
        for (uint32_t st = st_begin; st < l; ++st) {
            const uint32_t wp = (prev_hi_shift == 0u) ? 0u : impl->twiddle_raw(st, prev_hi_shift);
            const uint32_t wn = (next_hi_shift == 0u) ? 0u : impl->twiddle_raw(st, next_hi_shift);
            const uint32_t hj = wp ^ wn;
            if (hj == 0u) continue;
            const uint32_t half = uint32_t{1} << st;
            const uint32_t step = half << 1u;
            const size_t half_bytes = static_cast<size_t>(half) * slen;
            if (hj == 1u) {
                for (uint32_t t = 0u; t < 16u; ++t) {
                    uint8_t* slab = tile_slabs[t];
                    for (uint32_t g = 0u; g < q; g += step) {
                        impl->kt->xor_mem(slab + static_cast<size_t>(g) * slen,
                                          slab + static_cast<size_t>(g + half) * slen,
                                          half_bytes);
                    }
                }
            } else if ((hj >> 16u) == 0u) {
                const TowerTwiddle tw16 = impl->make_tw16_fast(static_cast<uint16_t>(hj));
                for (uint32_t t = 0u; t < 16u; ++t) {
                    uint8_t* slab = tile_slabs[t];
                    for (uint32_t g = 0u; g < q; g += step) {
                        impl->kt->tower16_r2_fwd_lo_only(slab + static_cast<size_t>(g) * slen,
                                                         slab + static_cast<size_t>(g + half) * slen,
                                                         tw16, half_bytes);
                    }
                }
            } else {
                const Tower32Twiddle tw32 = make_tower32_twiddle(hj, impl->alpha, impl->beta);
                for (uint32_t t = 0u; t < 16u; ++t) {
                    uint8_t* slab = tile_slabs[t];
                    for (uint32_t g = 0u; g < q; g += step) {
                        impl->kt->tower32_r2_fwd_lo_only(slab + static_cast<size_t>(g) * slen,
                                                         slab + static_cast<size_t>(g + half) * slen,
                                                         tw32, half_bytes);
                    }
                }
            }
        }
    }

#if defined(__GNUC__) || defined(__clang__)
    __attribute__((aligned(64)))
#endif
    static CHEETAH_NOINLINE bool accum_stack_lch_1pass_chunk_t16(const Impl* impl,
                                                                 const PreparedPayload* p,
                                                                 const uint8_t* em,
                                                                 uint8_t* const* shards,
                                                                 size_t c_off,
                                                                 size_t clen) noexcept {
        constexpr uint32_t T = 16u;
        constexpr uint32_t t_dim = 4u;
        constexpr size_t kLeafStep = 256u;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();
        const bool use_pure_gf8_256 =
            (impl->kt->loc_ops == nullptr && impl->pure_gf8_st0_lo256 &&
             impl->kt->sub_r4_inv_from_ptrs != nullptr);
        const bool use_gfni_ds =
            (!use_pure_gf8_256 && impl->active_ds_ops() != nullptr && impl->pure_gf8_st1_lo512);
        const uint32_t st_begin = use_gfni_ds ? 1u : 0u;
        const uint32_t grp_bits = use_gfni_ds ? 9u : 8u;
        const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
        const r2b32::R2B32LocatorOps* ds_ops = impl->active_ds_ops();

        uint8_t* out_dsts[16];
        for (uint32_t r = 0u; r < T; ++r) {
            out_dsts[r] = shards[p->out_slots[r]] + c_off;
        }

        alignas(64) uint8_t leaf_buf[4096];
        bool out_init = false;
        uint32_t prev_hi_shift = 0u;

        // Fastpath for full 4096 B chunks: store each 256 B tile t in contiguous out_dsts[t] ([16][256 B]),
        // fusing final stage + XOR via apply_gf8_stages_xor_acc (0 xor_mem calls, 0 16-way L1D page conflicts!),
        // then 16x16 transpose 256 B blocks back to [row r][tile t] in-place at the end of the chunk.
        if (clen == size_t{4096u}) {
            for (uint32_t b_idx = 1u; b_idx < num_blocks; ++b_idx) {
                const uint32_t pos = (b_idx - 1u) * T;
                if (pos >= bulk_k) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const bool clean = (take == T && dirty[b_idx] == 0u);
                uint32_t lp = take;
                if (!clean) {
                    lp = 0u;
                    for (uint32_t i = take; i > 0u; --i) {
                        if (em[pos + i - 1u] == 0u) { lp = i; break; }
                    }
                }
                if (lp == 0u) continue;

                const uint32_t blk_shift = b_idx * T;
                const uint32_t lo = blk_shift & lo_mask;
                const uint32_t cur_hi_shift = blk_shift & ~lo_mask;
                if (out_init && cur_hi_shift != prev_hi_shift) {
                    apply_deferred_shear_diff_slabs16(impl, out_dsts, st_begin,
                                                      prev_hi_shift, cur_hi_shift);
                    prev_hi_shift = cur_hi_shift;
                } else if (!out_init) {
                    prev_hi_shift = cur_hi_shift;
                }

                if (use_pure_gf8_256 && clean) {
                    const uint8_t w02_0 = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 0u));
                    const uint8_t w01_0 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 0u));
                    const uint8_t w23_0 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 2u));
                    const uint8_t w02_4 = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 4u));
                    const uint8_t w01_4 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 4u));
                    const uint8_t w23_4 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 6u));
                    const uint8_t w02_8 = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 8u));
                    const uint8_t w01_8 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 8u));
                    const uint8_t w23_8 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 10u));
                    const uint8_t w02_c = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 12u));
                    const uint8_t w01_c = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 12u));
                    const uint8_t w23_c = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 14u));
                    const uint8_t st2_w02 = static_cast<uint8_t>(impl->twiddle_raw(3u, lo));
                    const uint8_t st2_w01 = static_cast<uint8_t>(impl->twiddle_raw(2u, lo));
                    const uint8_t st2_w23 = static_cast<uint8_t>(impl->twiddle_raw(2u, lo + 8u));
                    constexpr size_t kQStep = 4u * kLeafStep;
                    const auto* sbase = reinterpret_cast<const uint8_t* const*>(shards + pos);
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        const size_t cur_off = c_off + static_cast<size_t>(t) * kLeafStep;
                        uint8_t* work = out_init ? leaf_buf : out_dsts[t];
                        impl->kt->sub_r4_inv_from_ptrs(work + 0u * kLeafStep, kLeafStep, sbase + 0u, cur_off, kLeafStep, w02_0, w01_0, w23_0);
                        impl->kt->sub_r4_inv_from_ptrs(work + 4u * kLeafStep, kLeafStep, sbase + 4u, cur_off, kLeafStep, w02_4, w01_4, w23_4);
                        impl->kt->sub_r4_inv_from_ptrs(work + 8u * kLeafStep, kLeafStep, sbase + 8u, cur_off, kLeafStep, w02_8, w01_8, w23_8);
                        impl->kt->sub_r4_inv_from_ptrs(work + 12u * kLeafStep, kLeafStep, sbase + 12u, cur_off, kLeafStep, w02_c, w01_c, w23_c);
                        if (!out_init) {
                            uint8_t* p0 = out_dsts[t];
                            impl->kt->sub_r4_inv(p0, p0 + kQStep, p0 + 2u * kQStep, p0 + 3u * kQStep,
                                                 st2_w02, st2_w01, st2_w23, kQStep);
                        } else {
                            impl->kt->sub_r4_inv_xor_acc(out_dsts[t], leaf_buf, kQStep,
                                                         st2_w02, st2_w01, st2_w23, kQStep);
                        }
                    }
                } else if (use_gfni_ds && clean) {
                    const r2b32::LinTw32 tw0 =
                        impl->make_lin_tw32_fast(impl->twiddle_raw(0u, blk_shift));
                    const uint8_t tw7[7] = {
                        static_cast<uint8_t>(impl->twiddle_raw(3u, lo)),
                        static_cast<uint8_t>(impl->twiddle_raw(2u, lo)),
                        static_cast<uint8_t>(impl->twiddle_raw(2u, lo + 8u)),
                        static_cast<uint8_t>(impl->twiddle_raw(1u, lo)),
                        static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 4u)),
                        static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 8u)),
                        static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 12u)),
                    };
                    constexpr size_t kEighthStep = 2u * kLeafStep;
                    const auto* sbase = reinterpret_cast<const uint8_t* const*>(shards + pos);
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        const size_t cur_off = c_off + static_cast<size_t>(t) * kLeafStep;
                        uint8_t* work = out_init ? leaf_buf : out_dsts[t];
                        ds_ops->tower32_st0_inv_from_ptrs(work, T, kLeafStep, sbase, cur_off,
                                                          tw0, impl->tw32_diff_lin[0]);
                        if (!out_init) {
                            ds_ops->sub_r8_rows(out_dsts[t], kEighthStep, 2u, kLeafStep, tw7, false);
                        } else {
                            impl->kt->sub_r8_inv_xor_acc(out_dsts[t], leaf_buf, kEighthStep, tw7, kEighthStep);
                        }
                    }
                } else {
                    for (uint32_t t = 0u; t < 16u; ++t) {
                        const size_t cur_off = c_off + static_cast<size_t>(t) * kLeafStep;
                        uint8_t* work = out_init ? leaf_buf : out_dsts[t];
                        for (uint32_t i = 0u; i < lp; ++i) {
                            uint8_t* dst = work + static_cast<size_t>(i) * kLeafStep;
                            if (em[pos + i] != 0u) std::memset(dst, 0, kLeafStep);
                            else impl->kt->copy_mem(dst, shards[pos + i] + cur_off, kLeafStep);
                        }
                        if (lp < T) {
                            std::memset(work + static_cast<size_t>(lp) * kLeafStep, 0,
                                        static_cast<size_t>(T - lp) * kLeafStep);
                        }
                        if (st_begin == 0u) {
                            if (!out_init) impl->apply_gf8_stages(out_dsts[t], 0u, t_dim, lo, kLeafStep);
                            else impl->apply_gf8_stages_xor_acc(out_dsts[t], leaf_buf, 0u, t_dim, lo, kLeafStep);
                        } else {
                            impl->apply_inv_stage_exact(work, 0u, T, blk_shift, kLeafStep);
                            if (!out_init) impl->apply_gf8_stages(out_dsts[t], 1u, t_dim, lo, kLeafStep);
                            else impl->apply_gf8_stages_xor_acc(out_dsts[t], leaf_buf, 1u, t_dim, lo, kLeafStep);
                        }
                    }
                }
                out_init = true;
            }

            if (out_init) {
                if (prev_hi_shift != 0u) {
                    apply_deferred_shear_diff_slabs16(impl, out_dsts, st_begin, prev_hi_shift, 0u);
                }
                for (uint32_t t = 0u; t < 16u; ++t) {
                    for (uint32_t r = t + 1u; r < 16u; ++r) {
                        uint8_t* p_tr = out_dsts[t] + static_cast<size_t>(r) * kLeafStep;
                        uint8_t* p_rt = out_dsts[r] + static_cast<size_t>(t) * kLeafStep;
                        std::memcpy(leaf_buf, p_tr, kLeafStep);
                        std::memcpy(p_tr, p_rt, kLeafStep);
                        std::memcpy(p_rt, leaf_buf, kLeafStep);
                    }
                }
            }
            return out_init;
        }

        for (uint32_t b_idx = 1u; b_idx < num_blocks; ++b_idx) {
            const uint32_t pos = (b_idx - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            const bool clean = (take == T && dirty[b_idx] == 0u);
            uint32_t lp = take;
            if (!clean) {
                lp = 0u;
                for (uint32_t i = take; i > 0u; --i) {
                    if (em[pos + i - 1u] == 0u) { lp = i; break; }
                }
            }
            if (lp == 0u) continue;

            const uint32_t blk_shift = b_idx * T;
            const uint32_t lo = blk_shift & lo_mask;
            const uint32_t cur_hi_shift = blk_shift & ~lo_mask;
            if (out_init && cur_hi_shift != prev_hi_shift) {
                apply_deferred_shear_diff_ptrs(impl, out_dsts, st_begin, t_dim,
                                               prev_hi_shift, cur_hi_shift, clen);
                prev_hi_shift = cur_hi_shift;
            } else if (!out_init) {
                prev_hi_shift = cur_hi_shift;
            }

            if (use_pure_gf8_256 && clean) {
                const uint8_t w02_0 = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 0u));
                const uint8_t w01_0 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 0u));
                const uint8_t w23_0 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 2u));
                const uint8_t w02_4 = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 4u));
                const uint8_t w01_4 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 4u));
                const uint8_t w23_4 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 6u));
                const uint8_t w02_8 = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 8u));
                const uint8_t w01_8 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 8u));
                const uint8_t w23_8 = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 10u));
                const uint8_t w02_c = static_cast<uint8_t>(impl->twiddle_raw(1u, lo + 12u));
                const uint8_t w01_c = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 12u));
                const uint8_t w23_c = static_cast<uint8_t>(impl->twiddle_raw(0u, lo + 14u));
                const auto* sbase = reinterpret_cast<const uint8_t* const*>(shards + pos);
                for (size_t bsub = 0u; bsub < clen; bsub += kLeafStep) {
                    const size_t slen = std::min<size_t>(kLeafStep, clen - bsub);
                    const size_t cur_off = c_off + bsub;
                    impl->kt->sub_r4_inv_from_ptrs(leaf_buf + 0u * slen, slen, sbase + 0u, cur_off, slen, w02_0, w01_0, w23_0);
                    impl->kt->sub_r4_inv_from_ptrs(leaf_buf + 4u * slen, slen, sbase + 4u, cur_off, slen, w02_4, w01_4, w23_4);
                    impl->kt->sub_r4_inv_from_ptrs(leaf_buf + 8u * slen, slen, sbase + 8u, cur_off, slen, w02_8, w01_8, w23_8);
                    impl->kt->sub_r4_inv_from_ptrs(leaf_buf + 12u * slen, slen, sbase + 12u, cur_off, slen, w02_c, w01_c, w23_c);
                    impl->apply_gf8_stages(leaf_buf, 2u, t_dim, lo, slen);
                    for (uint32_t r = 0u; r < T; ++r) {
                        uint8_t* dst_r = out_dsts[r] + bsub;
                        const uint8_t* src_r = leaf_buf + static_cast<size_t>(r) * slen;
                        if (!out_init) impl->kt->copy_mem(dst_r, src_r, slen);
                        else impl->kt->xor_mem(dst_r, src_r, slen);
                    }
                }
            } else if (use_gfni_ds && clean) {
                const r2b32::LinTw32 tw0 =
                    impl->make_lin_tw32_fast(impl->twiddle_raw(0u, blk_shift));
                const auto* sbase = reinterpret_cast<const uint8_t* const*>(shards + pos);
                for (size_t bsub = 0u; bsub < clen; bsub += kLeafStep) {
                    const size_t slen = std::min<size_t>(kLeafStep, clen - bsub);
                    const size_t cur_off = c_off + bsub;
                    ds_ops->tower32_st0_inv_from_ptrs(leaf_buf, T, slen, sbase, cur_off,
                                                      tw0, impl->tw32_diff_lin[0]);
                    impl->apply_gf8_stages(leaf_buf, 1u, t_dim, lo, slen);
                    for (uint32_t r = 0u; r < T; ++r) {
                        uint8_t* dst_r = out_dsts[r] + bsub;
                        const uint8_t* src_r = leaf_buf + static_cast<size_t>(r) * slen;
                        if (!out_init) impl->kt->copy_mem(dst_r, src_r, slen);
                        else impl->kt->xor_mem(dst_r, src_r, slen);
                    }
                }
            } else {
                for (size_t bsub = 0u; bsub < clen; bsub += kLeafStep) {
                    const size_t slen = std::min<size_t>(kLeafStep, clen - bsub);
                    const size_t cur_off = c_off + bsub;
                    for (uint32_t i = 0u; i < lp; ++i) {
                        uint8_t* dst = leaf_buf + static_cast<size_t>(i) * slen;
                        if (em[pos + i] != 0u) std::memset(dst, 0, slen);
                        else impl->kt->copy_mem(dst, shards[pos + i] + cur_off, slen);
                    }
                    if (lp < T) {
                        std::memset(leaf_buf + static_cast<size_t>(lp) * slen, 0,
                                    static_cast<size_t>(T - lp) * slen);
                    }
                    if (st_begin == 0u) {
                        impl->apply_gf8_stages(leaf_buf, 0u, t_dim, lo, slen);
                    } else {
                        impl->apply_inv_stage_exact(leaf_buf, 0u, T, blk_shift, slen);
                        impl->apply_gf8_stages(leaf_buf, 1u, t_dim, lo, slen);
                    }
                    for (uint32_t r = 0u; r < T; ++r) {
                        uint8_t* dst_r = out_dsts[r] + bsub;
                        const uint8_t* src_r = leaf_buf + static_cast<size_t>(r) * slen;
                        if (!out_init) impl->kt->copy_mem(dst_r, src_r, slen);
                        else impl->kt->xor_mem(dst_r, src_r, slen);
                    }
                }
            }
            out_init = true;
        }

        if (out_init && prev_hi_shift != 0u) {
            apply_deferred_shear_diff_ptrs(impl, out_dsts, st_begin, t_dim,
                                           prev_hi_shift, 0u, clen);
        }
        return out_init;
    }

    static inline bool accum_stack_lch_1pass_chunk(const Impl* impl,
                                                   const PreparedPayload* p,
                                                   const uint8_t* em,
                                                   uint8_t* const* shards,
                                                   size_t c_off,
                                                   size_t clen,
                                                   size_t b_leaf) noexcept {
        if (impl->T <= 8u) {
            return accum_stack_lch_1pass_chunk_le8(impl, p, em, shards, c_off, clen, b_leaf);
        }
        return accum_stack_lch_1pass_chunk_t16(impl, p, em, shards, c_off, clen);
    }

    static CHEETAH_NOINLINE void finish_stack_lch_1pass_chunk(const Impl* impl,
                                                              const PreparedPayload* p,
                                                              const uint8_t* em,
                                                              DecodeMode mode,
                                                              uint8_t* const* shards,
                                                              size_t c_off,
                                                              size_t clen,
                                                              size_t b_leaf,
                                                              bool acc_init) noexcept {
        const uint32_t T = impl->T;
        alignas(64) uint8_t blk_t[2048];
        for (size_t sub = 0u; sub < clen; sub += b_leaf) {
            const size_t slen = std::min<size_t>(b_leaf, clen - sub);
            const size_t cur_off = c_off + sub;
            if (!acc_init) {
                std::memset(blk_t, 0, static_cast<size_t>(T) * slen);
            } else {
                for (uint32_t r = 0u; r < T; ++r) {
                    impl->kt->copy_mem(blk_t + static_cast<size_t>(r) * slen,
                                       shards[p->out_slots[r]] + cur_off, slen);
                }
            }
            finish_stack_lch_strip_bulk(impl, p, em, mode, shards, blk_t, nullptr, cur_off, slen);
        }
    }

    // Strict 0 B-workspace 1-STLB-pass mode when out_cnt == T <= 16 and outputs are pairwise disjoint.
    static CHEETAH_NOINLINE void run_stack_lch_1pass(const Impl* impl,
                                                     const PreparedPayload* p,
                                                     const uint8_t* em,
                                                     DecodeMode mode,
                                                     uint8_t* const* shards,
                                                     size_t off_b,
                                                     size_t slice_len) noexcept {
        const uint32_t T = impl->T;
        const size_t slab_cap = (T <= 8u) ? size_t{1024u} : size_t{2048u};
        const size_t b_leaf = std::min<size_t>(slice_len, (slab_cap / T) & ~size_t{127u});
        for (size_t chunk = 0u; chunk < slice_len; chunk += size_t{4096u}) {
            const size_t clen = std::min<size_t>(size_t{4096u}, slice_len - chunk);
            const size_t c_off = off_b + chunk;
            const bool acc_init =
                accum_stack_lch_1pass_chunk(impl, p, em, shards, c_off, clen, b_leaf);
            finish_stack_lch_1pass_chunk(impl, p, em, mode, shards, c_off, clen, b_leaf, acc_init);
        }
    }

    static CHEETAH_NOINLINE void accum_stack_lch_le8_strip(const Impl* impl,
                                                           const PreparedPayload* p,
                                                           const uint8_t* em,
                                                           uint8_t* const* shards,
                                                           size_t cur_off,
                                                           size_t slen,
                                                           uint8_t* acc_syn) noexcept {
        const uint32_t T = impl->T;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();
        const bool use_pure_gf8_256 =
            (impl->kt->loc_ops == nullptr && impl->pure_gf8_st0_lo256 &&
             impl->kt->sub_r4_inv_from_ptrs != nullptr);
        const bool use_gfni_ds =
            (!use_pure_gf8_256 && impl->active_ds_ops() != nullptr &&
             ((impl->t_dim == 2u && impl->pure_gf8_st0_lo256) ||
              (impl->t_dim >= 3u && impl->t_dim <= 5u && impl->pure_gf8_st1_lo512)));
        const uint32_t st_begin = (use_gfni_ds && impl->t_dim >= 3u) ? 1u : 0u;
        const uint32_t grp_bits = (st_begin == 1u) ? 9u : 8u;
        const uint32_t blks_per_grp = uint32_t{1} << (grp_bits - impl->t_dim);

        alignas(64) uint8_t blk_t[1024];
        alignas(64) uint8_t leaf_buf[1024];
        const size_t t_slen = static_cast<size_t>(T) * slen;
        bool acc_init = false;
        uint32_t blk = 1u;
        while (blk < num_blocks) {
            const uint32_t pos0 = (blk - 1u) * T;
            if (pos0 >= bulk_k) break;
            const uint32_t cur_hi = (blk * T) >> grp_bits;
            uint32_t blk_end = blk + 1u;
            while (blk_end < num_blocks && (blk_end - blk) < blks_per_grp) {
                const uint32_t pb = (blk_end - 1u) * T;
                if (pb >= bulk_k) break;
                if (((blk_end * T) >> grp_bits) != cur_hi) break;
                ++blk_end;
            }
            const uint32_t g_cnt = blk_end - blk;
            uint8_t blk_last_pres[64];
            uint64_t blk_clean_mask = 0u;
            bool grp_active = false;
            for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                const uint32_t b_idx = blk + gi;
                const uint32_t pos = (b_idx - 1u) * T;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const bool clean = (take == T && dirty[b_idx] == 0u);
                uint32_t lp = take;
                if (!clean) {
                    lp = 0u;
                    for (uint32_t i = take; i > 0u; --i) {
                        if (em[pos + i - 1u] == 0u) { lp = i; break; }
                    }
                }
                blk_last_pres[gi] = static_cast<uint8_t>(lp);
                if (clean) blk_clean_mask |= (uint64_t{1u} << gi);
                if (lp > 0u) grp_active = true;
            }
            const StackLchGrpArgs ga{
                impl, em, shards, blk_last_pres, blk_clean_mask, blk_t, leaf_buf,
                cur_off, slen, blk, g_cnt, st_begin, grp_bits, cur_hi,
                use_pure_gf8_256, use_gfni_ds
            };
            if (grp_active && accum_stack_lch_group_packed(ga)) {
                if (!acc_init) {
                    impl->kt->copy_mem(acc_syn, blk_t, t_slen);
                    acc_init = true;
                } else {
                    impl->kt->xor_mem(acc_syn, blk_t, t_slen);
                }
            }
            blk = blk_end;
        }
        if (!acc_init) std::memset(acc_syn, 0, t_slen);
    }

    static CHEETAH_NOINLINE void run_stack_lch_strip_le8(const Impl* impl,
                                                         const PreparedPayload* p,
                                                         const uint8_t* em,
                                                         DecodeMode mode,
                                                         uint8_t* const* shards,
                                                         size_t off_b,
                                                         size_t slice_len) noexcept {
        const uint32_t T = impl->T;
        alignas(64) uint8_t acc_syn[1024];
        const size_t b_strip = std::min<size_t>(slice_len, (size_t{1024u} / T) & ~size_t{127u});
        for (size_t s_off = 0u; s_off < slice_len; s_off += b_strip) {
            const size_t slen = std::min<size_t>(b_strip, slice_len - s_off);
            const size_t cur_off = off_b + s_off;
            accum_stack_lch_le8_strip(impl, p, em, shards, cur_off, slen, acc_syn);
            finish_stack_lch_strip_bulk(impl, p, em, mode, shards, acc_syn, nullptr, cur_off, slen);
        }
    }

    static CHEETAH_NOINLINE void accum_stack_lch_t16_strip(const Impl* impl,
                                                           const PreparedPayload* p,
                                                           const uint8_t* em,
                                                           uint8_t* const* shards,
                                                           size_t cur_off,
                                                           uint8_t* acc_syn) noexcept {
        const uint32_t T = impl->T;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();
        const bool use_pure_gf8_256 =
            (impl->kt->loc_ops == nullptr && impl->pure_gf8_st0_lo256 &&
             impl->kt->sub_r4_inv_from_ptrs != nullptr);
        const bool use_gfni_ds =
            (!use_pure_gf8_256 && impl->active_ds_ops() != nullptr &&
             (impl->t_dim >= 3u && impl->t_dim <= 5u && impl->pure_gf8_st1_lo512));
        const uint32_t st_begin = use_gfni_ds ? 1u : 0u;
        const uint32_t grp_bits = (st_begin == 1u) ? 9u : 8u;

        alignas(16) uint8_t blk_t[2048];
        bool acc_init = false;
        for (uint32_t b_idx = 1u; b_idx < num_blocks; ++b_idx) {
            const uint32_t pos = (b_idx - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            const bool clean = (take == T && dirty[b_idx] == 0u);
            uint32_t lp = take;
            if (!clean) {
                lp = 0u;
                for (uint32_t i = take; i > 0u; --i) {
                    if (em[pos + i - 1u] == 0u) { lp = i; break; }
                }
            }
            if (lp == 0u) continue;
            const uint32_t t_dim = impl->t_dim;
            const uint32_t lo_mask = (uint32_t{1} << grp_bits) - 1u;
            const uint32_t blk_shift = b_idx * T;
            const uint32_t lo = blk_shift & lo_mask;
            const uint32_t cur_hi = blk_shift >> grp_bits;
            uint8_t* target = acc_init ? blk_t : acc_syn;
            if (use_pure_gf8_256) {
                impl->apply_gf8_block_from_ptrs(
                    target, nullptr, false, t_dim, lo,
                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                    clean ? nullptr : (em + pos), take, cur_off, size_t{128u});
            } else if (use_gfni_ds && clean) {
                const uint32_t st0_shift = (st_begin == 0u) ? lo : blk_shift;
                const r2b32::LinTw32 tw0 = impl->make_lin_tw32_fast(impl->twiddle_raw(0u, st0_shift));
                impl->active_ds_ops()->tower32_st0_inv_from_ptrs(
                    target, T, size_t{128u},
                    reinterpret_cast<const uint8_t* const*>(shards + pos),
                    cur_off, tw0, impl->tw32_diff_lin[0]);
                impl->apply_gf8_stages(target, 1u, t_dim, lo, size_t{128u});
            } else {
                for (uint32_t i = 0u; i < lp; ++i) {
                    uint8_t* dst = target + static_cast<size_t>(i) * size_t{128u};
                    if (em[pos + i] != 0u) std::memset(dst, 0, size_t{128u});
                    else impl->kt->copy_mem(dst, shards[pos + i] + cur_off, size_t{128u});
                }
                if (lp < T) {
                    std::memset(target + static_cast<size_t>(lp) * size_t{128u}, 0,
                                static_cast<size_t>(T - lp) * size_t{128u});
                }
                if (st_begin == 0u) {
                    impl->apply_gf8_stages(target, 0u, t_dim, lo, size_t{128u});
                } else {
                    impl->apply_inv_stage_exact(target, 0u, T, blk_shift, size_t{128u});
                    impl->apply_gf8_stages(target, 1u, t_dim, lo, size_t{128u});
                }
            }
            impl->apply_deferred_shear(target, st_begin, t_dim, cur_hi << grp_bits, size_t{128u});
            if (!acc_init) acc_init = true;
            else impl->kt->xor_mem(acc_syn, blk_t, size_t{2048u});
        }
        if (!acc_init) std::memset(acc_syn, 0, size_t{2048u});
    }

    static CHEETAH_NOINLINE void run_stack_lch_strip_t16(const Impl* impl,
                                                         const PreparedPayload* p,
                                                         const uint8_t* em,
                                                         DecodeMode mode,
                                                         uint8_t* const* shards,
                                                         size_t off_b,
                                                         size_t slice_len) noexcept {
        alignas(16) uint8_t acc_syn[2048];
        for (size_t s_off = 0u; s_off < slice_len; s_off += size_t{128u}) {
            const size_t cur_off = off_b + s_off;
            accum_stack_lch_t16_strip(impl, p, em, shards, cur_off, acc_syn);
            finish_stack_lch_strip_bulk(impl, p, em, mode, shards, acc_syn, nullptr,
                                        cur_off, size_t{128u});
        }
    }

    static inline void run_stack_lch_strip(const Impl* impl,
                                           const PreparedPayload* p,
                                           const uint8_t* em,
                                           DecodeMode mode,
                                           uint8_t* const* shards,
                                           size_t off_b,
                                           size_t slice_len) noexcept {
        if (impl->T <= 8u) {
            run_stack_lch_strip_le8(impl, p, em, mode, shards, off_b, slice_len);
        } else {
            run_stack_lch_strip_t16(impl, p, em, mode, shards, off_b, slice_len);
        }
    }

    static CHEETAH_NOINLINE void accum_stack_lch_tail64_into(const Impl* impl,
                                                             const PreparedPayload* p,
                                                             const uint8_t* em,
                                                             uint8_t* const* shards,
                                                             size_t tail_off,
                                                             uint8_t* acc_syn) noexcept {
        const uint32_t T = impl->T;
        const uint32_t t_dim = impl->t_dim;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const uint32_t blks_per_grp = uint32_t{256u} >> t_dim;
        const size_t slab128 = static_cast<size_t>(T) * size_t{128u};
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();

        alignas(64) uint8_t blk_t[2048];
        uint8_t* const grp_t = blk_t + size_t{1024u};

        bool acc_init = false;
        uint32_t blk = 1u;
        while (blk < num_blocks) {
            const uint32_t pos0 = (blk - 1u) * T;
            if (pos0 >= bulk_k) break;
            const uint32_t cur_hi = (blk * T) >> 8u;
            uint32_t blk_end = blk + 1u;
            while (blk_end < num_blocks && (blk_end - blk) < blks_per_grp) {
                const uint32_t pb = (blk_end - 1u) * T;
                if (pb >= bulk_k) break;
                if (((blk_end * T) >> 8u) != cur_hi) break;
                ++blk_end;
            }
            bool hi_init = false;
            for (uint32_t b_idx = blk; b_idx < blk_end; ++b_idx) {
                const uint32_t pos = (b_idx - 1u) * T;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                const bool clean = (take == T && dirty[b_idx] == 0u);
                uint32_t lp = take;
                if (!clean) {
                    lp = 0u;
                    for (uint32_t i = take; i > 0u; --i) {
                        if (em[pos + i - 1u] == 0u) { lp = i; break; }
                    }
                }
                if (lp == 0u) continue;
                const uint32_t lo = (b_idx * T) & 255u;
                uint8_t* dst64 = hi_init ? grp_t : blk_t;
                for (uint32_t i = 0u; i < lp; ++i) {
                    uint8_t* dst = dst64 + static_cast<size_t>(i) * size_t{64u};
                    if (!clean && em[pos + i] != 0u) std::memset(dst, 0, size_t{64u});
                    else std::memcpy(dst, shards[pos + i] + tail_off, size_t{64u});
                }
                if (lp < T) {
                    std::memset(dst64 + static_cast<size_t>(lp) * size_t{64u}, 0,
                                static_cast<size_t>(T - lp) * size_t{64u});
                }
                if (!hi_init) {
                    impl->apply_gf8_stages(blk_t, 0u, t_dim, lo, size_t{64u});
                    hi_init = true;
                } else {
                    impl->apply_gf8_stages_xor_acc(blk_t, grp_t, 0u, t_dim, lo, size_t{64u});
                }
            }
            if (hi_init) {
                for (uint32_t r = T - 1u; r > 0u; --r) {
                    pad_64_to_128(blk_t + static_cast<size_t>(r) * size_t{128u},
                                  blk_t + static_cast<size_t>(r) * size_t{64u});
                }
                uint8_t row0_64[64];
                std::memcpy(row0_64, blk_t, size_t{64u});
                pad_64_to_128(blk_t, row0_64);
                if (cur_hi != 0u) {
                    impl->apply_deferred_shear(blk_t, 0u, t_dim, cur_hi << 8u, size_t{128u});
                }
                if (!acc_init) {
                    impl->kt->copy_mem(acc_syn, blk_t, slab128);
                    acc_init = true;
                } else {
                    impl->kt->xor_mem(acc_syn, blk_t, slab128);
                }
            }
            blk = blk_end;
        }
        if (!acc_init) std::memset(acc_syn, 0, slab128);
    }

    static CHEETAH_NOINLINE void run_stack_lch_tail64(const Impl* impl,
                                                      const PreparedPayload* p,
                                                      const uint8_t* em,
                                                      DecodeMode mode,
                                                      uint8_t* const* shards,
                                                      size_t tail_off) noexcept {
        alignas(64) uint8_t acc_syn[2048];
        accum_stack_lch_tail64_into(impl, p, em, shards, tail_off, acc_syn);
        finish_stack_lch_strip_tail(impl, p, em, mode, shards, acc_syn, tail_off, size_t{64u});
    }

    static CHEETAH_NOINLINE void accum_stack_lch_tail_gen_into(const Impl* impl,
                                                               const PreparedPayload* p,
                                                               const uint8_t* em,
                                                               uint8_t* const* shards,
                                                               size_t tail_off,
                                                               size_t tail_len,
                                                               uint8_t* acc_syn) noexcept {
        const uint32_t T = impl->T;
        const uint32_t t_dim = impl->t_dim;
        const uint32_t bulk_k = impl->bulk_k;
        const uint32_t num_blocks = static_cast<uint32_t>(p->stack_lch_blk_dirty.size());
        const size_t slab128 = static_cast<size_t>(T) * size_t{128u};
        const uint8_t* dirty = p->stack_lch_blk_dirty.data();

        alignas(64) uint8_t blk_t[2048];
        bool acc_init = false;
        for (uint32_t b_idx = 1u; b_idx < num_blocks; ++b_idx) {
            if (p->stack_lch_single_blk && b_idx == p->stack_lch_erased_blk) continue;
            const uint32_t pos = (b_idx - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
            const bool clean = (take == T && dirty[b_idx] == 0u);
            uint32_t lp = take;
            if (!clean) {
                lp = 0u;
                for (uint32_t i = take; i > 0u; --i) {
                    if (em[pos + i - 1u] == 0u) { lp = i; break; }
                }
            }
            if (lp == 0u) continue;
            uint8_t* dst128 = acc_init ? blk_t : acc_syn;
            for (uint32_t i = 0u; i < lp; ++i) {
                uint8_t* dst = dst128 + static_cast<size_t>(i) * size_t{128u};
                if (!clean && em[pos + i] != 0u) std::memset(dst, 0, size_t{128u});
                else pad_tail_to_128(dst, shards[pos + i] + tail_off, tail_len);
            }
            if (lp < T) {
                std::memset(dst128 + static_cast<size_t>(lp) * size_t{128u}, 0,
                            static_cast<size_t>(T - lp) * size_t{128u});
            }
            for (uint32_t st = 0u; st < t_dim; ++st) {
                impl->apply_inv_stage_exact(dst128, st, T, b_idx * T, size_t{128u});
            }
            if (!acc_init) {
                acc_init = true;
            } else {
                impl->kt->xor_mem(acc_syn, blk_t, slab128);
            }
        }
        if (!acc_init) std::memset(acc_syn, 0, slab128);
    }

    static CHEETAH_NOINLINE void run_stack_lch_tail_gen(const Impl* impl,
                                                        const PreparedPayload* p,
                                                        const uint8_t* em,
                                                        DecodeMode mode,
                                                        uint8_t* const* shards,
                                                        size_t tail_off,
                                                        size_t tail_len) noexcept {
        alignas(64) uint8_t acc_syn[2048];
        accum_stack_lch_tail_gen_into(impl, p, em, shards, tail_off, tail_len, acc_syn);
        finish_stack_lch_strip_tail(impl, p, em, mode, shards, acc_syn, tail_off, tail_len);
    }

    static CHEETAH_NOINLINE void run_single_xor_range(const Impl* impl,
                                                      const PreparedPayload* p,
                                                      uint8_t* const* shards,
                                                      size_t sb,
                                                      size_t se,
                                                      size_t off,
                                                      size_t len,
                                                      uint8_t* dst) noexcept {
        constexpr uint32_t kBatch = 32u;
        const uint8_t* srcs[kBatch]{};
        bool fb = true;
        for (size_t pos = sb; pos < se; ) {
            const uint32_t cnt = static_cast<uint32_t>(std::min<size_t>(kBatch, se - pos));
            for (uint32_t i = 0u; i < cnt; ++i) srcs[i] = shards[p->xor_slots[pos + i]] + off;
            impl->accum_xor_batch(dst, srcs, cnt, len, fb);
            fb = false;
            pos += cnt;
        }
        if (fb) std::memset(dst, 0, len);
    }

    static CHEETAH_NOINLINE void run_prepared_full_tile_direct(const Impl* impl,
                                                              const PreparedPayload* p,
                                                              uint8_t* const* shards,
                                                              uint32_t n_threads,
                                                              size_t n16,
                                                              size_t n32,
                                                              size_t off,
                                                              size_t len,
                                                              uint8_t* stag) noexcept {
        uint8_t* dst_t[16]{};
        for (uint32_t d = 0u; d < p->out_cnt; ++d) dst_t[d] = shards[p->out_slots[d]] + off;
        if (run_prepared_slice_core(impl, p, shards, n_threads, 0u, n16, 0u, n32, true,
                                    off, len, dst_t, stag, nullptr)) {
            if (stag != nullptr) {
                const uint8_t* stag_ptrs[16]{};
                for (uint32_t r = 0u; r < p->e; ++r) {
                    stag_ptrs[r] = stag + size_t{64u} + static_cast<size_t>(r) * (len + size_t{128u});
                }
                impl->apply_gf32_matrix_tile(p->out_cnt, p->e, dst_t, stag_ptrs, p->inv_mat, len);
            } else {
                impl->apply_gf32_matrix_inplace(
                    p->out_cnt, p->e, dst_t, reinterpret_cast<const uint8_t* const*>(dst_t),
                    p->inv_mat, len);
            }
        }
    }

    static CHEETAH_NOINLINE void run_prepared_full_tile(const Impl* impl,
                                                       const PreparedPayload* p,
                                                       uint8_t* const* shards,
                                                       uint32_t n_threads,
                                                       bool need_extra_stack,
                                                       size_t off,
                                                       size_t len,
                                                       uint8_t* stag) noexcept {
        const size_t n16 = p->sub16_slots.size();
        const size_t n32 = p->hi32_slots.size();
        if (need_extra_stack && stag == nullptr) {
            run_prepared_slice_with_extra(impl, p, shards, n_threads, 0u, n16, 0u, n32, true,
                                          off, len, nullptr, 0u);
        } else {
            run_prepared_full_tile_direct(impl, p, shards, n_threads, n16, n32, off, len, stag);
        }
    }

    static CHEETAH_NOINLINE void run_prepared_worker_part_direct(const Impl* impl,
                                                                const PreparedPayload* p,
                                                                uint8_t* const* shards,
                                                                uint32_t n_threads,
                                                                size_t b16,
                                                                size_t e16,
                                                                size_t b32,
                                                                size_t e32,
                                                                bool include_q,
                                                                size_t off,
                                                                size_t len,
                                                                uint8_t* priv,
                                                                size_t slot_stride) noexcept {
        uint8_t* pdst[16]{};
        for (uint32_t d = 0u; d < p->out_cnt; ++d) pdst[d] = priv + d * slot_stride;
        if (run_prepared_slice_core(impl, p, shards, n_threads, b16, e16, b32, e32,
                                    include_q, off, len, pdst, nullptr, nullptr)) {
            impl->apply_gf32_matrix_inplace(
                p->out_cnt, p->e, pdst, reinterpret_cast<const uint8_t* const*>(pdst),
                p->inv_mat, len);
        }
    }

    static CHEETAH_NOINLINE void run_prepared_worker_part(const Impl* impl,
                                                         const PreparedPayload* p,
                                                         uint8_t* const* shards,
                                                         uint32_t n_threads,
                                                         bool need_extra_stack,
                                                         uint8_t* ws_base,
                                                         size_t wid,
                                                         size_t workers,
                                                         size_t off,
                                                         size_t len,
                                                         size_t slot_stride,
                                                         size_t per_worker) noexcept {
        const size_t n16 = p->sub16_slots.size();
        const size_t n32 = p->hi32_slots.size();
        const size_t b16 = (n16 * wid) / workers;
        const size_t e16 = (n16 * (wid + 1u)) / workers;
        const size_t b32 = (n32 * wid) / workers;
        const size_t e32 = (n32 * (wid + 1u)) / workers;
        uint8_t* priv = ws_base + wid * per_worker;
        if (need_extra_stack) {
            run_prepared_slice_with_extra(impl, p, shards, n_threads, b16, e16, b32, e32,
                                          wid == 0u, off, len, priv, slot_stride);
        } else {
            run_prepared_worker_part_direct(impl, p, shards, n_threads, b16, e16, b32, e32,
                                            wid == 0u, off, len, priv, slot_stride);
        }
    }

    static CodecStatus execute_repair_plan_hook(const IErasureCodec* codec,
                                                const void* ctx,
                                                const PreparedRepairPlan& plan,
                                                uint8_t* const* shards,
                                                size_t shard_bytes,
                                                CodecWorkspace& workspace,
                                                PinnedThreadPool* pool) {
        if (!codec || !ctx || !shards || (shard_bytes & size_t(3u)) != 0u) {
            return CodecStatus::InvalidArguments;
        }
        const auto* impl = static_cast<const Impl*>(ctx);
        const auto* p = plan.payload_as<PreparedPayload>();
        if (!p || p->mode == PreparedPayload::Mode::FallbackDecode) {
            return codec->decode(shards, plan.desc.erased_mask.data(), shard_bytes,
                                 workspace, pool, plan.desc.decode_mode);
        }

        const uint8_t* em = plan.desc.erased_mask.data();
        const DecodeMode mode = plan.desc.decode_mode;
        for (uint32_t i = 0u; i < impl->K; ++i) {
            if (!shards[i]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t j = 0u; j < impl->M; ++j) {
            const uint32_t idx = impl->K + j;
            if (em[idx] == 0u || mode == DecodeMode::RecoverAllErased) {
                if (!shards[idx]) return CodecStatus::InvalidArguments;
            }
        }
        if (shard_bytes == 0u || p->mode == PreparedPayload::Mode::ZeroLoss) {
            return CodecStatus::Ok;
        }

        const size_t req_ws = prepared_workspace_bytes_hook(codec, ctx, plan, shard_bytes);
        if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }

        const uint32_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;
        const size_t ws_cap = (workspace.data() != nullptr && is_aligned64(workspace.data()))
                                  ? workspace.capacity_bytes()
                                  : 0u;
        uint8_t* ws_base = (ws_cap > 0u) ? workspace.data() : nullptr;

        if (p->mode == PreparedPayload::Mode::StackLchDeferred) {
            return execute_repair_stack_lch(impl, p, em, mode, shards, shard_bytes,
                                            ws_base, ws_cap, n_threads, pool);
        }

        if (p->mode == PreparedPayload::Mode::SingleXor) {
            return execute_repair_single_xor(impl, p, shards, shard_bytes, ws_base, ws_cap,
                                             n_threads, pool);
        }

        return execute_repair_prepared_bary(impl, p, shards, shard_bytes, ws_base, ws_cap,
                                            n_threads, pool);
    }

    static CHEETAH_NOINLINE CodecStatus execute_repair_single_xor(const Impl* impl,
                                                                 const PreparedPayload* p,
                                                                 uint8_t* const* shards,
                                                                 size_t shard_bytes,
                                                                 uint8_t* ws_base,
                                                                 size_t ws_cap,
                                                                 uint32_t n_threads,
                                                                 PinnedThreadPool* pool) noexcept {
        const uint32_t dst_slot = p->out_slots[0];
        const size_t n_src = p->xor_slots.size();
        size_t tile_bytes = size_t{65536u};
        if (n_threads > 1u && shard_bytes >= size_t{4096u}) {
            const size_t par_tile = std::max<size_t>(
                size_t{4096u}, ((shard_bytes / static_cast<size_t>(n_threads)) & ~size_t(127u)));
            tile_bytes = std::min<size_t>(tile_bytes, par_tile);
        }
        tile_bytes = std::min<size_t>(tile_bytes, shard_bytes);
        const size_t n_tiles = ceil_div_sz(shard_bytes, tile_bytes);
        if (pool != nullptr && !pool->init_valid()) {
            return CodecStatus::InternalError;
        }
        if (n_threads > 1u && n_tiles >= n_threads) {
            if (!r2b32_pool_dispatch_chunks(
                    pool, n_tiles, [&](const ThreadContext&, size_t tb, size_t te_i) noexcept {
                        for (size_t ti = tb; ti < te_i; ++ti) {
                            const size_t off = ti * tile_bytes;
                            const size_t len = std::min<size_t>(tile_bytes, shard_bytes - off);
                            run_single_xor_range(impl, p, shards, 0u, n_src, off, len, shards[dst_slot] + off);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * tile_bytes;
            const size_t len = std::min<size_t>(tile_bytes, shard_bytes - off);
            const size_t slot_stride = (len + size_t{63u}) & ~size_t(63u);
            size_t workers = 1u;
            if (n_threads > 1u && ws_base != nullptr && slot_stride > 0u) {
                workers = std::min<size_t>({
                    static_cast<size_t>(n_threads),
                    ws_cap / slot_stride,
                    n_src / size_t{256u}
                });
            }
            if (workers <= 1u) {
                run_single_xor_range(impl, p, shards, 0u, n_src, off, len, shards[dst_slot] + off);
            } else {
                if (!r2b32_pool_dispatch_chunks(
                        pool, workers, [&](const ThreadContext&, size_t wb, size_t we) noexcept {
                            for (size_t wid = wb; wid < we; ++wid) {
                                const size_t sb = (n_src * wid) / workers;
                                const size_t se = (n_src * (wid + 1u)) / workers;
                                run_single_xor_range(impl, p, shards, sb, se, off, len, ws_base + wid * slot_stride);
                            }
                        })) {
                    return CodecStatus::InternalError;
                }
                uint8_t* dst = shards[dst_slot] + off;
                impl->kt->copy_mem(dst, ws_base, len);
                for (size_t wid = 1u; wid < workers; ++wid) {
                    impl->kt->xor_mem(dst, ws_base + wid * slot_stride, len);
                }
            }
        }
        return CodecStatus::Ok;
    }

    static CHEETAH_NOINLINE CodecStatus execute_repair_stack_lch(const Impl* impl,
                                                                 const PreparedPayload* p,
                                                                 const uint8_t* em,
                                                                 DecodeMode mode,
                                                                 uint8_t* const* shards,
                                                                 size_t shard_bytes,
                                                                 uint8_t* ws_base,
                                                                 size_t ws_cap,
                                                                 uint32_t n_threads,
                                                                 PinnedThreadPool* pool) noexcept {
        if (pool != nullptr && !pool->init_valid()) {
            return CodecStatus::InternalError;
        }
        const size_t full_128 = shard_bytes & ~size_t{127u};
        const size_t tail_len = shard_bytes & size_t{127u};
        if (full_128 > 0u) {
            bool out_distinct = (p->out_cnt == impl->T && impl->T >= 4u && impl->T <= 16u);
            if (out_distinct) {
                for (uint32_t i = 0u; i < impl->T && out_distinct; ++i) {
                    const uintptr_t ai = reinterpret_cast<uintptr_t>(shards[p->out_slots[i]]);
                    for (uint32_t j = i + 1u; j < impl->T; ++j) {
                        const uintptr_t aj = reinterpret_cast<uintptr_t>(shards[p->out_slots[j]]);
                        const uintptr_t diff = (ai >= aj) ? (ai - aj) : (aj - ai);
                        if (diff < shard_bytes) { out_distinct = false; break; }
                    }
                }
            }
            const size_t b_sub_1p =
                (impl->T <= 8u)  ? ((size_t{1024u} / impl->T) & ~size_t{127u})
              : (impl->T <= 16u) ? ((size_t{2048u} / impl->T) & ~size_t{127u})
                                 : size_t{128u};
            const size_t total_128_pkts = full_128 >> 7u;
            const size_t nw = (n_threads > 1u && total_128_pkts > 1u)
                                  ? std::min<size_t>(static_cast<size_t>(n_threads), total_128_pkts)
                                  : size_t{1u};
            const size_t per_w_ws = (ws_base != nullptr) ? ((ws_cap / nw) & ~size_t{63u}) : size_t{0u};
            const size_t min_ws_1p = static_cast<size_t>(2u) * static_cast<size_t>(impl->T) * size_t{512u};
            struct StackLchDispCtx {
                const Impl* impl;
                const PreparedPayload* p;
                const uint8_t* em;
                uint8_t* const* shards;
                uint8_t* ws_base;
                size_t total_128_pkts;
                size_t nw;
                size_t per_w_ws;
                size_t min_ws_1p;
                size_t b_sub_1p;
                DecodeMode mode;
                bool out_distinct;
            };
            const StackLchDispCtx sctx_v{
                impl, p, em, shards, ws_base, total_128_pkts, nw, per_w_ws, min_ws_1p,
                b_sub_1p, mode, out_distinct
            };
            if (nw <= 1u) {
                if (ws_base != nullptr && ws_cap >= min_ws_1p && full_128 >= size_t{512u}) {
                    run_stack_lch_ws_1pass(impl, p, em, mode, shards, 0u, full_128, ws_base, ws_cap);
                } else if (out_distinct && full_128 >= b_sub_1p) {
                    run_stack_lch_1pass(impl, p, em, mode, shards, 0u, full_128);
                } else {
                    run_stack_lch_strip(impl, p, em, mode, shards, 0u, full_128);
                }
            } else {
                const StackLchDispCtx* sctx = &sctx_v;
                if (!r2b32_pool_dispatch_subset(
                        pool, static_cast<uint32_t>(nw),
                        [sctx](uint32_t rank, uint32_t, const ThreadContext&) noexcept {
                        const size_t w = static_cast<size_t>(rank);
                        const size_t pb = mul_div_size_safe(sctx->total_128_pkts, w, sctx->nw);
                        const size_t pe = mul_div_size_safe(sctx->total_128_pkts, w + 1u, sctx->nw);
                        if (pb >= pe) return;
                        const size_t off_b = pb << 7u;
                        const size_t slice_len = (pe - pb) << 7u;
                        uint8_t* w_ws = (sctx->ws_base != nullptr && sctx->per_w_ws >= sctx->min_ws_1p)
                                            ? (sctx->ws_base + w * sctx->per_w_ws)
                                            : nullptr;
                        if (w_ws != nullptr && sctx->per_w_ws >= sctx->min_ws_1p && slice_len >= size_t{512u}) {
                            run_stack_lch_ws_1pass(sctx->impl, sctx->p, sctx->em, sctx->mode, sctx->shards,
                                                   off_b, slice_len, w_ws, sctx->per_w_ws);
                        } else if (sctx->out_distinct && slice_len >= sctx->b_sub_1p) {
                            run_stack_lch_1pass(sctx->impl, sctx->p, sctx->em, sctx->mode, sctx->shards,
                                                off_b, slice_len);
                        } else {
                            run_stack_lch_strip(sctx->impl, sctx->p, sctx->em, sctx->mode, sctx->shards,
                                                off_b, slice_len);
                        }
                    })) {
                    return CodecStatus::InternalError;
                }
            }
        }
        if (tail_len == size_t{64u}) {
            run_stack_lch_tail64(impl, p, em, mode, shards, full_128);
        } else if (tail_len != 0u) {
            run_stack_lch_tail_gen(impl, p, em, mode, shards, full_128, tail_len);
        }
        return CodecStatus::Ok;
    }

    static CHEETAH_NOINLINE CodecStatus execute_repair_prepared_bary(const Impl* impl,
                                                                     const PreparedPayload* p,
                                                                     uint8_t* const* shards,
                                                                     size_t shard_bytes,
                                                                     uint8_t* ws_base,
                                                                     size_t ws_cap,
                                                                     uint32_t n_threads,
                                                                     PinnedThreadPool* pool) noexcept {
        const uint32_t e = p->e;
        const uint32_t out_cnt = p->out_cnt;
        const bool is_sub = (p->mode == PreparedPayload::Mode::SubfieldBarycentric);
        const bool is_vander = (p->mode == PreparedPayload::Mode::DualVandermonde);
        const bool need_extra_stack = (out_cnt < e);
        const size_t n16 = p->sub16_slots.size();
        const size_t n32 = p->hi32_slots.size();

        const size_t bulk_bytes =
            ((shard_bytes & size_t{63u}) == 0u) ? shard_bytes : (shard_bytes & ~size_t{127u});
        const size_t tail_rem = shard_bytes - bulk_bytes;
        size_t tile_bytes = need_extra_stack ? size_t{1024u} : size_t{65536u};
        if (n_threads > 1u && bulk_bytes >= size_t{4096u}) {
            const size_t par_tile = std::max<size_t>(
                size_t{4096u}, ((bulk_bytes / static_cast<size_t>(n_threads)) & ~size_t(127u)));
            tile_bytes = std::min<size_t>(tile_bytes, par_tile);
        }
        tile_bytes = (bulk_bytes > 0u) ? std::min<size_t>(tile_bytes, bulk_bytes) : size_t{128u};

        struct PrepBaryDispCtx {
            const Impl* impl;
            const PreparedPayload* p;
            uint8_t* const* shards;
            uint8_t* ws_base;
            size_t bulk_bytes;
            size_t tile_bytes;
            size_t stag_per_t;
            size_t workers;
            size_t off;
            size_t len;
            size_t slot_stride;
            size_t per_worker;
            uint32_t n_threads;
            bool need_extra_stack;
            bool can_stag_mt;
        };
        if (pool != nullptr && !pool->init_valid()) {
            return CodecStatus::InternalError;
        }
        const size_t n_tiles = (bulk_bytes > 0u) ? ceil_div_sz(bulk_bytes, tile_bytes) : size_t{0u};
        if (n_threads > 1u && n_tiles >= n_threads) {
            const size_t stag_per_t = size_t{64u} + static_cast<size_t>(e) * (tile_bytes + size_t{128u});
            const bool can_stag_mt = (is_sub || is_vander) && ws_base != nullptr &&
                                     static_cast<size_t>(n_threads) * stag_per_t <= ws_cap;
            const PrepBaryDispCtx bctx_v{
                impl, p, shards, ws_base, bulk_bytes, tile_bytes, stag_per_t,
                0u, 0u, 0u, 0u, 0u, n_threads, need_extra_stack, can_stag_mt
            };
            const PrepBaryDispCtx* bctx = &bctx_v;
            if (!r2b32_pool_dispatch_chunks(
                    pool, n_tiles, [bctx](const ThreadContext& tctx, size_t tb, size_t te_i) noexcept {
                        uint8_t* stag = bctx->can_stag_mt
                                            ? (bctx->ws_base + static_cast<size_t>(tctx.global_tid) * bctx->stag_per_t)
                                            : nullptr;
                        for (size_t ti = tb; ti < te_i; ++ti) {
                            const size_t off = ti * bctx->tile_bytes;
                            const size_t len = std::min<size_t>(bctx->tile_bytes, bctx->bulk_bytes - off);
                            run_prepared_full_tile(bctx->impl, bctx->p, bctx->shards, bctx->n_threads,
                                                   bctx->need_extra_stack, off, len, stag);
                        }
                    })) {
                return CodecStatus::InternalError;
            }
            if (tail_rem > 0u) {
                run_prepared_tail_gen(impl, p, shards, n16, n32, bulk_bytes, tail_rem);
            }
            return CodecStatus::Ok;
        }

        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * tile_bytes;
            const size_t len = std::min<size_t>(tile_bytes, bulk_bytes - off);
            const size_t slot_stride = (len + size_t{63u}) & ~size_t(63u);
            const size_t per_worker = static_cast<size_t>(out_cnt) * slot_stride;
            size_t workers = 1u;
            if (n_threads > 1u && ws_base != nullptr && per_worker > 0u) {
                workers = std::min<size_t>({
                    static_cast<size_t>(n_threads),
                    ws_cap / per_worker,
                    (n16 + n32) / size_t{256u}
                });
            }
            if (workers <= 1u) {
                const size_t stag_need = size_t{64u} + static_cast<size_t>(e) * (len + size_t{128u});
                uint8_t* stag = ((is_sub || is_vander) && ws_base != nullptr && stag_need <= ws_cap)
                                    ? ws_base
                                    : nullptr;
                run_prepared_full_tile(impl, p, shards, n_threads, need_extra_stack, off, len, stag);
            } else {
                const PrepBaryDispCtx bctx_v{
                    impl, p, shards, ws_base, bulk_bytes, tile_bytes, 0u,
                    workers, off, len, slot_stride, per_worker, n_threads, need_extra_stack, false
                };
                const PrepBaryDispCtx* bctx = &bctx_v;
                if (!r2b32_pool_dispatch_chunks(
                        pool, workers, [bctx](const ThreadContext&, size_t wb, size_t we) noexcept {
                            for (size_t wid = wb; wid < we; ++wid) {
                                run_prepared_worker_part(bctx->impl, bctx->p, bctx->shards, bctx->n_threads,
                                                         bctx->need_extra_stack, bctx->ws_base,
                                                         wid, bctx->workers, bctx->off, bctx->len,
                                                         bctx->slot_stride, bctx->per_worker);
                            }
                        })) {
                    return CodecStatus::InternalError;
                }
                for (uint32_t d = 0u; d < out_cnt; ++d) {
                    uint8_t* dst = shards[p->out_slots[d]] + off;
                    impl->kt->copy_mem(dst, ws_base + d * slot_stride, len);
                    for (size_t wid = 1u; wid < workers; ++wid) {
                        impl->kt->xor_mem(dst, ws_base + wid * per_worker + d * slot_stride, len);
                    }
                }
            }
        }
        if (tail_rem > 0u) {
            run_prepared_tail_gen(impl, p, shards, n16, n32, bulk_bytes, tail_rem);
        }
        return CodecStatus::Ok;
    }

    CHEETAH_NOINLINE bool try_decode_fast_block(uint8_t* const* shards,
                                                const uint8_t* erased_mask,
                                                uint32_t erased_data,
                                                size_t shard_bytes,
                                                const WsLayout& ws,
                                                PinnedThreadPool* pool,
                                                DecodeMode mode,
                                                bool& out_aborted) const noexcept {
        out_aborted = false;
        struct DecFastArgs {
            const Impl* self;
            uint8_t* const* shards;
            const uint8_t* erased_mask;
            size_t shard_bytes;
            size_t tile_bytes;
            uint32_t blk;
            uint32_t lim;
            DecodeMode mode;
            bool eff_nt;
        };
        uint32_t sb_blk = 0u, sb_lim = 0u;
        const bool prefer_cropped_over_sb =
            (gamma == 0u && T >= 1024u && erased_data <= (T >> 2u) &&
             select_chunk_dispatch(ws, pool).mode == ChunkDispatchMode::ShardChunk);
        if (!prefer_cropped_over_sb && find_single_erased_data_block(erased_mask, sb_blk, sb_lim)) {
            const bool eff_nt = effective_nt_for(shard_bytes, ws, pool);
            const DecFastArgs da_v{this, shards, erased_mask, shard_bytes, ws.tile_bytes, sb_blk, sb_lim, mode, eff_nt};
            const DecFastArgs* da = &da_v;
            if (!dispatch_chunks(ws, pool, [da](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                                uint32_t lt, uint32_t ts, SpinBarrier* bar, StageCtx stg) noexcept {
                    const ChunkDesc cd = da->self->chunk_desc(da->shard_bytes, da->tile_bytes, c_idx);
                    return da->self->decode_single_block_chunk(da->shards, da->erased_mask, da->blk, da->lim,
                                                               cd.off, cd.len, slab_a, slab_b, da->eff_nt, lt, ts, bar, stg);
                }, eff_nt)) {
                out_aborted = true;
                return false;
            }
            return true;
        }
        uint32_t clean_blk = 0u;
        if (find_lowrate_clean_parity_block(erased_mask, clean_blk)) {
            const bool eff_nt = effective_nt_for(shard_bytes, ws, pool);
            const DecFastArgs da_v{this, shards, erased_mask, shard_bytes, ws.tile_bytes, clean_blk, 0u, mode, eff_nt};
            const DecFastArgs* da = &da_v;
            if (!dispatch_chunks(ws, pool, [da](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                                uint32_t lt, uint32_t ts, SpinBarrier* bar, StageCtx stg) noexcept {
                    const ChunkDesc cd = da->self->chunk_desc(da->shard_bytes, da->tile_bytes, c_idx);
                    return da->self->decode_low_clean_block_chunk(da->shards, da->erased_mask, da->mode, da->blk,
                                                                  cd.off, cd.len, slab_a, slab_b, da->eff_nt, lt, ts, bar, stg);
                }, eff_nt)) {
                out_aborted = true;
                return false;
            }
            return true;
        }
        return false;
    }

    static constexpr RepairPlanVtable kRepairVtable{
        &prepared_workspace_bytes_hook,
        &prepare_repair_plan_hook,
        &execute_repair_plan_hook
    };
};

// ============================================================================
// Regime2BTowerLCH32 Public Interface
// ============================================================================

Regime2BTowerLCH32::Regime2BTowerLCH32(const ScheduleConfig& config,
                                       const r2b32::R2B32KernelTable* kernels,
                                       bool allow_parent_bump,
                                       uint32_t max_capacity)
    : cfg_(config), impl_(new (std::nothrow) Impl()) {
    if (!impl_) {
        oom_ = true;
        return;
    }
    if (!impl_->init(config, kernels, allow_parent_bump, max_capacity)) {
        if (impl_->init_oom) oom_ = true;
        impl_.reset();
        return;
    }
    cfg_.N = impl_->N;
    cfg_.K = impl_->K;
    cfg_.M = impl_->M;
    cfg_.symbol_bits = 32u;
    cfg_.num_threads = impl_->max_threads;
    cfg_.num_stages = static_cast<uint8_t>(impl_->n_dim);
    cfg_.basis.field_bits = 32u;
    cfg_.basis.tower_alpha = impl_->alpha;
    cfg_.basis.deg4_extension_poly = impl_->beta;
    cfg_.basis.affine_shift = impl_->gamma;
    cfg_.basis.dim = static_cast<uint8_t>(impl_->n_dim);
    cfg_.basis.phi8_invariant_dim = static_cast<uint8_t>(impl_->n_dim);
    for (size_t s = 0u; s < cfg_.stage_radices.size(); ++s) {
        cfg_.stage_radices[s] = (s < impl_->n_dim) ? StageRadix::Radix8 : StageRadix::Radix2;
    }
    set_repair_plan_vtable(&Impl::kRepairVtable, impl_.get());
}

Regime2BTowerLCH32::~Regime2BTowerLCH32() = default;

bool Regime2BTowerLCH32::init_valid() const noexcept {
    return impl_ != nullptr;
}

size_t Regime2BTowerLCH32::workspace_bytes(size_t shard_bytes) const noexcept {
    if (!impl_) return kWorkspaceOverflow;
    return impl_->required_workspace_bytes_monotone(shard_bytes);
}

size_t Regime2BTowerLCH32::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    if (!impl_) return kWorkspaceOverflow;
    return impl_->verify_workspace_bytes_impl(shard_bytes, /*include_staging=*/true);
}

namespace {

CHEETAH_NOINLINE CodecStatus check_ws_req_r2b32(const auto* impl,
                                                size_t shard_bytes,
                                                CodecWorkspace& workspace) noexcept {
    typename std::remove_pointer_t<decltype(impl)>::WsLayout tmp{};
    const size_t req_sz = impl->layout_ws(shard_bytes, nullptr, 0u, tmp);
    if (req_sz == kWorkspaceOverflow || req_sz > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    return CodecStatus::Ok;
}

template <typename ImplT>
CHEETAH_NOINLINE const typename ImplT::WsLayout* carve_ws_in_place_r2b32(
    const ImplT* impl,
    size_t shard_bytes,
    CodecWorkspace& workspace) noexcept {
    typename ImplT::WsLayout tmp{};
    const size_t req = impl->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), tmp);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return nullptr;
    }
    // Store WsLayout header (~184 B) at end of nw6_meta_ws (+256 B) or loc_aux/loc_roots tail?
    // Wait: nw6_meta_ws has 64 * 8 = 512 B (Nw6Tree header is only 56 B!), and for M == 1 loc_aux has 256 * 4 = 1024 B!
    void* slot = (tmp.nw6_meta_ws != nullptr)
                     ? static_cast<void*>(tmp.nw6_meta_ws + 45u)
                     : static_cast<void*>(tmp.loc_aux);
    if (slot == nullptr) return nullptr;
    return new (slot) typename ImplT::WsLayout(tmp);
}

}  // namespace

CodecStatus Regime2BTowerLCH32::encode(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if (!data_shards || !parity_shards || (shard_bytes & size_t(3u)) != 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (impl_->M == 0u || shard_bytes == 0u) {
        return CodecStatus::Ok;
    }
    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (!data_shards[i]) return CodecStatus::InvalidArguments;
    }
    for (uint32_t i = 0u; i < impl_->M; ++i) {
        if (!parity_shards[i]) return CodecStatus::InvalidArguments;
    }
    if (const CodecStatus st = check_ws_req_r2b32(impl_.get(), shard_bytes, workspace);
        st != CodecStatus::Ok) {
        return st;
    }
    const auto* ws = carve_ws_in_place_r2b32(impl_.get(), shard_bytes, workspace);
    if (!ws) return CodecStatus::WorkspaceTooSmall;
    return impl_->encode_dispatch(data_shards, parity_shards, nullptr, shard_bytes, *ws, pool);
}

CodecStatus Regime2BTowerLCH32::encode_prevalidated(const uint8_t* const* data_u8,
                                                    const void* const* data_vp,
                                                    uint8_t* const* par_u8,
                                                    void* const* par_vp,
                                                    size_t shard_bytes,
                                                    CodecWorkspace& workspace,
                                                    PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if (impl_->M == 0u || shard_bytes == 0u) {
        return CodecStatus::Ok;
    }
    if ((data_u8 == nullptr && data_vp == nullptr) || (par_u8 == nullptr && par_vp == nullptr)) {
        return CodecStatus::UnsupportedConfig;
    }
    if (par_u8 == nullptr && impl_->M > 256u) {
        return CodecStatus::UnsupportedConfig;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws{};
    const size_t req = impl_->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    uint8_t* stack_par[8];
    uint8_t* const* rec_ptrs = par_u8;
    if (rec_ptrs == nullptr) {
        uint8_t** dst_par = (impl_->M <= 8u) ? stack_par : ws.par_ptrs_scratch;
        if (dst_par == nullptr) return CodecStatus::UnsupportedConfig;
        for (uint32_t i = 0u; i < impl_->M; ++i) {
            dst_par[i] = static_cast<uint8_t*>(par_vp[i]);
        }
        rec_ptrs = dst_par;
    }
    const R2b32PtrSlice slice{data_u8, data_u8 ? nullptr : data_vp, 0u};
    return impl_->encode_dispatch(slice, 0u, rec_ptrs, nullptr, shard_bytes, ws, pool);
}

CodecStatus Regime2BTowerLCH32::decode(uint8_t* const* shards,
                                       const uint8_t* erased_mask,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       DecodeMode mode) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    if (!shards || !erased_mask || (shard_bytes & size_t(3u)) != 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
        return CodecStatus::InvalidArguments;
    }

    uint32_t total_erased = 0u;
    uint32_t erased_data = 0u;
    uint32_t erased_par = 0u;
    uint32_t first_erased_data[4]{};

    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (erased_mask[i] != 0u) {
            if (erased_data < 4u) first_erased_data[erased_data] = i;
            ++erased_data;
            ++total_erased;
        }
        if (!shards[i]) return CodecStatus::InvalidArguments;
    }
    for (uint32_t j = 0u; j < impl_->M; ++j) {
        const uint32_t idx = impl_->K + j;
        const bool is_er = (erased_mask[idx] != 0u);
        if (is_er) {
            ++erased_par;
            ++total_erased;
            if (mode == DecodeMode::RecoverAllErased) {
                if (!shards[idx]) return CodecStatus::InvalidArguments;
            }
        } else {
            if (!shards[idx]) return CodecStatus::InvalidArguments;
        }
    }
    if (total_erased > impl_->M) {
        return CodecStatus::TooManyErasures;
    }
    if (total_erased == 0u || shard_bytes == 0u ||
        (mode == DecodeMode::RecoverDataOnly && erased_data == 0u)) {
        return CodecStatus::Ok;
    }

    if (const CodecStatus st = check_ws_req_r2b32(impl_.get(), shard_bytes, workspace);
        st != CodecStatus::Ok) {
        return st;
    }
    const auto* ws_ptr = carve_ws_in_place_r2b32(impl_.get(), shard_bytes, workspace);
    if (!ws_ptr) return CodecStatus::WorkspaceTooSmall;
    const Impl::WsLayout& ws = *ws_ptr;

    if (pool != nullptr && !pool->init_valid()) {
        return CodecStatus::InternalError;
    }

    // Zero-data-erased fastpath (only parity lost under RecoverAllErased -> encode only lost parities!)
    if (erased_data == 0u) {
        return impl_->encode_dispatch(shards, shards + impl_->K, erased_mask + impl_->K,
                                      shard_bytes, ws, pool, /*allow_nt=*/true, /*from_decode=*/true);
    }

    // Fastpath A0: HighRate Dual-Lagrange Constant-Weight Few-Loss (1 <= total_erased <= min(4, M))
    //   Valid on ALL HighRate Spillover AND zero-spillover M == T (0 per-survivor inversions!).
    const bool dual_eligible =
        (impl_->profile == PhiLCH32Profile::HighRate) &&
        (impl_->has_spillover || impl_->M == impl_->T) &&
        (total_erased >= 1u && total_erased <= std::min<uint32_t>(4u, impl_->M));
    const bool dual_preferred = dual_eligible && (
        impl_->has_spillover ||
        total_erased == 1u ||
        (mode == DecodeMode::RecoverAllErased && erased_par > 0u) ||
        (total_erased == 2u && static_cast<uint64_t>(impl_->K) * 2ull > static_cast<uint64_t>(impl_->N)) ||
        (total_erased >= 3u &&
         static_cast<uint64_t>(impl_->K) * total_erased >=
             static_cast<uint64_t>(impl_->N) * (total_erased - 1u)));
    if (dual_preferred) {
        return impl_->decode_dual_lagrange(
                   shards, erased_mask, mode, erased_data, total_erased, shard_bytes, ws, pool)
                   ? CodecStatus::Ok
                   : CodecStatus::InternalError;
    }

    // Fastpath A: Closed-Form 1-Pass Streaming Barycentric (1 <= E_d <= 4, Zero-Spillover)
    if (!impl_->has_spillover && erased_data >= 1u && erased_data <= 4u &&
        impl_->K >= 2u && impl_->M >= 2u &&
        (mode == DecodeMode::RecoverDataOnly || erased_par == 0u)) {
        return impl_->decode_barycentric(
                   shards, erased_mask, first_erased_data, erased_data, shard_bytes, ws, pool)
                   ? CodecStatus::Ok
                   : CodecStatus::InternalError;
    }

    bool fast_aborted = false;
    if (impl_->try_decode_fast_block(shards, erased_mask, erased_data, shard_bytes, ws, pool, mode, fast_aborted)) {
        return CodecStatus::Ok;
    }
    if (fast_aborted) {
        return CodecStatus::InternalError;
    }

    // Full general decoders (ZERO MidRateFull!)
    if (impl_->profile == PhiLCH32Profile::LowRate) {
        if (!impl_->decode_low_alg4(shards, erased_mask, mode, shard_bytes, ws, pool)) {
            return CodecStatus::InternalError;
        }
    } else if (!impl_->has_spillover && impl_->num_blocks == 2u &&
               mode == DecodeMode::RecoverAllErased && erased_par > 0u) {
        // Defer parity recovery to fast masked encode_dispatch (matches PhiLCH16 defer_par_reencode):
        // avoids Step-3b scalar dlam FFT + erased_par inversions + formal_deriv + parity RMW!
        if (!impl_->decode_high_alg5(shards, erased_mask, DecodeMode::RecoverDataOnly, shard_bytes, ws,
                                     pool)) {
            return CodecStatus::InternalError;
        }
        return impl_->encode_dispatch(shards, shards + impl_->K, erased_mask + impl_->K, shard_bytes, ws,
                                      pool, /*allow_nt=*/true, /*from_decode=*/true);
    } else {
        if (!impl_->decode_high_alg5(shards, erased_mask, mode, shard_bytes, ws, pool)) {
            return CodecStatus::InternalError;
        }
    }
    return CodecStatus::Ok;
}

ShardECWireDescriptor Regime2BTowerLCH32::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::PhiLCH32;
    if (!impl_) return d;
    d.supports_verify = (impl_->M > 0u);
    d.supports_correct = (impl_->M > 0u);
    d.field_bits = 32u;
    d.sym_bytes = 4u;
    d.packet_bytes = 128u;
    d.planar_altmap = true;
    d.tower_alpha = impl_->alpha;
    d.tower_beta = impl_->beta;
    d.K = impl_->K;
    d.R = impl_->M;
    d.N = impl_->N;
    d.T = impl_->T;
    d.n_par = impl_->n_par;
    d.eff_cap = impl_->eff_cap;
    d.bulk_k = impl_->bulk_k;
    d.bulk_r = impl_->bulk_r;
    d.spill_count = impl_->spillover_count;
    d.is_highrate = (impl_->profile == PhiLCH32Profile::HighRate);
    d.is_midrate_full = false;
    d.has_spillover = impl_->has_spillover;
    d.has_zero_punctured =
        d.is_highrate ? (impl_->has_spillover || impl_->M == impl_->T)
                      : (impl_->has_spillover ? (impl_->K + impl_->spillover_count == impl_->T)
                                              : ((impl_->T + impl_->M) == impl_->n_par));
    d.use_minilch = (impl_->spillover_mode == PhiLCH32SpilloverMode::MiniLCH);
    d.is_raid5 = (impl_->profile == PhiLCH32Profile::HighRate && impl_->M == 1u);
    d.use_standard_cantor = (impl_->gamma == 0u);
    d.gamma = impl_->gamma;
    d.max_threads = impl_->max_threads;
    d.hw_ccds = impl_->hw_num_ccds;
    d.spill_mini_lam_surv_32 =
        impl_->mini_lam_surv.empty() ? nullptr : impl_->mini_lam_surv.data();
    d.spill_mini_inv_lam_d_32 =
        impl_->mini_inv_lam_d.empty() ? nullptr : impl_->mini_inv_lam_d.data();
    return d;
}

namespace {

CHEETAH_NOINLINE void verify_raid5_range_r2b32(const void* const* original_data,
                                               const uint8_t* p_rec,
                                               uint32_t K,
                                               const shard_ec::ShardECKernelTable& sec,
                                               std::atomic<uint32_t>& mismatch,
                                               size_t off,
                                               size_t len) noexcept {
    constexpr size_t kSub = 512u;
    if (K == 1u) {
        const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
        for (size_t sub = 0u; sub < len; ) {
            if (mismatch.load(std::memory_order_relaxed) != 0u) return;
            const size_t slen = std::min(kSub, len - sub);
            if (sec.xor_cmp_or_reduce(d0 + off + sub, p_rec + off + sub, slen) != 0u) {
                mismatch.store(1u, std::memory_order_relaxed);
                return;
            }
            sub += slen;
        }
        return;
    }
    alignas(64) uint8_t tmp[kSub];
    for (size_t sub = 0u; sub < len; ) {
        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
        const size_t slen = std::min(kSub, len - sub);
        const size_t cur = off + sub;
        const auto* d0 = static_cast<const uint8_t*>(original_data[0]) + cur;
        const auto* d1 = static_cast<const uint8_t*>(original_data[1]) + cur;
        sec.mem_xor3(tmp, d0, d1, slen);
        for (uint32_t j = 2u; j < K; ++j) {
            sec.mem_xor(tmp, static_cast<const uint8_t*>(original_data[j]) + cur, slen);
        }
        if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
            mismatch.store(1u, std::memory_order_relaxed);
            return;
        }
        sub += slen;
    }
}

CHEETAH_NOINLINE bool parity_ptrs_disjoint_1024_r2b32(uint8_t* const* parity_shards,
                                                      uint32_t M,
                                                      size_t shard_bytes) noexcept {
    uintptr_t sorted_p[1024];
    for (uint32_t i = 0u; i < M; ++i) {
        sorted_p[i] = reinterpret_cast<uintptr_t>(parity_shards[i]);
    }
    overlap::heapsort_uptr(sorted_p, M);
    for (uint32_t i = 1u; i < M; ++i) {
        if ((sorted_p[i] - sorted_p[i - 1u]) < shard_bytes) return false;
    }
    return true;
}

}  // namespace

CodecStatus Regime2BTowerLCH32::verify_fused(const void* const* original_data,
                                             const void* const* recovery_data,
                                             size_t shard_bytes,
                                             CodecWorkspace& workspace,
                                             bool& out_match,
                                             PinnedThreadPool* pool,
                                             bool prevalidated) const {
    out_match = false;
    if (!impl_) return CodecStatus::InvalidArguments;
    if ((shard_bytes & size_t(3u)) != 0u || !original_data || !recovery_data) {
        return CodecStatus::InvalidArguments;
    }
    if (impl_->M == 0u) return CodecStatus::UnsupportedConfig;
    if (shard_bytes == 0u) {
        out_match = true;
        return CodecStatus::Ok;
    }
    if (!prevalidated) {
        for (uint32_t j = 0u; j < impl_->K; ++j) {
            if (!original_data[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0u; r < impl_->M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
        }
    }

    const auto& sec = shard_ec::get_shard_ec_kernels(impl_->sec_isa_tier);
    std::atomic<uint32_t> mismatch{0u};

    if (impl_->profile == PhiLCH32Profile::HighRate && impl_->M == 1u) {
        if (pool != nullptr && !pool->init_valid()) {
            out_match = false;
            return CodecStatus::InternalError;
        }
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        const size_t num_stripes = shard_bytes / 64u;
        const uint32_t k_cnt = impl_->K;
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u) {
            verify_raid5_range_r2b32(original_data, p_rec, k_cnt, sec, mismatch, 0u, shard_bytes);
        } else {
            struct Raid5VerArgs {
                const void* const* original_data;
                const uint8_t* p_rec;
                const shard_ec::ShardECKernelTable* sec;
                std::atomic<uint32_t>* mismatch;
                uint32_t k_cnt;
            };
            const Raid5VerArgs r5{original_data, p_rec, &sec, &mismatch, k_cnt};
            if (!Impl::r2b32_pool_dispatch_chunks(
                    pool, num_stripes, [&r5](const ThreadContext&, size_t sb, size_t se) noexcept {
                        if (sb < se) {
                            verify_raid5_range_r2b32(r5.original_data, r5.p_rec, r5.k_cnt, *r5.sec, *r5.mismatch,
                                                     sb * 64u, (se - sb) * 64u);
                        }
                    })) {
                out_match = false;
                return CodecStatus::InternalError;
            }
            if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
                verify_raid5_range_r2b32(original_data, p_rec, k_cnt, sec, mismatch,
                                         num_stripes * 64u, tail);
            }
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    // All non-terminal slices are multiples of 128B (64B quarter-lane tail only at terminal slice).
    // Check the monotone unstaged floor BEFORE `UnalignedBuffer` so direct IErasureCodec callers
    // passing the unstaged floor still succeed while layout_ws opportunistically uses any staging
    // suffix (public `cheetah_plan_verify` enforces advertised `verify_workspace_bytes(S)`!).
    const size_t min_ws = impl_->verify_workspace_bytes_impl(shard_bytes, /*include_staging=*/false);
    if (min_ws == kWorkspaceOverflow || workspace.capacity_bytes() < min_ws) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (min_ws > 0u && (!workspace.data() || !is_aligned64(workspace.data()))) {
        return CodecStatus::UnalignedBuffer;
    }
    const size_t v_tile_cap = compute_verify_tile_cap(
        static_cast<size_t>(impl_->M), size_t{128u}, static_cast<size_t>(impl_->T));

    struct VerLchArgs {
        const Impl* self;
        const void* const* original_data;
        const void* const* recovery_data;
        const shard_ec::ShardECKernelTable* sec;
        std::atomic<uint32_t>* mismatch;
        size_t base;
        size_t cur_slice;
        size_t tile_bytes;
    };
    for (size_t base = 0u; base < shard_bytes; ) {
        if (mismatch.load(std::memory_order_acquire) != 0u) break;
        const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
        const auto* ws = carve_ws_in_place_r2b32(impl_.get(), cur_slice, workspace);
        if (!ws) return CodecStatus::WorkspaceTooSmall;
        const VerLchArgs va_v{
            impl_.get(), original_data, recovery_data, &sec, &mismatch, base, cur_slice, ws->tile_bytes
        };
        const VerLchArgs* va = &va_v;
        if (!impl_->dispatch_chunks(
                *ws, pool,
                [va](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b, uint32_t lt, uint32_t ts,
                     SpinBarrier* bar, StageCtx stg) noexcept {
                    const ChunkDesc cd = va->self->chunk_desc(va->cur_slice, va->tile_bytes, c_idx);
                    return va->self->verify_chunk(R2b32PtrSlice{nullptr, va->original_data, 0u},
                                                  R2b32PtrSlice{nullptr, va->recovery_data, 0u},
                                                  va->base, cd.off, cd.len, slab_a, slab_b,
                                                  *va->sec, *va->mismatch, lt, ts, bar, stg);
                })) {
            out_match = false;
            return CodecStatus::InternalError;
        }
        base += cur_slice;
    }
    out_match = (mismatch.load(std::memory_order_acquire) == 0u);
    return CodecStatus::Ok;
}

CodecStatus Regime2BTowerLCH32::encode_slice_zero_null(const void* const* data_shards,
                                                       size_t byte_offset,
                                                       uint8_t* const* parity_out,
                                                       size_t slice_bytes,
                                                       CodecWorkspace& workspace,
                                                       PinnedThreadPool* pool) const {
    if (!impl_) return CodecStatus::InvalidArguments;
    size_t slice_end = 0u;
    if (!data_shards || !parity_out || (byte_offset & size_t(127u)) != 0u ||
        (slice_bytes & size_t(3u)) != 0u || !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (impl_->M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t r = 0u; r < impl_->M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
    }
    if (const CodecStatus st = check_ws_req_r2b32(impl_.get(), slice_bytes, workspace);
        st != CodecStatus::Ok) {
        return st;
    }
    const auto* ws = carve_ws_in_place_r2b32(impl_.get(), slice_bytes, workspace);
    if (!ws) return CodecStatus::WorkspaceTooSmall;
    return impl_->encode_dispatch(R2b32PtrSlice{nullptr, data_shards, 0u, /*allow_null=*/true}, byte_offset,
                                  parity_out, nullptr, slice_bytes, *ws, pool, /*allow_nt=*/false);
}

bool Regime2BTowerLCH32::lch_block_fft(uint8_t* slab,
                                       uint32_t block_idx,
                                       size_t stride,
                                       bool inverse,
                                       PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & size_t(127u)) != 0u || block_idx >= impl_->num_blocks) return false;
    if (impl_->T <= 1u || stride == 0u) return true;
    const uint32_t shift = block_idx * impl_->T;
    const uint64_t slab_bytes = static_cast<uint64_t>(impl_->T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (pool != nullptr && !pool->init_valid()) return false;
    if (!pool || pool->num_threads() <= 1u || impl_->T < 16u || slab_bytes < min_par) {
        return inverse ? impl_->ifft_slab(slab, impl_->T, shift, stride, impl_->T, 0u, 1u, nullptr)
                       : impl_->fft_slab(slab, impl_->T, shift, stride, impl_->T, 0u, 1u, nullptr);
    }
    std::atomic<bool> ok{true};
    const bool disp_ok = pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
        const bool step_ok =
            inverse ? impl_->ifft_slab(slab, impl_->T, shift, stride, impl_->T, ctx.global_tid,
                                       ctx.num_threads, ctx.global_barrier)
                    : impl_->fft_slab(slab, impl_->T, shift, stride, impl_->T, ctx.global_tid,
                                      ctx.num_threads, ctx.global_barrier);
        if (!step_ok) ok.store(false, std::memory_order_relaxed);
    });
    return disp_ok && ok.load(std::memory_order_acquire);
}

bool Regime2BTowerLCH32::lch_subblock_fft(uint8_t* slab,
                                          uint32_t sub_size,
                                          uint32_t shift,
                                          size_t stride,
                                          bool inverse) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & size_t(127u)) != 0u) return false;
    const uint32_t T = impl_->T;
    const uint64_t total_pts = static_cast<uint64_t>(impl_->num_blocks) * static_cast<uint64_t>(T);
    if (sub_size == 0u || (sub_size & (sub_size - 1u)) != 0u || sub_size > T ||
        (shift & (sub_size - 1u)) != 0u ||
        static_cast<uint64_t>(shift) + static_cast<uint64_t>(sub_size) > total_pts) {
        return false;
    }
    if (sub_size <= 1u || stride == 0u) return true;
    return inverse ? impl_->ifft_slab(slab, sub_size, shift, stride, sub_size, 0u, 1u, nullptr)
                   : impl_->fft_slab(slab, sub_size, shift, stride, sub_size, 0u, 1u, nullptr);
}

bool Regime2BTowerLCH32::lch_formal_deriv(uint8_t* slab,
                                          size_t stride,
                                          PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
    if (!slab || (stride & size_t(127u)) != 0u) return false;
    if (stride == 0u) return true;
    if (impl_->T <= 1u) {
        std::memset(slab, 0, stride);
        return true;
    }
    if (pool != nullptr && !pool->init_valid()) return false;
    const uint64_t slab_bytes = static_cast<uint64_t>(impl_->T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || impl_->T < 16u || slab_bytes < min_par) {
        return impl_->formal_deriv_slab(slab, impl_->T, stride, 0u, 1u, nullptr);
    }
    std::atomic<bool> ok{true};
    const bool disp_ok = pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
        if (!impl_->formal_deriv_slab(slab, impl_->T, stride, ctx.global_tid, ctx.num_threads,
                                      ctx.global_barrier)) {
            ok.store(false, std::memory_order_relaxed);
        }
    });
    return disp_ok && ok.load(std::memory_order_acquire);
}

PhiLCH32Profile Regime2BTowerLCH32::profile() const noexcept { return impl_ ? impl_->profile : PhiLCH32Profile::HighRate; }
PhiLCH32SpilloverMode Regime2BTowerLCH32::spillover_mode() const noexcept { return impl_ ? impl_->spillover_mode : PhiLCH32SpilloverMode::None; }
bool Regime2BTowerLCH32::has_spillover() const noexcept { return impl_ ? impl_->has_spillover : false; }
uint32_t Regime2BTowerLCH32::parent_size() const noexcept { return impl_ ? impl_->n_par : 0u; }
uint32_t Regime2BTowerLCH32::block_size() const noexcept { return impl_ ? impl_->T : 0u; }
uint32_t Regime2BTowerLCH32::eval_point(uint32_t user_slot) const noexcept {
    if (!impl_) return 0u;
    if (user_slot < impl_->K) return impl_->point(impl_->data_parent_idx(user_slot));
    if (user_slot < impl_->N) return impl_->point(impl_->parity_parent_idx(user_slot - impl_->K));
    return 0u;
}

uint64_t Regime2BTowerLCH32::detected_l3_bytes_per_ccd() const noexcept {
    return impl_ ? impl_->hw_l3_bytes_per_ccd : 0ull;
}

bool Regime2BTowerLCH32::will_use_l2_staging(size_t shard_bytes,
                                             const CodecWorkspace& workspace,
                                             PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
    if (impl_->M == 0u || shard_bytes == 0u || (shard_bytes & size_t(3u)) != 0u) {
        return false;
    }
    const uint8_t* cbase = workspace.data();
    const size_t cap = workspace.capacity_bytes();
    if (!cbase || !is_aligned64(cbase)) {
        return false;
    }
    Impl::WsLayout ws{};
    uint8_t* base = const_cast<uint8_t*>(cbase);
    const size_t req = impl_->layout_ws(shard_bytes, base, cap, ws);
    if (req == kWorkspaceOverflow || req > cap || ws.stage_base == nullptr) {
        return false;
    }
    const auto plan = impl_->select_chunk_dispatch(ws, pool);
    if (plan.mode != Impl::ChunkDispatchMode::ButterflySingleCCD &&
        plan.mode != Impl::ChunkDispatchMode::ButterflyAllCCD) {
        return false;
    }
    if (!pool) return false;
    const uint32_t p_threads = pool->num_threads();
    if (ws.stage_slots < p_threads) return false;
    const bool single_ccd_team = (plan.mode == Impl::ChunkDispatchMode::ButterflySingleCCD);
    const uint32_t pool_ccds = std::max<uint32_t>(1u, pool->num_active_ccds());
    const uint32_t ts = single_ccd_team ? pool->ccd0_team_size() : p_threads;
    const uint64_t team_ccds = static_cast<uint64_t>(single_ccd_team ? 1u : pool_ccds);
    const uint64_t bp_team_l3 =
        (impl_->hw_l3_bytes_per_ccd > std::numeric_limits<uint64_t>::max() / team_ccds)
            ? std::numeric_limits<uint64_t>::max()
            : (team_ccds * impl_->hw_l3_bytes_per_ccd);
    const StageCtx stg{ws.stage_base, ws.stage_tile_bytes, bp_team_l3};
    for (size_t c_idx = 0u; c_idx < ws.num_chunks; ++c_idx) {
        const ChunkDesc cd = impl_->chunk_desc(shard_bytes, ws.tile_bytes, c_idx);
        const size_t stride = (cd.len < 128u) ? size_t{128u} : cd.len;
        if (impl_->encode_uses_staging(stride, ts, stg)) {
            return true;
        }
    }
    return false;
}

bool Regime2BTowerLCH32::will_use_direct_nt(size_t shard_bytes,
                                            const CodecWorkspace& workspace,
                                            PinnedThreadPool* pool) const noexcept {
    if (!impl_) return false;
    if (impl_->M == 0u || shard_bytes == 0u || (shard_bytes & size_t(3u)) != 0u) {
        return false;
    }
    const uint8_t* cbase = workspace.data();
    const size_t cap = workspace.capacity_bytes();
    if (!cbase || !is_aligned64(cbase)) {
        return false;
    }
    Impl::WsLayout ws{};
    uint8_t* base = const_cast<uint8_t*>(cbase);
    const size_t req = impl_->layout_ws(shard_bytes, base, cap, ws);
    if (req == kWorkspaceOverflow || req > cap) {
        return false;
    }
    return impl_->effective_nt_for(shard_bytes, ws, pool);
}

const char* Regime2BTowerLCH32::selected_sec_isa_name() const noexcept {
    return impl_ ? shard_ec::get_shard_ec_kernels(impl_->sec_isa_tier).isa_name : "NONE";
}

CodecStatus Regime2BTowerLCH32::encode_private_reduce_with_scratch(
    const uint8_t* const* data_shards,
    uint8_t* const* parity_shards,
    size_t shard_bytes,
    CodecWorkspace& workspace,
    uint8_t* private_scratch,
    size_t private_scratch_bytes,
    PinnedThreadPool* pool) const noexcept {
    if (!impl_) return CodecStatus::InvalidArguments;
    if (!data_shards || !parity_shards || !private_scratch || !pool || pool->num_threads() <= 1u ||
        (shard_bytes & size_t{63u}) != 0u || shard_bytes == 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (shard_bytes != size_t{64u} && shard_bytes != size_t{128u}) {
        return CodecStatus::UnsupportedConfig;
    }
    if (impl_->profile != PhiLCH32Profile::HighRate || impl_->has_spillover ||
        impl_->T == 0u || (impl_->bulk_k % impl_->T) != 0u || impl_->bulk_k < 2u * impl_->T) {
        return CodecStatus::UnsupportedConfig;
    }
    if (!is_aligned64(private_scratch)) {
        return CodecStatus::UnalignedBuffer;
    }
    overlap::ByteSpan d_arr{}, p_arr{};
    if (!overlap::ptr_array_span(data_shards, impl_->K, d_arr) ||
        !overlap::ptr_array_span(parity_shards, impl_->M, p_arr)) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (!data_shards[i]) return CodecStatus::InvalidArguments;
    }
    for (uint32_t i = 0u; i < impl_->M; ++i) {
        if (!parity_shards[i]) return CodecStatus::InvalidArguments;
    }
    Impl::WsLayout ws_sz{};
    const size_t req_sz = impl_->layout_ws(shard_bytes, nullptr, 0u, ws_sz);
    if (req_sz == kWorkspaceOverflow || req_sz > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    // Enforce disjointness between external `private_scratch`, `workspace`, pointer arrays,
    // `data_shards`, and pairwise-disjoint `parity_shards` (before any mutation!).
    if (!overlap::span_valid(private_scratch, private_scratch_bytes) ||
        !overlap::span_valid(workspace.data(), workspace.capacity_bytes())) {
        return CodecStatus::InvalidArguments;
    }
    const overlap::ByteSpan p_span = overlap::make_span(private_scratch, private_scratch_bytes);
    const overlap::ByteSpan w_span = overlap::make_span(workspace.data(), workspace.capacity_bytes());
    if (overlap::spans_overlap(p_span, w_span)) {
        return CodecStatus::InvalidArguments;
    }
    if (overlap::spans_overlap(p_span, d_arr) || overlap::spans_overlap(p_span, p_arr) ||
        overlap::spans_overlap(w_span, d_arr) || overlap::spans_overlap(w_span, p_arr)) {
        return CodecStatus::InvalidArguments;
    }
    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (!overlap::span_valid(data_shards[i], shard_bytes)) {
            return CodecStatus::InvalidArguments;
        }
        const overlap::ByteSpan s_span = overlap::make_span(data_shards[i], shard_bytes);
        if (overlap::spans_overlap(p_span, s_span) || overlap::spans_overlap(w_span, s_span)) {
            return CodecStatus::InvalidArguments;
        }
    }
    bool p_strict_asc = true;
    bool p_strict_desc = true;
    uintptr_t p_prev = 0u;
    for (uint32_t i = 0u; i < impl_->M; ++i) {
        if (!overlap::span_valid(parity_shards[i], shard_bytes)) {
            return CodecStatus::InvalidArguments;
        }
        const overlap::ByteSpan s_span = overlap::make_span(parity_shards[i], shard_bytes);
        if (overlap::spans_overlap(p_span, s_span) || overlap::spans_overlap(w_span, s_span) ||
            overlap::spans_overlap(d_arr, s_span) || overlap::spans_overlap(p_arr, s_span)) {
            return CodecStatus::InvalidArguments;
        }
        const uintptr_t cur = s_span.lo;
        if (i > 0u) {
            if (!(cur > p_prev && (cur - p_prev) >= shard_bytes)) p_strict_asc = false;
            if (!(p_prev > cur && (p_prev - cur) >= shard_bytes)) p_strict_desc = false;
        }
        p_prev = cur;
    }
    if (impl_->M > 1u && !p_strict_asc && !p_strict_desc) {
        if (impl_->M <= 1024u) {
            if (!parity_ptrs_disjoint_1024_r2b32(parity_shards, impl_->M, shard_bytes)) {
                return CodecStatus::InvalidArguments;
            }
        } else {
            for (uint32_t i = 0u; i < impl_->M; ++i) {
                const overlap::ByteSpan si = overlap::make_span(parity_shards[i], shard_bytes);
                for (uint32_t j = i + 1u; j < impl_->M; ++j) {
                    if (overlap::spans_overlap(si, overlap::make_span(parity_shards[j], shard_bytes))) {
                        return CodecStatus::InvalidArguments;
                    }
                }
            }
        }
    }
    const size_t stride = size_t{128u};
    size_t pair_bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(impl_->T), size_t{2u} * stride, pair_bytes) ||
        pair_bytes == 0u || private_scratch_bytes <= size_t{16384u} ||
        (private_scratch_bytes - size_t{16384u}) < pair_bytes) {
        return CodecStatus::WorkspaceTooSmall;
    }
    Impl::WsLayout ws{};
    const size_t req = impl_->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (pool != nullptr && !pool->init_valid()) {
        return CodecStatus::InternalError;
    }
    const bool eff_nt = impl_->effective_nt_for(shard_bytes, ws, pool);
    bool c3b_aborted = false;
    if (!impl_->encode_high_private_reduce(R2b32PtrSlice{data_shards, nullptr, 0u}, 0u, parity_shards, shard_bytes,
                                           ws, private_scratch, private_scratch_bytes,
                                           pool, /*allow_nt=*/true, eff_nt, c3b_aborted)) {
        return c3b_aborted ? CodecStatus::InternalError : CodecStatus::UnsupportedConfig;
    }
    return CodecStatus::Ok;
}

}  // namespace cheetah_core
