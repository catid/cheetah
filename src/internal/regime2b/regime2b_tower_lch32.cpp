// PhiLCH32: Double-Subfield-Collapsed GF(2^32) Tower-LCH Baseline-ISA Engine.
// Compiled in CHEETAH_BASELINE_SOURCES (strict baseline ISA, zero AVX/AVX2/GFNI/SSSE3).
// Dispatches all hot vector loops through const r2b32::R2B32KernelTable* so all 5 CPU ISAs
// (AVX2+GFNI, AVX2, SSSE3, ARM NEON, Scalar) share bit-exact wire format and math.

#include "regime2b/regime2b_tower_lch32.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__linux__)
# include <dirent.h>
#endif

#include "cheetah_compiler.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core {

namespace {

struct R2b32PtrSlice {
    const uint8_t* const* u8 = nullptr;
    const void* const* vp = nullptr;
    uint32_t offset = 0u;

    inline const uint8_t* get(uint32_t idx) const noexcept {
        return u8 ? u8[offset + idx] : static_cast<const uint8_t*>(vp[offset + idx]);
    }
    inline R2b32PtrSlice sub(uint32_t delta) const noexcept {
        return R2b32PtrSlice{u8, vp, offset + delta};
    }
};

inline uint32_t sec_isa_tier_from_r2b32_name(const char* name) noexcept {
    if (!name) return 1u;
    if (std::strcmp(name, "AVX512_GFNI") == 0) return 6u;
    if (std::strcmp(name, "AVX2_GFNI") == 0) return 4u;
    if (std::strcmp(name, "AVX2") == 0) return 3u;
    if (std::strcmp(name, "SSSE3") == 0) return 2u;
    if (std::strcmp(name, "NEON") == 0) return 5u;
    return 1u;
}

constexpr uint8_t kCantor8[8] = {0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84};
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

inline OnlineHwInfoR2b32 cached_online_hw_info_r2b32() noexcept {
    constexpr uint64_t kMinL3 = uint64_t{1u} * 1024u * 1024u;
    constexpr uint64_t kDefL3 = uint64_t{32u} * 1024u * 1024u;
    // States: 0 = uninitialized, 1 = probing, 2 = published.
    // Constant-initialized .bss storage: ZERO .init_array, ZERO fscanf/__isoc23_*,
    // coherent (num_ccds, l3_bytes_per_ccd) publication, single sysfs walk under contention.
    static std::atomic<uint32_t> s_state{0u};
    static uint32_t s_cached_ccds = 0u;
    static uint64_t s_cached_l3 = 0ull;
    if (s_state.load(std::memory_order_acquire) == 2u) {
        return OnlineHwInfoR2b32{s_cached_ccds, s_cached_l3};
    }

    uint32_t expected = 0u;
    while (!s_state.compare_exchange_weak(expected, 1u,
                                          std::memory_order_acq_rel,
                                          std::memory_order_acquire)) {
        if (expected == 2u) {
            return OnlineHwInfoR2b32{s_cached_ccds, s_cached_l3};
        }
        s_state.wait(1u, std::memory_order_acquire);
        expected = 0u;
    }

    OnlineHwInfoR2b32 out{1u, kDefL3};
    bool probed_ok = false;
    try {
#if defined(__linux__)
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
        // Query physical L3/CCD domains AND minimum per-CCD L3 capacity across ALL online CPUs
        // (ignoring caller thread sched_getaffinity!) so pinning the caller thread never poisons
        // workspace planning with num_ccds == 1, while taking the conservative min L3 on X3D.
        bool have_ccds = false;
        uint64_t min_l3 = 0ull;
        {
            DirGuard dir{opendir("/sys/devices/system/cpu")};
            if (dir.d != nullptr) {
                std::vector<std::string> l3_keys;
                while (dirent* ent = readdir(dir.d)) {
                    const char* nm = ent->d_name;
                    if (std::strncmp(nm, "cpu", 3) != 0 || nm[3] < '0' || nm[3] > '9') continue;
                    bool all_dig = true;
                    for (const char* p = nm + 3; *p != '\0'; ++p) {
                        if (*p < '0' || *p > '9') { all_dig = false; break; }
                    }
                    if (!all_dig) continue;
                    const std::string cpu_dir = std::string("/sys/devices/system/cpu/") + nm;
                    {
                        FileGuard of{std::fopen((cpu_dir + "/online").c_str(), "r")};
                        if (of.f != nullptr) {
                            char obuf[16]{};
                            const bool is_offline =
                                (std::fgets(obuf, sizeof(obuf), of.f) != nullptr && obuf[0] == '0');
                            if (is_offline) continue;
                        }
                    }
                    const std::string cpath = cpu_dir + "/cache";
                    DirGuard cdir{opendir(cpath.c_str())};
                    if (cdir.d == nullptr) continue;
                    while (dirent* cent = readdir(cdir.d)) {
                        if (std::strncmp(cent->d_name, "index", 5) != 0) continue;
                        const std::string idx_path = cpath + "/" + cent->d_name;
                        bool is_l3 = false;
                        {
                            FileGuard lf{std::fopen((idx_path + "/level").c_str(), "r")};
                            if (lf.f == nullptr) continue;
                            char lbuf[16]{};
                            const bool got_lvl = (std::fgets(lbuf, sizeof(lbuf), lf.f) != nullptr);
                            is_l3 = got_lvl && lbuf[0] == '3' &&
                                    (lbuf[1] == '\0' || lbuf[1] == '\n' || lbuf[1] == '\r' || lbuf[1] == ' ');
                        }
                        if (is_l3) {
                            {
                                FileGuard sf{std::fopen((idx_path + "/shared_cpu_list").c_str(), "r")};
                                if (sf.f != nullptr) {
                                    char buf[256]{};
                                    if (std::fgets(buf, sizeof(buf), sf.f) != nullptr) {
                                        size_t n = std::strlen(buf);
                                        while (n > 0u &&
                                               (buf[n - 1u] == '\n' || buf[n - 1u] == '\r' || buf[n - 1u] == ' ')) {
                                            buf[--n] = '\0';
                                        }
                                        if (n > 0u) l3_keys.emplace_back(buf, n);
                                    }
                                }
                            }
                            {
                                FileGuard szf{std::fopen((idx_path + "/size").c_str(), "r")};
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
                            break;
                        }
                    }
                }
                if (!l3_keys.empty()) {
                    std::sort(l3_keys.begin(), l3_keys.end());
                    l3_keys.erase(std::unique(l3_keys.begin(), l3_keys.end()), l3_keys.end());
                    out.num_ccds = static_cast<uint32_t>(l3_keys.size());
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
#else
        const auto topo = discover_topology();
        out.num_ccds = std::max<uint32_t>(1u, static_cast<uint32_t>(topo.num_ccds));
        const uint64_t topo_l3 = static_cast<uint64_t>(topo.caches.l3_bytes_per_ccd);
        if (topo_l3 >= kMinL3) {
            out.l3_bytes_per_ccd = topo_l3;
        }
        probed_ok = true;
#endif
    } catch (...) {
        probed_ok = false;
    }

    if (probed_ok) {
        s_cached_ccds = out.num_ccds;
        s_cached_l3 = out.l3_bytes_per_ccd;
        s_state.store(2u, std::memory_order_release);
        s_state.notify_all();
        return out;
    }
    s_state.store(0u, std::memory_order_release);
    s_state.notify_all();
    return out;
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

CHEETAH_NOINLINE void barrier_sync_r2b32(SpinBarrier* bar) noexcept {
    if (bar != nullptr) {
        bar->arrive_and_wait();
    }
}

// 64B tail pad/unpad between wire [16B b0 | 16B b1 | 16B b2 | 16B b3] and
// 128B internal packet [16B b0 | 16B 0 | 16B b1 | 16B 0 | 16B b2 | 16B 0 | 16B b3 | 16B 0].
inline void pad_64_to_128(uint8_t* __restrict dst128, const uint8_t* __restrict src64) noexcept {
    std::memset(dst128, 0, 128u);
    std::memcpy(dst128 + 0u, src64 + 0u, 16u);
    std::memcpy(dst128 + 32u, src64 + 16u, 16u);
    std::memcpy(dst128 + 64u, src64 + 32u, 16u);
    std::memcpy(dst128 + 96u, src64 + 48u, 16u);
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
    bool beta_is_alpha_u = true;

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
    std::vector<Tower32Twiddle> cauchy_tw;
    std::vector<uint32_t> mini_lam_surv;
    std::vector<uint32_t> mini_inv_lam_d;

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

    void montgomery_batch_inv_par(const uint32_t* vals,
                                  uint32_t* out,
                                  uint32_t n,
                                  PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || n < 16384u) {
            montgomery_batch_inv(vals, out, n);
            return;
        }
        const uint32_t max_chunks = std::min<uint32_t>(pool->num_threads(), n / 2048u);
        if (max_chunks <= 1u) {
            montgomery_batch_inv(vals, out, n);
            return;
        }
        const uint32_t total_blks = (n + 31u) >> 5u;
        pool->dispatch_shard_chunk_parallel(
            max_chunks, [&](const ThreadContext&, size_t cb, size_t ce) {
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

    void lch_planar_upper_step(uint8_t* planar,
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

    void lch_fft_planar_rec(uint8_t* planar, uint32_t q, uint32_t shift) const noexcept {
        if (q <= 5u) return;
        uint32_t step = 1u;
        StageTier tier = StageTier::GF2p32;
        choose_planar_upper_step(q, shift, step, tier);
        lch_planar_upper_step(planar, q, shift, step, tier, true);
        const uint32_t sub_q = q - step;
        if (sub_q > 5u) {
            const uint32_t sub_r = uint32_t{1} << (sub_q - 5u);
            const uint32_t sub_e = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t child_idx = 0u; child_idx < nsub; ++child_idx) {
                lch_fft_planar_rec(planar + static_cast<size_t>(child_idx) * sub_r * 128u,
                                   sub_q, shift + child_idx * sub_e);
            }
        }
    }

    void lch_ifft_planar_rec(uint8_t* planar, uint32_t q, uint32_t shift) const noexcept {
        if (q <= 5u) return;
        uint32_t step = 1u;
        StageTier tier = StageTier::GF2p32;
        choose_planar_upper_step(q, shift, step, tier);
        const uint32_t sub_q = q - step;
        if (sub_q > 5u) {
            const uint32_t sub_r = uint32_t{1} << (sub_q - 5u);
            const uint32_t sub_e = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t child_idx = 0u; child_idx < nsub; ++child_idx) {
                lch_ifft_planar_rec(planar + static_cast<size_t>(child_idx) * sub_r * 128u,
                                    sub_q, shift + child_idx * sub_e);
            }
        }
        lch_planar_upper_step(planar, q, shift, step, tier, false);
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
    void lch_fft_u32_par_impl(uint32_t* buf, uint32_t size, uint32_t shift,
                              PinnedThreadPool* pool, bool do_pack, bool do_unpack) const noexcept {
        if (size <= 1u) return;
        if (kt->loc_ops == nullptr || size < 64u || (shift & (size - 1u)) != 0u) {
            lch_fft_scalar_par(buf, size, shift, pool);
            return;
        }
        auto* pl = reinterpret_cast<uint8_t*>(buf);
        if (!pool || pool->num_threads() <= 1u || size < 32768u) {
            if (do_pack) kt->loc_ops->pack_u32_to_planar(pl, buf, size);
            lch_fft_planar_st(pl, size, shift);
            if (do_unpack) kt->loc_ops->unpack_planar_to_u32(buf, pl, size);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        const uint32_t R = size >> 5u;
        const uint32_t ts_pool = pool->num_threads();
        const uint32_t min_subs = ((ts_pool & (ts_pool - 1u)) == 0u) ? ts_pool : (ts_pool * 4u);
        uint32_t q_sub = q;
        while (q_sub > 6u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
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
                barrier_sync_r2b32(bar);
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
                barrier_sync_r2b32(bar);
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
            barrier_sync_r2b32(bar);
        });
    }

    void lch_ifft_u32_par_impl(uint32_t* buf, uint32_t size, uint32_t shift,
                               PinnedThreadPool* pool, bool do_pack, bool do_unpack) const noexcept {
        if (size <= 1u) return;
        if (kt->loc_ops == nullptr || size < 64u || (shift & (size - 1u)) != 0u) {
            lch_ifft_scalar_par(buf, size, shift, pool);
            return;
        }
        auto* pl = reinterpret_cast<uint8_t*>(buf);
        if (!pool || pool->num_threads() <= 1u || size < 32768u) {
            if (do_pack) kt->loc_ops->pack_u32_to_planar(pl, buf, size);
            lch_ifft_planar_st(pl, size, shift);
            if (do_unpack) kt->loc_ops->unpack_planar_to_u32(buf, pl, size);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        const uint32_t R = size >> 5u;
        const uint32_t ts_pool = pool->num_threads();
        const uint32_t min_subs = ((ts_pool & (ts_pool - 1u)) == 0u) ? ts_pool : (ts_pool * 4u);
        uint32_t q_sub = q;
        while (q_sub > 6u && (uint32_t{1} << (q - q_sub)) < min_subs) {
            --q_sub;
        }
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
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
            barrier_sync_r2b32(bar);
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
                barrier_sync_r2b32(bar);
            }
            if (do_unpack) {
                const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(R) * lt) / ts);
                const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(R) * (lt + 1u)) / ts);
                if (rb < re) {
                    kt->loc_ops->unpack_planar_to_u32(
                        buf + static_cast<size_t>(rb) * 32u, pl + static_cast<size_t>(rb) * 128u, (re - rb) * 32u);
                }
                barrier_sync_r2b32(bar);
            }
        });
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
                                                           uint32_t* out) const noexcept {
        alignas(64) uint32_t roots_buf[1024];
        for (uint32_t i = 0u; i < e; ++i) roots_buf[i] = point(pidxs[i]);
        uint32_t starts32[32];
        uint8_t degs32[32];
        for (uint32_t l = 0u; l < 32u; ++l) {
            const uint32_t sb = (e * l) / 32u;
            const uint32_t se = (e * (l + 1u)) / 32u;
            starts32[l] = sb;
            degs32[l] = static_cast<uint8_t>(se - sb);
        }
        alignas(64) uint32_t polys_a[32u * 33u];
        alignas(64) uint32_t polys_b[16u * 65u];
        alignas(64) uint8_t work16k[16384];
        kt->loc_ops->subproduct_batch32(roots_buf, starts32, degs32, polys_a, work16k,
                                        batch32_tw_s, s_gamma.data(), b.data(), tw_b0, alpha, tw_beta);

        uint32_t cur_degs[32];
        for (uint32_t l = 0u; l < 32u; ++l) cur_degs[l] = degs32[l];
        uint32_t* src_p = polys_a;
        uint32_t* dst_p = polys_b;
        uint32_t cur_cnt = 32u;
        uint32_t cur_stride = 33u;
        alignas(64) uint32_t tmp_a[1024];
        alignas(64) uint32_t tmp_b[1024];
        while (cur_cnt > 1u) {
            const uint32_t pairs = cur_cnt >> 1u;
            const uint32_t next_stride = (cur_stride - 1u) * 2u + 1u;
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
        if (kt->loc_ops != nullptr && e >= 64u && e <= 1024u &&
            pidxs[e - 1u] != pidxs[0] + e - 1u) {
            lch_subproduct_tree_batch32_leaf(pidxs, e, out);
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
    void lch_fft_scalar_par(uint32_t* buf, uint32_t size, uint32_t shift,
                            PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || size < 16384u) {
            lch_fft_scalar(buf, size, shift);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        const uint32_t ts_pool = pool->num_threads();
        uint32_t q_sub = q;
        while (q_sub > 0u && ((uint32_t{1} << (q - q_sub)) < ts_pool || (uint32_t{1} << q_sub) > 4096u)) {
            --q_sub;
        }
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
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
                barrier_sync_r2b32(bar);
            }
            if (q_sub > 0u) {
                const uint32_t sub_sz = uint32_t{1} << q_sub;
                const uint32_t num_subs = size >> q_sub;
                for (uint32_t s = lt; s < num_subs; s += ts) {
                    lch_fft_scalar(buf + static_cast<size_t>(s) * sub_sz, sub_sz, shift + s * sub_sz);
                }
                barrier_sync_r2b32(bar);
            }
        });
    }

    void lch_ifft_scalar_par(uint32_t* buf, uint32_t size, uint32_t shift,
                             PinnedThreadPool* pool) const noexcept {
        if (!pool || pool->num_threads() <= 1u || size < 16384u) {
            lch_ifft_scalar(buf, size, shift);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        const uint32_t ts_pool = pool->num_threads();
        uint32_t q_sub = q;
        while (q_sub > 0u && ((uint32_t{1} << (q - q_sub)) < ts_pool || (uint32_t{1} << q_sub) > 4096u)) {
            --q_sub;
        }
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            const uint32_t lt = ctx.global_tid;
            const uint32_t ts = ctx.num_threads;
            SpinBarrier* bar = ctx.global_barrier;
            if (q_sub > 0u) {
                const uint32_t sub_sz = uint32_t{1} << q_sub;
                const uint32_t num_subs = size >> q_sub;
                for (uint32_t s = lt; s < num_subs; s += ts) {
                    lch_ifft_scalar(buf + static_cast<size_t>(s) * sub_sz, sub_sz, shift + s * sub_sz);
                }
                barrier_sync_r2b32(bar);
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
                barrier_sync_r2b32(bar);
            }
        });
    }

    void lch_eval_poly_on_block_par(const uint32_t* coeffs,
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
            lch_fft_u32_par_impl(out, block_size, shift, pool, true, true);
            return;
        }
        const uint32_t q = log2_pow2_u32(block_size);
        const uint32_t lead_val = gf_mul(coeffs[block_size], eval_s_bar_point(q, shift));
        std::memcpy(out, coeffs, static_cast<size_t>(block_size) * sizeof(uint32_t));
        out[0] ^= lead_val;
        lch_fft_u32_par_impl(out, block_size, shift, pool, true, true);
    }

    // Parallel Zero-Alloc Monic LCH Subproduct Tree (requires >= 5*S + 128 scratch words):
    //   Splits into P in {2, 4, 8, 16, 32, 64} independent subtrees, runs them in parallel, then merges bottom-up!
    void lch_subproduct_tree_idx_par(const uint32_t* pidxs,
                                     uint32_t e,
                                     uint32_t* out,
                                     uint32_t* scratch,
                                     PinnedThreadPool* pool) const noexcept {
        if (e <= 2u || is_aligned_dyadic_coset(pidxs, e)) {
            lch_subproduct_tree_idx(pidxs, e, out, scratch);
            return;
        }
        if (!pool || pool->num_threads() <= 1u || e < 4096u ||
            pidxs[e - 1u] == pidxs[0] + e - 1u) {
            lch_subproduct_tree_idx(pidxs, e, out, scratch);
            return;
        }
        const uint32_t S = next_pow2_u32(e);
        uint32_t P = 1u;
        while ((P << 1u) <= pool->num_threads() && (P << 1u) <= 64u &&
               (S >> 1u) >= (P << 1u) * 256u) {
            P <<= 1u;
        }
        if (P <= 1u) {
            lch_subproduct_tree_idx(pidxs, e, out, scratch);
            return;
        }

        const uint32_t chunk_s = S / P;
        const size_t leaf_stride = static_cast<size_t>(chunk_s) + 1u;
        uint32_t* cur_polys = scratch;                                       // size P * (chunk_s + 1) = S + P
        uint32_t* work_scr = scratch + static_cast<size_t>(P) * leaf_stride; // size >= 4 * S

        uint32_t degs[64]{};
        uint32_t starts[64]{};
        for (uint32_t p = 0u; p < P; ++p) {
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(e) * p) / P);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(e) * (p + 1u)) / P);
            starts[p] = sb;
            degs[p] = se - sb;
        }

        // Phase 1: Build all P independent leaf subproduct trees in parallel (0 barriers!)
        pool->dispatch_shard_chunk_parallel(
            P, [&](const ThreadContext&, size_t pb, size_t pe) {
                for (size_t p = pb; p < pe; ++p) {
                    uint32_t* dst_p = cur_polys + p * leaf_stride;
                    uint32_t* scr_p = work_scr + p * (static_cast<size_t>(chunk_s) * 4u);
                    lch_subproduct_tree_idx(pidxs + starts[p], degs[p], dst_p, scr_p);
                }
            });

        // Phase 2: Bottom-up pairwise merges (cur_cnt = P -> P/2 -> ... -> 2 -> 1)
        uint32_t cur_cnt = P;
        size_t cur_stride = leaf_stride;
        uint32_t* next_polys = work_scr + static_cast<size_t>(S) * 2u;  // [2*S .. 3*S + P] inside work_scr
        while (cur_cnt > 2u) {
            const uint32_t num_pairs = cur_cnt >> 1u;
            const uint32_t pair_s = S / num_pairs;
            const size_t next_stride = static_cast<size_t>(pair_s) + 1u;
            uint32_t next_degs[64]{};
            for (uint32_t j = 0u; j < num_pairs; ++j) {
                next_degs[j] = degs[2u * j] + degs[2u * j + 1u];
            }
            pool->dispatch_shard_chunk_parallel(
                num_pairs, [&](const ThreadContext&, size_t jb, size_t je) {
                    for (size_t j = jb; j < je; ++j) {
                        const uint32_t d_a = degs[2u * j];
                        const uint32_t d_b = degs[2u * j + 1u];
                        const uint32_t d = d_a + d_b;
                        const uint32_t sm = next_pow2_u32(d);
                        const uint32_t* pa = cur_polys + (2u * j) * cur_stride;
                        const uint32_t* pb_ptr = cur_polys + (2u * j + 1u) * cur_stride;
                        uint32_t* buf_a = work_scr + j * (static_cast<size_t>(pair_s) * 2u);
                        uint32_t* buf_b = buf_a + sm;
                        uint32_t* dst_j = next_polys + j * next_stride;
                        lch_mul_monic_polys(pa, d_a, pb_ptr, d_b, dst_j, buf_a, buf_b, sm);
                    }
                });
            std::memcpy(cur_polys, next_polys,
                        static_cast<size_t>(num_pairs) * next_stride * sizeof(uint32_t));
            for (uint32_t j = 0u; j < num_pairs; ++j) degs[j] = next_degs[j];
            cur_cnt = num_pairs;
            cur_stride = next_stride;
        }

        // Final top merge of the last 2 halves into `out` using cooperative parallel SIMD FFT!
        const uint32_t d_a = degs[0];
        const uint32_t d_b = degs[1];
        const uint32_t* pa = cur_polys;
        const uint32_t* pb_ptr = cur_polys + cur_stride;
        uint32_t* buf_a = work_scr;
        uint32_t* buf_b = work_scr + S;
        std::memcpy(buf_a, pa, static_cast<size_t>(d_a + 1u) * sizeof(uint32_t));
        if (d_a + 1u < S) {
            std::memset(buf_a + (d_a + 1u), 0, static_cast<size_t>(S - (d_a + 1u)) * sizeof(uint32_t));
        }
        std::memcpy(buf_b, pb_ptr, static_cast<size_t>(d_b + 1u) * sizeof(uint32_t));
        if (d_b + 1u < S) {
            std::memset(buf_b + (d_b + 1u), 0, static_cast<size_t>(S - (d_b + 1u)) * sizeof(uint32_t));
        }
        if (kt->loc_ops != nullptr && S >= 64u) {
            lch_fft_u32_par_impl(buf_a, S, 0u, pool, true, false);
            lch_fft_u32_par_impl(buf_b, S, 0u, pool, true, false);
            const uint32_t n_blks = S >> 5u;
            pool->dispatch_shard_chunk_parallel(
                n_blks, [&](const ThreadContext&, size_t bb, size_t be) {
                    if (bb < be) {
                        kt->loc_ops->gf32_mul_planar(
                            reinterpret_cast<uint8_t*>(buf_a) + bb * 128u,
                            reinterpret_cast<const uint8_t*>(buf_b) + bb * 128u,
                            (be - bb) * 128u, alpha, tw_beta);
                    }
                });
            lch_ifft_u32_par_impl(buf_a, S, 0u, pool, false, true);
        } else {
            lch_fft_scalar_par(buf_a, S, 0u, pool);
            lch_fft_scalar_par(buf_b, S, 0u, pool);
            pool->dispatch_shard_chunk_parallel(
                S, [&](const ThreadContext&, size_t ib, size_t ie) {
                    for (size_t i = ib; i < ie; ++i) buf_a[i] = gf_mul(buf_a[i], buf_b[i]);
                });
            lch_ifft_scalar_par(buf_a, S, 0u, pool);
        }
        if (e < S) {
            std::memcpy(out, buf_a, static_cast<size_t>(e + 1u) * sizeof(uint32_t));
        } else {
            std::memcpy(out, buf_a, static_cast<size_t>(S) * sizeof(uint32_t));
            const uint32_t q = log2_pow2_u32(S);
            if (gamma != 0u && q < 24u) out[0] ^= s_gamma[q];
            out[S] = (q < 24u) ? b[q] : 1u;
        }
    }

    // ------------------------------------------------------------------------
    // Slab Ingress / Egress Helpers (Zero-Copy on 128B*k, Pad/Unpad on 64B Tail)
    // ------------------------------------------------------------------------

    inline void load_row_slice(uint8_t* dst_row,
                               const uint8_t* src_shard,
                               size_t off,
                               size_t len) const noexcept {
        if (len == 64u) {
            pad_64_to_128(dst_row, src_shard + off);
        } else {
            kt->copy_mem(dst_row, src_shard + off, len);
        }
    }

    inline void store_row_slice(uint8_t* dst_shard,
                                const uint8_t* src_row,
                                size_t off,
                                size_t len,
                                bool nt_store) const noexcept {
        if (len == 64u) {
            unpad_128_to_64(dst_shard + off, src_row);
        } else if (nt_store) {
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
        if (len == 64u) {
            alignas(64) uint8_t tmp128[128];
            kt->tower32_scale(tmp128, src_row, tw, 128u);
            unpad_128_to_64(dst_shard + off, tmp128);
        } else {
            kt->tower32_scale(dst_shard + off, src_row, tw, len);
        }
    }

    inline void xor_scaled_row_into_shard(uint8_t* dst_shard,
                                          const uint8_t* src_row,
                                          const Tower32Twiddle& tw,
                                          size_t off,
                                          size_t len) const noexcept {
        if (len == 64u) {
            alignas(64) uint8_t tmp128[128];
            kt->tower32_scale(tmp128, src_row, tw, 128u);
            unpad_xor_128_into_64(dst_shard + off, tmp128);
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

    // Iterative L1d-resident forward FFT (top-down from q - 1 down to 0).
    void fft_rec_st(uint8_t* slab,
                    uint32_t q,
                    uint32_t shift,
                    size_t stride,
                    uint32_t out_lim) const noexcept {
        if (q == 0u || q > kMaxPhiLCH32Dim || out_lim == 0u) return;
        const uint32_t size = uint32_t{1} << q;
        if (out_lim > size) out_lim = size;

        // Output-pruned top recursion
        if (out_lim < size) {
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
                fft_rec_st(slab, q - 1u, shift, stride, out_lim);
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
                fft_rec_st(slab, q - 1u, shift, stride, half);
                fft_rec_st(slab + static_cast<size_t>(half) * stride,
                           q - 1u, shift + half, stride, out_lim - half);
            }
            return;
        }

        // Cache-oblivious split while working set exceeds L1d
        if (q >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, true, step, tier, use_f4);
            exec_top_fft_step(slab, q, shift, stride, step, tier, use_f4);
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                fft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                           sub_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            return;
        }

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

    void ifft_rec_st(uint8_t* slab,
                     uint32_t q,
                     uint32_t shift,
                     size_t stride,
                     uint32_t in_lim) const noexcept {
        if (q == 0u || q > kMaxPhiLCH32Dim) return;
        const uint32_t size = uint32_t{1} << q;
        if (in_lim > size) in_lim = size;
        if (in_lim == 0u) {
            std::memset(slab, 0, static_cast<size_t>(size) * stride);
            return;
        }

        // Input-pruned top recursion
        if (in_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const uint32_t w = twiddle_raw(st, shift);
            const bool is_gf16 = ((w >> 16u) == 0u);
            if (in_lim <= half) {
                ifft_rec_st(slab, q - 1u, shift, stride, in_lim);
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_inv_zero_hi(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw, alpha, stride);
                    }
                } else {
                    const Tower32Twiddle tw_1x = make_tower32_twiddle(w ^ 1u, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_inv_zero_hi(slab + static_cast<size_t>(i) * stride,
                                                   slab + static_cast<size_t>(i + half) * stride,
                                                   tw_1x, stride);
                    }
                }
            } else {
                ifft_rec_st(slab, q - 1u, shift, stride, half);
                ifft_rec_st(slab + static_cast<size_t>(half) * stride,
                            q - 1u, shift + half, stride, in_lim - half);
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_inv(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                } else {
                    const Tower32Twiddle tw = make_tower32_twiddle(w, alpha, beta);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower32_r2_inv(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride,
                                           tw, stride);
                    }
                }
            }
            return;
        }

        // Cache-oblivious split while working set exceeds L1d
        if (q >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, true, step, tier, use_f4);
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                            sub_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            exec_top_ifft_step(slab, q, shift, stride, step, tier, use_f4);
            return;
        }

        // Plan L1d stage groups top-down, then execute in exact reverse order bottom-up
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

    // Zero-copy shard ingress IFFT leaf: Stage 0 reads directly from `src_shards[0..size-1] + src_off`!
    // Preconditions: q >= 1, stride % 128 == 0, kt->loc_ops != nullptr, (shift & (size - 1)) == 0.
    // All pointers in `src_shards[0..size-1]` must be non-NULL.
    void ifft_rec_st_from_ptrs(uint8_t* slab,
                               uint32_t q,
                               uint32_t shift,
                               size_t stride,
                               R2b32PtrSlice src_shards,
                               size_t src_off) const noexcept {
        constexpr uint32_t kMaxLeafStagePtrs = 512u;
        const uint32_t size = uint32_t{1} << q;
        if (q >= 2u && (static_cast<size_t>(size) * stride > kL1ResidentBytes ||
                        (!src_shards.u8 && size > kMaxLeafStagePtrs))) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, true, step, tier, use_f4);
            if (step >= q) {
                // Keep sub_q >= 1 so Stage 0 ALWAYS executes in the leaf!
                if (q == 3u) {
                    step = 2u;
                    tier = StageTier::GF256;
                    use_f4 = false;
                } else {
                    step = 1u;
                    tier = stage_tier_in_block(q - 1u, shift, q);
                    use_f4 = false;
                }
            }
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st_from_ptrs(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                                      sub_q, shift + b_idx * sub_sz, stride,
                                      src_shards.sub(b_idx * sub_sz), src_off);
            }
            exec_top_ifft_step(slab, q, shift, stride, step, tier, use_f4);
            return;
        }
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

    // Zero-copy shard egress FFT leaf: Stage 0 writes directly into `dst_shards[0..out_lim-1] + dst_off`!
    // Preconditions: q >= 1, stride % 128 == 0, kt->loc_ops != nullptr, (shift & (size - 1)) == 0.
    void fft_rec_st_to_ptrs(uint8_t* slab,
                            uint32_t q,
                            uint32_t shift,
                            size_t stride,
                            uint8_t* const* dst_shards,
                            size_t dst_off,
                            uint32_t out_lim,
                            bool nt_store = false) const noexcept {
        if (q == 0u || out_lim == 0u) return;
        const uint32_t size = uint32_t{1} << q;
        if (out_lim > size) out_lim = size;
        if (q >= 2u && out_lim < size) {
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
                fft_rec_st_to_ptrs(slab, q - 1u, shift, stride, dst_shards, dst_off, out_lim, nt_store);
            } else {
                if (is_gf16) {
                    const TowerTwiddle tw = make_tower_twiddle(static_cast<uint16_t>(w), alpha);
                    for (uint32_t i = 0u; i < half; ++i) {
                        kt->tower16_r2_fwd(slab + static_cast<size_t>(i) * stride,
                                           slab + static_cast<size_t>(i + half) * stride, tw, stride);
                    }
                } else {
                    const r2b32::LinTw32 ltw = make_lin_tw32_fast(w);
                    kt->loc_ops->tower32_r2_rows_lin(
                        slab, slab + static_cast<size_t>(half) * stride, half, stride, ltw, true);
                }
                fft_rec_st_to_ptrs(slab, q - 1u, shift, stride, dst_shards, dst_off, half, nt_store);
                fft_rec_st_to_ptrs(slab + static_cast<size_t>(half) * stride,
                                   q - 1u, shift + half, stride, dst_shards + half, dst_off, out_lim - half,
                                   nt_store);
            }
            return;
        }
        if (q >= 2u && static_cast<size_t>(size) * stride > kL1ResidentBytes) {
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, true, step, tier, use_f4);
            if (step >= q) {
                // Keep sub_q >= 1 so Stage 0 ALWAYS executes in the leaf!
                if (q == 3u) {
                    step = 2u;
                    tier = StageTier::GF256;
                    use_f4 = false;
                } else {
                    step = 1u;
                    tier = stage_tier_in_block(q - 1u, shift, q);
                    use_f4 = false;
                }
            }
            exec_top_fft_step(slab, q, shift, stride, step, tier, use_f4);
            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            const uint32_t nsub = uint32_t{1} << step;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                fft_rec_st_to_ptrs(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                                   sub_q, shift + b_idx * sub_sz, stride,
                                   dst_shards + b_idx * sub_sz, dst_off, sub_sz, nt_store);
            }
            return;
        }
        // L1d leaf: run stages q-1 .. 1 in-place, then Stage 0 straight into dst_shards!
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
                kt->loc_ops->tower32_leaf_lin(slab, size, stride, st_lo, rem - 1u, base_tw, tw32_diff_lin, true);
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
        kt->loc_ops->tower32_st0_fwd_to_ptrs(
            slab, size, stride, dst_shards, dst_off, out_lim, tw0, tw32_diff_lin[0], nt_store);
    }

    // ------------------------------------------------------------------------
    // Cooperative Multi-Threaded Butterfly Stages (ts > 1, bar != nullptr)
    // ------------------------------------------------------------------------

    void par_stage_sub_r8(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st_lo,
                          size_t stride, bool forward,
                          uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st_lo + 2u >= kMaxPhiLCH32Dim) return;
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
        barrier_sync_r2b32(bar);
    }

    void par_stage_r4(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st_lo,
                      size_t stride, bool forward, StageTier tier, bool use_f4,
                      uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st_lo + 1u >= kMaxPhiLCH32Dim) return;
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
        barrier_sync_r2b32(bar);
    }

    void par_stage_r2(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                      size_t stride, bool forward, StageTier tier,
                      uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return;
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
        barrier_sync_r2b32(bar);
    }

    void par_stage_r2_fwd_pruned(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                                 size_t stride, uint32_t out_lim, StageTier tier,
                                 uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return;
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
        barrier_sync_r2b32(bar);
    }

    void par_stage_r2_inv_pruned(uint8_t* slab, uint32_t size, uint32_t shift, uint32_t st,
                                 size_t stride, uint32_t in_lim, StageTier tier,
                                 uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (st >= kMaxPhiLCH32Dim) return;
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
        barrier_sync_r2b32(bar);
    }

    // ------------------------------------------------------------------------
    // Multi-Stage Strided L2 Staging-Tile Scheduler (Plonky3-inspired)
    //   Gathers a closed strided cube of 2^g runs (each run_bytes >= 256 B)
    //   into per-worker L2-resident staging tile, executes ALL g stages inside
    //   L1/L2 via existing subfield-collapsed GFNI/portable kernels (0 barriers),
    //   and scatters back ONCE (with NT streaming stores when slab exceeds LLC).
    // ------------------------------------------------------------------------

    inline bool can_use_nt_stores() const noexcept {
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

    void exec_staged_window(uint8_t* dst_or_acc,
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
            barrier_sync_r2b32(bar);
        }
    }

    // Unified partial-stage cooperative FFT (stages start_q-1 .. 0 across ALL size = 2^q rows).
    // Flattens sibling sub-blocks into ONE work domain per stage (8x fewer barriers!).
    void fft_slab_partial(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                          uint32_t start_q, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                          StageCtx stg = {}) const noexcept {
        if (start_q == 0u || size <= 1u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (start_q > q) start_q = q;
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;

        StagePlan sp{};
        if (plan_staged_top_windows(q, start_q, shift, stride, eff_ts, stg, sp)) {
            for (uint32_t wi = sp.num_windows; wi > 0u; --wi) {
                const StageWindow& w = sp.wins[wi - 1u];
                exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   true, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg);
            }
            const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
            const uint32_t num_subs = size >> sp.q_bot;
            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
            for (uint32_t s = sb; s < se; ++s) {
                fft_rec_st(slab + static_cast<size_t>(s) * sub_sz * stride,
                           sp.q_bot, shift + s * sub_sz, stride, sub_sz);
            }
            if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
            return;
        }
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << start_q;
            const uint32_t nsub = size >> start_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                fft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                           start_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            return;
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
                par_stage_sub_r8(slab, size, shift, rem - 3u, stride, true, lt, ts, bar);
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                par_stage_r4(slab, size, shift, rem - 2u, stride, true, pair_tier, use_f4, lt, ts, bar);
                rem -= 2u;
            } else {
                par_stage_r2(slab, size, shift, rem - 1u, stride, true, t_hi, lt, ts, bar);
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
            barrier_sync_r2b32(bar);
        }
    }

    // Unified partial-stage cooperative IFFT (stages 0 .. stop_q-1 across ALL size = 2^q rows).
    void ifft_slab_partial(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                           uint32_t stop_q, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                           StageCtx stg = {}) const noexcept {
        if (stop_q == 0u || size <= 1u) return;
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
            if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
            for (uint32_t wi = 0u; wi < sp.num_windows; ++wi) {
                const StageWindow& w = sp.wins[wi];
                exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   false, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg);
            }
            return;
        }
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << stop_q;
            const uint32_t nsub = size >> stop_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                            stop_q, shift + b_idx * sub_sz, stride, sub_sz);
            }
            return;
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
            barrier_sync_r2b32(bar);
        }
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
                par_stage_sub_r8(slab, size, shift, ps.st_lo, stride, false, lt, ts, bar);
            } else if (ps.step == 2u) {
                par_stage_r4(slab, size, shift, ps.st_lo, stride, false, ps.tier, ps.use_f4, lt, ts, bar);
            } else {
                par_stage_r2(slab, size, shift, ps.st_lo, stride, false, ps.tier, lt, ts, bar);
            }
        }
    }

    // Unified slab FFT / IFFT entry points (both single-thread & cooperative ButterflyParallel).
    void fft_slab(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                  uint32_t out_lim, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                  StageCtx stg = {}) const noexcept {
        if (size <= 1u || out_lim == 0u) return;
        if (out_lim > size) out_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            fft_rec_st(slab, q, shift, stride, out_lim);
            return;
        }
        if (out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const StageTier tier = stage_tier_in_block(st, shift, q);
            if (out_lim <= half) {
                par_stage_r2_fwd_pruned(slab, size, shift, st, stride, out_lim, tier, lt, ts, bar);
                fft_slab(slab, half, shift, stride, out_lim, lt, ts, bar, stg);
            } else {
                par_stage_r2(slab, size, shift, st, stride, true, tier, lt, ts, bar);
                fft_slab(slab, half, shift, stride, half, lt, ts, bar, stg);
                fft_slab(slab + static_cast<size_t>(half) * stride,
                         half, shift + half, stride, out_lim - half, lt, ts, bar, stg);
            }
            return;
        }
        fft_slab_partial(slab, size, shift, stride, q, lt, ts, bar, stg);
    }

    void ifft_slab(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                   uint32_t in_lim, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                   StageCtx stg = {}) const noexcept {
        if (size <= 1u) return;
        if (in_lim > size) in_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (ts <= 1u || !bar) {
            ifft_rec_st(slab, q, shift, stride, in_lim);
            return;
        }
        if (in_lim == 0u) {
            const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(size) * lt) / ts);
            const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(size) * (lt + 1u)) / ts);
            if (rb < re) {
                std::memset(slab + static_cast<size_t>(rb) * stride, 0,
                            static_cast<size_t>(re - rb) * stride);
            }
            barrier_sync_r2b32(bar);
            return;
        }
        if (in_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const StageTier tier = stage_tier_in_block(st, shift, q);
            if (in_lim <= half) {
                ifft_slab(slab, half, shift, stride, in_lim, lt, ts, bar, stg);
                par_stage_r2_inv_pruned(slab, size, shift, st, stride, in_lim, tier, lt, ts, bar);
            } else {
                ifft_slab(slab, half, shift, stride, half, lt, ts, bar, stg);
                ifft_slab(slab + static_cast<size_t>(half) * stride,
                          half, shift + half, stride, in_lim - half, lt, ts, bar, stg);
                par_stage_r2(slab, size, shift, st, stride, false, tier, lt, ts, bar);
            }
            return;
        }
        ifft_slab_partial(slab, size, shift, stride, q, lt, ts, bar, stg);
    }

    // Fused IFFT + XOR accumulate into `acc`: computes `acc ^= IFFT(tmp)`!
    void ifft_slab_xor_acc(uint8_t* acc,
                           uint8_t* tmp,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t in_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar,
                           StageCtx stg = {}) const noexcept {
        if (size <= 1u) {
            if (lt == 0u) kt->xor_mem(acc, tmp, stride);
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        if (in_lim > size) in_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (in_lim == size && q >= 1u) {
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
                if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
                for (uint32_t wi = 0u; wi + 1u < sp.num_windows; ++wi) {
                    const StageWindow& w = sp.wins[wi];
                    exec_staged_window(tmp, tmp, q, shift, stride, w.s_lo, w.s_hi,
                                       false, StagedIoMode::InPlace, true,
                                       eff_lt, eff_ts, eff_bar, stg);
                }
                const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
                exec_staged_window(acc, tmp, q, shift, stride, w_top.s_lo, w_top.s_hi,
                                   false, StagedIoMode::XorAcc, false,
                                   eff_lt, eff_ts, eff_bar, stg);
                return;
            }
            uint32_t step = 1u;
            StageTier tier = StageTier::GF2p32;
            bool use_f4 = false;
            choose_top_step(q, shift, /*allow_f4=*/false, step, tier, use_f4);

            const uint32_t sub_q = q - step;
            const uint32_t sub_sz = uint32_t{1} << sub_q;
            if (sub_q > 0u) {
                ifft_slab_partial(tmp, size, shift, stride, sub_q, lt, ts, bar, stg);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        // Pruned in_lim < size fallback
        ifft_slab(tmp, size, shift, stride, in_lim, lt, ts, bar, stg);
        const uint32_t rb = static_cast<uint32_t>((static_cast<uint64_t>(size) * lt) / ts);
        const uint32_t re = static_cast<uint32_t>((static_cast<uint64_t>(size) * (lt + 1u)) / ts);
        for (uint32_t i = rb; i < re; ++i) {
            kt->xor_mem(acc + static_cast<size_t>(i) * stride,
                        tmp + static_cast<size_t>(i) * stride, stride);
        }
        if (ts > 1u) barrier_sync_r2b32(bar);
    }

    // Out-of-place FFT: writes `dst = FFT(src)` without mutating `src`.
    void fft_slab_from_src(uint8_t* dst,
                           const uint8_t* src,
                           uint32_t size,
                           uint32_t shift,
                           size_t stride,
                           uint32_t out_lim,
                           uint32_t lt,
                           uint32_t ts,
                           SpinBarrier* bar,
                           StageCtx stg = {}) const noexcept {
        if (out_lim == 0u) return;
        if (out_lim > size) out_lim = size;
        if (size <= 1u) {
            if (lt == 0u) kt->copy_mem(dst, src, stride);
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        const uint32_t q = log2_pow2_u32(size);
        if (out_lim == size) {
            const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
            const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
            SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;
            StagePlan sp{};
            if (plan_staged_top_windows(q, q, shift, stride, eff_ts, stg, sp)) {
                const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
                exec_staged_window(dst, src, q, shift, stride, w_top.s_lo, w_top.s_hi,
                                   true, StagedIoMode::FromSrc, true,
                                   eff_lt, eff_ts, eff_bar, stg);
                for (uint32_t wi = sp.num_windows - 1u; wi > 0u; --wi) {
                    const StageWindow& w = sp.wins[wi - 1u];
                    exec_staged_window(dst, dst, q, shift, stride, w.s_lo, w.s_hi,
                                       true, StagedIoMode::InPlace, true,
                                       eff_lt, eff_ts, eff_bar, stg);
                }
                const uint32_t sub_sz = uint32_t{1} << sp.q_bot;
                const uint32_t num_subs = size >> sp.q_bot;
                const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * eff_lt) / eff_ts);
                const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(num_subs) * (eff_lt + 1u)) / eff_ts);
                for (uint32_t s = sb; s < se; ++s) {
                    fft_rec_st(dst + static_cast<size_t>(s) * sub_sz * stride,
                               sp.q_bot, shift + s * sub_sz, stride, sub_sz);
                }
                if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
                return;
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            if (q > 3u) {
                fft_slab_partial(dst, size, shift, stride, q - 3u, lt, ts, bar, stg);
            }
            return;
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            if (q > 1u) {
                fft_slab_partial(dst, size, shift, stride, q - 1u, lt, ts, bar, stg);
            }
            return;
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            fft_slab(dst, half, shift, stride, out_lim, lt, ts, bar, stg);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            fft_slab(dst, half, shift, stride, half, lt, ts, bar, stg);
            fft_slab(dst + static_cast<size_t>(half) * stride,
                     half, shift + half, stride, out_lim - half, lt, ts, bar, stg);
        }
    }

    // ------------------------------------------------------------------------
    // Cooperative Zero-Copy Shard Ingress / Egress Slab FFT / IFFT Wrappers
    //   Preconditions: size >= 2, stride % 128 == 0, kt->loc_ops != nullptr,
    //                  (shift & (size - 1)) == 0.
    // ------------------------------------------------------------------------

    void ifft_slab_partial_from_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                                     uint32_t stop_q, R2b32PtrSlice src_shards, size_t src_off,
                                     uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                     StageCtx stg = {}) const noexcept {
        if (stop_q == 0u || size <= 1u) return;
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
            if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
            for (uint32_t wi = 0u; wi < sp.num_windows; ++wi) {
                const StageWindow& w = sp.wins[wi];
                exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   false, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg);
            }
            return;
        }
        if (eff_ts <= 1u) {
            const uint32_t sub_sz = uint32_t{1} << stop_q;
            const uint32_t nsub = size >> stop_q;
            for (uint32_t b_idx = 0u; b_idx < nsub; ++b_idx) {
                ifft_rec_st_from_ptrs(slab + static_cast<size_t>(b_idx) * sub_sz * stride,
                                      stop_q, shift + b_idx * sub_sz, stride,
                                      src_shards.sub(b_idx * sub_sz), src_off);
            }
            return;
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
        barrier_sync_r2b32(bar);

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
                par_stage_sub_r8(slab, size, shift, ps.st_lo, stride, false, lt, ts, bar);
            } else if (ps.step == 2u) {
                par_stage_r4(slab, size, shift, ps.st_lo, stride, false, ps.tier, ps.use_f4, lt, ts, bar);
            } else {
                par_stage_r2(slab, size, shift, ps.st_lo, stride, false, ps.tier, lt, ts, bar);
            }
        }
    }

    void ifft_slab_from_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                             R2b32PtrSlice src_shards, size_t src_off,
                             uint32_t lt, uint32_t ts, SpinBarrier* bar,
                             StageCtx stg = {}) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        ifft_slab_partial_from_ptrs(slab, size, shift, stride, q, src_shards, src_off, lt, ts, bar, stg);
    }

    inline void ifft_slab_from_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                                    const uint8_t* const* src_shards, size_t src_off,
                                    uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                    StageCtx stg = {}) const noexcept {
        ifft_slab_from_ptrs(slab, size, shift, stride, R2b32PtrSlice{src_shards, nullptr, 0u},
                            src_off, lt, ts, bar, stg);
    }

    inline void ifft_slab_xor_acc_from_ptrs(uint8_t* acc, uint8_t* tmp, uint32_t size,
                                            uint32_t shift, size_t stride,
                                            const uint8_t* const* src_shards, size_t src_off,
                                            uint32_t lt, uint32_t ts,
                                            SpinBarrier* bar,
                                            StageCtx stg = {}) const noexcept {
        ifft_slab_xor_acc_from_ptrs(acc, tmp, size, shift, stride,
                                    R2b32PtrSlice{src_shards, nullptr, 0u}, src_off, lt, ts, bar, stg);
    }

    void ifft_slab_xor_acc_from_ptrs(uint8_t* acc, uint8_t* tmp, uint32_t size, uint32_t shift,
                                     size_t stride, R2b32PtrSlice src_shards, size_t src_off,
                                     uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                     StageCtx stg = {}) const noexcept {
        const uint32_t q = log2_pow2_u32(size);
        if (q <= 1u) {
            ifft_slab_from_ptrs(tmp, size, shift, stride, src_shards, src_off, lt, ts, bar, stg);
            if (lt == 0u) {
                for (uint32_t i = 0u; i < size; ++i) {
                    kt->xor_mem(acc + static_cast<size_t>(i) * stride,
                                tmp + static_cast<size_t>(i) * stride, stride);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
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
            if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
            for (uint32_t wi = 0u; wi + 1u < sp.num_windows; ++wi) {
                const StageWindow& w = sp.wins[wi];
                exec_staged_window(tmp, tmp, q, shift, stride, w.s_lo, w.s_hi,
                                   false, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg);
            }
            const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
            exec_staged_window(acc, tmp, q, shift, stride, w_top.s_lo, w_top.s_hi,
                               false, StagedIoMode::XorAcc, false,
                               eff_lt, eff_ts, eff_bar, stg);
            return;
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
        ifft_slab_partial_from_ptrs(tmp, size, shift, stride, sub_q, src_shards, src_off, lt, ts, bar, stg);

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
        if (ts > 1u) barrier_sync_r2b32(bar);
    }

    void fft_slab_partial_to_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                                  uint32_t start_q, uint8_t* const* dst_shards, size_t dst_off,
                                  bool allow_nt, bool nt_store, uint32_t lt, uint32_t ts,
                                  SpinBarrier* bar, StageCtx stg = {}) const noexcept {
        if (start_q == 0u || size <= 1u) return;
        const uint32_t q = log2_pow2_u32(size);
        if (start_q > q) start_q = q;
        const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
        const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
        SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;

        StagePlan sp{};
        if (plan_staged_top_windows(q, start_q, shift, stride, eff_ts, stg, sp)) {
            for (uint32_t wi = sp.num_windows; wi > 0u; --wi) {
                const StageWindow& w = sp.wins[wi - 1u];
                exec_staged_window(slab, slab, q, shift, stride, w.s_lo, w.s_hi,
                                   true, StagedIoMode::InPlace, true,
                                   eff_lt, eff_ts, eff_bar, stg);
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
            if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
            return;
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
            return;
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
                par_stage_sub_r8(slab, size, shift, rem - 3u, stride, true, lt, ts, bar);
                rem -= 3u;
            } else if (rem - q_sub >= 2u && rem >= 2u && t_hi != StageTier::GF2p32 &&
                       stage_tier_in_block(rem - 2u, shift, q) != StageTier::GF2p32) {
                const StageTier t_lo = stage_tier_in_block(rem - 2u, shift, q);
                const StageTier pair_tier = (t_hi == StageTier::GF256 && t_lo == StageTier::GF256)
                                                ? StageTier::GF256
                                                : StageTier::GF65536;
                const bool use_f4 = (pair_tier == StageTier::GF65536 && f4_omega[rem - 2u] != 0u);
                par_stage_r4(slab, size, shift, rem - 2u, stride, true, pair_tier, use_f4, lt, ts, bar);
                rem -= 2u;
            } else {
                par_stage_r2(slab, size, shift, rem - 1u, stride, true, t_hi, lt, ts, bar);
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
        barrier_sync_r2b32(bar);
    }

    void fft_slab_to_ptrs(uint8_t* slab, uint32_t size, uint32_t shift, size_t stride,
                          uint8_t* const* dst_shards, size_t dst_off, uint32_t out_lim,
                          bool allow_nt, bool nt_store, uint32_t lt, uint32_t ts, SpinBarrier* bar,
                          StageCtx stg = {}) const noexcept {
        if (size <= 1u || out_lim == 0u) return;
        if (out_lim > size) out_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        const bool leaf_nt = allow_nt && nt_store;
        if (ts <= 1u || !bar) {
            fft_rec_st_to_ptrs(slab, q, shift, stride, dst_shards, dst_off, out_lim, leaf_nt);
            return;
        }
        if (size == 2u) {
            if (lt == 0u) {
                fft_rec_st_to_ptrs(slab, 1u, shift, stride, dst_shards, dst_off, out_lim, leaf_nt);
            }
            barrier_sync_r2b32(bar);
            return;
        }
        if (out_lim < size) {
            const uint32_t half = size >> 1u;
            const uint32_t st = q - 1u;
            const StageTier tier = stage_tier_in_block(st, shift, q);
            if (out_lim <= half) {
                par_stage_r2_fwd_pruned(slab, size, shift, st, stride, out_lim, tier, lt, ts, bar);
                fft_slab_to_ptrs(slab, half, shift, stride, dst_shards, dst_off, out_lim,
                                 allow_nt, nt_store, lt, ts, bar, stg);
            } else {
                par_stage_r2(slab, size, shift, st, stride, true, tier, lt, ts, bar);
                fft_slab_to_ptrs(slab, half, shift, stride, dst_shards, dst_off, half,
                                 allow_nt, nt_store, lt, ts, bar, stg);
                fft_slab_to_ptrs(slab + static_cast<size_t>(half) * stride,
                                 half, shift + half, stride, dst_shards + half, dst_off, out_lim - half,
                                 allow_nt, nt_store, lt, ts, bar, stg);
            }
            return;
        }
        fft_slab_partial_to_ptrs(slab, size, shift, stride, q, dst_shards, dst_off,
                                 allow_nt, nt_store, lt, ts, bar, stg);
    }

    void fft_slab_from_src_to_ptrs(uint8_t* dst, const uint8_t* src, uint32_t size, uint32_t shift,
                                   size_t stride, uint8_t* const* dst_shards, size_t dst_off,
                                   uint32_t out_lim, bool allow_nt, bool nt_store, uint32_t lt,
                                   uint32_t ts, SpinBarrier* bar, StageCtx stg = {}) const noexcept {
        if (out_lim == 0u || size <= 1u) return;
        if (out_lim > size) out_lim = size;
        const uint32_t q = log2_pow2_u32(size);
        if (q == 1u) {
            if (lt == 0u) {
                const r2b32::LinTw32 tw0 = make_lin_tw32_fast(twiddle_raw(0u, shift));
                kt->loc_ops->tower32_st0_fwd_to_ptrs(
                    src, 2u, stride, dst_shards, dst_off, out_lim, tw0, tw32_diff_lin[0],
                    allow_nt && nt_store);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        if (out_lim == size) {
            const uint32_t eff_ts = (ts <= 1u || !bar) ? 1u : ts;
            const uint32_t eff_lt = (eff_ts <= 1u) ? 0u : lt;
            SpinBarrier* eff_bar = (eff_ts <= 1u) ? nullptr : bar;
            StagePlan sp{};
            if (plan_staged_top_windows(q, q, shift, stride, eff_ts, stg, sp)) {
                const StageWindow& w_top = sp.wins[sp.num_windows - 1u];
                exec_staged_window(dst, src, q, shift, stride, w_top.s_lo, w_top.s_hi,
                                   true, StagedIoMode::FromSrc, true,
                                   eff_lt, eff_ts, eff_bar, stg);
                for (uint32_t wi = sp.num_windows - 1u; wi > 0u; --wi) {
                    const StageWindow& w = sp.wins[wi - 1u];
                    exec_staged_window(dst, dst, q, shift, stride, w.s_lo, w.s_hi,
                                       true, StagedIoMode::InPlace, true,
                                       eff_lt, eff_ts, eff_bar, stg);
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
                if (eff_ts > 1u) barrier_sync_r2b32(eff_bar);
                return;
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            fft_slab_partial_to_ptrs(dst, size, shift, stride, q - 3u, dst_shards, dst_off,
                                     allow_nt, nt_store, lt, ts, bar, stg);
            return;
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            fft_slab_partial_to_ptrs(dst, size, shift, stride, q - 1u, dst_shards, dst_off,
                                     allow_nt, nt_store, lt, ts, bar, stg);
            return;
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            fft_slab_to_ptrs(dst, half, shift, stride, dst_shards, dst_off, out_lim,
                             allow_nt, nt_store, lt, ts, bar, stg);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            fft_slab_to_ptrs(dst, half, shift, stride, dst_shards, dst_off, half,
                             allow_nt, nt_store, lt, ts, bar, stg);
            fft_slab_to_ptrs(dst + static_cast<size_t>(half) * stride,
                             half, shift + half, stride, dst_shards + half, dst_off, out_lim - half,
                             allow_nt, nt_store, lt, ts, bar, stg);
        }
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
    void formal_deriv_slab(uint8_t* slab, uint32_t n, size_t stride,
                           uint32_t lt, uint32_t ts, SpinBarrier* bar) const noexcept {
        if (n <= 1u) {
            if (n == 1u && lt == 0u) std::memset(slab, 0, stride);
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }
        if (ts <= 1u || !bar) {
            formal_deriv_cantor_co_range(slab, n, stride, 0u, stride);
            return;
        }
        const size_t num_cols = stride / 64u;
        if (num_cols >= ts) {
            const size_t base = num_cols / ts;
            const size_t rem = num_cols % ts;
            const size_t cb = lt * base + (lt < rem ? lt : rem);
            const size_t ce = cb + base + (lt < rem ? 1u : 0u);
            formal_deriv_cantor_co_range(slab, n, stride, cb * 64u, ce * 64u);
            barrier_sync_r2b32(bar);
            return;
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
            barrier_sync_r2b32(bar);
        }
    }

    // ------------------------------------------------------------------------
    // Single-Source-of-Truth Checked Workspace Layout
    // ------------------------------------------------------------------------

    struct WsLayout {
        size_t tile_bytes = 128u;
        size_t num_chunks = 1u;
        size_t num_slabs = 1u;
        size_t slab_bytes = 0u;  // T * tile_bytes
        bool use_chunk_parallel = false;
        bool use_hybrid_ccd = false;

        uint8_t* slabs_base = nullptr;      // num_slabs * 2 * slab_bytes
        uint32_t* loc_roots = nullptr;      // HighRate: T; LowRate: n_par
        uint32_t* loc_lam_poly = nullptr;   // HighRate: T + 1; LowRate: n_par + 1
        uint32_t* loc_scratch = nullptr;    // HighRate: max(4*T, 5*T+64); LowRate: max(5*S_tree+64, n_par+3*T)
        uint32_t* loc_aux = nullptr;        // HighRate: 2*T (lam_blk0 + dlam_poly); LowRate: 0
        uint32_t* dirty_blk_list = nullptr; // HighRate: num_blocks
        uint8_t* blk_erased_flag = nullptr; // HighRate: num_blocks
        uint8_t* stage_base = nullptr;      // optional per-worker L2 staging tiles (stage_slots * stage_tile_bytes)
        size_t stage_tile_bytes = 0u;
        size_t stage_slots = 0u;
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
        const size_t has_tail64 = ((shard_bytes & size_t(64u)) != 0u) ? 1u : 0u;
        return n_full + has_tail64;
    }

    inline ChunkDesc chunk_desc(size_t shard_bytes, size_t tile, size_t idx) const noexcept {
        const size_t full128 = shard_bytes & ~size_t(127u);
        const size_t n_full = (full128 == 0u) ? 0u : ceil_div_sz(full128, tile);
        if (idx < n_full) {
            const size_t off = idx * tile;
            const size_t rem = full128 - off;
            return ChunkDesc{off, std::min<size_t>(tile, rem)};
        }
        return ChunkDesc{full128, size_t{64u}};
    }

    size_t layout_ws(size_t shard_bytes,
                     uint8_t* base,
                     size_t cap,
                     WsLayout& out) const noexcept {
        out = WsLayout{};
        if (shard_bytes == 0u || (shard_bytes & size_t(63u)) != 0u) {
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
                    const size_t has_tail64 = ((shard_bytes & size_t(64u)) != 0u) ? 1u : 0u;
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
                        const size_t has_tail64 = ((shard_bytes & size_t(64u)) != 0u) ? 1u : 0u;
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

        out.tile_bytes = tile;
        out.num_chunks = num_chunks;
        out.num_slabs = num_slabs;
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
            out.loc_roots = lay.alloc_array<uint32_t>(t_sz);
            out.loc_lam_poly = lay.alloc_array<uint32_t>(t_sz + 1u);
            // 5*T + 128 words for P<=64 parallel subproduct tree (reused for d_blk_tmp, erased_dvals, erased_inv_d)
            out.loc_scratch = lay.alloc_array<uint32_t>(t_sz * 5u + 128u);
            // lam_blk0[T] + dlam_poly[T]
            out.loc_aux = lay.alloc_array<uint32_t>(t_sz * 2u);
            out.dirty_blk_list = lay.alloc_array<uint32_t>(static_cast<size_t>(num_blocks));
            out.blk_erased_flag = lay.alloc_array<uint8_t>(static_cast<size_t>(num_blocks));
        } else {
            const size_t n_sz = static_cast<size_t>(n_par);
            const size_t t_sz = static_cast<size_t>(T);
            const uint32_t max_e = n_par - K;
            const size_t s_tree = static_cast<size_t>(next_pow2_u32(std::max<uint32_t>(1u, max_e)));
            const size_t scr_words = std::max<size_t>({s_tree * 5u + 128u, n_sz * 5u, n_sz + t_sz * 3u});
            out.loc_roots = lay.alloc_array<uint32_t>(n_sz);
            out.loc_lam_poly = lay.alloc_array<uint32_t>(n_sz + 1u);
            out.loc_scratch = lay.alloc_array<uint32_t>(scr_words);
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
                    out.stage_tile_bytes = st_tile;
                    out.stage_slots = st_slots;
                }
            }
        }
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
        if ((shard_bytes & size_t(63u)) != 0u) {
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
            (void)lay.alloc_array<uint32_t>(t_sz);
            (void)lay.alloc_array<uint32_t>(t_sz + 1u);
            (void)lay.alloc_array<uint32_t>(t_sz * 5u + 128u);
            (void)lay.alloc_array<uint32_t>(t_sz * 2u);
            (void)lay.alloc_array<uint32_t>(static_cast<size_t>(num_blocks));
            (void)lay.alloc_array<uint8_t>(static_cast<size_t>(num_blocks));
        } else {
            const size_t n_sz = static_cast<size_t>(n_par);
            const size_t t_sz = static_cast<size_t>(T);
            const uint32_t max_e = n_par - K;
            const size_t s_tree = static_cast<size_t>(next_pow2_u32(std::max<uint32_t>(1u, max_e)));
            const size_t scr_words = std::max<size_t>({s_tree * 5u + 128u, n_sz * 5u, n_sz + t_sz * 3u});
            (void)lay.alloc_array<uint32_t>(n_sz);
            (void)lay.alloc_array<uint32_t>(n_sz + 1u);
            (void)lay.alloc_array<uint32_t>(scr_words);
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

    void init(const ScheduleConfig& sc,
              const r2b32::R2B32KernelTable* kernels_in,
              bool allow_parent_bump,
              uint32_t max_capacity) {
        if (!kernels_in) {
            throw std::invalid_argument("Regime2BTowerLCH32: null kernel table");
        }
        if (sc.K == 0u || sc.M == 0u || sc.N == 0u ||
            static_cast<uint64_t>(sc.K) + static_cast<uint64_t>(sc.M) !=
                static_cast<uint64_t>(sc.N)) {
            throw std::invalid_argument("Regime2BTowerLCH32: invalid (N, K, M)");
        }
        const uint32_t cap = std::min<uint32_t>(kMaxPhiLCH32Cap, std::max<uint32_t>(2u, max_capacity));
        if (sc.N > cap) {
            throw std::invalid_argument("Regime2BTowerLCH32: N exceeds max_capacity");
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
        use_nt_stores = false;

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

        // Precompute compact SIMD locator & bottom-leaf tables (< 13 KiB)
        tw_beta = make_tower_twiddle(beta, alpha);
        tw_b0 = r2b32::make_lin_tw32(b[0], alpha, beta);
        beta_is_alpha_u = (beta == tower_pack(0u, alpha));
        const uint8_t alpha_sq = gf256_mul(alpha, alpha);
        for (uint32_t x = 0u; x < 256u; ++x) {
            alpha_mul_tbl[x] = gf256_mul(alpha, static_cast<uint8_t>(x));
            alpha_sq_mul_tbl[x] = gf256_mul(alpha_sq, static_cast<uint8_t>(x));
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
            if (profile == PhiLCH32Profile::HighRate) {
                init_high_spillover_static();
            } else {
                init_low_spillover_static();
            }
        }
    }

    void init_high_spillover_static() {
        const uint32_t d = spillover_d;
        if (d <= kSpilloverCauchyMaxD &&
            static_cast<uint64_t>(M) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
            spillover_mode = PhiLCH32SpilloverMode::Cauchy;
            std::vector<uint32_t> s_pts(d), ws_der(d), inv_ws_der(d);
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
            std::vector<uint32_t> ws_u(M), diffs(total), inv_diffs(total);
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

            cauchy_tw.resize(total);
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
            std::vector<uint32_t> pidxs(M);
            for (uint32_t i = 0u; i < M; ++i) pidxs[i] = i;
            std::vector<uint32_t> lam_poly(M + 1u);
            const uint32_t s_tree = next_pow2_u32(std::max<uint32_t>(1u, M));
            std::vector<uint32_t> scr(static_cast<size_t>(s_tree) * 4u);
            lch_subproduct_tree_idx(pidxs.data(), M, lam_poly.data(), scr.data());

            std::vector<uint32_t> lam_ev(T);
            lch_eval_poly_on_block_scalar(lam_poly.data(), M + 1u, 0u, T, lam_ev.data());
            mini_lam_surv.assign(lam_ev.begin() + M, lam_ev.end());

            std::vector<uint32_t> dlam_poly(T, 0u);
            lch_formal_derivative_scalar(lam_poly.data(), M + 1u, dlam_poly.data(), M);
            lch_fft_u32(dlam_poly.data(), T, 0u);
            mini_inv_lam_d.resize(M);
            montgomery_batch_inv(dlam_poly.data(), mini_inv_lam_d.data(), M);
        }
    }

    void init_low_spillover_static() {
        const uint32_t d = spillover_d;
        if (d <= kSpilloverCauchyMaxD &&
            static_cast<uint64_t>(K) * static_cast<uint64_t>(d) <= kSpilloverCauchyMaxEntries) {
            spillover_mode = PhiLCH32SpilloverMode::Cauchy;
            std::vector<uint32_t> s_pts(K), u_pts(d), wu_der(d), inv_wu_der(d), wu_s(K);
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
            std::vector<uint32_t> diffs(total), inv_diffs(total);
            size_t idx = 0u;
            for (uint32_t j = 0u; j < d; ++j) {
                const uint32_t uj = u_pts[j];
                for (uint32_t i = 0u; i < K; ++i) diffs[idx++] = uj ^ s_pts[i];
            }
            montgomery_batch_inv(diffs.data(), inv_diffs.data(), static_cast<uint32_t>(total));

            cauchy_tw.resize(total);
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
            std::vector<uint32_t> pidxs(d);
            for (uint32_t j = 0u; j < d; ++j) pidxs[j] = K + j;
            std::vector<uint32_t> lam_poly(d + 1u);
            const uint32_t s_tree = next_pow2_u32(std::max<uint32_t>(1u, d));
            std::vector<uint32_t> scr(static_cast<size_t>(s_tree) * 4u);
            lch_subproduct_tree_idx(pidxs.data(), d, lam_poly.data(), scr.data());

            std::vector<uint32_t> lam_ev(T);
            lch_eval_poly_on_block_scalar(lam_poly.data(), d + 1u, 0u, T, lam_ev.data());
            mini_lam_surv.assign(lam_ev.begin(), lam_ev.begin() + K);

            std::vector<uint32_t> dlam_poly(T, 0u);
            lch_formal_derivative_scalar(lam_poly.data(), d + 1u, dlam_poly.data(), d);
            lch_fft_u32(dlam_poly.data(), T, 0u);
            mini_inv_lam_d.resize(d);
            montgomery_batch_inv(dlam_poly.data() + K, mini_inv_lam_d.data(), d);
        }
    }

    // ------------------------------------------------------------------------
    // Systematic Encode Core (One Chunk `off`, `len` with Optional Parity Mask)
    //   If `write_parity_mask != nullptr`, ONLY writes parity `j` when mask[j] != 0!
    // ------------------------------------------------------------------------

    void encode_chunk(R2b32PtrSlice data_shards,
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
        const size_t stride = (len == 64u) ? size_t{128u} : len;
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
                if (can_zc_lr && data_shards.u8 == nullptr) {
                    for (uint32_t i = 0u; i < T; ++i) {
                        if (data_shards.get(i) == nullptr) {
                            can_zc_lr = false;
                            break;
                        }
                    }
                }
                if (can_zc_lr) {
                    ifft_slab_from_ptrs(slab_a, T, 0u, stride, data_shards, d_off, lt, ts, bar, stg);
                } else {
                    row_range(K, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        load_or_zero(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i));
                    }
                    if (ts > 1u) barrier_sync_r2b32(bar);
                    ifft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg);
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
                            fft_slab_from_src_to_ptrs(
                                slab_b, slab_a, T, blk * T, stride, parity_shards + written, off, take,
                                allow_nt, eff_nt, lt, ts, bar, stg);
                        } else {
                            fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, take, lt, ts, bar, stg);
                            row_range(take, rb, re);
                            for (uint32_t i = rb; i < re; ++i) {
                                if (!write_parity_mask || write_parity_mask[written + i] != 0u) {
                                    store_row_slice(parity_shards[written + i],
                                                    slab_b + static_cast<size_t>(i) * stride, off, len,
                                                    eff_nt);
                                }
                            }
                            if (ts > 1u) barrier_sync_r2b32(bar);
                        }
                    }
                    written += take;
                }
                return;
            }

            // Spillover LowRate: load K data into slab_a[0..K-1], recover slab_a[K..T-1]
            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_or_zero(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i));
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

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
                if (ts > 1u) barrier_sync_r2b32(bar);
            } else {
                // Static-locator size-T mini-LCH in slab_b
                row_range(K, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i], alpha, beta);
                    kt->tower32_scale(slab_b + static_cast<size_t>(i) * stride,
                                      slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_b, T, 0u, stride, K, lt, ts, bar, stg);
                formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
                fft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg);
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[j], alpha, beta);
                    kt->tower32_scale(slab_a + static_cast<size_t>(K + j) * stride,
                                      slab_b + static_cast<size_t>(K + j) * stride, tw, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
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
            if (ts > 1u) barrier_sync_r2b32(bar);

            // IFFT_0(slab_a) -> polynomial coeffs[0..K-1], then stream bulk parity blocks
            ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg);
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
                        fft_slab_from_src_to_ptrs(
                            slab_b, slab_a, T, blk * T, stride, parity_shards + p_base, off, T,
                            allow_nt, eff_nt, lt, ts, bar, stg);
                    } else {
                        fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, T, lt, ts, bar, stg);
                        row_range(T, rb, re);
                        for (uint32_t i = rb; i < re; ++i) {
                            if (!write_parity_mask || write_parity_mask[p_base + i] != 0u) {
                                store_row_slice(parity_shards[p_base + i],
                                                slab_b + static_cast<size_t>(i) * stride, off, len,
                                                eff_nt);
                            }
                        }
                        if (ts > 1u) barrier_sync_r2b32(bar);
                    }
                }
            }
            return;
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
            bool any_non_null = (data_shards.u8 != nullptr);
            if (data_shards.u8 == nullptr) {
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
                    ifft_slab_from_ptrs(slab_a, T, blk * T, stride,
                                        data_shards.sub(pos), d_off, lt, ts, bar, stg);
                    acc_init = true;
                } else {
                    ifft_slab_xor_acc_from_ptrs(
                        slab_a, slab_b, T, blk * T, stride,
                        data_shards.sub(pos), d_off, lt, ts, bar, stg);
                }
            } else {
                uint8_t* target = acc_init ? slab_b : slab_a;
                row_range(take, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_or_zero(target + static_cast<size_t>(i) * stride, data_shards.get(pos + i));
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                if (!acc_init) {
                    ifft_slab(slab_a, T, blk * T, stride, take, lt, ts, bar, stg);
                    acc_init = true;
                } else {
                    ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar, stg);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
        }

        if (!has_spillover) {
            if (can_zc_blk(0u) && write_parity_mask == nullptr) {
                fft_slab_to_ptrs(slab_a, T, 0u, stride, parity_shards, off, M, allow_nt, eff_nt, lt, ts, bar, stg);
                return;
            }
            fft_slab(slab_a, T, 0u, stride, M, lt, ts, bar, stg);
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (!write_parity_mask || write_parity_mask[i] != 0u) {
                    store_row_slice(parity_shards[i], slab_a + static_cast<size_t>(i) * stride, off, len,
                                    eff_nt);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }

        // Spillover HighRate: FFT_0(h_later) on ALL T slots -> slab_a = h0[0..T-1]
        fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg);
        const uint32_t d = spillover_d;
        // Form discrepancies delta[j] = h0[M + j] ^ u_j into slab_a[M + j] (in-place!)
        row_range(spillover_count, rb, re);
        for (uint32_t j = rb; j < re; ++j) {
            const uint8_t* p = data_shards.get(bulk_k + j);
            if (!p) continue;
            uint8_t* d_row = slab_a + static_cast<size_t>(M + j) * stride;
            if (len == 64u) {
                alignas(64) uint8_t u128[128];
                pad_64_to_128(u128, p + d_off);
                kt->xor_mem(d_row, u128, 128u);
            } else {
                kt->xor_mem(d_row, p + d_off, stride);
            }
        }
        if (ts > 1u) barrier_sync_r2b32(bar);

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
            if (ts > 1u) barrier_sync_r2b32(bar);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg);
            formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
            fft_slab(slab_b, T, 0u, stride, M, lt, ts, bar, stg);
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (write_parity_mask && write_parity_mask[i] == 0u) continue;
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[i], alpha, beta);
                kt->tower32_scale_xor(h_row, slab_b + static_cast<size_t>(i) * stride, tw, stride);
                store_row_slice(parity_shards[i], h_row, off, len, eff_nt);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        }
    }

    void verify_chunk(R2b32PtrSlice data_shards,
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
        if (ts == 1u && mismatch.load(std::memory_order_relaxed) != 0u) return;
        const size_t abs_off = base_off + off;
        const size_t stride = (len == 64u) ? size_t{128u} : len;
        auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
            rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
            re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
        };
        auto cmp_row = [&](const uint8_t* slab_row, const uint8_t* rec_shard) noexcept {
            if (len == 64u) {
                alignas(64) uint8_t tmp64[64];
                unpad_128_to_64(tmp64, slab_row);
                if (sec.xor_cmp_or_reduce(tmp64, rec_shard + abs_off, 64u) != 0u) {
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
                    ifft_slab_from_ptrs(slab_a, T, 0u, stride, data_shards, abs_off, lt, ts, bar, stg);
                } else {
                    row_range(K, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        load_row_slice(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i),
                                       abs_off, len);
                    }
                    if (ts > 1u) barrier_sync_r2b32(bar);
                    ifft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg);
                }
                uint32_t written = 0u;
                for (uint32_t blk = 1u; written < M; ++blk) {
                    const uint32_t take = std::min<uint32_t>(T, M - written);
                    fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, take, lt, ts, bar, stg);
                    row_range(take, rb, re);
                    for (uint32_t i = rb; i < re; ++i) {
                        cmp_row(slab_b + static_cast<size_t>(i) * stride,
                                rec_shards.get(written + i));
                    }
                    if (ts > 1u) barrier_sync_r2b32(bar);
                    written += take;
                }
                return;
            }

            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride, data_shards.get(i),
                               abs_off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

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
                if (ts > 1u) barrier_sync_r2b32(bar);
            } else {
                row_range(K, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_lam_surv[i], alpha, beta);
                    kt->tower32_scale(slab_b + static_cast<size_t>(i) * stride,
                                      slab_a + static_cast<size_t>(i) * stride, tw, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_b, T, 0u, stride, K, lt, ts, bar, stg);
                formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
                fft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg);
                row_range(d, rb, re);
                for (uint32_t j = rb; j < re; ++j) {
                    const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[j], alpha, beta);
                    kt->tower32_scale(slab_a + static_cast<size_t>(K + j) * stride,
                                      slab_b + static_cast<size_t>(K + j) * stride, tw, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            row_range(spillover_count, rb, re);
            for (uint32_t j = rb; j < re; ++j) {
                cmp_row(slab_a + static_cast<size_t>(K + j) * stride,
                        rec_shards.get(bulk_r + j));
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

            ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg);
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t p_base = (blk - 1u) * T;
                fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, T, lt, ts, bar, stg);
                row_range(T, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    cmp_row(slab_b + static_cast<size_t>(i) * stride,
                            rec_shards.get(p_base + i));
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }
            return;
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
                    ifft_slab_from_ptrs(slab_a, T, blk * T, stride,
                                        data_shards.sub(pos), abs_off, lt, ts, bar, stg);
                    acc_init = true;
                } else {
                    ifft_slab_xor_acc_from_ptrs(
                        slab_a, slab_b, T, blk * T, stride,
                        data_shards.sub(pos), abs_off, lt, ts, bar, stg);
                }
            } else {
                uint8_t* target = acc_init ? slab_b : slab_a;
                row_range(take, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_row_slice(target + static_cast<size_t>(i) * stride,
                                   data_shards.get(pos + i), abs_off, len);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                if (!acc_init) {
                    ifft_slab(slab_a, T, blk * T, stride, take, lt, ts, bar, stg);
                    acc_init = true;
                } else {
                    ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar, stg);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
        }

        if (!has_spillover) {
            fft_slab(slab_a, T, 0u, stride, M, lt, ts, bar, stg);
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                cmp_row(slab_a + static_cast<size_t>(i) * stride, rec_shards.get(i));
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }

        fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg);
        const uint32_t d = spillover_d;
        row_range(spillover_count, rb, re);
        for (uint32_t j = rb; j < re; ++j) {
            uint8_t* d_row = slab_a + static_cast<size_t>(M + j) * stride;
            const uint8_t* p = data_shards.get(bulk_k + j);
            if (len == 64u) {
                alignas(64) uint8_t u128[128];
                pad_64_to_128(u128, p + abs_off);
                kt->xor_mem(d_row, u128, 128u);
            } else {
                kt->xor_mem(d_row, p + abs_off, stride);
            }
        }
        if (ts > 1u) barrier_sync_r2b32(bar);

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
            if (ts > 1u) barrier_sync_r2b32(bar);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
            ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg);
            formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
            fft_slab(slab_b, T, 0u, stride, M, lt, ts, bar, stg);
            row_range(M, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                const Tower32Twiddle tw = make_tower32_twiddle(mini_inv_lam_d[i], alpha, beta);
                kt->tower32_scale_xor(h_row, slab_b + static_cast<size_t>(i) * stride, tw, stride);
                cmp_row(h_row, rec_shards.get(i));
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        }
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

    // Helper: accumulate `k_out` (1..4) weighted outputs using LinTw32 (GFNI) or Tower32Twiddle (portable).
    // `srcs[j]` MUST already be shifted to tile offset; writes `out_dsts[d][0 .. len)`.
    inline void accum_fewloss_weights(uint32_t k_out,
                                      uint8_t* const* out_dsts,
                                      const uint8_t* const* srcs,
                                      uint32_t (*w_u32)[256],
                                      uint32_t cnt,
                                      size_t len,
                                      bool first_batch) const noexcept {
        if (kt->loc_ops != nullptr) {
            alignas(64) r2b32::LinTw32 ltw[4][256];
            for (uint32_t d = 0u; d < k_out; ++d) {
                for (uint32_t i = 0u; i < cnt; ++i) {
                    ltw[d][i] = make_lin_tw32_fast(w_u32[d][i]);
                }
            }
            if (k_out == 1u) {
                kt->loc_ops->bary32_accum_1_lin(out_dsts[0], srcs, ltw[0], cnt, len, first_batch, false);
            } else if (k_out == 2u) {
                kt->loc_ops->bary32_accum_2_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                cnt, len, first_batch, false);
            } else if (k_out == 3u) {
                kt->loc_ops->bary32_accum_2_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                cnt, len, first_batch, false);
                kt->loc_ops->bary32_accum_1_lin(out_dsts[2], srcs, ltw[2], cnt, len, first_batch, false);
            } else {
                kt->loc_ops->bary32_accum_2_lin(out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1],
                                                cnt, len, first_batch, false);
                kt->loc_ops->bary32_accum_2_lin(out_dsts[2], out_dsts[3], srcs, ltw[2], ltw[3],
                                                cnt, len, first_batch, false);
            }
            return;
        }
        Tower32Twiddle tw_batch[4][256];
        for (uint32_t d = 0u; d < k_out; ++d) {
            for (uint32_t i = 0u; i < cnt; ++i) {
                tw_batch[d][i] = make_tower32_twiddle(w_u32[d][i], alpha, beta);
            }
        }
        if (k_out == 1u) {
            kt->bary32_accum_1(out_dsts[0], srcs, tw_batch[0], cnt, 0u, len, first_batch, false);
        } else if (k_out == 2u) {
            kt->bary32_accum_2(out_dsts[0], out_dsts[1], srcs, tw_batch[0], tw_batch[1],
                               cnt, 0u, len, first_batch, false);
        } else if (k_out == 3u) {
            kt->bary32_accum_3(out_dsts, srcs, tw_batch[0], tw_batch[1], tw_batch[2],
                               cnt, 0u, len, first_batch, false);
        } else {
            kt->bary32_accum_4(out_dsts, srcs, tw_batch[0], tw_batch[1], tw_batch[2], tw_batch[3],
                               cnt, 0u, len, first_batch, false);
        }
    }

    // ------------------------------------------------------------------------
    // Fastpath A0: HighRate Dual-Lagrange Constant-Weight Few-Loss (1 <= |D| <= min(4, M))
    //   Valid on ALL HighRate Spillover (Cauchy & MiniLCH) AND zero-spillover M == T!
    //   ZERO per-survivor inversions, pure XOR for e==1, (e-1) MACs + XOR when out_cnt==e!
    //   Recovers BOTH erased data and (under RecoverAllErased) erased parities in ONE pass!
    // ------------------------------------------------------------------------

    void decode_dual_lagrange(uint8_t* const* shards,
                              const uint8_t* erased_mask,
                              DecodeMode mode,
                              uint32_t erased_data,
                              uint32_t total_erased,
                              size_t shard_bytes,
                              const WsLayout& ws,
                              PinnedThreadPool* pool) const noexcept {
        const uint32_t e = total_erased;
        uint32_t unk_slots[4]{};
        uint32_t unk_pts[4]{};
        uint32_t u_cnt = 0u;
        // Put erased data slots FIRST so [0..erased_data-1] are always the data targets!
        for (uint32_t i = 0u; i < K && u_cnt < e; ++i) {
            if (erased_mask[i] != 0u) {
                unk_slots[u_cnt] = i;
                unk_pts[u_cnt] = point(data_parent_idx(i));
                ++u_cnt;
            }
        }
        for (uint32_t j = 0u; j < M && u_cnt < e; ++j) {
            if (erased_mask[K + j] != 0u) {
                unk_slots[u_cnt] = K + j;
                unk_pts[u_cnt] = point(parity_parent_idx(j));
                ++u_cnt;
            }
        }
        const uint32_t out_cnt = (mode == DecodeMode::RecoverDataOnly) ? erased_data : e;
        const bool use_xor_shortcut = (out_cnt == e);
        const uint32_t w_cnt = use_xor_shortcut ? (e - 1u) : out_cnt;

        // Precompute e fixed Lagrange denominators inv_den[i] = (prod_{j!=i} (x_i ^ x_j))^{-1}
        uint32_t inv_den[4]{1u, 1u, 1u, 1u};
        Tower32Twiddle tw_inv_den[4]{};
        if (e >= 2u) {
            uint32_t dens_f[4]{1u, 1u, 1u, 1u};
            for (uint32_t i = 0u; i < e; ++i) {
                uint32_t p = 1u;
                for (uint32_t j = 0u; j < e; ++j) {
                    if (j != i) p = gf_mul(p, unk_pts[i] ^ unk_pts[j]);
                }
                dens_f[i] = p;
            }
            montgomery_batch_inv_scalar(dens_f, inv_den, e);
            for (uint32_t i = 0u; i < e; ++i) {
                tw_inv_den[i] = make_tower32_twiddle(inv_den[i], alpha, beta);
            }
        }

        // Process a range of user slots [slot_begin .. slot_end) into `out_dsts[0..out_cnt-1]` (offset 0).
        auto run_slot_slice = [&](uint32_t slot_begin, uint32_t slot_end,
                                  size_t off, size_t len, uint8_t* const* out_dsts) noexcept {
            constexpr uint32_t kBatch = 256u;
            const uint8_t* srcs[kBatch]{};
            uint32_t pts[kBatch]{};
            uint32_t diff_x[4][kBatch]{};
            uint32_t w_u32[4][kBatch]{};
            bool first_batch = true;
            uint32_t cnt = 0u;

            auto flush_batch = [&]() noexcept {
                if (cnt == 0u) return;
                if (e == 1u) {
                    if (kt->loc_ops != nullptr) {
                        kt->loc_ops->bary32_xor_accum(out_dsts[0], srcs, cnt, len, first_batch, false);
                    } else {
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            if (first_batch && j == 0u) kt->copy_mem(out_dsts[0], srcs[0], len);
                            else kt->xor_mem(out_dsts[0], srcs[j], len);
                        }
                    }
                    first_batch = false;
                    cnt = 0u;
                    return;
                }

                // Compute Lagrange weights L_i(x_s) = inv_den[i] * prod_{j!=i} (x_s ^ unk_pts[j])
                for (uint32_t j = 0u; j < e; ++j) {
                    const uint32_t xj = unk_pts[j];
                    for (uint32_t c_i = 0u; c_i < cnt; ++c_i) diff_x[j][c_i] = pts[c_i] ^ xj;
                }
                for (uint32_t mi = 0u; mi < w_cnt; ++mi) {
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
                    const Tower32Twiddle& td = tw_inv_den[mi];
                    for (uint32_t c_i = 0u; c_i < cnt; ++c_i) {
                        w_u32[mi][c_i] = gf32_mul_const(w_u32[mi][c_i], td);
                    }
                }

                if (use_xor_shortcut) {
                    // Compute w_cnt = e - 1 weighted outputs + S_all = XOR_s src_s into out_dsts[e - 1]!
                    if (kt->loc_ops != nullptr) {
                        alignas(64) r2b32::LinTw32 ltw[3][256];
                        for (uint32_t d = 0u; d < w_cnt; ++d) {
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
                            kt->loc_ops->bary32_accum_2_lin(
                                out_dsts[0], out_dsts[1], srcs, ltw[0], ltw[1], cnt, len, first_batch, false);
                            kt->loc_ops->bary32_accum_1_xor_lin(
                                out_dsts[2], out_dsts[3], srcs, ltw[2], cnt, len, first_batch, false);
                        }
                    } else {
                        accum_fewloss_weights(w_cnt, out_dsts, srcs, w_u32, cnt, len, first_batch);
                        for (uint32_t j = 0u; j < cnt; ++j) {
                            if (first_batch && j == 0u) kt->copy_mem(out_dsts[e - 1u], srcs[0], len);
                            else kt->xor_mem(out_dsts[e - 1u], srcs[j], len);
                        }
                    }
                } else {
                    accum_fewloss_weights(out_cnt, out_dsts, srcs, w_u32, cnt, len, first_batch);
                }
                first_batch = false;
                cnt = 0u;
            };

            for (uint32_t slot = slot_begin; slot < slot_end; ++slot) {
                if (erased_mask[slot] != 0u) continue;
                const uint32_t pidx = (slot < K) ? data_parent_idx(slot) : parity_parent_idx(slot - K);
                srcs[cnt] = shards[slot] + off;
                pts[cnt] = point(pidx);
                ++cnt;
                if (cnt == kBatch) flush_batch();
            }
            flush_batch();
            if (first_batch) {
                for (uint32_t d = 0u; d < out_cnt; ++d) std::memset(out_dsts[d], 0, len);
            } else if (use_xor_shortcut && e >= 2u) {
                for (uint32_t d = 0u; d < e - 1u; ++d) {
                    kt->xor_mem(out_dsts[e - 1u], out_dsts[d], len);
                }
            }
        };

        constexpr size_t kBaryTile = 4096u;
        const size_t n_tiles = ceil_div_sz(shard_bytes, kBaryTile);
        const uint32_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;

        if (n_threads > 1u && n_tiles >= n_threads) {
            pool->dispatch_shard_chunk_parallel(
                n_tiles, [&](const ThreadContext&, size_t tb, size_t te) {
                    for (size_t ti = tb; ti < te; ++ti) {
                        const size_t off = ti * kBaryTile;
                        const size_t len = std::min<size_t>(kBaryTile, shard_bytes - off);
                        uint8_t* dst_t[4]{};
                        for (uint32_t d = 0u; d < out_cnt; ++d) dst_t[d] = shards[unk_slots[d]] + off;
                        run_slot_slice(0u, N, off, len, dst_t);
                    }
                });
            return;
        }

        const size_t ws_slab_total = ws.num_slabs * size_t{2u} * ws.slab_bytes;
        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * kBaryTile;
            const size_t len = std::min<size_t>(kBaryTile, shard_bytes - off);
            const size_t slot_stride = (len + 63u) & ~size_t(63u);
            const size_t per_worker = static_cast<size_t>(out_cnt) * slot_stride;
            size_t workers = 1u;
            if (n_threads > 1u && per_worker > 0u && ws.slabs_base != nullptr) {
                workers = std::min<size_t>({
                    static_cast<size_t>(n_threads),
                    ws_slab_total / per_worker,
                    static_cast<size_t>(N / 256u)
                });
            }
            if (workers <= 1u) {
                uint8_t* dst_t[4]{};
                for (uint32_t d = 0u; d < out_cnt; ++d) dst_t[d] = shards[unk_slots[d]] + off;
                run_slot_slice(0u, N, off, len, dst_t);
            } else {
                // Parallel shard-split across `workers` private slices carved strictly inside dead ws.slabs_base!
                pool->dispatch_shard_chunk_parallel(
                    workers, [&](const ThreadContext&, size_t wb, size_t we) {
                        for (size_t wid = wb; wid < we; ++wid) {
                            const uint32_t sb = static_cast<uint32_t>((static_cast<uint64_t>(N) * wid) / workers);
                            const uint32_t se = static_cast<uint32_t>((static_cast<uint64_t>(N) * (wid + 1u)) / workers);
                            uint8_t* priv = ws.slabs_base + wid * per_worker;
                            uint8_t* pdst[4]{};
                            for (uint32_t d = 0u; d < out_cnt; ++d) pdst[d] = priv + d * slot_stride;
                            run_slot_slice(sb, se, off, len, pdst);
                        }
                    });
                for (uint32_t d = 0u; d < out_cnt; ++d) {
                    uint8_t* dst = shards[unk_slots[d]] + off;
                    kt->copy_mem(dst, ws.slabs_base + d * slot_stride, len);
                    for (size_t wid = 1u; wid < workers; ++wid) {
                        kt->xor_mem(dst, ws.slabs_base + wid * per_worker + d * slot_stride, len);
                    }
                }
            }
        }
    }

    void decode_barycentric(uint8_t* const* shards,
                            const uint8_t* erased_mask,
                            const uint32_t* erased_data_slots,
                            uint32_t e,
                            size_t shard_bytes,
                            const WsLayout& ws,
                            PinnedThreadPool* pool) const noexcept {
        uint32_t q_slots[4]{};
        uint32_t q_found = 0u;
        for (uint32_t j = 0u; j < M && q_found < e; ++j) {
            if (erased_mask[K + j] == 0u) {
                q_slots[q_found++] = j;
            }
        }
        uint32_t m_pts[4]{};
        uint32_t q_pts[4]{};
        uint32_t wi_at_m[4]{};
        Tower32Twiddle tw_wi[4]{};
        for (uint32_t mi = 0u; mi < e; ++mi) {
            const uint32_t pidx = data_parent_idx(erased_data_slots[mi]);
            m_pts[mi] = point(pidx);
        }
        for (uint32_t ql = 0u; ql < e; ++ql) {
            q_pts[ql] = point(parity_parent_idx(q_slots[ql]));
        }
        for (uint32_t mi = 0u; mi < e; ++mi) {
            const uint32_t pidx = data_parent_idx(erased_data_slots[mi]);
            const uint32_t xm = m_pts[mi];
            uint32_t num = closed_form_wb_deriv_data(pidx);
            for (uint32_t ql = 0u; ql < e; ++ql) num = gf_mul(num, xm ^ q_pts[ql]);
            uint32_t den = 1u;
            for (uint32_t mj = 0u; mj < e; ++mj) {
                if (mj != mi) den = gf_mul(den, xm ^ m_pts[mj]);
            }
            wi_at_m[mi] = gf_div(num, den);
            tw_wi[mi] = make_tower32_twiddle(wi_at_m[mi], alpha, beta);
        }

        // Process data range [kb..ke) + optional chosen e parities into `out_dsts[0..e-1]` (offset 0).
        auto run_shard_slice = [&](uint32_t kb, uint32_t ke, bool include_q,
                                   size_t off, size_t len, uint8_t* const* out_dsts) noexcept {
            constexpr uint32_t kBatch = 256u;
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
                // Finish denominator product for data shards in SIMD? Already built in dens[] below!
                montgomery_batch_inv(dens, inv_dens, cnt);
                for (uint32_t mi = 0u; mi < e; ++mi) {
                    const Tower32Twiddle& twi = tw_wi[mi];
                    for (uint32_t c_i = 0u; c_i < cnt; ++c_i) {
                        w_u32[mi][c_i] = gf32_mul_const(inv_dens[c_i], twi);
                    }
                    for (uint32_t mj = 0u; mj < e; ++mj) {
                        if (mj == mi) continue;
                        const uint32_t xm = m_pts[mj];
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
                // Multiply dens[] by prod_{ql=0..e-1} (pts[] ^ q_pts[ql]) in 32-wide SIMD!
                for (uint32_t ql = 0u; ql < e; ++ql) {
                    const uint32_t xq = q_pts[ql];
                    for (uint32_t c_i = 0u; c_i < cnt; ++c_i) tmp_q[c_i] = pts[c_i] ^ xq;
                    mul_u32_batch(dens, tmp_q, cnt);
                }
                flush_batch();
            };

            for (uint32_t j = kb; j < ke; ++j) {
                if (erased_mask[j] != 0u) continue;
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
                srcs[cnt] = shards[j] + off;
                pts[cnt] = xj;
                dens[cnt] = wb;
                ++cnt;
                if (cnt == kBatch) flush_data_batch();
            }
            flush_data_batch();

            if (include_q) {
                for (uint32_t ql = 0u; ql < e; ++ql) {
                    const uint32_t pj = q_slots[ql];
                    const uint32_t pidx = parity_parent_idx(pj);
                    const uint32_t xq = q_pts[ql];
                    uint32_t dval = closed_form_wb_val_parity(pidx);
                    for (uint32_t qo = 0u; qo < e; ++qo) {
                        if (qo != ql) dval = gf_mul(dval, xq ^ q_pts[qo]);
                    }
                    srcs[cnt] = shards[K + pj] + off;
                    pts[cnt] = xq;
                    dens[cnt] = dval;
                    ++cnt;
                }
                flush_batch();
            }
            if (first_batch) {
                for (uint32_t d = 0u; d < e; ++d) std::memset(out_dsts[d], 0, len);
            }
        };

        constexpr size_t kBaryTile = 4096u;
        const size_t n_tiles = ceil_div_sz(shard_bytes, kBaryTile);
        const uint32_t n_threads = (pool != nullptr) ? pool->num_threads() : 1u;

        if (n_threads > 1u && n_tiles >= n_threads) {
            pool->dispatch_shard_chunk_parallel(
                n_tiles, [&](const ThreadContext&, size_t tb, size_t te) {
                    for (size_t ti = tb; ti < te; ++ti) {
                        const size_t off = ti * kBaryTile;
                        const size_t len = std::min<size_t>(kBaryTile, shard_bytes - off);
                        uint8_t* dst_t[4]{};
                        for (uint32_t d = 0u; d < e; ++d) dst_t[d] = shards[erased_data_slots[d]] + off;
                        run_shard_slice(0u, K, true, off, len, dst_t);
                    }
                });
            return;
        }

        const size_t ws_slab_total = ws.num_slabs * size_t{2u} * ws.slab_bytes;
        for (size_t ti = 0u; ti < n_tiles; ++ti) {
            const size_t off = ti * kBaryTile;
            const size_t len = std::min<size_t>(kBaryTile, shard_bytes - off);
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
                run_shard_slice(0u, K, true, off, len, dst_t);
            } else {
                pool->dispatch_shard_chunk_parallel(
                    workers, [&](const ThreadContext&, size_t wb, size_t we) {
                        for (size_t wid = wb; wid < we; ++wid) {
                            const uint32_t kb = static_cast<uint32_t>((static_cast<uint64_t>(K) * wid) / workers);
                            const uint32_t ke = static_cast<uint32_t>((static_cast<uint64_t>(K) * (wid + 1u)) / workers);
                            uint8_t* priv = ws.slabs_base + wid * per_worker;
                            uint8_t* pdst[4]{};
                            for (uint32_t d = 0u; d < e; ++d) pdst[d] = priv + d * slot_stride;
                            run_shard_slice(kb, ke, wid == 0u, off, len, pdst);
                        }
                    });
                for (uint32_t d = 0u; d < e; ++d) {
                    uint8_t* dst = shards[erased_data_slots[d]] + off;
                    kt->copy_mem(dst, ws.slabs_base + d * slot_stride, len);
                    for (size_t wid = 1u; wid < workers; ++wid) {
                        kt->xor_mem(dst, ws.slabs_base + wid * per_worker + d * slot_stride, len);
                    }
                }
            }
        }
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

    void decode_single_block_chunk(uint8_t* const* shards,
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
        const size_t stride = (len == 64u) ? size_t{128u} : len;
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
            ifft_slab_from_ptrs(slab_a, T, 0u, stride, shards + K, off, lt, ts, bar, stg);
        } else {
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride, shards[K + i], off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            ifft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg);
        }

        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            if (blk == erased_blk) continue;
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= K) break;
            const uint32_t take = std::min<uint32_t>(T, K - pos);
            if (can_zc_blk(blk * T) && take == T) {
                ifft_slab_xor_acc_from_ptrs(slab_a, slab_b, T, blk * T, stride, shards + pos, off, lt, ts, bar, stg);
            } else {
                row_range(take, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    load_row_slice(slab_b + static_cast<size_t>(i) * stride, shards[pos + i], off, len);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, take, lt, ts, bar, stg);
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
            fft_slab_to_ptrs(slab_a, T, erased_blk * T, stride, shards + erased_pos, off, out_lim,
                             /*allow_nt=*/true, eff_nt, lt, ts, bar, stg);
            return;
        }
        fft_slab(slab_a, T, erased_blk * T, stride, out_lim, lt, ts, bar, stg);
        row_range(out_lim, rb, re);
        for (uint32_t i = rb; i < re; ++i) {
            if (erased_mask[erased_pos + i] != 0u) {
                store_row_slice(shards[erased_pos + i],
                                slab_a + static_cast<size_t>(i) * stride, off, len, eff_nt);
            }
        }
        if (ts > 1u) barrier_sync_r2b32(bar);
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

    void decode_low_clean_block_chunk(uint8_t* const* shards,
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
        const size_t stride = (len == 64u) ? size_t{128u} : len;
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
            ifft_slab_from_ptrs(slab_a, T, clean_blk * T, stride, shards + K + clean_pbase, off, lt, ts, bar, stg);
        } else {
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                load_row_slice(slab_a + static_cast<size_t>(i) * stride,
                               shards[K + clean_pbase + i], off, len);
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            ifft_slab(slab_a, T, clean_blk * T, stride, T, lt, ts, bar, stg);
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
                fft_slab_to_ptrs(slab_a, T, 0u, stride, shards, off, K,
                                 /*allow_nt=*/true, eff_nt, lt, ts, bar, stg);
                return;
            }
            fft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg);
            row_range(K, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (erased_mask[i] != 0u) {
                    store_row_slice(shards[i], slab_a + static_cast<size_t>(i) * stride, off, len,
                                    eff_nt);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
            return;
        }

        // 2b. RecoverAllErased: preserve coeffs in slab_a, evaluate Block 0 into slab_b
        const uint32_t blk0_lim = has_spillover ? (K + spillover_count) : K;
        fft_slab_from_src(slab_b, slab_a, T, 0u, stride, blk0_lim, lt, ts, bar, stg);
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
        if (ts > 1u) barrier_sync_r2b32(bar);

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
            fft_slab_from_src(slab_b, slab_a, T, blk * T, stride, out_lim, lt, ts, bar, stg);
            row_range(out_lim, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                if (erased_mask[K + pb + i] != 0u) {
                    store_row_slice(shards[K + pb + i], slab_b + static_cast<size_t>(i) * stride,
                                    off, len, eff_nt);
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);
        }
    }

    // ------------------------------------------------------------------------
    // Unified HighRate Alg-5 Decoder (Zero-Spillover AND Spillover, 0 Re-Encode!)
    // ------------------------------------------------------------------------

    void decode_high_alg5(uint8_t* const* shards,
                          const uint8_t* erased_mask,
                          DecodeMode mode,
                          size_t shard_bytes,
                          const WsLayout& ws,
                          PinnedThreadPool* pool) const noexcept {
        // 1. Collect all erased parent coordinates (<= T) and identify dirty bulk blocks + blk0 targets
        uint32_t e_cnt = 0u;
        uint32_t blk0_out_cnt = 0u;
        uint32_t blk0_out_max = 0u;
        uint32_t num_dirty_bulk = 0u;

        // Block 0 [0..T-1]: parities [0..M-1], then either punctured [M..T-1] or spillover [M..M+sc-1]
        for (uint32_t i = 0u; i < M; ++i) {
            if (erased_mask[K + i] != 0u) {
                ws.loc_roots[e_cnt++] = i;
                if (mode == DecodeMode::RecoverAllErased) {
                    ++blk0_out_cnt;
                    blk0_out_max = i + 1u;
                }
            }
        }
        if (!has_spillover) {
            for (uint32_t i = M; i < T; ++i) {
                ws.loc_roots[e_cnt++] = i;  // punctured parity
            }
        } else {
            for (uint32_t j = 0u; j < spillover_count; ++j) {
                if (erased_mask[bulk_k + j] != 0u) {
                    const uint32_t pidx = M + j;
                    ws.loc_roots[e_cnt++] = pidx;
                    ++blk0_out_cnt;
                    blk0_out_max = pidx + 1u;
                }
            }
        }

        // Bulk data blocks [1 .. num_blocks-1]
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t pos = (blk - 1u) * T;
            if (pos >= bulk_k) break;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            uint32_t blk_erased = 0u;
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) {
                    ws.loc_roots[e_cnt++] = blk * T + i;
                    ++blk_erased;
                }
            }
            ws.blk_erased_flag[blk] = (blk_erased > 0u) ? uint8_t{1} : uint8_t{0};
            if (blk_erased > 0u) {
                ws.dirty_blk_list[num_dirty_bulk++] = blk;
            }
        }

        if (num_dirty_bulk == 0u && blk0_out_cnt == 0u) return;

        // 2. Build Lambda(x) via zero-alloc Parallel Coset-Collapsed SIMD Subproduct Tree (e_cnt <= T!)
        lch_subproduct_tree_idx_par(ws.loc_roots, e_cnt, ws.loc_lam_poly, ws.loc_scratch, pool);

        uint32_t* lam_blk0 = ws.loc_aux;
        uint32_t* dlam_poly = ws.loc_aux + T;
        lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt + 1u, 0u, T, lam_blk0, pool);
        const uint32_t d_len = std::min<uint32_t>(T, e_cnt);
        lch_formal_derivative_scalar(ws.loc_lam_poly, e_cnt + 1u, dlam_poly, d_len);
        if (d_len < T) {
            std::memset(dlam_poly + d_len, 0, static_cast<size_t>(T - d_len) * sizeof(uint32_t));
        }

        // Reuse ws.loc_scratch (5*T words) for: d_blk_tmp[T], erased_dvals[T], erased_inv_d[T]
        uint32_t* d_blk_tmp = ws.loc_scratch;
        uint32_t* erased_dvals = ws.loc_scratch + T;
        uint32_t* erased_inv_d = ws.loc_scratch + static_cast<size_t>(2u) * T;

        // Evaluate Lambda' ONLY on Block 0 (if blk0_out_cnt > 0) + dirty bulk blocks!
        uint32_t need_cnt = 0u;
        if (blk0_out_cnt > 0u) {
            lch_eval_poly_on_block_par(dlam_poly, T, 0u, T, d_blk_tmp, pool);
            for (uint32_t i = 0u; i < M; ++i) {
                if (mode == DecodeMode::RecoverAllErased && erased_mask[K + i] != 0u) {
                    erased_dvals[need_cnt++] = d_blk_tmp[i];
                }
            }
            if (has_spillover) {
                for (uint32_t j = 0u; j < spillover_count; ++j) {
                    if (erased_mask[bulk_k + j] != 0u) {
                        erased_dvals[need_cnt++] = d_blk_tmp[M + j];
                    }
                }
            }
        }
        for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
            const uint32_t blk = ws.dirty_blk_list[di];
            const uint32_t pos = (blk - 1u) * T;
            const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
            lch_eval_poly_on_block_par(dlam_poly, T, blk * T, T, d_blk_tmp, pool);
            for (uint32_t i = 0u; i < lim; ++i) {
                if (erased_mask[pos + i] != 0u) {
                    erased_dvals[need_cnt++] = d_blk_tmp[i];
                }
            }
        }
        // ONE SIMD Parallel Montgomery batch inversion across ALL needed erased slots!
        montgomery_batch_inv_par(erased_dvals, erased_inv_d, need_cnt, pool);

        // 3. Execute Alg-5 data-plane transforms across chunks (2*T rows per slab group!)
        auto run_chunk = [&](size_t chunk_idx, uint8_t* slab_a, uint8_t* slab_b,
                             uint32_t lt, uint32_t ts, SpinBarrier* bar, StageCtx stg) noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, chunk_idx);
            const size_t off = cd.off;
            const size_t len = cd.len;
            const size_t stride = (len == 64u) ? size_t{128u} : len;
            auto row_range = [&](uint32_t total_rows, uint32_t& rb, uint32_t& re) noexcept {
                rb = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * lt) / ts);
                re = static_cast<uint32_t>((static_cast<uint64_t>(total_rows) * (lt + 1u)) / ts);
            };
            uint32_t rb = 0u, re = 0u;

            // Step 2a: h_later = XOR_{blk>=1} IFFT_blk(ftilde_blk) into slab_a
            auto can_zc_blk = [&](uint32_t shift) noexcept {
                return T >= 2u && len >= 128u && kt->loc_ops != nullptr &&
                       stage_tier_in_block(0u, shift, t_dim) == StageTier::GF2p32;
            };
            bool acc_init = false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t pos = (blk - 1u) * T;
                if (pos >= bulk_k) break;
                const uint32_t take = std::min<uint32_t>(T, bulk_k - pos);
                if (can_zc_blk(blk * T) && ws.blk_erased_flag[blk] == 0u && take == T) {
                    if (!acc_init) {
                        ifft_slab_from_ptrs(slab_a, T, blk * T, stride, shards + pos, off, lt, ts, bar, stg);
                        acc_init = true;
                    } else {
                        ifft_slab_xor_acc_from_ptrs(
                            slab_a, slab_b, T, blk * T, stride, shards + pos, off, lt, ts, bar, stg);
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
                if (ts > 1u) barrier_sync_r2b32(bar);
                if (!acc_init) {
                    ifft_slab(slab_a, T, blk * T, stride, last_present, lt, ts, bar, stg);
                    acc_init = true;
                } else {
                    ifft_slab_xor_acc(slab_a, slab_b, T, blk * T, stride, last_present, lt, ts, bar, stg);
                }
            }
            if (!acc_init) {
                row_range(T, rb, re);
                if (rb < re) {
                    std::memset(slab_a + static_cast<size_t>(rb) * stride,
                                0, static_cast<size_t>(re - rb) * stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // Step 2b: h_on_vt = FFT_0(h_later) in slab_a (SKIPPED completely when !acc_init!)
            if (acc_init) {
                fft_slab(slab_a, T, 0u, stride, T, lt, ts, bar, stg);
            }

            // Step 2c: Form z_eval0[0..T-1] in slab_b, AND stash h_on_vt for blk0_out targets
            // directly into their caller output buffers (always temporal: immediately RMW'd in Step 3b!).
            row_range(T, rb, re);
            for (uint32_t i = rb; i < re; ++i) {
                uint8_t* z_row = slab_b + static_cast<size_t>(i) * stride;
                const uint8_t* h_row = slab_a + static_cast<size_t>(i) * stride;
                if (i < M) {
                    if (erased_mask[K + i] != 0u) {
                        std::memset(z_row, 0, stride);
                        if (mode == DecodeMode::RecoverAllErased) {
                            store_row_slice(shards[K + i], h_row, off, len, false);
                        }
                    } else {
                        load_row_slice(z_row, shards[K + i], off, len);
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_blk0[i], alpha, beta);
                        kt->tower32_xor_scale_inplace(z_row, h_row, tw, stride);
                    }
                } else if (!has_spillover) {
                    std::memset(z_row, 0, stride);  // punctured slot
                } else {
                    const uint32_t sj = i - M;
                    if (sj < spillover_count) {
                        if (erased_mask[bulk_k + sj] != 0u) {
                            std::memset(z_row, 0, stride);
                            store_row_slice(shards[bulk_k + sj], h_row, off, len, false);
                        } else {
                            load_row_slice(z_row, shards[bulk_k + sj], off, len);
                            const Tower32Twiddle tw = make_tower32_twiddle(lam_blk0[i], alpha, beta);
                            kt->tower32_xor_scale_inplace(z_row, h_row, tw, stride);
                        }
                    } else {
                        // Virtual shortened zero slot in [M + spillover_count .. T - 1]: ftilde == 0!
                        const Tower32Twiddle tw = make_tower32_twiddle(lam_blk0[i], alpha, beta);
                        kt->tower32_scale(z_row, h_row, tw, stride);
                    }
                }
            }
            if (ts > 1u) barrier_sync_r2b32(bar);

            // Step 2d: z_coeffs = IFFT_0(z_eval0) in slab_b
            ifft_slab(slab_b, T, 0u, stride, T, lt, ts, bar, stg);

            // Step 3a: Recover bulk erased data blocks (blk >= 1) using slab_a as FFT scratch
            uint32_t inv_cursor = blk0_out_cnt;
            const uint32_t c_t = c[t_dim];
            for (uint32_t di = 0u; di < num_dirty_bulk; ++di) {
                const uint32_t blk = ws.dirty_blk_list[di];
                const uint32_t pos = (blk - 1u) * T;
                const uint32_t lim = std::min<uint32_t>(T, bulk_k - pos);
                uint32_t out_lim = 0u;
                uint32_t blk_ecnt = 0u;
                for (uint32_t i = 0u; i < lim; ++i) {
                    if (erased_mask[pos + i] != 0u) {
                        out_lim = i + 1u;
                        ++blk_ecnt;
                    }
                }
                fft_slab_from_src(slab_a, slab_b, T, blk * T, stride, out_lim, lt, ts, bar, stg);
                const uint32_t s_t_shift = eval_s_subspace(t_dim, blk * T);
                const uint32_t block_factor = gf_div(c_t, s_t_shift);

                // Deterministic index mapping for each thread without contention
                uint32_t local_idx = 0u;
                for (uint32_t i = 0u; i < out_lim; ++i) {
                    if (erased_mask[pos + i] == 0u) continue;
                    if (local_idx % ts == lt) {
                        const uint32_t rev = gf_mul(block_factor, erased_inv_d[inv_cursor + local_idx]);
                        const Tower32Twiddle tw = make_tower32_twiddle(rev, alpha, beta);
                        store_scaled_row_slice(
                            shards[pos + i], slab_a + static_cast<size_t>(i) * stride, tw, off, len);
                    }
                    ++local_idx;
                }
                inv_cursor += blk_ecnt;
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // Step 3b: Recover ALL erased Block-0 targets (erased parity + spillover data)
            // in ONE size-T FFT directly in-place inside slab_b (z_coeffs is now dead!):
            //   P(omega_i) = Z'(omega_i) / Lambda'(omega_i) ^ h_on_vt(omega_i)
            if (blk0_out_cnt > 0u) {
                formal_deriv_slab(slab_b, T, stride, lt, ts, bar);
                fft_slab(slab_b, T, 0u, stride, blk0_out_max, lt, ts, bar, stg);
                uint32_t local_idx = 0u;
                for (uint32_t i = 0u; i < M; ++i) {
                    if (mode == DecodeMode::RecoverAllErased && erased_mask[K + i] != 0u) {
                        if (local_idx % ts == lt) {
                            const Tower32Twiddle tw =
                                make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                            xor_scaled_row_into_shard(
                                shards[K + i], slab_b + static_cast<size_t>(i) * stride, tw, off, len);
                        }
                        ++local_idx;
                    }
                }
                if (has_spillover) {
                    for (uint32_t j = 0u; j < spillover_count; ++j) {
                        if (erased_mask[bulk_k + j] != 0u) {
                            if (local_idx % ts == lt) {
                                const Tower32Twiddle tw =
                                    make_tower32_twiddle(erased_inv_d[local_idx], alpha, beta);
                                xor_scaled_row_into_shard(
                                    shards[bulk_k + j],
                                    slab_b + static_cast<size_t>(M + j) * stride, tw, off, len);
                            }
                            ++local_idx;
                        }
                    }
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }
        };

        dispatch_chunks(ws, pool, run_chunk);
    }

    // ------------------------------------------------------------------------
    // Unified LowRate Alg-4 Decoder (Zero-Spillover AND Spillover!)
    // ------------------------------------------------------------------------

    void decode_low_alg4(uint8_t* const* shards,
                         const uint8_t* erased_mask,
                         DecodeMode mode,
                         size_t shard_bytes,
                         const WsLayout& ws,
                         PinnedThreadPool* pool) const noexcept {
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

        if (erased_data_cnt == 0u) {
            if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
                encode_dispatch(shards, shards + K, erased_mask + K, shard_bytes, ws, pool);
            }
            return;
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

            lch_subproduct_tree_idx_par(ws.loc_roots, h_idx, ws.loc_lam_poly, ws.loc_scratch, pool);

            // Evaluate H(x) on Block 0 -> 1/E'(e) = H(e) * c[n_dim]^{-1} (0 erased inversions!)
            if (gamma == 0u) {
                const uint32_t trunc_len = std::min<uint32_t>(h_idx + 1u, T);
                lch_eval_poly_on_block_par(ws.loc_lam_poly, trunc_len, 0u, T, dlam_blk0, pool);
            } else {
                lch_eval_poly_on_block_par(ws.loc_lam_poly, h_idx + 1u, 0u, n_par, ws.loc_roots, pool);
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
            lch_eval_poly_on_block_par(ws.loc_lam_poly, h_idx, 0u, n_par, dH_eval, pool);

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
            montgomery_batch_inv_par(surv_dvals, surv_inv_d, surv_cnt, pool);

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
            lch_subproduct_tree_idx_par(ws.loc_roots, e_cnt, ws.loc_lam_poly, ws.loc_scratch, pool);

            lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt + 1u, 0u, n_par, lam_eval, pool);
            // Formal derivative in-place in ws.loc_lam_poly (length e_cnt < n_par)
            lch_formal_derivative_scalar(ws.loc_lam_poly, e_cnt + 1u, ws.loc_lam_poly, e_cnt);
            if (gamma == 0u) {
                const uint32_t trunc_len = std::min<uint32_t>(e_cnt, T);
                lch_eval_poly_on_block_par(ws.loc_lam_poly, trunc_len, 0u, T, dlam_blk0, pool);
            } else {
                lch_eval_poly_on_block_par(ws.loc_lam_poly, e_cnt, 0u, n_par, ws.loc_roots, pool);
                std::memcpy(dlam_blk0, ws.loc_roots, static_cast<size_t>(T) * sizeof(uint32_t));
            }

            uint32_t ed_idx = 0u;
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_mask[i] != 0u) {
                    erased_dvals[ed_idx++] = dlam_blk0[i];
                }
            }
            montgomery_batch_inv_par(erased_dvals, erased_inv_d, ed_idx, pool);
        }

        // 3. Alg-4 data-plane transforms across chunks (recovers all erased data [0..K-1])
        auto run_chunk = [&](size_t chunk_idx, uint8_t* slab_a, uint8_t* slab_b,
                             uint32_t lt, uint32_t ts, SpinBarrier* bar, StageCtx stg) noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, chunk_idx);
            const size_t off = cd.off;
            const size_t len = cd.len;
            const size_t stride = (len == 64u) ? size_t{128u} : len;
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
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_a, T, 0u, stride, blk0_last, lt, ts, bar, stg);
                formal_deriv_slab(slab_a, T, stride, lt, ts, bar);
            } else {
                row_range(T, rb, re);
                if (rb < re) {
                    std::memset(slab_a + static_cast<size_t>(rb) * stride,
                                0, static_cast<size_t>(re - rb) * stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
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
                if (ts > 1u) barrier_sync_r2b32(bar);
                ifft_slab(slab_b, T, blk_off, stride, last_present, lt, ts, bar, stg);

                const uint32_t factor = gf_div(c_p, eval_s_subspace(t_dim, blk_off));
                const Tower32Twiddle tw_f = make_tower32_twiddle(factor, alpha, beta);
                row_range(T, rb, re);
                for (uint32_t i = rb; i < re; ++i) {
                    kt->tower32_scale_xor(slab_a + static_cast<size_t>(i) * stride,
                                          slab_b + static_cast<size_t>(i) * stride, tw_f, stride);
                }
                if (ts > 1u) barrier_sync_r2b32(bar);
            }

            // g_eval = FFT_0(g) in slab_a, then divide erased data by Lambda'(omega_i)
            fft_slab(slab_a, T, 0u, stride, K, lt, ts, bar, stg);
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
            if (ts > 1u) barrier_sync_r2b32(bar);
        };

        dispatch_chunks(ws, pool, run_chunk);

        // 4. If RecoverAllErased and any parity was erased, re-encode ONLY erased parity slots!
        if (mode == DecodeMode::RecoverAllErased && erased_par_cnt > 0u) {
            encode_dispatch(shards, shards + K, erased_mask + K, shard_bytes, ws, pool);
        }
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
        uint32_t ccd0_team = 1u;
        for (uint32_t tid = 0u; tid < p_threads; ++tid) {
            const ThreadContext& tc = pool->thread_context(tid);
            if (tc.ccd_index == 0u) {
                ccd0_team = tc.ccd_team_size;
                break;
            }
        }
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

    template <typename ChunkFn>
    void dispatch_chunks(const WsLayout& ws,
                         PinnedThreadPool* pool,
                         ChunkFn&& fn,
                         bool eff_nt = false) const noexcept {
        const size_t group_bytes = size_t{2u} * ws.slab_bytes;
        auto finish_nt = [&]() noexcept {
            if (eff_nt && kt->sfence) kt->sfence();
        };
        const ChunkDispatchPlan plan = select_chunk_dispatch(ws, pool);
        if (plan.mode == ChunkDispatchMode::SingleThread) {
            uint8_t* slab_a = ws.slabs_base;
            uint8_t* slab_b = ws.slabs_base + ws.slab_bytes;
            for (size_t c_idx = 0u; c_idx < ws.num_chunks; ++c_idx) {
                fn(c_idx, slab_a, slab_b, 0u, 1u, nullptr, StageCtx{});
            }
            finish_nt();
            return;
        }
        if (plan.mode == ChunkDispatchMode::ShardChunk) {
            pool->dispatch_shard_chunk_parallel(
                ws.num_chunks,
                [&](const ThreadContext& ctx, size_t cb, size_t ce) {
                    if (cb >= ce) return;
                    uint8_t* slab_a = ws.slabs_base + static_cast<size_t>(ctx.global_tid) * group_bytes;
                    uint8_t* slab_b = slab_a + ws.slab_bytes;
                    for (size_t c_idx = cb; c_idx < ce; ++c_idx) {
                        fn(c_idx, slab_a, slab_b, 0u, 1u, nullptr, StageCtx{});
                    }
                    finish_nt();
                });
            return;
        }
        const uint32_t pool_ccds = pool->num_active_ccds();
        if (plan.mode == ChunkDispatchMode::Hybrid2DCCD) {
            pool->dispatch_2d_ccd_hybrid(
                ws.num_chunks,
                [&](const ThreadContext& ctx, size_t cb, size_t ce) {
                    if (cb >= ce) return;
                    const size_t slot = (ws.num_chunks < static_cast<size_t>(pool_ccds))
                                            ? cb
                                            : static_cast<size_t>(ctx.ccd_index);
                    uint8_t* slab_a = ws.slabs_base + slot * group_bytes;
                    uint8_t* slab_b = slab_a + ws.slab_bytes;
                    for (size_t c_idx = cb; c_idx < ce; ++c_idx) {
                        fn(c_idx, slab_a, slab_b, ctx.local_tid, ctx.ccd_team_size, ctx.ccd_barrier, StageCtx{});
                    }
                    finish_nt();
                });
            return;
        }
        const uint32_t p_threads = pool->num_threads();
        const bool team_stg = (ws.stage_base != nullptr && ws.stage_slots >= p_threads);
        const bool single_ccd_team = (plan.mode == ChunkDispatchMode::ButterflySingleCCD);
        const uint64_t team_ccds =
            static_cast<uint64_t>(single_ccd_team ? 1u : std::max<uint32_t>(1u, pool_ccds));
        const uint64_t bp_team_l3 =
            (hw_l3_bytes_per_ccd > std::numeric_limits<uint64_t>::max() / team_ccds)
                ? std::numeric_limits<uint64_t>::max()
                : (team_ccds * hw_l3_bytes_per_ccd);
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) {
            if (single_ccd_team && ctx.ccd_index != 0u) return;
            uint8_t* slab_a = ws.slabs_base;
            uint8_t* slab_b = ws.slabs_base + ws.slab_bytes;
            const uint32_t lt = single_ccd_team ? ctx.local_tid : ctx.global_tid;
            const uint32_t ts = single_ccd_team ? ctx.ccd_team_size : ctx.num_threads;
            SpinBarrier* bar = single_ccd_team ? ctx.ccd_barrier : ctx.global_barrier;
            const StageCtx stg{
                team_stg ? (ws.stage_base + static_cast<size_t>(ctx.global_tid) * ws.stage_tile_bytes)
                         : nullptr,
                team_stg ? ws.stage_tile_bytes : 0u,
                bp_team_l3
            };
            for (size_t c_idx = 0u; c_idx < ws.num_chunks; ++c_idx) {
                fn(c_idx, slab_a, slab_b, lt, ts, bar, stg);
            }
            finish_nt();
        });
    }

    void encode_dispatch(R2b32PtrSlice data_shards,
                         size_t data_base_off,
                         uint8_t* const* parity_shards,
                         const uint8_t* write_parity_mask,
                         size_t shard_bytes,
                         const WsLayout& ws,
                         PinnedThreadPool* pool,
                         bool allow_nt = true) const noexcept {
        const bool eff_nt = allow_nt && effective_nt_for(shard_bytes, ws, pool);
        dispatch_chunks(ws, pool, [&](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                      uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                      StageCtx stg) noexcept {
            const ChunkDesc cd = chunk_desc(shard_bytes, ws.tile_bytes, c_idx);
            encode_chunk(data_shards, data_base_off, parity_shards, write_parity_mask,
                         cd.off, cd.len, slab_a, slab_b, allow_nt, eff_nt, lt, ts, bar, stg);
        }, eff_nt);
    }

    inline void encode_dispatch(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* write_parity_mask,
                                size_t shard_bytes,
                                const WsLayout& ws,
                                PinnedThreadPool* pool,
                                bool allow_nt = true) const noexcept {
        encode_dispatch(R2b32PtrSlice{data_shards, nullptr, 0u}, 0u, parity_shards,
                        write_parity_mask, shard_bytes, ws, pool, allow_nt);
    }
    size_t verify_workspace_bytes_impl(size_t shard_bytes, bool include_staging) const noexcept {
        if (M == 0u || shard_bytes == 0u) return 0u;
        if ((shard_bytes & size_t(63u)) != 0u) return kWorkspaceOverflow;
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
};

// ============================================================================
// Regime2BTowerLCH32 Public Interface
// ============================================================================

Regime2BTowerLCH32::Regime2BTowerLCH32(const ScheduleConfig& config,
                                       const r2b32::R2B32KernelTable* kernels,
                                       bool allow_parent_bump,
                                       uint32_t max_capacity)
    : cfg_(config), impl_(std::make_unique<Impl>()) {
    impl_->init(config, kernels, allow_parent_bump, max_capacity);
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
}

Regime2BTowerLCH32::~Regime2BTowerLCH32() = default;

size_t Regime2BTowerLCH32::workspace_bytes(size_t shard_bytes) const noexcept {
    return impl_->required_workspace_bytes_monotone(shard_bytes);
}

size_t Regime2BTowerLCH32::verify_workspace_bytes(size_t shard_bytes) const noexcept {
    return impl_->verify_workspace_bytes_impl(shard_bytes, /*include_staging=*/true);
}

CodecStatus Regime2BTowerLCH32::encode(const uint8_t* const* data_shards,
                                       uint8_t* const* parity_shards,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const {
    if (!data_shards || !parity_shards || (shard_bytes & size_t(63u)) != 0u) {
        return CodecStatus::InvalidArguments;
    }
    if (impl_->M == 0u || shard_bytes == 0u) {
        return CodecStatus::Ok;
    }
    for (uint32_t i = 0u; i < impl_->K; ++i) {
        if (!data_shards[i]) return CodecStatus::InvalidArguments;
        if (!is_aligned64(data_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t i = 0u; i < impl_->M; ++i) {
        if (!parity_shards[i]) return CodecStatus::InvalidArguments;
        if (!is_aligned64(parity_shards[i])) return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws_sz{};
    const size_t req_sz = impl_->layout_ws(shard_bytes, nullptr, 0u, ws_sz);
    if (req_sz == kWorkspaceOverflow || req_sz > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws{};
    const size_t req = impl_->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    impl_->encode_dispatch(data_shards, parity_shards, nullptr, shard_bytes, ws, pool);
    return CodecStatus::Ok;
}

CodecStatus Regime2BTowerLCH32::decode(uint8_t* const* shards,
                                       const uint8_t* erased_mask,
                                       size_t shard_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool,
                                       DecodeMode mode) const {
    if (!shards || !erased_mask || (shard_bytes & size_t(63u)) != 0u) {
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
        if (shard_bytes > 0u && !is_aligned64(shards[i])) return CodecStatus::UnalignedBuffer;
    }
    for (uint32_t j = 0u; j < impl_->M; ++j) {
        const uint32_t idx = impl_->K + j;
        const bool is_er = (erased_mask[idx] != 0u);
        if (is_er) {
            ++erased_par;
            ++total_erased;
            if (mode == DecodeMode::RecoverAllErased) {
                if (!shards[idx]) return CodecStatus::InvalidArguments;
                if (shard_bytes > 0u && !is_aligned64(shards[idx])) return CodecStatus::UnalignedBuffer;
            }
        } else {
            if (!shards[idx]) return CodecStatus::InvalidArguments;
            if (shard_bytes > 0u && !is_aligned64(shards[idx])) return CodecStatus::UnalignedBuffer;
        }
    }
    if (total_erased > impl_->M) {
        return CodecStatus::TooManyErasures;
    }
    if (total_erased == 0u || shard_bytes == 0u ||
        (mode == DecodeMode::RecoverDataOnly && erased_data == 0u)) {
        return CodecStatus::Ok;
    }

    Impl::WsLayout ws_sz{};
    const size_t req_sz = impl_->layout_ws(shard_bytes, nullptr, 0u, ws_sz);
    if (req_sz == kWorkspaceOverflow || req_sz > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws{};
    const size_t req = impl_->layout_ws(shard_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }

    // Zero-data-erased fastpath (only parity lost under RecoverAllErased -> encode only lost parities!)
    if (erased_data == 0u) {
        impl_->encode_dispatch(shards, shards + impl_->K, erased_mask + impl_->K,
                               shard_bytes, ws, pool);
        return CodecStatus::Ok;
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
        impl_->decode_dual_lagrange(
            shards, erased_mask, mode, erased_data, total_erased, shard_bytes, ws, pool);
        return CodecStatus::Ok;
    }

    // Fastpath A: Closed-Form 1-Pass Streaming Barycentric (1 <= E_d <= 4, Zero-Spillover)
    if (!impl_->has_spillover && erased_data >= 1u && erased_data <= 4u &&
        impl_->K >= 2u && impl_->M >= 2u &&
        (mode == DecodeMode::RecoverDataOnly || erased_par == 0u)) {
        impl_->decode_barycentric(
            shards, erased_mask, first_erased_data, erased_data, shard_bytes, ws, pool);
        return CodecStatus::Ok;
    }

    // Fastpath B: Single-Block Coset Parity (HighRate, R == T, 0 parity losses, 1 dirty block)
    uint32_t sb_blk = 0u, sb_lim = 0u;
    if (impl_->find_single_erased_data_block(erased_mask, sb_blk, sb_lim)) {
        const bool eff_nt = impl_->effective_nt_for(shard_bytes, ws, pool);
        impl_->dispatch_chunks(ws, pool, [&](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                             uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                             StageCtx stg) noexcept {
            const ChunkDesc cd = impl_->chunk_desc(shard_bytes, ws.tile_bytes, c_idx);
            impl_->decode_single_block_chunk(shards, erased_mask, sb_blk, sb_lim,
                                             cd.off, cd.len, slab_a, slab_b, eff_nt, lt, ts, bar, stg);
        }, eff_nt);
        return CodecStatus::Ok;
    }

    // Fastpath C: LowRate Clean-Block Parity Recovery (K <= T, 1 intact full T-aligned parity coset)
    uint32_t clean_blk = 0u;
    if (impl_->find_lowrate_clean_parity_block(erased_mask, clean_blk)) {
        const bool eff_nt = impl_->effective_nt_for(shard_bytes, ws, pool);
        impl_->dispatch_chunks(ws, pool, [&](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b,
                                             uint32_t lt, uint32_t ts, SpinBarrier* bar,
                                             StageCtx stg) noexcept {
            const ChunkDesc cd = impl_->chunk_desc(shard_bytes, ws.tile_bytes, c_idx);
            impl_->decode_low_clean_block_chunk(shards, erased_mask, mode, clean_blk,
                                                cd.off, cd.len, slab_a, slab_b, eff_nt, lt, ts, bar, stg);
        }, eff_nt);
        return CodecStatus::Ok;
    }

    // Full general decoders (ZERO MidRateFull!)
    if (impl_->profile == PhiLCH32Profile::LowRate) {
        impl_->decode_low_alg4(shards, erased_mask, mode, shard_bytes, ws, pool);
    } else if (!impl_->has_spillover && impl_->num_blocks == 2u &&
               mode == DecodeMode::RecoverAllErased && erased_par > 0u) {
        // Defer parity recovery to fast masked encode_dispatch (matches PhiLCH16 defer_par_reencode):
        // avoids Step-3b scalar dlam FFT + erased_par inversions + formal_deriv + parity RMW!
        impl_->decode_high_alg5(shards, erased_mask, DecodeMode::RecoverDataOnly, shard_bytes, ws,
                                pool);
        impl_->encode_dispatch(shards, shards + impl_->K, erased_mask + impl_->K, shard_bytes, ws,
                               pool);
    } else {
        impl_->decode_high_alg5(shards, erased_mask, mode, shard_bytes, ws, pool);
    }
    return CodecStatus::Ok;
}

ShardECWireDescriptor Regime2BTowerLCH32::describe_shard_ec() const noexcept {
    ShardECWireDescriptor d{};
    d.family = ShardECFamily::PhiLCH32;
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
    d.basis_dim = 24u;
    for (uint32_t i = 0u; i < 24u; ++i) d.basis_v[i] = impl_->basis_v[i];
    d.max_threads = impl_->max_threads;
    d.hw_ccds = impl_->hw_num_ccds;
    d.spill_mini_lam_surv_32 =
        impl_->mini_lam_surv.empty() ? nullptr : impl_->mini_lam_surv.data();
    d.spill_mini_inv_lam_d_32 =
        impl_->mini_inv_lam_d.empty() ? nullptr : impl_->mini_inv_lam_d.data();
    return d;
}

CodecStatus Regime2BTowerLCH32::verify_fused(const void* const* original_data,
                                             const void* const* recovery_data,
                                             size_t shard_bytes,
                                             CodecWorkspace& workspace,
                                             bool& out_match,
                                             PinnedThreadPool* pool,
                                             bool prevalidated) const {
    out_match = false;
    if ((shard_bytes & size_t(63u)) != 0u || !original_data || !recovery_data) {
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
            if (!is_aligned64(original_data[j])) return CodecStatus::UnalignedBuffer;
        }
        for (uint32_t r = 0u; r < impl_->M; ++r) {
            if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            if (!is_aligned64(recovery_data[r])) return CodecStatus::UnalignedBuffer;
        }
    }

    const auto& sec = shard_ec::get_shard_ec_kernels(impl_->sec_isa_tier);
    std::atomic<uint32_t> mismatch{0u};

    // 0B-workspace RAID-5 verify fastpath (HighRate && R == 1): accepts (nullptr, 0) workspace.
    if (impl_->profile == PhiLCH32Profile::HighRate && impl_->M == 1u) {
        const auto* p_rec = static_cast<const uint8_t*>(recovery_data[0]);
        const size_t num_stripes = shard_bytes / 64u;
        auto run_r = [&](size_t off, size_t len) noexcept {
            constexpr size_t kSub = 4096u;
            if (impl_->K == 1u) {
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
                for (uint32_t j = 2u; j < impl_->K; ++j) {
                    sec.mem_xor(tmp, static_cast<const uint8_t*>(original_data[j]) + cur, slen);
                }
                if (sec.xor_cmp_or_reduce(tmp, p_rec + cur, slen) != 0u) {
                    mismatch.store(1u, std::memory_order_relaxed);
                    return;
                }
                sub += slen;
            }
        };
        if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u) {
            run_r(0u, shard_bytes);
        } else {
            pool->dispatch_shard_chunk_parallel(
                num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
                    if (sb < se) run_r(sb * 64u, (se - sb) * 64u);
                });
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

    const R2b32PtrSlice data_ptrs{nullptr, original_data, 0u};
    const R2b32PtrSlice rec_ptrs{nullptr, recovery_data, 0u};
    for (size_t base = 0u; base < shard_bytes; ) {
        if (mismatch.load(std::memory_order_acquire) != 0u) break;
        const size_t cur_slice = std::min(v_tile_cap, shard_bytes - base);
        Impl::WsLayout ws{};
        const size_t req =
            impl_->layout_ws(cur_slice, workspace.data(), workspace.capacity_bytes(), ws);
        if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
            return CodecStatus::WorkspaceTooSmall;
        }
        impl_->dispatch_chunks(
            ws, pool,
            [&](size_t c_idx, uint8_t* slab_a, uint8_t* slab_b, uint32_t lt, uint32_t ts,
                SpinBarrier* bar, StageCtx stg) noexcept {
                const ChunkDesc cd = impl_->chunk_desc(cur_slice, ws.tile_bytes, c_idx);
                impl_->verify_chunk(data_ptrs, rec_ptrs, base, cd.off, cd.len, slab_a, slab_b,
                                    sec, mismatch, lt, ts, bar, stg);
            });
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
    // Non-terminal GF32 slices must start/end on 128B packet boundaries (64B tail only at end).
    size_t slice_end = 0u;
    if (!data_shards || !parity_out || (byte_offset & size_t(127u)) != 0u ||
        (slice_bytes & size_t(63u)) != 0u || !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
        return CodecStatus::InvalidArguments;
    }
    if (impl_->M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
    for (uint32_t j = 0u; j < impl_->K; ++j) {
        if (data_shards[j] != nullptr && !is_aligned64(data_shards[j])) {
            return CodecStatus::UnalignedBuffer;
        }
    }
    for (uint32_t r = 0u; r < impl_->M; ++r) {
        if (!parity_out[r]) return CodecStatus::InvalidArguments;
        if (!is_aligned64(parity_out[r])) return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws_sz{};
    const size_t req_sz = impl_->layout_ws(slice_bytes, nullptr, 0u, ws_sz);
    if (req_sz == kWorkspaceOverflow || req_sz > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    if (!workspace.data() || !is_aligned64(workspace.data())) {
        return CodecStatus::UnalignedBuffer;
    }
    Impl::WsLayout ws{};
    const size_t req =
        impl_->layout_ws(slice_bytes, workspace.data(), workspace.capacity_bytes(), ws);
    if (req == kWorkspaceOverflow || req > workspace.capacity_bytes()) {
        return CodecStatus::WorkspaceTooSmall;
    }
    impl_->encode_dispatch(R2b32PtrSlice{nullptr, data_shards, 0u}, byte_offset, parity_out,
                           nullptr, slice_bytes, ws, pool, /*allow_nt=*/false);
    return CodecStatus::Ok;
}

bool Regime2BTowerLCH32::lch_block_fft(uint8_t* slab,
                                       uint32_t block_idx,
                                       size_t stride,
                                       bool inverse,
                                       PinnedThreadPool* pool) const noexcept {
    if (!slab || (stride & size_t(127u)) != 0u || block_idx >= impl_->num_blocks) return false;
    if (impl_->T <= 1u || stride == 0u) return true;
    const uint32_t shift = block_idx * impl_->T;
    const uint64_t slab_bytes = static_cast<uint64_t>(impl_->T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || impl_->T < 16u || slab_bytes < min_par) {
        if (inverse) impl_->ifft_slab(slab, impl_->T, shift, stride, impl_->T, 0u, 1u, nullptr);
        else impl_->fft_slab(slab, impl_->T, shift, stride, impl_->T, 0u, 1u, nullptr);
    } else {
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
            if (inverse) {
                impl_->ifft_slab(slab, impl_->T, shift, stride, impl_->T, ctx.global_tid,
                                 ctx.num_threads, ctx.global_barrier);
            } else {
                impl_->fft_slab(slab, impl_->T, shift, stride, impl_->T, ctx.global_tid,
                                ctx.num_threads, ctx.global_barrier);
            }
        });
    }
    return true;
}

bool Regime2BTowerLCH32::lch_formal_deriv(uint8_t* slab,
                                          size_t stride,
                                          PinnedThreadPool* pool) const noexcept {
    if (!slab || (stride & size_t(127u)) != 0u) return false;
    if (stride == 0u) return true;
    if (impl_->T <= 1u) {
        std::memset(slab, 0, stride);
        return true;
    }
    const uint64_t slab_bytes = static_cast<uint64_t>(impl_->T) * static_cast<uint64_t>(stride);
    const uint64_t min_par =
        pool ? std::max<uint64_t>(uint64_t{512u} * 1024u,
                                  uint64_t{16u} * 1024u * static_cast<uint64_t>(pool->num_threads()))
             : uint64_t{0u};
    if (!pool || pool->num_threads() <= 1u || impl_->T < 16u || slab_bytes < min_par) {
        impl_->formal_deriv_slab(slab, impl_->T, stride, 0u, 1u, nullptr);
    } else {
        pool->dispatch_butterfly_parallel([&](const ThreadContext& ctx) noexcept {
            impl_->formal_deriv_slab(slab, impl_->T, stride, ctx.global_tid, ctx.num_threads,
                                     ctx.global_barrier);
        });
    }
    return true;
}

PhiLCH32Profile Regime2BTowerLCH32::profile() const noexcept { return impl_->profile; }
PhiLCH32SpilloverMode Regime2BTowerLCH32::spillover_mode() const noexcept { return impl_->spillover_mode; }
bool Regime2BTowerLCH32::has_spillover() const noexcept { return impl_->has_spillover; }
uint32_t Regime2BTowerLCH32::parent_size() const noexcept { return impl_->n_par; }
uint32_t Regime2BTowerLCH32::block_size() const noexcept { return impl_->T; }
uint32_t Regime2BTowerLCH32::eval_point(uint32_t user_slot) const noexcept {
    if (user_slot < impl_->K) return impl_->point(impl_->data_parent_idx(user_slot));
    if (user_slot < impl_->N) return impl_->point(impl_->parity_parent_idx(user_slot - impl_->K));
    return 0u;
}

uint64_t Regime2BTowerLCH32::detected_l3_bytes_per_ccd() const noexcept {
    return impl_->hw_l3_bytes_per_ccd;
}

bool Regime2BTowerLCH32::will_use_l2_staging(size_t shard_bytes,
                                             const CodecWorkspace& workspace,
                                             PinnedThreadPool* pool) const noexcept {
    if (impl_->M == 0u || shard_bytes == 0u || (shard_bytes & size_t(63u)) != 0u) {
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
        const size_t stride = (cd.len == 64u) ? size_t{128u} : cd.len;
        if (impl_->encode_uses_staging(stride, ts, stg)) {
            return true;
        }
    }
    return false;
}

bool Regime2BTowerLCH32::will_use_direct_nt(size_t shard_bytes,
                                            const CodecWorkspace& workspace,
                                            PinnedThreadPool* pool) const noexcept {
    if (impl_->M == 0u || shard_bytes == 0u || (shard_bytes & size_t(63u)) != 0u) {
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

}  // namespace cheetah_core
