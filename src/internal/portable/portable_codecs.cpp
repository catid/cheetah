// Baseline-ISA portable codec orchestration for Cheetah:
//   - PortableDirectGF256   (wire-exact with Regime0DirectGF256)
//   - PortableDirectGF65536 (wire-exact with Regime0DirectGF65536)
//   - PortableLCHGF256      (wire-exact with Regime1GF256LCH, High/Low/MidRate)
//   - PortableTowerLCH      (wire-exact with Regime2BTowerLCH, High/Low/MidRate)
//   - Regime2BTowerLCH32    (wire-exact PhiLCH32 GF(2^32) via R2B32KernelTable)
//
// Compiles with ZERO non-baseline SIMD flags on every CPU architecture.
// Zero heap allocations in encode()/decode(); strict const-safety on surviving
// shards; full PinnedThreadPool parallelism.

#include "portable_factory.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "core/cpu_caps.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/nothrow_vec.hpp"
#include "core/shard_layout.hpp"
#include "core/quotient_repair.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"
#include "shard_ec/shard_ec_kernels.hpp"

namespace cheetah_core {

CHEETAH_NOINLINE_NOVEC TowerLogExpTables::TowerLogExpTables(uint8_t alpha_in) noexcept
    : alpha(alpha_in) {
    constexpr uint32_t kOrd16 = 65536u;
    constexpr uint32_t kMod16 = 65535u;
    constexpr std::array<uint32_t, 4> kFactors = {3u, 5u, 17u, 257u};
    uint16_t gen = 0u;
    for (uint32_t cand = 256u; cand < kOrd16; ++cand) {
        bool ok = true;
        for (uint32_t p : kFactors) {
            if (tower_pow(static_cast<uint16_t>(cand), kMod16 / p, alpha) == 1u) {
                ok = false;
                break;
            }
        }
        if (ok) {
            gen = static_cast<uint16_t>(cand);
            break;
        }
    }
    uint16_t cur = 1u;
    for (uint32_t i = 0u; i < kMod16; ++i) {
        exp_tbl[i] = cur;
        log_tbl[cur] = static_cast<uint16_t>(i);
        cur = tower_mul(cur, gen, alpha);
    }
    exp_tbl[kMod16] = 1u;
    log_tbl[0] = 0u;
}

const TowerLogExpTables* get_shared_tower_log_exp_tables(uint8_t alpha) {
    // Constant-initialized .bss pointer slots: zero .init_array, zero mutex held during build,
    // 100% fork-safe, and immortal process-lifetime storage shared across Portable & Regime2B.
    static std::atomic<const TowerLogExpTables*> s_cache[256]{};
    if (const TowerLogExpTables* hit = s_cache[alpha].load(std::memory_order_acquire)) {
        return hit;
    }
    std::unique_ptr<TowerLogExpTables> fresh(new (std::nothrow) TowerLogExpTables(alpha));
    if (!fresh) {
        return nullptr;
    }
    const TowerLogExpTables* expected = nullptr;
    if (s_cache[alpha].compare_exchange_strong(expected, fresh.get(),
                                               std::memory_order_release,
                                               std::memory_order_acquire)) {
        return fresh.release();
    }
    return expected;
}

}  // namespace cheetah_core

namespace cheetah_core::portable {

namespace {

constexpr size_t kMinTileBytes = 64u;
constexpr size_t kDefaultChunkBytes = 4096u;
constexpr uint32_t kOrder8 = 256u;
constexpr uint32_t kModulus8 = 255u;
constexpr uint32_t kOrder16 = 65536u;
constexpr uint32_t kModulus16 = 65535u;
using cheetah_core::kCantor8;

inline constexpr size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

inline constexpr size_t phys_bytes64(size_t n) noexcept {
    return (n <= size_t{64u}) ? size_t{64u} : align64(n);
}

inline bool is_aligned64_ptr(const void* p) noexcept {
    return (reinterpret_cast<uintptr_t>(p) & size_t{63u}) == 0u;
}

inline uint32_t isa_tier_from_portable_table(const PortableKernelTable* kt) noexcept {
    if (!kt || !kt->isa_name) return static_cast<uint32_t>(CHEETAH_ISA_SCALAR);
    if (std::strcmp(kt->isa_name, "AVX512") == 0) return static_cast<uint32_t>(CHEETAH_ISA_AVX512);
    if (std::strcmp(kt->isa_name, "AVX2") == 0) return static_cast<uint32_t>(CHEETAH_ISA_AVX2);
    if (std::strcmp(kt->isa_name, "SSSE3") == 0) return static_cast<uint32_t>(CHEETAH_ISA_SSSE3);
    if (std::strcmp(kt->isa_name, "SVE2") == 0) return static_cast<uint32_t>(CHEETAH_ISA_SVE2);
    if (std::strcmp(kt->isa_name, "NEON_SHA3") == 0) return static_cast<uint32_t>(CHEETAH_ISA_NEON_SHA3);
    if (std::strcmp(kt->isa_name, "NEON") == 0) return static_cast<uint32_t>(CHEETAH_ISA_NEON);
    if (std::strcmp(kt->isa_name, "WASM_SIMD128") == 0) return static_cast<uint32_t>(CHEETAH_ISA_WASM_SIMD128);
    return static_cast<uint32_t>(CHEETAH_ISA_SCALAR);
}

inline const shard_ec::ShardECKernelTable& get_shard_ec_for_portable(
    const PortableKernelTable* kt) noexcept {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64)) && \
    defined(CHEETAH_HAS_AVX512_PORTABLE)
    if (kt && kt->isa_name && std::strcmp(kt->isa_name, "AVX512") == 0) {
        return shard_ec::get_shard_ec_kernels_avx512();
    }
#endif
    return shard_ec::get_shard_ec_kernels(isa_tier_from_portable_table(kt));
}

// Montgomery batch inversion over GF(2^8) and GF(2^16) (XFER-14):
// Computes out[i] = inv(in[i]) (with 0 -> 0) using 1 field inversion + 3*(n-1) muls.
inline void gf8_montgomery_batch_inv(const uint8_t* in, uint8_t* out, size_t n) noexcept {
    if (n == 0u) return;
    uint8_t acc = 1u;
    for (size_t i = 0u; i < n; ++i) {
        out[i] = acc;
        if (in[i] != 0u) acc = gf256_mul(acc, in[i]);
    }
    uint8_t inv_acc = gf256_inv(acc);
    for (size_t i = n; i-- > 0u; ) {
        if (in[i] == 0u) {
            out[i] = 0u;
        } else {
            out[i] = gf256_mul(out[i], inv_acc);
            inv_acc = gf256_mul(inv_acc, in[i]);
        }
    }
}

inline void gf16_montgomery_batch_inv(const uint16_t* in, uint16_t* out,
                                      size_t n, uint8_t alpha) noexcept {
    if (n == 0u) return;
    uint16_t acc = 1u;
    for (size_t i = 0u; i < n; ++i) {
        out[i] = acc;
        if (in[i] != 0u) acc = tower_mul(acc, in[i], alpha);
    }
    uint16_t inv_acc = tower_inv(acc, alpha);
    for (size_t i = n; i-- > 0u; ) {
        if (in[i] == 0u) {
            out[i] = 0u;
        } else {
            out[i] = tower_mul(out[i], inv_acc, alpha);
            inv_acc = tower_mul(inv_acc, in[i], alpha);
        }
    }
}

struct PortPtrSlice {
    const void* const* raw = nullptr;
    const uint8_t* operator[](uint32_t i) const noexcept {
        return static_cast<const uint8_t*>(raw[i]);
    }
};

// Clamp tile bytes BEFORE 64B round-up & uint32_t narrowing so UINT32_MAX never wraps to 0.
inline constexpr size_t kMaxTileBytesU32 = size_t{0xFFFFFFC0u};

inline size_t clamp_tile_bytes(size_t req) noexcept {
    if (req == 0u) return kDefaultChunkBytes;
    if (req >= kMaxTileBytesU32) return kMaxTileBytesU32;
    const size_t c = align64(req);
    return std::max<size_t>(kMinTileBytes, c);
}

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(x - 1u)));
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 0u;
    // Pure De Bruijn CTZ (zero tzcnt / f3 0f bc emission on baseline x86-64).
    static constexpr uint8_t kDeBruijn32[32] = {
        0u, 1u, 28u, 2u, 29u, 14u, 24u, 3u, 30u, 22u, 20u, 15u, 25u, 17u, 4u, 8u,
        31u, 27u, 13u, 23u, 21u, 19u, 16u, 7u, 26u, 12u, 18u, 6u, 11u, 5u, 10u, 9u};
    const uint32_t lsb = x & (0u - x);
    return kDeBruijn32[(lsb * 0x077CB531u) >> 27u];
}

inline uint32_t add_mod_65535(uint32_t a, uint32_t b) noexcept {
    const uint32_t s = a + b;
    return (s >= kModulus16) ? (s - kModulus16) : s;
}

inline uint16_t mul_mod_65535(uint16_t a, uint16_t b) noexcept {
    const uint32_t p = static_cast<uint32_t>(a) * static_cast<uint32_t>(b);
    uint32_t t = (p & 0xFFFFu) + (p >> 16);
    t = (t & 0xFFFFu) + (t >> 16);
    if (t >= kModulus16) t -= kModulus16;
    return static_cast<uint16_t>(t);
}

void fwht_mod_65535_u16(uint16_t* data, uint32_t n) noexcept {
    for (uint32_t dist = 1u; dist < n; dist <<= 1) {
        const uint32_t step = dist << 1;
        for (uint32_t base = 0u; base < n; base += step) {
            for (uint32_t j = 0u; j < dist; ++j) {
                const uint32_t a = data[base + j];
                const uint32_t b = data[base + j + dist];
                const uint32_t s = a + b;
                data[base + j] = static_cast<uint16_t>((s >= kModulus16) ? (s - kModulus16) : s);
                data[base + j + dist] = static_cast<uint16_t>((a >= b) ? (a - b) : (a + kModulus16 - b));
            }
        }
    }
}

using PortableTowerLogExp = TowerLogExpTables;

const PortableTowerLogExp* get_portable_tower_log_exp(uint8_t alpha) {
    return get_shared_tower_log_exp_tables(alpha);
}

enum class PortableProfile : uint8_t {
    HighRate = 1,
    LowRate = 2
};

inline PortableProfile choose_profile_auto(uint32_t K, uint32_t R) noexcept {
    // Stage 3: 100% Zero-MidRateFull across all (K, R) via Spillover Block-0!
    return (R <= K) ? PortableProfile::HighRate : PortableProfile::LowRate;
}

inline uint32_t compute_direct_active_threads(uint32_t K,
                                              size_t shard_bytes,
                                              PinnedThreadPool* pool,
                                              uint32_t num_dst = 1u) noexcept {
    if (!pool || !pool->init_valid() || pool->num_threads() <= 1u) return 1u;
    const uint32_t pool_t = pool->num_threads();
    const uint64_t k_sz = std::max<uint64_t>(uint64_t{1u}, static_cast<uint64_t>(K));
    const uint64_t m_sz = std::max<uint64_t>(uint64_t{1u}, static_cast<uint64_t>(num_dst));
    const uint64_t row_passes = (m_sz <= 4ull) ? 1ull : ((m_sz + 3ull) / 4ull);
    const uint64_t s64 = static_cast<uint64_t>(shard_bytes);
    auto sat_mul = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return (a != 0ull && b > std::numeric_limits<uint64_t>::max() / a)
                   ? std::numeric_limits<uint64_t>::max()
                   : (a * b);
    };
    const uint64_t total_work_bytes =
        std::max<uint64_t>(sat_mul(sat_mul(k_sz, s64), row_passes), sat_mul(k_sz + m_sz, s64));
    uint64_t max_useful = std::max<uint64_t>(uint64_t{1u}, total_work_bytes / (uint64_t{128u} * 1024u));
    const uint32_t ccd0_team = pool->thread_context(0u).ccd_team_size;
    if (total_work_bytes < (uint64_t{2u} * 1024u * 1024u) && ccd0_team > 0u &&
        max_useful > static_cast<uint64_t>(ccd0_team)) {
        max_useful = static_cast<uint64_t>(ccd0_team);
    }
    return static_cast<uint32_t>(std::min<uint64_t>(static_cast<uint64_t>(pool_t), max_useful));
}

template <typename Fn>
CHEETAH_NOINLINE void portable_invoke_1t_range(Fn& fn, size_t off, size_t len) {
    fn(off, len);
}

template <typename Fn>
[[nodiscard]] bool run_stripe_parallel(size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn) {
    if (shard_bytes == 0u) return true;
    const size_t num_stripes = shard_bytes / 64u;
    if (!pool || !pool->init_valid() || pool->num_threads() <= 1u || num_stripes <= 1u) {
        portable_invoke_1t_range(fn, size_t{0}, shard_bytes);
        return true;
    }
    if (!pool->dispatch_shard_chunk_parallel(
            num_stripes, [&](const ThreadContext&, size_t sb, size_t se) noexcept {
                if (sb < se) fn(sb * 64u, (se - sb) * 64u);
            })) {
        return false;
    }
    if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
        portable_invoke_1t_range(fn, num_stripes * 64u, tail);
    }
    return true;
}

template <typename Fn>
[[nodiscard]] bool run_direct_matmul_parallel(uint32_t K,
                                              uint32_t num_dst,
                                              size_t shard_bytes,
                                              PinnedThreadPool* pool,
                                              Fn&& fn) {
    if (shard_bytes == 0u) return true;
    const size_t num_stripes = shard_bytes / 64u;
    const uint32_t active_t = compute_direct_active_threads(K, shard_bytes, pool, num_dst);
    if (!pool || !pool->init_valid() || active_t <= 1u || num_stripes <= 1u) {
        portable_invoke_1t_range(fn, size_t{0}, shard_bytes);
        return true;
    }
    if (!pool->dispatch_subset_chunks(
            num_stripes, active_t, [&](uint32_t, size_t sb, size_t se) noexcept {
                if (sb < se) fn(sb * 64u, (se - sb) * 64u);
            })) {
        return false;
    }
    if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
        portable_invoke_1t_range(fn, num_stripes * 64u, tail);
    }
    return true;
}

template <typename Fn>
[[nodiscard]] bool run_direct_stripe_parallel(uint32_t K,
                                              size_t shard_bytes,
                                              PinnedThreadPool* pool,
                                              Fn&& fn) {
    return run_direct_matmul_parallel(K, 1u, shard_bytes, pool, std::forward<Fn>(fn));
}

template <typename Fn>
[[nodiscard]] bool run_direct_stripe_parallel_tid(uint32_t K,
                                                  uint32_t num_dst,
                                                  size_t shard_bytes,
                                                  size_t max_slots,
                                                  PinnedThreadPool* pool,
                                                  Fn&& fn) {
    if (shard_bytes == 0u) return true;
    const size_t num_stripes = shard_bytes / 64u;
    const uint32_t active_t = compute_direct_active_threads(K, shard_bytes, pool, num_dst);
    const uint32_t nt = static_cast<uint32_t>(
        std::min<size_t>(static_cast<size_t>(active_t),
                         std::min<size_t>(max_slots, num_stripes)));
    if (!pool || !pool->init_valid() || nt <= 1u || num_stripes <= 1u) {
        fn(size_t{0}, size_t{0}, shard_bytes);
        return true;
    }
    if (!pool->dispatch_subset_chunks(
            num_stripes, nt, [&](uint32_t rank, size_t sb, size_t se) noexcept {
                if (sb < se) fn(static_cast<size_t>(rank), sb * 64u, (se - sb) * 64u);
            })) {
        return false;
    }
    if (const size_t tail = shard_bytes & size_t{63u}; tail > 0u) {
        fn(size_t{0}, num_stripes * 64u, tail);
    }
    return true;
}

bool gf256_invert_matrix(uint8_t* mat, uint8_t* inv, uint32_t dim) noexcept {
    std::memset(inv, 0, static_cast<size_t>(dim) * dim);
    for (uint32_t i = 0; i < dim; ++i) inv[static_cast<size_t>(i) * dim + i] = 1u;
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        while (pivot < dim && mat[static_cast<size_t>(pivot) * dim + col] == 0u) ++pivot;
        if (pivot == dim) return false;
        if (pivot != col) {
            for (uint32_t j = 0; j < dim; ++j) {
                std::swap(mat[static_cast<size_t>(col) * dim + j],
                          mat[static_cast<size_t>(pivot) * dim + j]);
                std::swap(inv[static_cast<size_t>(col) * dim + j],
                          inv[static_cast<size_t>(pivot) * dim + j]);
            }
        }
        const uint8_t inv_p = gf256_inv(mat[static_cast<size_t>(col) * dim + col]);
        for (uint32_t j = 0; j < dim; ++j) {
            mat[static_cast<size_t>(col) * dim + j] = gf256_mul(mat[static_cast<size_t>(col) * dim + j], inv_p);
            inv[static_cast<size_t>(col) * dim + j] = gf256_mul(inv[static_cast<size_t>(col) * dim + j], inv_p);
        }
        for (uint32_t row = 0; row < dim; ++row) {
            if (row == col) continue;
            const uint8_t f = mat[static_cast<size_t>(row) * dim + col];
            if (f == 0u) continue;
            for (uint32_t j = 0; j < dim; ++j) {
                mat[static_cast<size_t>(row) * dim + j] ^= gf256_mul(f, mat[static_cast<size_t>(col) * dim + j]);
                inv[static_cast<size_t>(row) * dim + j] ^= gf256_mul(f, inv[static_cast<size_t>(col) * dim + j]);
            }
        }
    }
    return true;
}

bool gf65536_invert_matrix(uint16_t* mat, uint16_t* inv, uint32_t dim, uint8_t alpha) noexcept {
    std::memset(inv, 0, static_cast<size_t>(dim) * dim * sizeof(uint16_t));
    for (uint32_t i = 0; i < dim; ++i) inv[static_cast<size_t>(i) * dim + i] = 1u;
    for (uint32_t col = 0; col < dim; ++col) {
        uint32_t pivot = col;
        while (pivot < dim && mat[static_cast<size_t>(pivot) * dim + col] == 0u) ++pivot;
        if (pivot == dim) return false;
        if (pivot != col) {
            for (uint32_t j = 0; j < dim; ++j) {
                std::swap(mat[static_cast<size_t>(col) * dim + j],
                          mat[static_cast<size_t>(pivot) * dim + j]);
                std::swap(inv[static_cast<size_t>(col) * dim + j],
                          inv[static_cast<size_t>(pivot) * dim + j]);
            }
        }
        const uint16_t inv_p = tower_inv(mat[static_cast<size_t>(col) * dim + col], alpha);
        for (uint32_t j = 0; j < dim; ++j) {
            mat[static_cast<size_t>(col) * dim + j] =
                tower_mul(mat[static_cast<size_t>(col) * dim + j], inv_p, alpha);
            inv[static_cast<size_t>(col) * dim + j] =
                tower_mul(inv[static_cast<size_t>(col) * dim + j], inv_p, alpha);
        }
        for (uint32_t row = 0; row < dim; ++row) {
            if (row == col) continue;
            const uint16_t f = mat[static_cast<size_t>(row) * dim + col];
            if (f == 0u) continue;
            for (uint32_t j = 0; j < dim; ++j) {
                mat[static_cast<size_t>(row) * dim + j] ^=
                    tower_mul(f, mat[static_cast<size_t>(col) * dim + j], alpha);
                inv[static_cast<size_t>(row) * dim + j] ^=
                    tower_mul(f, inv[static_cast<size_t>(col) * dim + j], alpha);
            }
        }
    }
    return true;
}

// ============================================================================
// 1. PortableDirectGF256 (Wire-Exact with Regime0DirectGF256)
// ============================================================================

class PortableDirectGF256 final : public IErasureCodec {
    bool valid_ = true;
    bool oom_ = false;
public:
    bool init_valid() const noexcept override { return valid_ && kt_ != nullptr; }
    bool init_oom() const noexcept override { return oom_; }

    PortableDirectGF256(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (!kt_ || sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > 256u) {
            valid_ = false;
            return;
        }
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime0_AffineGFNI;
        cfg_.symbol_bits = 8;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        if (!parity_mat_.try_assign(static_cast<size_t>(cfg_.M) * cfg_.K, uint8_t{0u})) {
            oom_ = true;
            valid_ = false;
            return;
        }
        if (cfg_.M == 1u) {
            std::fill(parity_mat_.begin(), parity_mat_.end(), uint8_t{1});
        } else if (cfg_.M == 2u) {
            for (uint32_t j = 0; j < cfg_.K; ++j) {
                parity_mat_[j] = 1u;
                parity_mat_[cfg_.K + j] = kGF256Tables.exp_table[j];
            }
        } else if (cfg_.M >= 3u) {
            // Row-0 & Col-0 All-Ones Normalized Cauchy matrix (exact match to Regime0DirectGF256):
            //   C'[r, j] = ((K + r) / K) * (K ^ j) / ((K + r) ^ j)
            // Montgomery batch inversion reduces M*K inversions to 1 inversion (XFER-14).
            const uint8_t k8 = static_cast<uint8_t>(cfg_.K);
            const uint8_t inv_k8 = gf256_inv(k8);
            const size_t total = static_cast<size_t>(cfg_.M) * cfg_.K;
            NothrowVec<uint8_t> dens, inv_dens;
            if (!dens.try_resize(total) || !inv_dens.try_resize(total)) {
                oom_ = true;
                valid_ = false;
                return;
            }
            for (uint32_t r = 0; r < cfg_.M; ++r) {
                const uint8_t xr = static_cast<uint8_t>(cfg_.K + r);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    dens[static_cast<size_t>(r) * cfg_.K + j] =
                        static_cast<uint8_t>(xr ^ static_cast<uint8_t>(j));
                }
            }
            gf8_montgomery_batch_inv(dens.data(), inv_dens.data(), total);
            for (uint32_t r = 0; r < cfg_.M; ++r) {
                const uint8_t xr = static_cast<uint8_t>(cfg_.K + r);
                const uint8_t row_scale = gf256_mul(xr, inv_k8);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    const uint8_t yj = static_cast<uint8_t>(j);
                    const uint8_t num = gf256_mul(row_scale, static_cast<uint8_t>(k8 ^ yj));
                    parity_mat_[static_cast<size_t>(r) * cfg_.K + j] =
                        gf256_mul(num, inv_dens[static_cast<size_t>(r) * cfg_.K + j]);
                }
            }
        }
    }

    const char* name() const noexcept override { return "Portable_Direct_GF256"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime0_AffineGFNI; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }

    struct DirectGF256Scratch {
        uint32_t* erased_data = nullptr;
        uint32_t* surv_data = nullptr;
        uint32_t* erased_par = nullptr;
        uint32_t* surv_par = nullptr;
        const uint8_t** sd_srcs = nullptr;
        uint8_t* b_mat = nullptr;
        uint8_t* b_inv = nullptr;
        uint8_t* syn_mat = nullptr;
        uint8_t** dst_ptrs = nullptr;
        size_t tile_cap = 0u;
    };

    DirectGF256Scratch layout_ws(CheckedWorkspaceLayout& lay, size_t shard_bytes) const noexcept {
        DirectGF256Scratch s{};
        const size_t K = cfg_.K;
        const size_t M = cfg_.M;
        if (M == 0u || shard_bytes == 0u) return s;
        const size_t max_ed = std::min(K, M);
        s.erased_data = lay.alloc_array<uint32_t>(max_ed);
        s.surv_data = lay.alloc_array<uint32_t>(K);
        s.erased_par = lay.alloc_array<uint32_t>(M);
        s.surv_par = lay.alloc_array<uint32_t>(M);
        s.sd_srcs = lay.alloc_array<const uint8_t*>(K);
        s.b_mat = lay.alloc_matrix<uint8_t>(max_ed, max_ed);
        s.b_inv = lay.alloc_matrix<uint8_t>(max_ed, max_ed);
        s.syn_mat = lay.alloc_matrix<uint8_t>(max_ed, K);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(max_ed);

        const size_t s_phys = phys_bytes64(shard_bytes);
        s.tile_cap = std::min<size_t>(s_phys, static_cast<size_t>(cfg_.chunk_bytes));
        return s;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
        CheckedWorkspaceLayout lay;
        (void)layout_ws(lay, shard_bytes);
        return lay.total_bytes();
    }

    size_t verify_workspace_bytes(size_t /*shard_bytes*/) const noexcept override {
        // 100% stack-resident across all M: 0B external workspace!
        return 0u;
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& ws,
                       PinnedThreadPool* pool) const override {
        if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < cfg_.K; ++j) {
            if (!data_shards[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0; r < cfg_.M; ++r) {
            if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        }
        return encode_prevalidated(data_shards, nullptr, parity_shards, nullptr, shard_bytes, ws, pool);
    }

    CodecStatus encode_prevalidated(const uint8_t* const* data_shards,
                                    const void* const*,
                                    uint8_t* const* parity_shards,
                                    void* const*,
                                    size_t shard_bytes,
                                    CodecWorkspace&,
                                    PinnedThreadPool* pool) const override {
        if (!data_shards || !parity_shards) return CodecStatus::UnsupportedConfig;
        if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool is_avx2_kt = (kt_ == &get_portable_kernels_avx2());
#else
        constexpr bool is_avx2_kt = false;
#endif
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64)) && \
    defined(CHEETAH_HAS_AVX512_PORTABLE)
        const bool is_avx512_kt = (kt_ == &get_portable_kernels_avx512());
#else
        constexpr bool is_avx512_kt = false;
#endif
        const bool stripe_exceeds_1536k =
            (cfg_.N > 0u) &&
            (static_cast<uint64_t>(shard_bytes) >
             (uint64_t{1572864u} / static_cast<uint64_t>(cfg_.N)));
        size_t target_cb = static_cast<size_t>(cfg_.chunk_bytes);
        if (is_avx512_kt && shard_bytes > size_t{4096u}) {
            target_cb = !stripe_exceeds_1536k ? size_t{8192u} : size_t{16384u};
        } else if (is_avx2_kt && (cfg_.M <= 4u || cfg_.K > 11u) && shard_bytes > size_t{4096u} && stripe_exceeds_1536k) {
            // 9 * 512 B = 4608 B (> 4096 B): routes DRAM-resident (> 1.5 MiB) single-pass (M <= 4)
            // or wide-K (K > 11) AVX2 stripes to the 1-stream k += 32u 512 B tile while keeping
            // 2-pass low-K stripes (e.g. RS(10+6)) at 4096 B so 10 * 4 KiB stays L1D-resident.
            target_cb = size_t{4608u};
        }
        const size_t cb = std::max<size_t>(static_cast<size_t>(cfg_.chunk_bytes), target_cb);
        if (!run_direct_matmul_parallel(cfg_.K, cfg_.M, shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                const size_t cur = off + sub;
                // All GF(2^8) Direct modes (M==1 RAID-5, M==2 RAID-6, M>=3 Normalized Cauchy)
                // have row 0 == 1 and col 0 == 1 (g^0 == 1)!
                kt_->gf8_matmul_4out(parity_shards, cfg_.M, data_shards, cfg_.K,
                                     parity_mat_.data(), /*row0_is_ones=*/true,
                                     /*col0_is_ones=*/true, cur, slen);
            }
        })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        return exec_repair_pd8(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }

    CHEETAH_NOINLINE CodecStatus exec_repair_pd8(uint8_t* const* shards,
                                                 const uint8_t* erased_mask,
                                                 size_t shard_bytes,
                                                 CodecWorkspace& workspace,
                                                 PinnedThreadPool* pool,
                                                 DecodeMode mode) const {
        if (!shards || !erased_mask) return CodecStatus::InvalidArguments;
        if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
            return CodecStatus::InvalidArguments;
        }
        uint32_t total_erased = 0, ed_cnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
            if (need) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
            }
            if (erased_mask[i] != 0) {
                ++total_erased;
                if (i < cfg_.K) ++ed_cnt;
            }
        }
        if (total_erased > cfg_.M) return CodecStatus::TooManyErasures;
        if (total_erased == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;

        const size_t req_ws = workspace_bytes(shard_bytes);
        if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }
        CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
        const DirectGF256Scratch s = layout_ws(lay, shard_bytes);
        if (lay.overflow) return CodecStatus::WorkspaceTooSmall;

        uint32_t* erased_data = s.erased_data;
        uint32_t* surv_data = s.surv_data;
        uint32_t* erased_par = s.erased_par;
        uint32_t* surv_par = s.surv_par;
        const uint8_t** sd_srcs = s.sd_srcs;
        uint8_t* b_mat = s.b_mat;
        uint8_t* b_inv = s.b_inv;
        uint8_t* syn_mat = s.syn_mat;
        uint8_t** dst_ptrs = s.dst_ptrs;

        uint32_t ed = 0, sd = 0, ep = 0, sp = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            if (erased_mask[i] != 0) {
                if (i < cfg_.K) erased_data[ed++] = i;
                else erased_par[ep++] = i - cfg_.K;
            } else {
                if (i < cfg_.K) surv_data[sd++] = i;
                else surv_par[sp++] = i - cfg_.K;
            }
        }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool is_avx2_kt = (kt_ == &get_portable_kernels_avx2());
#else
        constexpr bool is_avx2_kt = false;
#endif
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64)) && \
    defined(CHEETAH_HAS_AVX512_PORTABLE)
        const bool is_avx512_kt = (kt_ == &get_portable_kernels_avx512());
#else
        constexpr bool is_avx512_kt = false;
#endif
        const size_t eff_threads =
            (pool != nullptr && pool->num_threads() > 1u)
                ? static_cast<size_t>(pool->num_threads())
                : size_t{1u};
        const size_t per_thread_bytes = shard_bytes / eff_threads;
        const bool stripe_exceeds_1536k =
            (cfg_.N > 0u) &&
            (static_cast<uint64_t>(shard_bytes) >
             (uint64_t{1572864u} / static_cast<uint64_t>(cfg_.N)));
        // Once a wide-K (K > 11, e.g. RS(16+4) at S >= 64 KiB => 1.25 MiB) stripe exceeds
        // modern x86 1 MiB (16-way, 64 KiB way-strided) L2 capacity with > 4 KiB per worker,
        // route AVX2 decode to the 1-pass 4608 B (9 * 512 B j-outer L1D tile) schedule while
        // keeping RS(10+6) 64 KiB (1.0 MiB, K = 10 <= 11) and MT sub-4 KiB slices on 2-pass L1D.
        const bool wide_stripe_exceeds_1024k =
            (cfg_.N > 0u) && (cfg_.K > 11u) && (per_thread_bytes > size_t{4096u}) &&
            (static_cast<uint64_t>(shard_bytes) >
             (uint64_t{1048576u} / static_cast<uint64_t>(cfg_.N)));
        size_t target_cb = s.tile_cap;
        if (is_avx512_kt && shard_bytes > size_t{4096u}) {
            target_cb = !stripe_exceeds_1536k ? size_t{8192u} : size_t{16384u};
        } else if (is_avx2_kt && shard_bytes > size_t{4096u} &&
                   (wide_stripe_exceeds_1024k ||
                    ((((ed == 0u && ep <= 4u) || ed <= 2u) || cfg_.K > 11u) && stripe_exceeds_1536k))) {
            target_cb = size_t{4608u};
        }
        const size_t cb = std::max<size_t>(s.tile_cap, target_cb);
        // Fuse erased-parity regeneration directly into the L1D-hot data-recovery tile loop
        // whenever RecoverAllErased has ed > 0 && 0 < ep <= min(8, K, M) && K <= 32 (excluding
        // AVX2 at K > 11), eliminating a second full-stripe cold DRAM read pass over all K data
        // shards (+0 B workspace, +0 B worker stack).
        uint8_t* ep_dst_ptrs[8] = {};
        alignas(64) uint8_t ep_mat[8u * 32u];
        const uint32_t max_fuse_ep = std::min<uint32_t>(8u, std::min(cfg_.K, cfg_.M));
        const bool fuse_ep =
            (mode == DecodeMode::RecoverAllErased) && (ed > 0u) && (ep > 0u) &&
            (ep <= max_fuse_ep) && (cfg_.K <= 32u) &&
            !(is_avx2_kt && cfg_.K > 11u);
        const bool ep_row0_ones = fuse_ep && (erased_par[0] == 0u);
        if (fuse_ep) {
            for (uint32_t r = 0u; r < ep; ++r) {
                const uint32_t pidx = erased_par[r];
                ep_dst_ptrs[r] = shards[cfg_.K + pidx];
                std::memcpy(ep_mat + static_cast<size_t>(r) * cfg_.K,
                            parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K,
                            cfg_.K);
            }
        }
        if (ed == 1u) {
            // XFER-12: Direct e=1 fastpath (normalized Cauchy / RAID-5 / RAID-6 row 0 is all 1s).
            // - P_0 survives: pure XOR (0 muls, 0 matrix inv, 0 syn_buf).
            // - P_0 erased:   1-pass folded row multiply directly into shards[ea] (0 syn_buf).
            const uint32_t ea = erased_data[0];
            const uint32_t p = surv_par[0];
            uint8_t* dst_ea = shards[ea];
            const size_t e1_cb =
                (fuse_ep && (static_cast<size_t>(cfg_.K + ep + 1u) * cb > size_t{40960u}))
                    ? std::min<size_t>(cb, size_t{2048u})
                    : cb;
            if (p == 0u) {
                for (uint32_t j = 0; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
                sd_srcs[sd] = shards[cfg_.K];
                const uint32_t nsrc = sd + 1u;
                static constexpr uint8_t kOne = 1u;
                auto e1_xor_fn = [&](size_t off, size_t len) {
                    uint8_t* dst1[1] = {dst_ea};
                    for (size_t sub = 0; sub < len; sub += e1_cb) {
                        const size_t slen = std::min(e1_cb, len - sub);
                        const size_t pos = off + sub;
                        kt_->gf8_matmul_4out(dst1, 1u, sd_srcs, nsrc, &kOne,
                                             /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                             pos, slen);
                        if (fuse_ep) {
                            kt_->gf8_matmul_4out(ep_dst_ptrs, ep, shards, cfg_.K, ep_mat,
                                                 ep_row0_ones, /*col0_is_ones=*/true,
                                                 pos, slen);
                        }
                    }
                };
                if (fuse_ep) {
                    if (!run_direct_matmul_parallel(cfg_.K, 1u + ep, shard_bytes, pool, e1_xor_fn)) {
                        return CodecStatus::InternalError;
                    }
                } else {
                    if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, e1_xor_fn)) {
                        return CodecStatus::InternalError;
                    }
                }
            } else {
                const uint8_t inv_b = gf256_inv(parity_mat_[static_cast<size_t>(p) * cfg_.K + ea]);
                for (uint32_t j = 0; j < sd; ++j) {
                    sd_srcs[j] = shards[surv_data[j]];
                    syn_mat[j] = gf256_mul(
                        inv_b, parity_mat_[static_cast<size_t>(p) * cfg_.K + surv_data[j]]);
                }
                sd_srcs[sd] = shards[cfg_.K + p];
                syn_mat[sd] = inv_b;
                const uint32_t nsrc = sd + 1u;
                auto e1_mul_fn = [&](size_t off, size_t len) {
                    uint8_t* dst1[1] = {dst_ea};
                    for (size_t sub = 0; sub < len; sub += e1_cb) {
                        const size_t slen = std::min(e1_cb, len - sub);
                        const size_t pos = off + sub;
                        kt_->gf8_matmul_4out(dst1, 1u, sd_srcs, nsrc, syn_mat,
                                             /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                             pos, slen);
                        if (fuse_ep) {
                            kt_->gf8_matmul_4out(ep_dst_ptrs, ep, shards, cfg_.K, ep_mat,
                                                 ep_row0_ones, /*col0_is_ones=*/true,
                                                 pos, slen);
                        }
                    }
                };
                if (fuse_ep) {
                    if (!run_direct_matmul_parallel(cfg_.K, 1u + ep, shard_bytes, pool, e1_mul_fn)) {
                        return CodecStatus::InternalError;
                    }
                } else {
                    if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, e1_mul_fn)) {
                        return CodecStatus::InternalError;
                    }
                }
            }
        } else if (ed > 1u) {
            for (uint32_t a = 0; a < ed; ++a) {
                const uint32_t p = surv_par[a];
                const uint8_t* prow = parity_mat_.data() + static_cast<size_t>(p) * cfg_.K;
                for (uint32_t b = 0; b < ed; ++b) {
                    b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
                }
                dst_ptrs[a] = shards[erased_data[a]];
            }
            if (!gf256_invert_matrix(b_mat, b_inv, ed)) return CodecStatus::InternalError;

            static constexpr uint8_t kOne = 1u;
            const uint32_t par_rows = ed + (fuse_ep ? ep : 0u);
            // On 4-output SIMD kernels (AVX2 / NEON / SSSE3, and plain AVX-512 on > 1.5 MiB K <= 11
            // stripes at ed >= 4 below 4 MiB or ed >= 5 at >= 4 MiB), multi-megabyte stripes with
            // 1-stage merged M force 2..3 passes over all K surviving shards or >12-way 4 KiB L1D
            // page-aliasing conflicts on the P_0 XOR pass. A 6,144 B L1D-resident stack syndrome
            // buffer (1,024 B sub-tiles for ed <= 6, 768 B for ed in {7, 8}; +0 B WS, <= 7.0 KiB
            // measured worker stack) streams every surviving shard ONCE and writes every erased
            // shard ONCE while preserving the P_0 pure-XOR multiply reduction.
            const bool use_stack_syn =
                (ed <= 8u && sd > 0u && sd <= 24u) &&
                ((!is_avx512_kt && (eff_threads > size_t{1u} || shard_bytes >= size_t{1048576u}) &&
                  (ed >= 5u || (ed >= 3u && cfg_.K <= 11u))) ||
                 (is_avx512_kt && stripe_exceeds_1536k && (ed >= 5u || (ed >= 4u && shard_bytes < size_t{4194304u})) && cfg_.K <= 11u));
            if (use_stack_syn) {
                for (uint32_t j = 0u; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
                for (uint32_t a = 0u; a < ed; ++a) sd_srcs[sd + a] = shards[cfg_.K + surv_par[a]];
                const bool p0_surv = (surv_par[0] == 0u);
                const uint32_t a_first = p0_surv ? 1u : 0u;
                for (uint32_t a = a_first; a < ed; ++a) {
                    const uint8_t* prow =
                        parity_mat_.data() + static_cast<size_t>(surv_par[a]) * cfg_.K;
                    uint8_t* srow = syn_mat + static_cast<size_t>(a) * sd;
                    for (uint32_t j = 0u; j < sd; ++j) {
                        srow[j] = prow[surv_data[j]];
                    }
                }
                const size_t syn_tile = (ed <= 6u) ? size_t{1024u} : size_t{768u};
                if (!run_direct_matmul_parallel(cfg_.K, par_rows, shard_bytes, pool, [&](size_t off, size_t len) {
                    alignas(64) uint8_t stack_syn_raw[6144];
                    uint8_t* syn_ptrs[8];
                    const uint8_t* syn_cptrs[8];
                    for (uint32_t a = 0u; a < ed; ++a) {
                        syn_ptrs[a] = stack_syn_raw + static_cast<size_t>(a) * syn_tile;
                        syn_cptrs[a] = syn_ptrs[a];
                    }
                    const uint8_t* d_off[25];
                    uint8_t* dst_off[8];
                    const uint8_t* xor_tail[8];
                    for (size_t sub = 0u; sub < len; sub += syn_tile) {
                        const size_t slen = std::min<size_t>(syn_tile, len - sub);
                        const size_t pos = off + sub;
                        for (uint32_t j = 0u; j < sd; ++j) d_off[j] = sd_srcs[j] + pos;
                        for (uint32_t r = 0u; r < ed; ++r) dst_off[r] = dst_ptrs[r] + pos;
                        if (p0_surv) {
                            d_off[sd] = sd_srcs[sd] + pos;
                            kt_->gf8_matmul_4out(syn_ptrs, 1u, d_off, sd + 1u, &kOne,
                                                 /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                                 size_t{0u}, slen);
                            kt_->gf8_matmul_4out(syn_ptrs + 1u, ed - 1u, d_off, sd,
                                                 syn_mat + sd, /*row0_is_ones=*/false,
                                                 /*col0_is_ones=*/false, size_t{0u}, slen);
                            for (uint32_t a = 1u; a < ed; ++a) {
                                kt_->xor_buf(syn_ptrs[a], sd_srcs[sd + a] + pos, slen);
                            }
                            kt_->gf8_matmul_4out(dst_off + 1u, ed - 1u, syn_cptrs, ed,
                                                 b_inv + ed, /*row0_is_ones=*/false,
                                                 /*col0_is_ones=*/false, size_t{0u}, slen);
                            xor_tail[0] = syn_ptrs[0];
                            for (uint32_t r = 1u; r < ed; ++r) xor_tail[r] = dst_off[r];
                            kt_->gf8_matmul_4out(dst_off, 1u, xor_tail, ed, &kOne,
                                                 /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                                 size_t{0u}, slen);
                        } else {
                            kt_->gf8_matmul_4out(syn_ptrs, ed, d_off, sd, syn_mat,
                                                 /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                                 size_t{0u}, slen);
                            for (uint32_t a = 0u; a < ed; ++a) {
                                kt_->xor_buf(syn_ptrs[a], sd_srcs[sd + a] + pos, slen);
                            }
                            kt_->gf8_matmul_4out(dst_off, ed, syn_cptrs, ed, b_inv,
                                                 /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                                 size_t{0u}, slen);
                        }
                        if (fuse_ep) {
                            kt_->gf8_matmul_4out(ep_dst_ptrs, ep, shards, cfg_.K, ep_mat,
                                                 ep_row0_ones, /*col0_is_ones=*/true,
                                                 pos, slen);
                        }
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            } else {
                // Single-pass merged repair matrix M = B^{-1} * [C_surv | I_{ed}] (+0 B workspace:
                // sd_srcs holds sd + ed == K pointers; syn_mat holds ed * K <= max_ed * K bytes).
                // When surv_par[0] == 0 (P_0 survives), row 0 of C is all-1s so D_erased[0] is
                // recovered by pure XOR of [D_surv, P_0, D_erased[1..ed-1]] (cutting e=2 muls by 2x).
                for (uint32_t j = 0; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
                for (uint32_t a = 0; a < ed; ++a) sd_srcs[sd + a] = shards[cfg_.K + surv_par[a]];
                const uint32_t nsrc = sd + ed;
                // Gate the 2-pass P_0-survives split on nsrc <= 64u (and bypass it on cold > 1.5 MiB
                // x86 stripes with nsrc > 11u, or 1-pass 5..8-row ZMM AVX-512 tiles) so wide stripes
                // stream DRAM/L3 once instead of re-reading evicted lines.
                const bool x86_cold_wide =
                    (nsrc > 11u) &&
                    (((is_avx2_kt || is_avx512_kt) && stripe_exceeds_1536k) ||
                     (is_avx2_kt && wide_stripe_exceeds_1024k));
                const bool p0_survives = (surv_par[0] == 0u) && (nsrc <= 64u) && !x86_cold_wide;
                const uint32_t r_first = p0_survives ? 1u : 0u;
                for (uint32_t r = r_first; r < ed; ++r) {
                    uint8_t* mrow = syn_mat + static_cast<size_t>(r) * nsrc;
                    const uint8_t* brow = b_inv + static_cast<size_t>(r) * ed;
                    for (uint32_t j = 0; j < sd; ++j) {
                        const uint32_t dj = surv_data[j];
                        uint8_t acc = p0_survives ? brow[0] : uint8_t{0u};
                        for (uint32_t a = r_first; a < ed; ++a) {
                            acc ^= gf256_mul(
                                brow[a],
                                parity_mat_[static_cast<size_t>(surv_par[a]) * cfg_.K + dj]);
                        }
                        mrow[j] = acc;
                    }
                    for (uint32_t a = 0; a < ed; ++a) {
                        mrow[sd + a] = brow[a];
                    }
                }

                const size_t step_cb =
                    ((p0_survives || fuse_ep) &&
                     (static_cast<size_t>(nsrc + par_rows) * cb > size_t{40960u}))
                        ? std::min<size_t>(cb, size_t{2048u})
                        : cb;
                if (!run_direct_matmul_parallel(cfg_.K, par_rows, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += step_cb) {
                        const size_t slen = std::min(step_cb, len - sub);
                        const size_t pos = off + sub;
                        if (p0_survives) {
                            kt_->gf8_matmul_4out(dst_ptrs + 1u, ed - 1u, sd_srcs, nsrc,
                                                 syn_mat + nsrc, /*row0_is_ones=*/false,
                                                 /*col0_is_ones=*/false, pos, slen);
                            const uint8_t* xor_srcs[64];
                            for (uint32_t j = 0u; j <= sd; ++j) xor_srcs[j] = sd_srcs[j];
                            for (uint32_t r = 1u; r < ed; ++r) xor_srcs[sd + r] = dst_ptrs[r];
                            kt_->gf8_matmul_4out(dst_ptrs, 1u, xor_srcs, nsrc, &kOne,
                                                 /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                                 pos, slen);
                        } else {
                            kt_->gf8_matmul_4out(dst_ptrs, ed, sd_srcs, nsrc, syn_mat,
                                                 /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                                 pos, slen);
                        }
                        if (fuse_ep) {
                            kt_->gf8_matmul_4out(ep_dst_ptrs, ep, shards, cfg_.K, ep_mat,
                                                 ep_row0_ones, /*col0_is_ones=*/true,
                                                 pos, slen);
                        }
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            }
        }

        if (mode == DecodeMode::RecoverAllErased && ep > 0u && !fuse_ep) {
            const uint32_t max_ed_cap = std::min(cfg_.K, cfg_.M);
            if (ep <= max_ed_cap) {
                for (uint32_t r = 0u; r < ep; ++r) {
                    const uint32_t pidx = erased_par[r];
                    dst_ptrs[r] = shards[cfg_.K + pidx];
                    std::memcpy(syn_mat + static_cast<size_t>(r) * cfg_.K,
                                parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K,
                                cfg_.K);
                }
                const bool ep_row0_ones = (erased_par[0] == 0u);
                if (!run_direct_matmul_parallel(cfg_.K, ep, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        kt_->gf8_matmul_4out(dst_ptrs, ep, shards, cfg_.K, syn_mat,
                                             ep_row0_ones, /*col0_is_ones=*/true,
                                             off + sub, slen);
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            } else {
                if (!run_direct_matmul_parallel(cfg_.K, ep, shard_bytes, pool, [&](size_t off, size_t len) {
                    uint8_t row_mat[4u * 256u];
                    uint8_t* row_dst[8];
                    const uint32_t batch_rows = (cfg_.K <= 128u) ? 8u : 4u;
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        const size_t pos = off + sub;
                        if (cfg_.K <= 256u) {
                            for (uint32_t r0 = 0; r0 < ep; r0 += batch_rows) {
                                const uint32_t rcnt = std::min<uint32_t>(batch_rows, ep - r0);
                                for (uint32_t r = 0; r < rcnt; ++r) {
                                    const uint32_t pidx = erased_par[r0 + r];
                                    row_dst[r] = shards[cfg_.K + pidx];
                                    std::memcpy(row_mat + static_cast<size_t>(r) * cfg_.K,
                                                parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K,
                                                cfg_.K);
                                }
                                kt_->gf8_matmul_4out(row_dst, rcnt, shards, cfg_.K, row_mat,
                                                     (erased_par[r0] == 0u), /*col0_is_ones=*/true,
                                                     pos, slen);
                            }
                        } else {
                            for (uint32_t r = 0; r < ep; ++r) {
                                const uint32_t pidx = erased_par[r];
                                uint8_t* dst1[1] = {shards[cfg_.K + pidx]};
                                kt_->gf8_matmul_4out(
                                    dst1, 1u, shards, cfg_.K,
                                    parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K,
                                    (pidx == 0u), /*col0_is_ones=*/true, pos, slen);
                            }
                        }
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            }
        }
        return CodecStatus::Ok;
    }

    ShardECWireDescriptor describe_shard_ec() const noexcept override {
        ShardECWireDescriptor d{};
        d.family = ShardECFamily::DirectGF8;
        d.supports_verify = (cfg_.M > 0u);
        d.supports_correct = (cfg_.M > 0u);
        d.field_bits = 8u;
        d.sym_bytes = 1u;
        d.packet_bytes = 64u;
        d.planar_altmap = false;
        d.K = cfg_.K;
        d.R = cfg_.M;
        d.N = cfg_.N;
        d.eff_cap = kOrder8;
        d.is_highrate = (cfg_.M <= cfg_.K);
        d.is_raid5 = (cfg_.M == 1u);
        d.is_raid6 = (cfg_.M == 2u);
        d.max_threads = std::max<uint32_t>(1u, cfg_.num_threads);
        d.hw_ccds = 1u;
        if (cfg_.M == 2u) {
            d.raid6_q_coefs_8 = parity_mat_.data() + cfg_.K;
        } else if (cfg_.M >= 3u) {
            d.direct_parity_mat_8 = parity_mat_.data();
            d.direct_canonical_cauchy = true;
        }
        return d;
    }

    CodecStatus verify_fused(const void* const* original_data,
                             const void* const* recovery_data,
                             size_t shard_bytes,
                             CodecWorkspace& /*workspace*/,
                             bool& out_match,
                             PinnedThreadPool* pool,
                             bool prevalidated = false) const override {
        out_match = false;
        if (!original_data || !recovery_data) {
            return CodecStatus::InvalidArguments;
        }
        if (cfg_.M == 0u) return CodecStatus::UnsupportedConfig;
        if (shard_bytes == 0u) {
            out_match = true;
            return CodecStatus::Ok;
        }
        if (!prevalidated) {
            for (uint32_t j = 0u; j < cfg_.K; ++j) {
                if (!original_data[j]) return CodecStatus::InvalidArguments;
            }
            for (uint32_t r = 0u; r < cfg_.M; ++r) {
                if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            }
        }

        const auto& sec = get_shard_ec_for_portable(kt_);
        std::atomic<uint32_t> mismatch{0u};
        const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{4096u});

        if (cfg_.M == 1u) {
            const auto* rec0 = static_cast<const uint8_t*>(recovery_data[0]);
            if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                if (cfg_.K == 1u) {
                    const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(cb, len - sub);
                        if (sec.xor_cmp_or_reduce(d0 + off + sub, rec0 + off + sub, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                        sub += slen;
                    }
                    return;
                }
                alignas(64) uint8_t acc[2048];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min<size_t>(size_t{2048u}, len - sub);
                    const size_t pos = off + sub;
                    sec.mem_xor3(acc, static_cast<const uint8_t*>(original_data[0]) + pos,
                                 static_cast<const uint8_t*>(original_data[1]) + pos, slen);
                    for (uint32_t j = 2u; j < cfg_.K; ++j) {
                        kt_->xor_buf(acc, static_cast<const uint8_t*>(original_data[j]) + pos, slen);
                    }
                    if (sec.xor_cmp_or_reduce(acc, rec0 + pos, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            })) {
                return CodecStatus::InternalError;
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        if (cfg_.K <= 32u) {
            const size_t vcb = std::min<size_t>(cb, size_t{512u});
            if (!run_direct_matmul_parallel(cfg_.K, cfg_.M, shard_bytes, pool, [&](size_t off, size_t len) {
                alignas(64) uint8_t acc[8][512];
                uint8_t* dst_acc[8] = {
                    acc[0], acc[1], acc[2], acc[3], acc[4], acc[5], acc[6], acc[7]
                };
                const uint8_t* srcs_sub[32];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(vcb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t j = 0u; j < cfg_.K; ++j) {
                        srcs_sub[j] = static_cast<const uint8_t*>(original_data[j]) + pos;
                    }
                    for (uint32_t r0 = 0u; r0 < cfg_.M; r0 += 8u) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const uint32_t rcnt = std::min<uint32_t>(8u, cfg_.M - r0);
                        kt_->gf8_matmul_4out(
                            dst_acc, rcnt, srcs_sub, cfg_.K,
                            parity_mat_.data() + static_cast<size_t>(r0) * cfg_.K,
                            (r0 == 0u), true, 0u, slen);
                        for (uint32_t r = 0u; r < rcnt; ++r) {
                            const auto* rec =
                                static_cast<const uint8_t*>(recovery_data[r0 + r]) + pos;
                            if (sec.xor_cmp_or_reduce(acc[r], rec, slen) != 0u) {
                                mismatch.store(1u, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                    sub += slen;
                }
            })) {
                return CodecStatus::InternalError;
            }
        } else {
            const size_t vcb = std::min<size_t>(cb, size_t{512u});
            if (!run_direct_matmul_parallel(cfg_.K, cfg_.M, shard_bytes, pool, [&](size_t off, size_t len) {
                alignas(64) uint8_t acc[4][512];
                alignas(64) uint8_t part[4][512];
                uint8_t* dst_acc[4] = {acc[0], acc[1], acc[2], acc[3]};
                uint8_t* dst_part[4] = {part[0], part[1], part[2], part[3]};
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min(vcb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t r0 = 0u; r0 < cfg_.M; r0 += 4u) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const uint32_t rcnt = std::min<uint32_t>(4u, cfg_.M - r0);
                        for (uint32_t j0 = 0u; j0 < cfg_.K; j0 += 32u) {
                            const uint32_t jcnt = std::min<uint32_t>(32u, cfg_.K - j0);
                            const uint8_t* srcs_sub[32];
                            uint8_t mat_sub[4u * 32u];
                            for (uint32_t j = 0u; j < jcnt; ++j) {
                                srcs_sub[j] = static_cast<const uint8_t*>(original_data[j0 + j]) + pos;
                            }
                            for (uint32_t r = 0u; r < rcnt; ++r) {
                                std::memcpy(mat_sub + static_cast<size_t>(r) * jcnt,
                                            parity_mat_.data() + static_cast<size_t>(r0 + r) * cfg_.K + j0,
                                            jcnt);
                            }
                            if (j0 == 0u) {
                                kt_->gf8_matmul_4out(dst_acc, rcnt, srcs_sub, jcnt, mat_sub,
                                                     (r0 == 0u), true, 0u, slen);
                            } else {
                                kt_->gf8_matmul_4out(dst_part, rcnt, srcs_sub, jcnt, mat_sub,
                                                     (r0 == 0u), false, 0u, slen);
                                for (uint32_t r = 0u; r < rcnt; ++r) {
                                    kt_->xor_buf(acc[r], part[r], slen);
                                }
                            }
                        }
                        for (uint32_t r = 0u; r < rcnt; ++r) {
                            const auto* rec =
                                static_cast<const uint8_t*>(recovery_data[r0 + r]) + pos;
                            if (sec.xor_cmp_or_reduce(acc[r], rec, slen) != 0u) {
                                mismatch.store(1u, std::memory_order_relaxed);
                                return;
                            }
                        }
                    }
                    sub += slen;
                }
            })) {
                return CodecStatus::InternalError;
            }
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                       size_t byte_offset,
                                       uint8_t* const* parity_out,
                                       size_t slice_bytes,
                                       CodecWorkspace&,
                                       PinnedThreadPool* pool) const override {
        return exec_zero_null_pd8(data_shards, byte_offset, parity_out, slice_bytes, pool);
    }

    CHEETAH_NOINLINE CodecStatus exec_zero_null_pd8(const void* const* data_shards,
                                                    size_t byte_offset,
                                                    uint8_t* const* parity_out,
                                                    size_t slice_bytes,
                                                    PinnedThreadPool* pool) const {
        size_t slice_end = 0u;
        if ((byte_offset & 63u) != 0u ||
            !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
            return CodecStatus::InvalidArguments;
        }
        if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_out) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!parity_out[r]) return CodecStatus::InvalidArguments;
        }

        uint32_t live_cnt = 0u;
        for (uint32_t j = 0u; j < cfg_.K; ++j) {
            if (data_shards[j] != nullptr) ++live_cnt;
        }
        if (live_cnt == 0u) {
            for (uint32_t r = 0u; r < cfg_.M; ++r) {
                std::memset(parity_out[r], 0, slice_bytes);
            }
            return CodecStatus::Ok;
        }

        if (live_cnt <= 32u) {
            uint32_t live_idx[32];
            uint32_t bcnt = 0u;
            for (uint32_t j = 0u; j < cfg_.K; ++j) {
                if (data_shards[j] != nullptr) live_idx[bcnt++] = j;
            }
            const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{4096u});
            if (!run_direct_matmul_parallel(live_cnt, cfg_.M, slice_bytes, pool, [&](size_t off, size_t len) {
                uint8_t row4_mat[4u * 32u];
                const uint8_t* batch_srcs[32];
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t a = 0u; a < bcnt; ++a) {
                        batch_srcs[a] = static_cast<const uint8_t*>(data_shards[live_idx[a]]) + byte_offset + pos;
                    }
                    for (uint32_t r0 = 0u; r0 < cfg_.M; r0 += 4u) {
                        const uint32_t rcnt = std::min<uint32_t>(4u, cfg_.M - r0);
                        uint8_t* dst_init[4];
                        for (uint32_t r = 0u; r < rcnt; ++r) {
                            dst_init[r] = parity_out[r0 + r] + pos;
                            const uint8_t* full_row =
                                parity_mat_.data() + static_cast<size_t>(r0 + r) * cfg_.K;
                            uint8_t* dst_row = row4_mat + static_cast<size_t>(r) * bcnt;
                            for (uint32_t a = 0u; a < bcnt; ++a) dst_row[a] = full_row[live_idx[a]];
                        }
                        kt_->gf8_matmul_4out(dst_init, rcnt, batch_srcs, bcnt, row4_mat,
                                             (r0 == 0u), (live_idx[0] == 0u), 0u, slen);
                    }
                }
            })) {
                return CodecStatus::InternalError;
            }
        } else {
            const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{512u});
            if (!run_direct_matmul_parallel(live_cnt, cfg_.M, slice_bytes, pool, [&](size_t off, size_t len) {
                uint8_t row4_mat[4u * 32u];
                uint8_t* row4_dst[4];
                alignas(64) uint8_t tmp_part[4][512];
                uint8_t* dst_part[4] = {tmp_part[0], tmp_part[1], tmp_part[2], tmp_part[3]};
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t r0 = 0u; r0 < cfg_.M; r0 += 4u) {
                        const uint32_t rcnt = std::min<uint32_t>(4u, cfg_.M - r0);
                        for (uint32_t r = 0u; r < rcnt; ++r) row4_dst[r] = parity_out[r0 + r];
                        bool first_batch = true;
                        uint32_t j = 0u;
                        while (j < cfg_.K) {
                            const uint8_t* batch_srcs[32];
                            uint32_t batch_idx[32];
                            uint32_t bcnt = 0u;
                            for (; j < cfg_.K && bcnt < 32u; ++j) {
                                if (data_shards[j] != nullptr) {
                                    batch_srcs[bcnt] = static_cast<const uint8_t*>(data_shards[j]) + byte_offset + pos;
                                    batch_idx[bcnt] = j;
                                    ++bcnt;
                                }
                            }
                            if (bcnt == 0u) break;
                            for (uint32_t r = 0u; r < rcnt; ++r) {
                                const uint8_t* full_row =
                                    parity_mat_.data() + static_cast<size_t>(r0 + r) * cfg_.K;
                                uint8_t* dst_row = row4_mat + static_cast<size_t>(r) * bcnt;
                                for (uint32_t a = 0u; a < bcnt; ++a) dst_row[a] = full_row[batch_idx[a]];
                            }
                            if (first_batch) {
                                uint8_t* dst_init[4];
                                for (uint32_t r = 0u; r < rcnt; ++r) dst_init[r] = row4_dst[r] + pos;
                                kt_->gf8_matmul_4out(dst_init, rcnt, batch_srcs, bcnt, row4_mat,
                                                     (r0 == 0u), (batch_idx[0] == 0u), 0u, slen);
                                first_batch = false;
                            } else {
                                kt_->gf8_matmul_4out(dst_part, rcnt, batch_srcs, bcnt, row4_mat,
                                                     (r0 == 0u), false, 0u, slen);
                                for (uint32_t r = 0u; r < rcnt; ++r) {
                                    kt_->xor_buf(row4_dst[r] + pos, tmp_part[r], slen);
                                }
                            }
                        }
                    }
                }
            })) {
                return CodecStatus::InternalError;
            }
        }
        return CodecStatus::Ok;
    }

private:
    ScheduleConfig cfg_{};
    const PortableKernelTable* kt_ = nullptr;
    NothrowVec<uint8_t> parity_mat_;
};

// ============================================================================
// 2. PortableDirectGF65536 (Wire-Exact with Regime0DirectGF65536)
// ============================================================================

class PortableDirectGF65536 final : public IErasureCodec {
    bool valid_ = true;
    bool oom_ = false;
public:
    bool init_valid() const noexcept override { return valid_ && kt_ != nullptr; }
    bool init_oom() const noexcept override { return oom_; }

    PortableDirectGF65536(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (!kt_ || sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > 65536u) {
            valid_ = false;
            return;
        }
        alpha_ = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
        planar_ = sc.use_planar_layout;
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime0_AffineGFNI;
        cfg_.symbol_bits = 16;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        cfg_.basis.tower_alpha = alpha_;
        if (!parity_mat_.try_assign(static_cast<size_t>(cfg_.M) * cfg_.K, uint16_t{0u}) ||
            !parity_tw_.try_resize(static_cast<size_t>(cfg_.M) * cfg_.K)) {
            oom_ = true;
            valid_ = false;
            return;
        }
        if (cfg_.M == 1u) {
            std::fill(parity_mat_.begin(), parity_mat_.end(), uint16_t{1});
        } else if (cfg_.M >= 2u) {
            // Row-0 & Col-0 All-Ones Normalized Cauchy matrix over GF(2^16) (exact match to Regime0DirectGF65536):
            //   C'[r, j] = ((K + r) / K) * (K ^ j) / ((K + r) ^ j)
            // Montgomery batch inversion reduces M*K tower_inv calls to 1 inversion (XFER-14)
            // using a single prefix buffer alongside parity_mat_ (halving constructor scratch RAM).
            const uint16_t k16 = static_cast<uint16_t>(cfg_.K);
            const uint16_t inv_k16 = tower_inv(k16, alpha_);
            const size_t total = static_cast<size_t>(cfg_.M) * cfg_.K;
            NothrowVec<uint16_t> prefix;
            if (!prefix.try_resize(total)) {
                oom_ = true;
                valid_ = false;
                return;
            }
            uint16_t acc = 1u;
            for (uint32_t r = 0; r < cfg_.M; ++r) {
                const uint16_t xr = static_cast<uint16_t>(cfg_.K + r);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    const size_t idx = static_cast<size_t>(r) * cfg_.K + j;
                    const uint16_t den = static_cast<uint16_t>(xr ^ static_cast<uint16_t>(j));
                    parity_mat_[idx] = den;
                    prefix[idx] = acc;
                    acc = tower_mul(acc, den, alpha_);
                }
            }
            uint16_t inv_acc = tower_inv(acc, alpha_);
            for (uint32_t r = cfg_.M; r-- > 0u; ) {
                const uint16_t xr = static_cast<uint16_t>(cfg_.K + r);
                const uint16_t row_scale = tower_mul(xr, inv_k16, alpha_);
                for (uint32_t j = cfg_.K; j-- > 0u; ) {
                    const size_t idx = static_cast<size_t>(r) * cfg_.K + j;
                    const uint16_t den = parity_mat_[idx];
                    const uint16_t inv_den = tower_mul(prefix[idx], inv_acc, alpha_);
                    inv_acc = tower_mul(inv_acc, den, alpha_);
                    const uint16_t num =
                        tower_mul(row_scale, static_cast<uint16_t>(k16 ^ static_cast<uint16_t>(j)), alpha_);
                    parity_mat_[idx] = tower_mul(num, inv_den, alpha_);
                }
            }
        }
        for (size_t i = 0; i < parity_mat_.size(); ++i) {
            parity_tw_[i] = make_tower_twiddle(parity_mat_[i], alpha_);
        }
    }

    const char* name() const noexcept override { return "Portable_Direct_GF65536"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime0_AffineGFNI; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }

    struct DirectGF65536Scratch {
        uint32_t* erased_data = nullptr;
        uint32_t* surv_data = nullptr;
        uint32_t* erased_par = nullptr;
        uint32_t* surv_par = nullptr;
        const uint8_t** sd_srcs = nullptr;
        uint16_t* b_mat = nullptr;
        uint16_t* b_inv = nullptr;
        uint8_t* raw_b_inv_tw = nullptr;
        uint8_t* raw_syn_tw = nullptr;
        uint8_t** dst_ptrs = nullptr;
        uint8_t* syn_buf = nullptr;
        size_t tile_cap = 0u;
        size_t slot_stride = 0u;
        size_t num_slots = 1u;
    };

    DirectGF65536Scratch layout_ws(CheckedWorkspaceLayout& lay, size_t shard_bytes) const noexcept {
        DirectGF65536Scratch s{};
        const size_t K = cfg_.K;
        const size_t M = cfg_.M;
        if (M == 0u || shard_bytes == 0u) return s;
        const size_t max_ed = std::min(K, M);
        s.erased_data = lay.alloc_array<uint32_t>(max_ed);
        s.surv_data = lay.alloc_array<uint32_t>(K);
        s.erased_par = lay.alloc_array<uint32_t>(M);
        s.surv_par = lay.alloc_array<uint32_t>(M);
        s.sd_srcs = lay.alloc_array<const uint8_t*>(K);
        s.b_mat = lay.alloc_matrix<uint16_t>(max_ed, max_ed);
        s.b_inv = lay.alloc_matrix<uint16_t>(max_ed, max_ed);
        // Reserve raw bytes for TowerTwiddle matrices and activate lifetimes lazily per actual ed
        // so XFER-12 e=1 does not zero-fill 4*min(K,M)*K unused TowerTwiddle entries!
        size_t b_inv_tw_elems = 0u, b_inv_tw_bytes = 0u;
        size_t syn_tw_elems = 0u, syn_tw_bytes = 0u;
        if (!checked_mul_sz(max_ed, max_ed, b_inv_tw_elems) ||
            !checked_mul_sz(b_inv_tw_elems, sizeof(TowerTwiddle), b_inv_tw_bytes) ||
            !checked_mul_sz(max_ed, K, syn_tw_elems) ||
            !checked_mul_sz(syn_tw_elems, sizeof(TowerTwiddle), syn_tw_bytes)) {
            lay.overflow = true;
            return s;
        }
        s.raw_b_inv_tw = lay.alloc_bytes(b_inv_tw_bytes);
        s.raw_syn_tw = lay.alloc_bytes(syn_tw_bytes);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(max_ed);

        const size_t s_phys = phys_bytes64(shard_bytes);
        const size_t cb = std::min<size_t>(static_cast<size_t>(cfg_.chunk_bytes), size_t{4096u});
        s.tile_cap = std::min<size_t>(s_phys, cb);
        size_t raw_slot = 0u;
        if (!checked_mul_sz(max_ed, s.tile_cap, raw_slot) ||
            !checked_align64_sz(raw_slot, s.slot_stride)) {
            lay.overflow = true;
            return s;
        }
        const size_t stripes = std::max<size_t>(1u, s_phys / 64u);
        s.num_slots = std::min<size_t>(std::max<size_t>(1u, cfg_.num_threads), stripes);
        s.syn_buf = lay.alloc_matrix<uint8_t>(s.num_slots, s.slot_stride);
        return s;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
        if ((shard_bytes & size_t{1u}) != 0u) return kWorkspaceOverflow;
        CheckedWorkspaceLayout lay;
        (void)layout_ws(lay, shard_bytes);
        return lay.total_bytes();
    }

    size_t verify_workspace_bytes(size_t /*shard_bytes*/) const noexcept override {
        // 100% stack-resident across all M: 0B external workspace!
        return 0u;
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& ws,
                       PinnedThreadPool* pool) const override {
        if ((shard_bytes & 1u) != 0u) return CodecStatus::InvalidArguments;
        if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < cfg_.K; ++j) {
            if (!data_shards[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0; r < cfg_.M; ++r) {
            if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        }
        return encode_prevalidated(data_shards, nullptr, parity_shards, nullptr, shard_bytes, ws, pool);
    }

    CodecStatus encode_prevalidated(const uint8_t* const* data_shards,
                                    const void* const*,
                                    uint8_t* const* parity_shards,
                                    void* const*,
                                    size_t shard_bytes,
                                    CodecWorkspace&,
                                    PinnedThreadPool* pool) const override {
        if ((shard_bytes & 1u) != 0u) return CodecStatus::InvalidArguments;
        if (!data_shards || !parity_shards) return CodecStatus::UnsupportedConfig;
        if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;

        size_t cb = std::min<size_t>(cfg_.chunk_bytes, 4096u);
        static constexpr uint8_t kOne = 1u;
        if (cfg_.M == 1u) {
            if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                uint8_t* dst0[1] = {parity_shards[0]};
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    kt_->gf8_matmul_4out(dst0, 1u, data_shards, cfg_.K, &kOne,
                                         /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                         off + sub, slen);
                }
            })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        // Bound (K + M) * cb to 512 KiB (multiple of 512 B, min 512 B) so data shards touched by
        // row-0 XOR stay L2-resident (e.g. 257 KiB on 512+2 vs 2.01 MiB L2 spill at cb = 4096).
        const size_t n_tot = std::max<size_t>(1u, static_cast<size_t>(cfg_.K) + cfg_.M);
        const size_t l2_cb = std::max<size_t>(512u, (size_t{512u * 1024u} / n_tot) & ~size_t{511u});
        cb = std::min<size_t>(cb, l2_cb);
        if (!run_direct_matmul_parallel(cfg_.K, cfg_.M, shard_bytes, pool, [&](size_t off, size_t len) {
            uint8_t* dst0[1] = {parity_shards[0]};
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                const size_t pos = off + sub;
                // Row 0 of Normalized Cauchy over GF(2^16) is identically all-1s -> single-pass register XOR!
                kt_->gf8_matmul_4out(dst0, 1u, data_shards, cfg_.K, &kOne,
                                     /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                     pos, slen);
                // XFER-02: Multi-row gf16_matmul hoists deinterleave_64B outside r (M*K -> K).
                run_gf16_matmul(parity_shards + 1u, cfg_.M - 1u, pos,
                                data_shards, cfg_.K, pos,
                                parity_tw_.data() + cfg_.K, slen,
                                planar_, planar_, /*xor_acc=*/false);
            }
        })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        return exec_repair_pd16(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }

    CHEETAH_NOINLINE CodecStatus exec_repair_pd16(uint8_t* const* shards,
                                                  const uint8_t* erased_mask,
                                                  size_t shard_bytes,
                                                  CodecWorkspace& workspace,
                                                  PinnedThreadPool* pool,
                                                  DecodeMode mode) const {
        if ((shard_bytes & 1u) != 0u || !shards || !erased_mask) return CodecStatus::InvalidArguments;
        if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
            return CodecStatus::InvalidArguments;
        }
        uint32_t total_erased = 0, ed_cnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
            if (need) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
            }
            if (erased_mask[i] != 0) {
                ++total_erased;
                if (i < cfg_.K) ++ed_cnt;
            }
        }
        if (total_erased > cfg_.M) return CodecStatus::TooManyErasures;
        if (total_erased == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;

        const size_t req_ws = workspace_bytes(shard_bytes);
        if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }
        CheckedWorkspaceLayout lay(workspace.data(), workspace.capacity_bytes());
        const DirectGF65536Scratch s = layout_ws(lay, shard_bytes);
        if (lay.overflow) return CodecStatus::WorkspaceTooSmall;

        uint32_t* erased_data = s.erased_data;
        uint32_t* surv_data = s.surv_data;
        uint32_t* erased_par = s.erased_par;
        uint32_t* surv_par = s.surv_par;
        const uint8_t** sd_srcs = s.sd_srcs;
        uint16_t* b_mat = s.b_mat;
        uint16_t* b_inv = s.b_inv;
        uint8_t** dst_ptrs = s.dst_ptrs;
        uint8_t* syn_buf = s.syn_buf;

        uint32_t ed = 0, sd = 0, ep = 0, sp = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            if (erased_mask[i] != 0) {
                if (i < cfg_.K) erased_data[ed++] = i;
                else erased_par[ep++] = i - cfg_.K;
            } else {
                if (i < cfg_.K) surv_data[sd++] = i;
                else surv_par[sp++] = i - cfg_.K;
            }
        }

        const size_t cb = s.tile_cap;
        if (ed == 1u) {
            // XFER-12: Direct GF(2^16) e=1 fastpath (normalized Cauchy row 0 is all 1s).
            // - P_0 survives: pure XOR (0 muls, 0 deinterleave/interleave, 0 inv, 0 syn_buf).
            // - P_0 erased:   1-pass folded gf16_matmul directly into shards[ea] (0 syn_buf).
            const uint32_t ea = erased_data[0];
            const uint32_t p = surv_par[0];
            uint8_t* dst_ea = shards[ea];
            if (p == 0u) {
                for (uint32_t j = 0; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
                sd_srcs[sd] = shards[cfg_.K];
                const uint32_t nsrc = sd + 1u;
                static constexpr uint8_t kOne = 1u;
                if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    uint8_t* dst1[1] = {dst_ea};
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        kt_->gf8_matmul_4out(dst1, 1u, sd_srcs, nsrc, &kOne,
                                             /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                             off + sub, slen);
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            } else {
                const uint32_t nsrc = sd + 1u;
                TowerTwiddle* syn_tw = start_lifetime_array<TowerTwiddle>(s.raw_syn_tw, nsrc);
                const uint16_t inv_b =
                    tower_inv(parity_mat_[static_cast<size_t>(p) * cfg_.K + ea], alpha_);
                for (uint32_t j = 0; j < sd; ++j) {
                    sd_srcs[j] = shards[surv_data[j]];
                    syn_tw[j] = make_tower_twiddle(
                        tower_mul(inv_b,
                                  parity_mat_[static_cast<size_t>(p) * cfg_.K + surv_data[j]],
                                  alpha_),
                        alpha_);
                }
                sd_srcs[sd] = shards[cfg_.K + p];
                syn_tw[sd] = make_tower_twiddle(inv_b, alpha_);
                if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                    uint8_t* dst1[1] = {dst_ea};
                    for (size_t sub = 0; sub < len; sub += cb) {
                        const size_t slen = std::min(cb, len - sub);
                        run_gf16_matmul(dst1, 1u, off + sub, sd_srcs, nsrc, off + sub,
                                        syn_tw, slen, planar_, planar_, /*xor_acc=*/false);
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            }
        } else if (ed > 1u && (ed <= 4u || static_cast<size_t>(ed) * ed <= shard_bytes)) {
            // Single-pass merged GF(2^16) repair matrix M = B^{-1} * [C_surv | I_{ed}] (+0 B WS).
            // When surv_par[0] == 0 (P_0 survives), row 0 of Normalized Cauchy is all-1s so only
            // ed - 1 rows require GF(2^16) multiplies and dst_ptrs[0] is recovered by pure XOR!
            for (uint32_t a = 0; a < ed; ++a) {
                const uint32_t p = surv_par[a];
                const uint16_t* prow = parity_mat_.data() + static_cast<size_t>(p) * cfg_.K;
                for (uint32_t b = 0; b < ed; ++b) {
                    b_mat[static_cast<size_t>(a) * ed + b] = prow[erased_data[b]];
                }
                dst_ptrs[a] = shards[erased_data[a]];
            }
            if (!gf65536_invert_matrix(b_mat, b_inv, ed, alpha_)) return CodecStatus::InternalError;

            const uint32_t nsrc = sd + ed;
            TowerTwiddle* syn_tw = start_lifetime_array<TowerTwiddle>(
                s.raw_syn_tw, static_cast<size_t>(ed) * nsrc);
            for (uint32_t j = 0; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
            for (uint32_t a = 0; a < ed; ++a) sd_srcs[sd + a] = shards[cfg_.K + surv_par[a]];

            const bool p0_survives = (surv_par[0] == 0u) && (nsrc <= 64u || ed <= 9u);
            const uint32_t r_first = p0_survives ? 1u : 0u;
            for (uint32_t r = r_first; r < ed; ++r) {
                TowerTwiddle* mrow = syn_tw + static_cast<size_t>(r) * nsrc;
                const uint16_t* brow = b_inv + static_cast<size_t>(r) * ed;
                for (uint32_t j = 0; j < sd; ++j) {
                    const uint32_t dj = surv_data[j];
                    uint16_t acc = p0_survives ? brow[0] : uint16_t{0u};
                    for (uint32_t a = r_first; a < ed; ++a) {
                        acc ^= tower_mul(
                            brow[a],
                            parity_mat_[static_cast<size_t>(surv_par[a]) * cfg_.K + dj],
                            alpha_);
                    }
                    mrow[j] = make_tower_twiddle(acc, alpha_);
                }
                for (uint32_t a = 0; a < ed; ++a) {
                    mrow[sd + a] = make_tower_twiddle(brow[a], alpha_);
                }
            }

            static constexpr uint8_t kOne = 1u;
            if (p0_survives && nsrc > 64u) {
                // Large-K (e.g. 512+2 / 512+4 with 64 KiB-strided shards aliasing onto 8-way L2 sets):
                // fuse row-0 pure XOR inside the jb=16 source-batch loop (16 * 2048 B = 32 KiB <= 64 KiB L1d)
                // so all 512 shards stream from L3 ONCE while still cutting GF(2^16) multiply rows to ed - 1!
                const auto& sec = get_shard_ec_for_portable(kt_);
                const size_t fuse_cb = std::min<size_t>(cb, size_t{2048u});
                const uint32_t mul_rows = ed - 1u;
                if (!run_direct_matmul_parallel(cfg_.K, ed, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += fuse_cb) {
                        const size_t slen = std::min(fuse_cb, len - sub);
                        const size_t pos = off + sub;
                        uint8_t* dst0 = dst_ptrs[0] + pos;
                        for (uint32_t j0 = 0u; j0 < nsrc; j0 += 16u) {
                            const uint32_t jcnt = std::min<uint32_t>(16u, nsrc - j0);
                            TowerTwiddle tw_blk[8u * 16u];
                            for (uint32_t r = 0u; r < mul_rows; ++r) {
                                std::memcpy(
                                    tw_blk + static_cast<size_t>(r) * jcnt,
                                    syn_tw + static_cast<size_t>(1u + r) * nsrc + j0,
                                    static_cast<size_t>(jcnt) * sizeof(TowerTwiddle));
                            }
                            run_gf16_matmul(dst_ptrs + 1u, mul_rows, pos,
                                            sd_srcs + j0, jcnt, pos,
                                            tw_blk, slen, planar_, planar_,
                                            /*xor_acc=*/(j0 > 0u));
                            if (j0 <= sd) {
                                const uint32_t xcnt = std::min<uint32_t>(jcnt, sd + 1u - j0);
                                if (j0 == 0u) {
                                    kt_->gf8_matmul_4out(dst_ptrs, 1u, sd_srcs, xcnt, &kOne,
                                                         /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                                         pos, slen);
                                } else {
                                    uint32_t u = 0u;
                                    for (; u + 2u <= xcnt; u += 2u) {
                                        sec.mem_xor_acc2(dst0,
                                                         sd_srcs[j0 + u] + pos,
                                                         sd_srcs[j0 + u + 1u] + pos,
                                                         slen);
                                    }
                                    if (u < xcnt) {
                                        kt_->xor_buf(dst0, sd_srcs[j0 + u] + pos, slen);
                                    }
                                }
                            }
                        }
                        uint32_t r = 1u;
                        for (; r + 2u <= ed; r += 2u) {
                            sec.mem_xor_acc2(dst0, dst_ptrs[r] + pos, dst_ptrs[r + 1u] + pos, slen);
                        }
                        if (r < ed) {
                            kt_->xor_buf(dst0, dst_ptrs[r] + pos, slen);
                        }
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            } else {
                const size_t n_tot = std::max<size_t>(1u, static_cast<size_t>(nsrc) + ed);
                const size_t l2_cb = std::max<size_t>(512u, (size_t{512u * 1024u} / n_tot) & ~size_t{511u});
                const size_t eff_cb = p0_survives ? std::min<size_t>(cb, l2_cb) : cb;
                if (!run_direct_matmul_parallel(cfg_.K, ed, shard_bytes, pool, [&](size_t off, size_t len) {
                    for (size_t sub = 0; sub < len; sub += eff_cb) {
                        const size_t slen = std::min(eff_cb, len - sub);
                        const size_t pos = off + sub;
                        if (p0_survives) {
                            run_gf16_matmul(dst_ptrs + 1u, ed - 1u, pos, sd_srcs, nsrc, pos,
                                            syn_tw + nsrc, slen, planar_, planar_, /*xor_acc=*/false);
                            kt_->gf8_matmul_4out(dst_ptrs, 1u, sd_srcs, sd + 1u, &kOne,
                                                 /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                                 pos, slen);
                            for (uint32_t r = 1u; r < ed; ++r) {
                                kt_->xor_buf(dst_ptrs[0] + pos, dst_ptrs[r] + pos, slen);
                            }
                        } else {
                            run_gf16_matmul(dst_ptrs, ed, pos, sd_srcs, nsrc, pos,
                                            syn_tw, slen, planar_, planar_, /*xor_acc=*/false);
                        }
                    }
                })) {
                    return CodecStatus::InternalError;
                }
            }
        } else if (ed > 1u) {
            TowerTwiddle* b_inv_tw = start_lifetime_array<TowerTwiddle>(
                s.raw_b_inv_tw, static_cast<size_t>(ed) * ed);
            TowerTwiddle* syn_tw = (sd > 0u)
                ? start_lifetime_array<TowerTwiddle>(s.raw_syn_tw, static_cast<size_t>(ed) * sd)
                : nullptr;
            for (uint32_t a = 0; a < ed; ++a) {
                const uint32_t p = surv_par[a];
                for (uint32_t b = 0; b < ed; ++b) {
                    b_mat[static_cast<size_t>(a) * ed + b] =
                        parity_mat_[static_cast<size_t>(p) * cfg_.K + erased_data[b]];
                }
                for (uint32_t j = 0; j < sd; ++j) {
                    syn_tw[static_cast<size_t>(a) * sd + j] =
                        parity_tw_[static_cast<size_t>(p) * cfg_.K + surv_data[j]];
                }
                dst_ptrs[a] = shards[erased_data[a]];
            }
            for (uint32_t j = 0; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
            if (!gf65536_invert_matrix(b_mat, b_inv, ed, alpha_)) return CodecStatus::InternalError;
            for (uint32_t i = 0; i < ed * ed; ++i) b_inv_tw[i] = make_tower_twiddle(b_inv[i], alpha_);

            if (!run_direct_stripe_parallel_tid(cfg_.K, ed, shard_bytes, s.num_slots, pool,
                                           [&](size_t tid, size_t off, size_t len) {
                uint8_t* slot_syn = syn_buf + tid * s.slot_stride;
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    // Step A: Compute planar syndromes in slot_syn using hoisted-deinterleave gf16_matmul.
                    for (uint32_t a0 = 0u; a0 < ed; a0 += 64u) {
                        const uint32_t acnt = std::min<uint32_t>(64u, ed - a0);
                        uint8_t* syn_wptrs[64];
                        for (uint32_t a = 0u; a < acnt; ++a) {
                            syn_wptrs[a] = slot_syn + static_cast<size_t>(a0 + a) * cb;
                            wire_to_planar_buf(syn_wptrs[a], shards[cfg_.K + surv_par[a0 + a]] + pos, slen);
                        }
                        if (sd > 0u) {
                            run_gf16_matmul(syn_wptrs, acnt, size_t{0u},
                                            sd_srcs, sd, pos,
                                            syn_tw + static_cast<size_t>(a0) * sd, slen,
                                            planar_, /*dst_planar=*/true, /*xor_acc=*/true,
                                            /*src_is_wire=*/true, /*dst_is_wire=*/false);
                        }
                    }
                    // Step B: Solve dst_ptrs = b_inv * slot_syn via multi-row gf16_matmul.
                    if (ed <= 64u) {
                        const uint8_t* syn_rptrs[64];
                        for (uint32_t b = 0u; b < ed; ++b) {
                            syn_rptrs[b] = slot_syn + static_cast<size_t>(b) * cb;
                        }
                        run_gf16_matmul(dst_ptrs, ed, pos, syn_rptrs, ed, size_t{0u},
                                        b_inv_tw, slen, /*src_planar=*/true, planar_, /*xor_acc=*/false,
                                        /*src_is_wire=*/false, /*dst_is_wire=*/true);
                    } else {
                        const size_t bulk_s = slen & ~size_t{63u};
                        const size_t tail_s = slen & size_t{63u};
                        for (uint32_t a0 = 0u; a0 < ed; a0 += 4u) {
                            const uint32_t acnt = std::min<uint32_t>(4u, ed - a0);
                            alignas(64) uint8_t out_tail[4][64];
                            uint8_t* tail_ptrs[4];
                            for (uint32_t a = 0u; a < acnt; ++a) tail_ptrs[a] = out_tail[a];
                            for (uint32_t b0 = 0u; b0 < ed; b0 += 8u) {
                                const uint32_t bcnt = std::min<uint32_t>(8u, ed - b0);
                                const uint8_t* syn_b[8];
                                TowerTwiddle b_sub[4u * 8u];
                                for (uint32_t b = 0u; b < bcnt; ++b) {
                                    syn_b[b] = slot_syn + static_cast<size_t>(b0 + b) * cb;
                                }
                                for (uint32_t a = 0u; a < acnt; ++a) {
                                    std::memcpy(
                                        b_sub + static_cast<size_t>(a) * bcnt,
                                        b_inv_tw + static_cast<size_t>(a0 + a) * ed + b0,
                                        static_cast<size_t>(bcnt) * sizeof(TowerTwiddle));
                                }
                                if (bulk_s > 0u) {
                                    run_gf16_matmul_aligned(dst_ptrs + a0, acnt, pos, syn_b, bcnt, size_t{0u},
                                                            b_sub, bulk_s, /*src_planar=*/true, /*dst_planar=*/true,
                                                            /*xor_acc=*/(b0 > 0u));
                                }
                                if (tail_s > 0u) {
                                    run_gf16_matmul_aligned(tail_ptrs, acnt, size_t{0u}, syn_b, bcnt, bulk_s,
                                                            b_sub, size_t{64u}, /*src_planar=*/true, /*dst_planar=*/true,
                                                            /*xor_acc=*/(b0 > 0u));
                                }
                            }
                            if (bulk_s > 0u && !planar_) {
                                alignas(64) uint8_t il_tmp[128];
                                for (uint32_t a = 0u; a < acnt; ++a) {
                                    for (size_t off_b = 0u; off_b < bulk_s; off_b += 128u) {
                                        const size_t tlen = std::min<size_t>(128u, bulk_s - off_b);
                                        std::memcpy(il_tmp, dst_ptrs[a0 + a] + pos + off_b, tlen);
                                        kt_->interleave_64B(dst_ptrs[a0 + a] + pos + off_b, il_tmp, tlen);
                                    }
                                }
                            }
                            if (tail_s > 0u) {
                                for (uint32_t a = 0u; a < acnt; ++a) {
                                    planar_buf_to_wire(dst_ptrs[a0 + a] + pos + bulk_s, out_tail[a], tail_s);
                                }
                            }
                        }
                    }
                }
            })) {
                return CodecStatus::InternalError;
            }
        }

        if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
            const uint32_t r_start = (erased_par[0] == 0u) ? 1u : 0u;
            bool ep_contiguous = true;
            for (uint32_t r = r_start; r < ep; ++r) {
                if (erased_par[r] != erased_par[r_start] + (r - r_start)) {
                    ep_contiguous = false;
                    break;
                }
            }
            if (!run_direct_matmul_parallel(cfg_.K, ep, shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    if (r_start == 1u) {
                        static constexpr uint8_t kOne = 1u;
                        uint8_t* p0_dst[1] = {shards[cfg_.K]};
                        kt_->gf8_matmul_4out(p0_dst, 1u, shards, cfg_.K, &kOne,
                                             /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                             pos, slen);
                    }
                    if (r_start >= ep) continue;
                    if (ep_contiguous) {
                        for (uint32_t r0 = r_start; r0 < ep; r0 += 64u) {
                            const uint32_t rcnt = std::min<uint32_t>(64u, ep - r0);
                            uint8_t* par_dst[64];
                            for (uint32_t r = 0u; r < rcnt; ++r) {
                                par_dst[r] = shards[cfg_.K + erased_par[r0 + r]];
                            }
                            run_gf16_matmul(par_dst, rcnt, pos, shards, cfg_.K, pos,
                                            parity_tw_.data() + static_cast<size_t>(erased_par[r0]) * cfg_.K,
                                            slen, planar_, planar_, /*xor_acc=*/false);
                        }
                    } else {
                        for (uint32_t r0 = r_start; r0 < ep; r0 += 4u) {
                            const uint32_t rcnt = std::min<uint32_t>(4u, ep - r0);
                            uint8_t* par_dst[4];
                            for (uint32_t r = 0u; r < rcnt; ++r) {
                                par_dst[r] = shards[cfg_.K + erased_par[r0 + r]];
                            }
                            for (uint32_t j0 = 0u; j0 < cfg_.K; j0 += 16u) {
                                const uint32_t jcnt = std::min<uint32_t>(16u, cfg_.K - j0);
                                TowerTwiddle tw_blk[4u * 16u];
                                for (uint32_t r = 0u; r < rcnt; ++r) {
                                    std::memcpy(
                                        tw_blk + static_cast<size_t>(r) * jcnt,
                                        parity_tw_.data() + static_cast<size_t>(erased_par[r0 + r]) * cfg_.K + j0,
                                        static_cast<size_t>(jcnt) * sizeof(TowerTwiddle));
                                }
                                run_gf16_matmul(par_dst, rcnt, pos, shards + j0, jcnt, pos,
                                                tw_blk, slen, planar_, planar_,
                                                /*xor_acc=*/(j0 > 0u));
                            }
                        }
                    }
                }
            })) {
                return CodecStatus::InternalError;
            }
        }
        return CodecStatus::Ok;
    }

    ShardECWireDescriptor describe_shard_ec() const noexcept override {
        ShardECWireDescriptor d{};
        d.family = ShardECFamily::DirectGF16;
        d.supports_verify = (cfg_.M > 0u);
        d.supports_correct = (cfg_.M > 0u);
        d.field_bits = 16u;
        d.sym_bytes = 2u;
        d.packet_bytes = 64u;
        d.planar_altmap = planar_;
        d.tower_alpha = alpha_;
        d.K = cfg_.K;
        d.R = cfg_.M;
        d.N = cfg_.N;
        d.eff_cap = kOrder16;
        d.is_highrate = (cfg_.M <= cfg_.K);
        d.is_raid5 = (cfg_.M == 1u);
        d.max_threads = std::max<uint32_t>(1u, cfg_.num_threads);
        d.hw_ccds = 1u;
        d.direct_parity_mat_16 = (cfg_.M >= 2u) ? parity_mat_.data() : nullptr;
        d.direct_canonical_cauchy = (cfg_.M >= 2u);
        return d;
    }

    CodecStatus verify_fused(const void* const* original_data,
                             const void* const* recovery_data,
                             size_t shard_bytes,
                             CodecWorkspace& /*workspace*/,
                             bool& out_match,
                             PinnedThreadPool* pool,
                             bool prevalidated = false) const override {
        out_match = false;
        if ((shard_bytes & 1u) != 0u || !original_data || !recovery_data) {
            return CodecStatus::InvalidArguments;
        }
        if (cfg_.M == 0u) return CodecStatus::UnsupportedConfig;
        if (shard_bytes == 0u) {
            out_match = true;
            return CodecStatus::Ok;
        }
        if (!prevalidated) {
            for (uint32_t j = 0u; j < cfg_.K; ++j) {
                if (!original_data[j]) return CodecStatus::InvalidArguments;
            }
            for (uint32_t r = 0u; r < cfg_.M; ++r) {
                if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            }
        }

        const auto& sec = get_shard_ec_for_portable(kt_);
        std::atomic<uint32_t> mismatch{0u};
        const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{4096u});

        if (cfg_.M == 1u) {
            const auto* rec0 = static_cast<const uint8_t*>(recovery_data[0]);
            if (!run_direct_stripe_parallel(cfg_.K, shard_bytes, pool, [&](size_t off, size_t len) {
                if (cfg_.K == 1u) {
                    const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(cb, len - sub);
                        if (sec.xor_cmp_or_reduce(d0 + off + sub, rec0 + off + sub, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                        sub += slen;
                    }
                    return;
                }
                alignas(64) uint8_t acc[2048];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min<size_t>(size_t{2048u}, len - sub);
                    const size_t pos = off + sub;
                    sec.mem_xor3(acc, static_cast<const uint8_t*>(original_data[0]) + pos,
                                 static_cast<const uint8_t*>(original_data[1]) + pos, slen);
                    for (uint32_t j = 2u; j < cfg_.K; ++j) {
                        kt_->xor_buf(acc, static_cast<const uint8_t*>(original_data[j]) + pos, slen);
                    }
                    if (sec.xor_cmp_or_reduce(acc, rec0 + pos, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            })) {
                return CodecStatus::InternalError;
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t vcb = std::min<size_t>(cfg_.chunk_bytes, size_t{512u});
        if (!run_direct_matmul_parallel(cfg_.K, cfg_.M, shard_bytes, pool, [&](size_t off, size_t len) {
            alignas(64) uint8_t tmp[2][512];
            alignas(64) uint8_t wire_tmp[512];
            uint8_t* dst8[2] = {tmp[0], tmp[1]};
            for (size_t sub = 0u; sub < len; ) {
                if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                const size_t slen = std::min(vcb, len - sub);
                const size_t pos = off + sub;
                // Row 0: pure XOR verify (0 muls, 0 deinterleave/interleave).
                {
                    if (cfg_.K == 1u) {
                        const auto* d0 = static_cast<const uint8_t*>(original_data[0]) + pos;
                        const auto* rec0 = static_cast<const uint8_t*>(recovery_data[0]) + pos;
                        if (sec.xor_cmp_or_reduce(d0, rec0, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    } else {
                        sec.mem_xor3(tmp[0], static_cast<const uint8_t*>(original_data[0]) + pos,
                                     static_cast<const uint8_t*>(original_data[1]) + pos, slen);
                        for (uint32_t j = 2u; j < cfg_.K; ++j) {
                            kt_->xor_buf(tmp[0], static_cast<const uint8_t*>(original_data[j]) + pos, slen);
                        }
                        if (sec.xor_cmp_or_reduce(
                                tmp[0], static_cast<const uint8_t*>(recovery_data[0]) + pos, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                // Rows 1..M-1: batched 2-row gf16_matmul with hoisted deinterleave_64B.
                for (uint32_t r0 = 1u; r0 < cfg_.M; r0 += 2u) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const uint32_t rcnt = std::min<uint32_t>(2u, cfg_.M - r0);
                    for (uint32_t j0 = 0u; j0 < cfg_.K; j0 += 16u) {
                        const uint32_t jcnt = std::min<uint32_t>(16u, cfg_.K - j0);
                        const uint8_t* src_blk[16];
                        for (uint32_t j = 0u; j < jcnt; ++j) {
                            src_blk[j] = static_cast<const uint8_t*>(original_data[j0 + j]);
                        }
                        if (j0 == 0u && jcnt == cfg_.K) {
                            run_gf16_matmul(dst8, rcnt, size_t{0u}, src_blk, jcnt, pos,
                                            parity_tw_.data() + static_cast<size_t>(r0) * cfg_.K,
                                            slen, planar_, /*dst_planar=*/true, /*xor_acc=*/false,
                                            /*src_is_wire=*/true, /*dst_is_wire=*/false);
                        } else {
                            TowerTwiddle tw_blk[2u * 16u];
                            for (uint32_t r = 0u; r < rcnt; ++r) {
                                std::memcpy(
                                    tw_blk + static_cast<size_t>(r) * jcnt,
                                    parity_tw_.data() + static_cast<size_t>(r0 + r) * cfg_.K + j0,
                                    static_cast<size_t>(jcnt) * sizeof(TowerTwiddle));
                            }
                            run_gf16_matmul(dst8, rcnt, size_t{0u}, src_blk, jcnt, pos,
                                            tw_blk, slen, planar_, /*dst_planar=*/true,
                                            /*xor_acc=*/(j0 > 0u),
                                            /*src_is_wire=*/true, /*dst_is_wire=*/false);
                        }
                    }
                    for (uint32_t r = 0u; r < rcnt; ++r) {
                        planar_buf_to_wire(wire_tmp, tmp[r], slen);
                        const uint8_t* cmp_buf = wire_tmp;
                        const auto* rec = static_cast<const uint8_t*>(recovery_data[r0 + r]) + pos;
                        if (sec.xor_cmp_or_reduce(cmp_buf, rec, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                    }
                }
                sub += slen;
            }
        })) {
            return CodecStatus::InternalError;
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                       size_t byte_offset,
                                       uint8_t* const* parity_out,
                                       size_t slice_bytes,
                                       CodecWorkspace&,
                                       PinnedThreadPool* pool) const override {
        size_t slice_end = 0u;
        if ((byte_offset & 63u) != 0u || (slice_bytes & 1u) != 0u ||
            !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
            return CodecStatus::InvalidArguments;
        }
        if (cfg_.M == 0u || slice_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_out) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0u; r < cfg_.M; ++r) {
            if (!parity_out[r]) return CodecStatus::InvalidArguments;
        }

        const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{4096u});
        if (cfg_.M == 1u) {
            if (!run_direct_stripe_parallel(cfg_.K, slice_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0u; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t out_pos = off + sub;
                    const size_t in_pos = byte_offset + out_pos;
                    bool first = true;
                    for (uint32_t j = 0u; j < cfg_.K; ++j) {
                        if (!data_shards[j]) continue;
                        const auto* s = static_cast<const uint8_t*>(data_shards[j]) + in_pos;
                        if (first) {
                            std::memcpy(parity_out[0] + out_pos, s, slen);
                            first = false;
                        } else {
                            kt_->xor_buf(parity_out[0] + out_pos, s, slen);
                        }
                    }
                    if (first) std::memset(parity_out[0] + out_pos, 0, slen);
                }
            })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }

        if (!run_direct_matmul_parallel(cfg_.K, cfg_.M, slice_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                const size_t out_pos = off + sub;
                const size_t in_pos = byte_offset + out_pos;
                // Row 0: pure XOR (0 muls, 0 deinterleave/interleave).
                {
                    bool first = true;
                    for (uint32_t j = 0u; j < cfg_.K; ++j) {
                        if (!data_shards[j]) continue;
                        const auto* s = static_cast<const uint8_t*>(data_shards[j]) + in_pos;
                        if (first) {
                            std::memcpy(parity_out[0] + out_pos, s, slen);
                            first = false;
                        } else {
                            kt_->xor_buf(parity_out[0] + out_pos, s, slen);
                        }
                    }
                    if (first) {
                        for (uint32_t r = 0u; r < cfg_.M; ++r) {
                            std::memset(parity_out[r] + out_pos, 0, slen);
                        }
                        continue;
                    }
                }
                // Rows 1..M-1: batched gf16_matmul over non-null data shards.
                for (uint32_t r0 = 1u; r0 < cfg_.M; r0 += 2u) {
                    const uint32_t rcnt = std::min<uint32_t>(2u, cfg_.M - r0);
                    bool any_acc = false;
                    uint32_t j = 0u;
                    while (j < cfg_.K) {
                        const uint8_t* live_blk[16];
                        uint32_t live_idx[16];
                        uint32_t lcnt = 0u;
                        for (; j < cfg_.K && lcnt < 16u; ++j) {
                            if (data_shards[j] != nullptr) {
                                live_blk[lcnt] = static_cast<const uint8_t*>(data_shards[j]);
                                live_idx[lcnt] = j;
                                ++lcnt;
                            }
                        }
                        if (lcnt == 0u) break;
                        TowerTwiddle tw_blk[2u * 16u];
                        for (uint32_t r = 0u; r < rcnt; ++r) {
                            const TowerTwiddle* full_row =
                                parity_tw_.data() + static_cast<size_t>(r0 + r) * cfg_.K;
                            TowerTwiddle* dst_row = tw_blk + static_cast<size_t>(r) * lcnt;
                            for (uint32_t a = 0u; a < lcnt; ++a) dst_row[a] = full_row[live_idx[a]];
                        }
                        run_gf16_matmul(parity_out + r0, rcnt, out_pos, live_blk, lcnt, in_pos,
                                        tw_blk, slen, planar_, planar_,
                                        /*xor_acc=*/any_acc);
                        any_acc = true;
                    }
                }
            }
        })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

private:
    void wire_to_planar_buf(uint8_t* dst_planar, const uint8_t* src_wire, size_t len) const noexcept {
        const size_t bulk = len & ~size_t{63u};
        if (bulk > 0u) {
            if (planar_) std::memcpy(dst_planar, src_wire, bulk);
            else kt_->deinterleave_64B(dst_planar, src_wire, bulk);
        }
        if (const size_t tail = len & size_t{63u}; tail > 0u) {
            const ShardTailLayout tl = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, planar_);
            if (!planar_) {
                alignas(64) uint8_t tmp_pkt[64];
                stage_tail_in(tmp_pkt, src_wire + bulk, tl);
                kt_->deinterleave_64B(dst_planar + bulk, tmp_pkt, size_t{64u});
            } else {
                stage_tail_in(dst_planar + bulk, src_wire + bulk, tl);
            }
        }
    }

    void planar_buf_to_wire(uint8_t* dst_wire, const uint8_t* src_planar, size_t len) const noexcept {
        const size_t bulk = len & ~size_t{63u};
        if (bulk > 0u) {
            if (planar_) std::memcpy(dst_wire, src_planar, bulk);
            else kt_->interleave_64B(dst_wire, src_planar, bulk);
        }
        if (const size_t tail = len & size_t{63u}; tail > 0u) {
            const ShardTailLayout tl = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, planar_);
            if (!planar_) {
                alignas(64) uint8_t il_pkt[64];
                kt_->interleave_64B(il_pkt, src_planar + bulk, size_t{64u});
                commit_tail_out(dst_wire + bulk, il_pkt, tl);
            } else {
                commit_tail_out(dst_wire + bulk, src_planar + bulk, tl);
            }
        }
    }

    void run_gf16_matmul_aligned(uint8_t* const* dsts,
                                 uint32_t num_dst,
                                 size_t dst_offset,
                                 const uint8_t* const* srcs,
                                 uint32_t num_src,
                                 size_t src_offset,
                                 const TowerTwiddle* row_major_tw,
                                 size_t len,
                                 bool src_planar,
                                 bool dst_planar,
                                 bool xor_acc) const noexcept {
        if (len == 0u || num_dst == 0u) return;
        if (kt_->gf16_matmul) {
            kt_->gf16_matmul(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                             row_major_tw, len, src_planar, dst_planar, xor_acc);
            return;
        }
        alignas(64) uint8_t src_tmp[128];
        alignas(64) uint8_t dst_tmp[128];
        for (size_t pos = 0u; pos < len; pos += 128u) {
            const size_t tlen = std::min<size_t>(128u, len - pos);
            for (uint32_t r = 0u; r < num_dst; ++r) {
                uint8_t* dp = dsts[r] + dst_offset + pos;
                uint8_t* acc = dst_planar ? dp : dst_tmp;
                const TowerTwiddle* row = row_major_tw + static_cast<size_t>(r) * num_src;
                if (xor_acc && !dst_planar) kt_->deinterleave_64B(dst_tmp, dp, tlen);
                bool init = xor_acc;
                for (uint32_t j = 0u; j < num_src; ++j) {
                    const uint8_t* sp = srcs[j] + src_offset + pos;
                    if (!src_planar) {
                        kt_->deinterleave_64B(src_tmp, sp, tlen);
                        sp = src_tmp;
                    }
                    if (!init) {
                        kt_->tower_scale_planar(acc, sp, row[j], tlen);
                        init = true;
                    } else {
                        kt_->tower_scale_xor_planar(acc, sp, row[j], tlen);
                    }
                }
                if (!init) std::memset(acc, 0, tlen);
                if (!dst_planar) kt_->interleave_64B(dp, dst_tmp, tlen);
            }
        }
    }

    CHEETAH_NOINLINE void run_gf16_matmul_tail(uint8_t* const* dsts,
                                               uint32_t num_dst,
                                               size_t dst_tail_off,
                                               const uint8_t* const* srcs,
                                               uint32_t num_src,
                                               size_t src_tail_off,
                                               const TowerTwiddle* row_major_tw,
                                               size_t tail,
                                               bool src_planar,
                                               bool dst_planar,
                                               bool xor_acc,
                                               bool src_is_wire,
                                               bool dst_is_wire) const noexcept {
        if (num_dst == 0u || tail == 0u) return;
        const ShardTailLayout tl_src = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, src_planar);
        const ShardTailLayout tl_dst = make_shard_tail_layout(tail, uint8_t{2u}, uint8_t{64u}, dst_planar);
        if (num_src == 0u) {
            if (!xor_acc) {
                for (uint32_t r = 0u; r < num_dst; ++r) {
                    std::memset(dsts[r] + dst_tail_off, 0, dst_is_wire ? tail : size_t{64u});
                }
            }
            return;
        }
        // Each batch has exactly one output row. Its coefficients are contiguous
        // and internal buffers are already full planar packets. Only the wire
        // boundaries need padding or layout conversion.
        alignas(64) uint8_t src_pkts[4][64];
        alignas(64) uint8_t dst_pkt[64];
        alignas(64) uint8_t interleaved[64];
        auto load_wire = [&](uint8_t* pkt, const uint8_t* wire, const ShardTailLayout& layout) noexcept {
            if (layout.planar_altmap) {
                stage_tail_in(pkt, wire, layout);
            } else {
                stage_tail_in(interleaved, wire, layout);
                kt_->deinterleave_64B(pkt, interleaved, 64u);
            }
        };
        for (uint32_t r = 0; r < num_dst; ++r) {
            uint8_t* out = dsts[r] + dst_tail_off;
            uint8_t* dp = dst_is_wire ? dst_pkt : out;
            if (dst_is_wire && xor_acc) load_wire(dp, out, tl_dst);
            const TowerTwiddle* row = row_major_tw + static_cast<size_t>(r) * num_src;
            for (uint32_t j0 = 0; j0 < num_src; ) {
                const uint32_t jcnt = std::min<uint32_t>(4u, num_src - j0);
                const uint8_t* sp[4];
                for (uint32_t j = 0; j < jcnt; ++j) {
                    const uint8_t* in = srcs[j0 + j] + src_tail_off;
                    if (src_is_wire) load_wire(src_pkts[j], in, tl_src);
                    sp[j] = src_is_wire ? src_pkts[j] : in;
                }
                run_gf16_matmul_aligned(&dp, 1u, 0u, sp, jcnt, 0u, row + j0, 64u,
                                        true, true, xor_acc || j0 != 0u);
                j0 += jcnt;
            }
            if (dst_is_wire) {
                if (!dst_planar) kt_->interleave_64B(interleaved, dp, 64u);
                commit_tail_out(out, dst_planar ? dp : interleaved, tl_dst);
            }
        }
    }

    void run_gf16_matmul(uint8_t* const* dsts,
                         uint32_t num_dst,
                         size_t dst_offset,
                         const uint8_t* const* srcs,
                         uint32_t num_src,
                         size_t src_offset,
                         const TowerTwiddle* row_major_tw,
                         size_t len,
                         bool src_planar,
                         bool dst_planar,
                         bool xor_acc,
                         bool src_is_wire = true,
                         bool dst_is_wire = true) const noexcept {
        const size_t bulk = len & ~size_t{63u};
        if (bulk > 0u) [[likely]] {
            run_gf16_matmul_aligned(dsts, num_dst, dst_offset, srcs, num_src, src_offset,
                                    row_major_tw, bulk, src_planar, dst_planar, xor_acc);
        }
        if (const size_t tail = len & size_t{63u}; tail > 0u) [[unlikely]] {
            run_gf16_matmul_tail(dsts, num_dst, dst_offset + bulk, srcs, num_src, src_offset + bulk,
                                 row_major_tw, tail, src_planar, dst_planar, xor_acc,
                                 src_is_wire, dst_is_wire);
        }
    }

    ScheduleConfig cfg_{};
    const PortableKernelTable* kt_ = nullptr;
    uint8_t alpha_ = kDefaultTowerAlpha;
    bool planar_ = true;
    NothrowVec<uint16_t> parity_mat_;
    NothrowVec<TowerTwiddle> parity_tw_;
};

// ============================================================================
// 3. PortableLCHGF256 (Wire-Exact with Regime1GF256LCH, High/Low/MidRate)
// ============================================================================

class PortableLCHGF256 final : public IErasureCodec {
    bool valid_ = true;
    bool oom_ = false;
public:
    bool init_valid() const noexcept override { return valid_ && kt_ != nullptr; }
    bool init_oom() const noexcept override { return oom_; }

    PortableLCHGF256(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (!kt_ || sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > kOrder8) {
            valid_ = false;
            return;
        }
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime1_LCH_GF256;
        cfg_.symbol_bits = 8;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        cfg_.num_threads = std::max<uint32_t>(1u, sc.num_threads);
        N_ = cfg_.N;
        K_ = cfg_.K;
        M_ = cfg_.M;
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        is_x86_avx2_kt_ = (kt_ == &get_portable_kernels_avx2());
#endif
        gamma_ = static_cast<uint8_t>(sc.basis.affine_shift & 0xFFu);
        if (sc.basis.gl8_conjugation != 0u && sc.basis.gl8_conjugation != kGF256AffineIdentity) {
            gl8_fwd_ = sc.basis.gl8_conjugation;
            if (!gf256_affine_invert(gl8_fwd_, gl8_inv_)) {
                valid_ = false; return;
            }
            has_gl8_ = true;
        }

        // Complete F_2 basis identically to Regime1GF256LCH
        std::array<uint8_t, 8> echelon{};
        auto try_ins = [&](uint8_t vec) -> bool {
            uint8_t x = vec;
            for (int bit = 7; bit >= 0; --bit) {
                if (((x >> bit) & 1u) == 0u) continue;
                if (echelon[static_cast<size_t>(bit)] != 0u) x ^= echelon[static_cast<size_t>(bit)];
                else { echelon[static_cast<size_t>(bit)] = x; return true; }
            }
            return false;
        };
        uint32_t raw_dim = (sc.basis.dim > 0 && sc.basis.dim <= 8 && sc.basis.basis_vectors[0] != 0)
                               ? sc.basis.dim : 0u;
        uint32_t cur_dim = 0u;
        for (uint32_t j = 0; j < raw_dim; ++j) {
            const uint8_t v8 = static_cast<uint8_t>(sc.basis.basis_vectors[j] & 0xFFu);
            if (v8 != 0u && try_ins(v8)) basis_v_[cur_dim++] = v8;
        }
        for (uint32_t j = 0; j < 8u && cur_dim < 8u; ++j) {
            if (try_ins(kCantor8[j])) basis_v_[cur_dim++] = kCantor8[j];
        }
        for (uint32_t cand = 1u; cand < 256u && cur_dim < 8u; ++cand) {
            if (try_ins(static_cast<uint8_t>(cand))) basis_v_[cur_dim++] = static_cast<uint8_t>(cand);
        }

        uint8_t c_cur = 1u;
        for (uint32_t j = 0; j < 8u; ++j) {
            const uint8_t bj = eval_s(j, basis_v_[j]);
            b_[j] = bj;
            b_inv_[j] = gf256_inv(bj);
            c_[j] = c_cur;
            deriv_scale_[j] = gf256_mul(c_cur, b_inv_[j]);
            c_cur = gf256_mul(c_cur, bj);
        }
        c_[8] = c_cur;

        for (uint32_t j = 0; j < 8u; ++j) {
            sbar_gamma_[j] = eval_s_bar(j, gamma_);
            for (uint32_t k = 0; k < 8u; ++k) sbar_basis_[j][k] = eval_s_bar(j, basis_v_[k]);
        }

        if (M_ == 0u) {
            profile_ = PortableProfile::HighRate;
            block_ = 1u;
            n_par_ = next_pow2_u32(std::max<uint32_t>(1u, N_));
            bulk_k_ = K_;
            bulk_r_ = 0u;
            spill_ = 0u;
            spill_d_ = 0u;
            has_spillover_ = false;
            has_zero_punctured_ = true;
        } else {
            profile_ = choose_profile_auto(K_, M_);
            if (profile_ == PortableProfile::HighRate) {
                block_ = next_pow2_u32(M_);
                n_par_ = std::min<uint32_t>(kOrder8, next_pow2_u32(block_ + K_));
                bulk_k_ = std::min<uint32_t>(K_, n_par_ - block_);
                bulk_r_ = 0u;
                spill_ = K_ - bulk_k_;
                spill_d_ = block_ - M_;
                has_spillover_ = (spill_ > 0u);
                has_zero_punctured_ = has_spillover_ || (M_ == block_);
            } else {
                block_ = next_pow2_u32(K_);
                n_par_ = std::min<uint32_t>(kOrder8, next_pow2_u32(block_ + M_));
                bulk_r_ = std::min<uint32_t>(M_, n_par_ - block_);
                bulk_k_ = 0u;
                spill_ = M_ - bulk_r_;
                spill_d_ = block_ - K_;
                has_spillover_ = (spill_ > 0u);
                has_zero_punctured_ = has_spillover_ ? (K_ + M_ == n_par_) : (block_ + M_ == n_par_);
            }
        }
        n_dim_ = log2_pow2_u32(n_par_);
        block_dim_ = log2_pow2_u32(block_);

        subspace_pt_.fill(0u);
        for (uint32_t bit = 0; bit < n_dim_; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint8_t vb = basis_v_[bit];
            for (uint32_t i = 0; i < w; ++i) subspace_pt_[i + w] = static_cast<uint8_t>(subspace_pt_[i] ^ vb);
        }

        for (uint32_t st = 0; st < n_dim_; ++st) {
            stage_tw_[st][0] = sbar_gamma_[st];
            for (uint32_t b_idx = 0; b_idx < (n_dim_ - st - 1u); ++b_idx) {
                const uint32_t w = uint32_t{1} << b_idx;
                const uint8_t delta = sbar_basis_[st][st + 1u + b_idx];
                for (uint32_t i = 0; i < w; ++i) {
                    stage_tw_[st][i + w] = static_cast<uint8_t>(stage_tw_[st][i] ^ delta);
                }
            }
        }

        fwht_log_g_.fill(0);
        for (uint32_t j = 1u; j < n_par_; ++j) fwht_log_g_[j] = kGF256Tables.log_table[subspace_pt_[j]];
        for (uint32_t len = 1u; len < n_par_; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par_; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int64_t u = fwht_log_g_[i + j];
                    const int64_t v = fwht_log_g_[i + j + len];
                    fwht_log_g_[i + j] = u + v;
                    fwht_log_g_[i + j + len] = u - v;
                }
            }
        }
        fwht_log_g32_.fill(0);
        for (uint32_t i = 0u; i < n_par_; ++i) {
            fwht_log_g32_[i] = static_cast<int32_t>(fwht_log_g_[i]);
        }
        bary_w_logs_.fill(0u);
        if (M_ > 0u && !(profile_ == PortableProfile::HighRate && M_ == 1u)) {
            uint8_t bmask[256]{};
            if (profile_ == PortableProfile::HighRate) {
                const uint32_t start = has_spillover_ ? M_ : block_;
                for (uint32_t i = start; i < n_par_; ++i) bmask[i] = 1u;
            } else {
                const uint32_t end = has_spillover_ ? K_ : block_;
                for (uint32_t i = 0u; i < end; ++i) bmask[i] = 1u;
            }
            eval_locator_logs(bmask, bary_w_logs_.data());
        }

        if (M_ > 0u && has_spillover_) {
            const uint32_t primary_dim = (profile_ == PortableProfile::HighRate) ? M_ : K_;
            spill_use_cauchy_ =
                (spill_d_ <= 32u) &&
                (static_cast<uint64_t>(primary_dim) * static_cast<uint64_t>(spill_d_) <= 131072u);
            if (profile_ == PortableProfile::HighRate) {
                if (spill_use_cauchy_) {
                    if (!spill_cauchy_.try_assign(static_cast<size_t>(M_) * spill_d_, uint8_t{0u})) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    std::array<uint8_t, 32> inv_den_j{};
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        uint8_t prod = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            if (l != j) prod = gf256_mul(prod, subspace_pt_[(M_ + j) ^ (M_ + l)]);
                        }
                        inv_den_j[j] = gf256_inv(prod);
                    }
                    for (uint32_t i = 0; i < M_; ++i) {
                        uint8_t num_i = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            num_i = gf256_mul(num_i, subspace_pt_[i ^ (M_ + l)]);
                        }
                        for (uint32_t j = 0; j < spill_d_; ++j) {
                            const uint8_t inv_diff = gf256_inv(subspace_pt_[i ^ (M_ + j)]);
                            spill_cauchy_[static_cast<size_t>(i) * spill_d_ + j] =
                                gf256_mul(num_i, gf256_mul(inv_diff, inv_den_j[j]));
                        }
                    }
                } else {
                    std::array<uint32_t, 256> logs{};
                    for (uint32_t e = 0; e < M_; ++e) {
                        for (uint32_t x = 0; x < block_; ++x) {
                            if (x != e) logs[x] += kGF256Tables.log_table[subspace_pt_[x ^ e]];
                        }
                    }
                    if (!mini_lam_surv_.try_resize(spill_d_) || !mini_inv_lam_d_.try_resize(M_)) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        mini_lam_surv_[j] = kGF256Tables.exp_table[logs[M_ + j] % kModulus8];
                    }
                    for (uint32_t i = 0; i < M_; ++i) {
                        mini_inv_lam_d_[i] = kGF256Tables.exp_table[kModulus8 - (logs[i] % kModulus8)];
                    }
                }
            } else {
                if (spill_use_cauchy_) {
                    if (!spill_cauchy_.try_assign(static_cast<size_t>(spill_d_) * K_, uint8_t{0u})) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    std::array<uint8_t, 32> inv_den_j{};
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        uint8_t prod = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            if (l != j) prod = gf256_mul(prod, subspace_pt_[(K_ + j) ^ (K_ + l)]);
                        }
                        inv_den_j[j] = gf256_inv(prod);
                    }
                    std::array<uint8_t, 256> num_i{};
                    for (uint32_t i = 0; i < K_; ++i) {
                        uint8_t p = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            p = gf256_mul(p, subspace_pt_[i ^ (K_ + l)]);
                        }
                        num_i[i] = p;
                    }
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        for (uint32_t i = 0; i < K_; ++i) {
                            const uint8_t inv_diff = gf256_inv(subspace_pt_[(K_ + j) ^ i]);
                            spill_cauchy_[static_cast<size_t>(j) * K_ + i] =
                                gf256_mul(num_i[i], gf256_mul(inv_diff, inv_den_j[j]));
                        }
                    }
                } else {
                    std::array<uint32_t, 256> logs{};
                    for (uint32_t e = K_; e < block_; ++e) {
                        for (uint32_t x = 0; x < block_; ++x) {
                            if (x != e) logs[x] += kGF256Tables.log_table[subspace_pt_[x ^ e]];
                        }
                    }
                    if (!mini_lam_surv_.try_resize(K_) || !mini_inv_lam_d_.try_resize(spill_d_)) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    for (uint32_t i = 0; i < K_; ++i) {
                        mini_lam_surv_[i] = kGF256Tables.exp_table[logs[i] % kModulus8];
                    }
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        mini_inv_lam_d_[j] = kGF256Tables.exp_table[kModulus8 - (logs[K_ + j] % kModulus8)];
                    }
                }
            }
        }
        // Precompute per-block scaling factors c[block_dim_] / s_{block_dim_}(omega_{blk*block_})
        // once via Montgomery batch inversion instead of per-tile inside decode (XFER-14).
        {
            const uint32_t num_blocks = n_par_ / block_;
            if (!block_factor_.try_assign(num_blocks, uint8_t{0u})) {
                oom_ = true;
                valid_ = false;
                return;
            }
            if (num_blocks > 1u) {
                NothrowVec<uint8_t> dens, inv_dens;
                if (!dens.try_resize(num_blocks - 1u) || !inv_dens.try_resize(num_blocks - 1u)) {
                    oom_ = true;
                    valid_ = false;
                    return;
                }
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    dens[blk - 1u] = eval_s(block_dim_, subspace_pt_[blk * block_]);
                }
                gf8_montgomery_batch_inv(dens.data(), inv_dens.data(), num_blocks - 1u);
                const uint8_t cb_val = c_[block_dim_];
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    block_factor_[blk] = gf256_mul(cb_val, inv_dens[blk - 1u]);
                }
            }
        }
    }

    const char* name() const noexcept override { return "Portable_LCH_GF256"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime1_LCH_GF256; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }

    size_t slab_rows() const noexcept {
        return 2u * static_cast<size_t>(block_);
    }

    size_t cache_tile_cap_for(uint32_t nt, uint32_t chunk_bytes) const noexcept {
        const size_t rows = slab_rows();
        const size_t base = static_cast<size_t>(chunk_bytes);
        if (rows == 0u) return base;
        const size_t active_rows = std::max<size_t>(size_t{1u}, rows >> 1u);
        const size_t l2_cap = ((512u * 1024u) / active_rows) & ~size_t{63u};
        size_t cache_tile = base;
        if (nt <= 1u) {
            if (l2_cap >= 256u) {
                cache_tile = l2_cap;
            } else {
                const size_t l3_cap = ((8u * 1024u * 1024u) / active_rows) & ~size_t{63u};
                cache_tile = std::max<size_t>(size_t{256u}, l3_cap);
            }
        } else {
            const size_t mt_target = (active_rows <= 1024u) ? (512u * 1024u) : (1024u * 1024u);
            cache_tile = std::max<size_t>(size_t{64u}, (mt_target / active_rows) & ~size_t{63u});
        }
        return std::min<size_t>(base, std::max<size_t>(size_t{64u}, cache_tile));
    }

    size_t cache_tile_cap(uint32_t nt) const noexcept {
        return cache_tile_cap_for(nt, cfg_.chunk_bytes);
    }

    size_t workspace_bytes_for(size_t shard_bytes, uint32_t nt, uint32_t chunk_bytes) const noexcept {
        const uint32_t plan_nt = std::max<uint32_t>(1u, nt);
        const size_t s_phys = phys_bytes64(shard_bytes);
        const size_t tile = std::min<size_t>(s_phys, cache_tile_cap_for(plan_nt, chunk_bytes));
        const size_t slabs = static_cast<size_t>(plan_nt);
        size_t raw_slab = 0u, aligned_slab = 0u, slabs_bytes = 0u, total = 0u;
        if (!checked_mul_sz(slab_rows(), tile, raw_slab) ||
            !checked_align64_sz(raw_slab, aligned_slab) ||
            !checked_mul_sz(slabs, aligned_slab, slabs_bytes) ||
            !checked_add_sz(align64(4096u), slabs_bytes, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (M_ == 0u || shard_bytes == 0u) return 0u;
        const size_t raw_ws = workspace_bytes_for(shard_bytes, cfg_.num_threads, cfg_.chunk_bytes);

        return raw_ws;
    }

    size_t verify_workspace_bytes(size_t shard_bytes) const noexcept override {
        if (M_ == 0u || shard_bytes == 0u) return 0u;
        if (profile_ == PortableProfile::HighRate && M_ == 1u) return 0u;
        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M_), size_t{64u}, static_cast<size_t>(block_));
        const size_t v_tile = std::min(shard_bytes, v_tile_cap);
        const size_t enc_ws = workspace_bytes(v_tile);
        if (enc_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
        size_t aligned = 0u;
        if (!checked_align64_sz(enc_ws, aligned)) return kWorkspaceOverflow;
        return aligned;
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool) const override {
        if (M_ == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < K_; ++j) {
            if (!data_shards[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0; r < M_; ++r) {
            if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        }
        return encode_internal(data_shards, parity_shards, nullptr, shard_bytes, workspace, pool);
    }

    CodecStatus encode_prevalidated(const uint8_t* const* data_u8,
                                    const void* const*,
                                    uint8_t* const* par_u8,
                                    void* const*,
                                    size_t shard_bytes,
                                    CodecWorkspace& workspace,
                                    PinnedThreadPool* pool) const override {
        if (!data_u8 || !par_u8) return CodecStatus::UnsupportedConfig;
        if (M_ == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        return encode_internal(data_u8, par_u8, nullptr, shard_bytes, workspace, pool);
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        if (!shards || !erased_mask) return CodecStatus::InvalidArguments;
        if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
            return CodecStatus::InvalidArguments;
        }
        uint32_t ed_cnt = 0, ep_cnt = 0;
        for (uint32_t i = 0; i < N_; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < K_);
            if (need) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
            }
            if (erased_mask[i] != 0) {
                if (i < K_) ++ed_cnt; else ++ep_cnt;
            }
        }
        const uint32_t tot = ed_cnt + ep_cnt;
        if (tot > M_) return CodecStatus::TooManyErasures;
        if (tot == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;
        if (has_zero_punctured_ && tot == 1u) {
            uint32_t eidx = 0u;
            const uint8_t* surv_srcs[256];
            uint32_t nsrc = 0u;
            for (uint32_t i = 0; i < N_; ++i) {
                if (erased_mask[i] != 0) eidx = i;
                else surv_srcs[nsrc++] = shards[i];
            }
            uint8_t* dst_e = shards[eidx];
            static constexpr uint8_t kOne = 1u;
            PinnedThreadPool* eff_pool =
                (cfg_.parallel_strategy == ParallelStrategy::SingleThread) ? nullptr : pool;
            if (!run_stripe_parallel(shard_bytes, eff_pool, [&](size_t off, size_t len) {
                uint8_t* dst1[1] = {dst_e};
                constexpr size_t kXorStrip = 4096u;
                for (size_t sub = 0u; sub < len; sub += kXorStrip) {
                    const size_t slen = std::min<size_t>(kXorStrip, len - sub);
                    const size_t pos = off + sub;
                    kt_->gf8_matmul_4out(dst1, 1u, surv_srcs, nsrc, &kOne,
                                         /*row0_is_ones=*/true, /*col0_is_ones=*/true,
                                         pos, slen);
                }
            })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        if (ed_cnt == 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, workspace, pool);
        }
        if (!has_gl8_ && M_ > 1u && K_ <= 32u && ed_cnt <= 4u &&
            (mode == DecodeMode::RecoverDataOnly || ep_cnt == 0u)) {
            const uint32_t num_blocks = std::max<uint32_t>(1u, n_par_ / block_);
            const uint32_t log2_t = std::max<uint32_t>(1u, block_dim_);
            if (static_cast<uint64_t>(ed_cnt) * static_cast<uint64_t>(K_) * 2u <=
                static_cast<uint64_t>(num_blocks) * static_cast<uint64_t>(block_) *
                    static_cast<uint64_t>(log2_t) * 3u) {
                return decode_direct_bary_small(shards, erased_mask, ed_cnt, shard_bytes,
                                                workspace, pool);
            }
        }
        if (profile_ == PortableProfile::HighRate) {
            return decode_high_alg5(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
        }
        return decode_low_alg4(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
    }

    ShardECWireDescriptor describe_shard_ec() const noexcept override {
        ShardECWireDescriptor d{};
        d.family = ShardECFamily::Regime1GF8LCH;
        d.supports_verify = (M_ > 0u);
        d.supports_correct = (M_ > 0u && !has_gl8_);
        d.field_bits = 8u;
        d.sym_bytes = 1u;
        d.packet_bytes = 64u;
        d.planar_altmap = false;
        d.K = K_;
        d.R = M_;
        d.N = N_;
        d.T = block_;
        d.n_par = n_par_;
        d.eff_cap = kOrder8;
        d.bulk_k = bulk_k_;
        d.bulk_r = bulk_r_;
        d.spill_count = spill_;
        d.is_highrate = (profile_ == PortableProfile::HighRate);
        d.is_midrate_full = false;
        d.has_spillover = has_spillover_;
        d.has_zero_punctured = has_zero_punctured_;
        d.use_minilch = (has_spillover_ && !spill_use_cauchy_);
        d.is_raid5 = (profile_ == PortableProfile::HighRate && M_ == 1u);
        bool is_std = (gamma_ == 0u);
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (basis_v_[j] != kCantor8[j]) is_std = false;
        }
        d.use_standard_cantor = is_std;
        d.gamma = gamma_;
        d.has_gl8_conj = has_gl8_;
        d.max_threads = std::max<uint32_t>(1u, cfg_.num_threads);
        d.hw_ccds = 1u;
        d.spill_mini_lam_surv_8 = mini_lam_surv_.empty() ? nullptr : mini_lam_surv_.data();
        d.spill_mini_inv_lam_d_8 = mini_inv_lam_d_.empty() ? nullptr : mini_inv_lam_d_.data();
        return d;
    }

    CodecStatus verify_fused(const void* const* original_data,
                             const void* const* recovery_data,
                             size_t shard_bytes,
                             CodecWorkspace& workspace,
                             bool& out_match,
                             PinnedThreadPool* pool,
                             bool prevalidated = false) const override {
        out_match = false;
        if (!original_data || !recovery_data) {
            return CodecStatus::InvalidArguments;
        }
        if (M_ == 0u) return CodecStatus::UnsupportedConfig;
        if (shard_bytes == 0u) {
            out_match = true;
            return CodecStatus::Ok;
        }
        if (!prevalidated) {
            for (uint32_t j = 0u; j < K_; ++j) {
                if (!original_data[j]) return CodecStatus::InvalidArguments;
            }
            for (uint32_t r = 0u; r < M_; ++r) {
                if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            }
        }

        const auto& sec = get_shard_ec_for_portable(kt_);
        std::atomic<uint32_t> mismatch{0u};

        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            const auto* rec0 = static_cast<const uint8_t*>(recovery_data[0]);
            const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{4096u});
            if (!run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                if (K_ == 1u) {
                    const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(cb, len - sub);
                        if (sec.xor_cmp_or_reduce(d0 + off + sub, rec0 + off + sub, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                        sub += slen;
                    }
                    return;
                }
                alignas(64) uint8_t acc[2048];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min<size_t>(size_t{2048u}, len - sub);
                    const size_t pos = off + sub;
                    sec.mem_xor3(acc, static_cast<const uint8_t*>(original_data[0]) + pos,
                                 static_cast<const uint8_t*>(original_data[1]) + pos, slen);
                    for (uint32_t j = 2u; j < K_; ++j) {
                        kt_->xor_buf(acc, static_cast<const uint8_t*>(original_data[j]) + pos, slen);
                    }
                    if (sec.xor_cmp_or_reduce(acc, rec0 + pos, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            })) {
                return CodecStatus::InternalError;
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t req_ws = verify_workspace_bytes(shard_bytes);
        if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }

        const size_t kVTile = compute_verify_tile_cap(
            static_cast<size_t>(M_), size_t{64u}, static_cast<size_t>(block_));
        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_len = std::min(kVTile, shard_bytes - base);
            CodecStatus st = CodecStatus::Ok;
            if (profile_ == PortableProfile::HighRate) {
                const uint32_t T = block_;
                st = run_tiles(cur_len, workspace, pool, [&](uint8_t* slab, size_t off, size_t len) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t abs_off = base + off;
                    uint8_t* acc = slab;
                    uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                    bool init = false;
                    uint32_t pos = 0u, shift = T;
                    while (pos < bulk_k_) {
                        const uint32_t take = std::min(T, bulk_k_ - pos);
                        if (!has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_inv_from_ptrs != nullptr) {
                            ifft_block_from_ptrs_acc(
                                acc, tmp, init, shift, abs_off, len, take,
                                [&](uint32_t i) -> const uint8_t* {
                                    return static_cast<const uint8_t*>(original_data[pos + i]);
                                });
                            init = true;
                        } else {
                            uint8_t* dst = init ? tmp : acc;
                            for (uint32_t i = 0u; i < T; ++i) {
                                if (i < take) {
                                    load_slice(dst + static_cast<size_t>(i) * len,
                                               static_cast<const uint8_t*>(original_data[pos + i]),
                                               abs_off, len);
                                } else {
                                    std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                                }
                            }
                            ifft_rec(dst, block_dim_, shift, len, take);
                            if (init) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    kt_->xor_buf(acc + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, len);
                                }
                            } else {
                                init = true;
                            }
                        }
                        pos += take;
                        shift += T;
                    }
                    if (!init) std::memset(acc, 0, static_cast<size_t>(T) * len);
                    if (!has_spillover_) {
                        fft_rec(acc, block_dim_, 0u, len, M_);
                        for (uint32_t r = 0u; r < M_; ++r) {
                            if (!cmp_slice_gf8_vs_wire(
                                    acc + static_cast<size_t>(r) * len,
                                    static_cast<const uint8_t*>(recovery_data[r]) + abs_off,
                                    len, sec)) {
                                mismatch.store(1u, std::memory_order_release);
                                return;
                            }
                        }
                    } else {
                        fft_rec(acc, block_dim_, 0u, len, T);
                        for (uint32_t j = 0u; j < spill_; ++j) {
                            load_slice(tmp, static_cast<const uint8_t*>(original_data[bulk_k_ + j]),
                                       abs_off, len);
                            kt_->xor_buf(acc + static_cast<size_t>(M_ + j) * len, tmp, len);
                        }
                        if (spill_use_cauchy_) {
                            for (uint32_t i = 0u; i < M_; ++i) {
                                uint8_t* dst = acc + static_cast<size_t>(i) * len;
                                const uint8_t* crow =
                                    spill_cauchy_.data() + static_cast<size_t>(i) * spill_d_;
                                for (uint32_t j = 0u; j < spill_d_; ++j) {
                                    kt_->scale_xor_buf(dst, acc + static_cast<size_t>(M_ + j) * len,
                                                       len, crow[j]);
                                }
                                if (!cmp_slice_gf8_vs_wire(
                                        dst,
                                        static_cast<const uint8_t*>(recovery_data[i]) + abs_off,
                                        len, sec)) {
                                    mismatch.store(1u, std::memory_order_release);
                                    return;
                                }
                            }
                        } else {
                            std::memset(tmp, 0, static_cast<size_t>(M_) * len);
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                kt_->scale_buf(tmp + static_cast<size_t>(M_ + j) * len,
                                               acc + static_cast<size_t>(M_ + j) * len, len,
                                               mini_lam_surv_[j]);
                            }
                            ifft_rec(tmp, block_dim_, 0u, len, T);
                            formal_deriv(tmp, T, len);
                            fft_rec(tmp, block_dim_, 0u, len, M_);
                            for (uint32_t i = 0u; i < M_; ++i) {
                                uint8_t* dst = acc + static_cast<size_t>(i) * len;
                                kt_->scale_xor_buf(dst, tmp + static_cast<size_t>(i) * len, len,
                                                   mini_inv_lam_d_[i]);
                                if (!cmp_slice_gf8_vs_wire(
                                        dst,
                                        static_cast<const uint8_t*>(recovery_data[i]) + abs_off,
                                        len, sec)) {
                                    mismatch.store(1u, std::memory_order_release);
                                    return;
                                }
                            }
                        }
                    }
                });
            } else {
                const uint32_t P = block_;
                st = run_tiles(cur_len, workspace, pool, [&](uint8_t* slab, size_t off, size_t len) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t abs_off = base + off;
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    for (uint32_t i = 0u; i < K_; ++i) {
                        load_slice(coeffs + static_cast<size_t>(i) * len,
                                   static_cast<const uint8_t*>(original_data[i]), abs_off, len);
                    }
                    if (!has_spillover_) {
                        for (uint32_t i = K_; i < P; ++i) {
                            std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                        }
                        ifft_rec(coeffs, block_dim_, 0u, len, K_);
                    } else {
                        if (spill_use_cauchy_) {
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                uint8_t* dst = coeffs + static_cast<size_t>(K_ + j) * len;
                                const uint8_t* crow =
                                    spill_cauchy_.data() + static_cast<size_t>(j) * K_;
                                kt_->scale_buf(dst, coeffs, len, crow[0]);
                                for (uint32_t i = 1u; i < K_; ++i) {
                                    kt_->scale_xor_buf(dst, coeffs + static_cast<size_t>(i) * len,
                                                       len, crow[i]);
                                }
                            }
                        } else {
                            for (uint32_t i = 0u; i < K_; ++i) {
                                kt_->scale_buf(ev + static_cast<size_t>(i) * len,
                                               coeffs + static_cast<size_t>(i) * len, len,
                                               mini_lam_surv_[i]);
                            }
                            std::memset(ev + static_cast<size_t>(K_) * len, 0,
                                        static_cast<size_t>(spill_d_) * len);
                            ifft_rec(ev, block_dim_, 0u, len, K_);
                            formal_deriv(ev, P, len);
                            fft_rec(ev, block_dim_, 0u, len, P);
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                kt_->scale_buf(coeffs + static_cast<size_t>(K_ + j) * len,
                                               ev + static_cast<size_t>(K_ + j) * len, len,
                                               mini_inv_lam_d_[j]);
                            }
                        }
                        for (uint32_t s = 0u; s < spill_; ++s) {
                            const uint32_t pidx = bulk_r_ + s;
                            if (!cmp_slice_gf8_vs_wire(
                                    coeffs + static_cast<size_t>(K_ + s) * len,
                                    static_cast<const uint8_t*>(recovery_data[pidx]) + abs_off,
                                    len, sec)) {
                                mismatch.store(1u, std::memory_order_release);
                                return;
                            }
                        }
                        ifft_rec(coeffs, block_dim_, 0u, len, P);
                    }
                    uint32_t p_done = 0u, shift = P;
                    while (p_done < bulk_r_) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const uint32_t take = std::min(P, bulk_r_ - p_done);
                        std::memcpy(ev, coeffs, static_cast<size_t>(P) * len);
                        fft_rec(ev, block_dim_, shift, len, take);
                        for (uint32_t i = 0u; i < take; ++i) {
                            if (!cmp_slice_gf8_vs_wire(
                                    ev + static_cast<size_t>(i) * len,
                                    static_cast<const uint8_t*>(recovery_data[p_done + i]) + abs_off,
                                    len, sec)) {
                                mismatch.store(1u, std::memory_order_release);
                                return;
                            }
                        }
                        p_done += take;
                        shift += P;
                    }
                });
            }
            if (st != CodecStatus::Ok) return st;
            base += cur_len;
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                       size_t byte_offset,
                                       uint8_t* const* parity_out,
                                       size_t slice_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const override {
        size_t slice_end = 0u;
        if ((byte_offset & 63u) != 0u ||
            !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
            return CodecStatus::InvalidArguments;
        }
        if (M_ == 0u || slice_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_out) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0u; r < M_; ++r) {
            if (!parity_out[r]) return CodecStatus::InvalidArguments;
        }
        return encode_internal_t(PortPtrSlice{data_shards}, byte_offset, parity_out, nullptr,
                                 slice_bytes, workspace, pool);
    }

    bool lch_block_fft(uint8_t* slab,
                       uint32_t block_idx,
                       size_t stride,
                       bool inverse,
                       PinnedThreadPool* pool) const noexcept override {
        if (!slab || (stride & 63u) != 0u || M_ == 0u || has_gl8_) return false;
        if (static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(block_) >= n_par_) {
            return false;
        }
        if (block_ <= 1u || stride == 0u) return true;
        const uint32_t shift = block_idx * block_;
        return run_stripe_parallel(stride, pool, [&](size_t off, size_t len) {
            if (inverse) ifft_rec_sub(slab + off, block_dim_, shift, stride, len, block_);
            else fft_rec_sub(slab + off, block_dim_, shift, stride, len, block_);
        });
    }

    bool lch_subblock_fft(uint8_t* slab,
                          uint32_t sub_size,
                          uint32_t shift,
                          size_t stride,
                          bool inverse) const noexcept override {
        if (!slab || (stride & 63u) != 0u || M_ == 0u || has_gl8_) return false;
        if (sub_size == 0u || (sub_size & (sub_size - 1u)) != 0u || sub_size > block_ ||
            (shift & (sub_size - 1u)) != 0u ||
            static_cast<uint64_t>(shift) + static_cast<uint64_t>(sub_size) > n_par_) {
            return false;
        }
        if (sub_size <= 1u || stride == 0u) return true;
        uint32_t sub_dim = 0u;
        for (uint32_t x = sub_size; x > 1u; x >>= 1u) ++sub_dim;
        if (inverse) ifft_rec_sub(slab, sub_dim, shift, stride, stride, sub_size);
        else fft_rec_sub(slab, sub_dim, shift, stride, stride, sub_size);
        return true;
    }

    bool lch_formal_deriv(uint8_t* slab,
                          size_t stride,
                          PinnedThreadPool* pool) const noexcept override {
        if (!slab || (stride & 63u) != 0u || M_ == 0u || has_gl8_) return false;
        if (stride == 0u) return true;
        if (block_ <= 1u) {
            std::memset(slab, 0, stride);
            return true;
        }
        return run_stripe_parallel(stride, pool, [&](size_t off, size_t len) {
            formal_deriv_sub(slab + off, block_, stride, len);
        });
    }

private:
    uint8_t eval_s(uint32_t j, uint8_t x) const noexcept {
        uint8_t y = x;
        for (uint32_t r = 0; r < j; ++r) y = static_cast<uint8_t>(gf256_square(y) ^ gf256_mul(b_[r], y));
        return y;
    }
    uint8_t eval_s_bar(uint32_t j, uint8_t x) const noexcept { return gf256_mul(eval_s(j, x), b_inv_[j]); }

    void eval_locator_logs(const uint8_t* erased_parent, uint8_t* out_logs) const noexcept {
        if (kt_->eval_locator_logs_gf8 != nullptr) {
            kt_->eval_locator_logs_gf8(erased_parent, fwht_log_g32_.data(), n_par_, n_dim_, out_logs);
            return;
        }
        eval_locator_logs_scalar_fallback(erased_parent, out_logs);
    }

    CHEETAH_NOINLINE void eval_locator_logs_scalar_fallback(const uint8_t* erased_parent,
                                                            uint8_t* out_logs) const noexcept {
        int32_t f[256];
        for (uint32_t i = 0; i < n_par_; ++i) f[i] = (erased_parent[i] != 0) ? 1 : 0;
        for (uint32_t len = 1u; len < n_par_; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par_; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int32_t u = f[i + j], v = f[i + j + len];
                    f[i + j] = u + v;
                    f[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < n_par_; ++i) f[i] *= static_cast<int32_t>(fwht_log_g_[i]);
        for (uint32_t len = 1u; len < n_par_; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par_; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int32_t u = f[i + j], v = f[i + j + len];
                    f[i + j] = u + v;
                    f[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < n_par_; ++i) {
            const int32_t val = f[i] >> n_dim_;
            out_logs[i] = static_cast<uint8_t>(static_cast<uint32_t>(val) % kModulus8);
        }
    }

    void load_slice(uint8_t* dst, const uint8_t* src, size_t off, size_t len) const noexcept {
        std::memcpy(dst, src + off, len);
        if (has_gl8_) kt_->affine_inplace(dst, gl8_fwd_, len);
    }
    void load_scale_slice(uint8_t* dst, const uint8_t* src, size_t off, size_t len, uint8_t s) const noexcept {
        if (s == 0u) { std::memset(dst, 0, len); return; }
        if (!has_gl8_) { kt_->scale_buf(dst, src + off, len, s); return; }
        load_slice(dst, src, off, len);
        if (s != 1u) kt_->scale_buf(dst, dst, len, s);
    }
    void store_slice(uint8_t* dst, uint8_t* src, size_t off, size_t len) const noexcept {
        if (has_gl8_) kt_->affine_inplace(src, gl8_inv_, len);
        std::memcpy(dst + off, src, len);
    }
    void scale_store_slice(uint8_t* dst, uint8_t* src, size_t off, size_t len, uint8_t s) const noexcept {
        if (!has_gl8_) { kt_->scale_buf(dst + off, src, len, s); return; }
        kt_->scale_buf(src, src, len, s);
        store_slice(dst, src, off, len);
    }
    bool cmp_slice_gf8_vs_wire(const uint8_t* slab_row,
                               const uint8_t* wire_rec,
                               size_t len,
                               const shard_ec::ShardECKernelTable& sec) const noexcept {
        if (!has_gl8_) return sec.xor_cmp_or_reduce(slab_row, wire_rec, len) == 0u;
        alignas(64) uint8_t tmp[256];
        for (size_t pos = 0u; pos < len; pos += size_t{256u}) {
            const size_t slen = std::min<size_t>(size_t{256u}, len - pos);
            std::memcpy(tmp, slab_row + pos, slen);
            kt_->affine_inplace(tmp, gl8_inv_, slen);
            if (sec.xor_cmp_or_reduce(tmp, wire_rec + pos, slen) != 0u) return false;
        }
        return true;
    }

    void fft_rec_sub(uint8_t* slab, uint32_t q, uint32_t shift,
                     size_t row_stride, size_t len, uint32_t out_lim) const noexcept {
        if (q == 0u || q > 8u || out_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw_[st][shift >> q];
        if (out_lim <= half) {
            for (uint32_t i = 0; i < half; ++i) {
                kt_->scale_xor_buf(slab + static_cast<size_t>(i) * row_stride,
                                   slab + static_cast<size_t>(half + i) * row_stride, len, tw);
            }
            fft_rec_sub(slab, q - 1u, shift, row_stride, len, out_lim);
            return;
        }
        if ((q >= 5u || (q == 3u && !is_x86_avx2_kt())) && kt_->r2b32 != nullptr) {
            const uint32_t quarter = sz >> 2u;
            const uint32_t eighth = sz >> 3u;
            const uint8_t tw7[7] = {
                tw,
                stage_tw_[q - 2u][shift >> (q - 1u)],
                stage_tw_[q - 2u][(shift + half) >> (q - 1u)],
                stage_tw_[q - 3u][shift >> (q - 2u)],
                stage_tw_[q - 3u][(shift + quarter) >> (q - 2u)],
                stage_tw_[q - 3u][(shift + half) >> (q - 2u)],
                stage_tw_[q - 3u][(shift + half + quarter) >> (q - 2u)],
            };
            const size_t step8 = static_cast<size_t>(eighth) * row_stride;
            for (uint32_t r = 0u; r < eighth; ++r) {
                kt_->r2b32->sub_r8_fwd(slab + static_cast<size_t>(r) * row_stride, step8, tw7, len);
            }
            if (q > 3u) {
                for (uint32_t o = 0u; o < 8u; ++o) {
                    const uint32_t base_row = o * eighth;
                    if (base_row >= out_lim) break;
                    fft_rec_sub(slab + static_cast<size_t>(base_row) * row_stride,
                                q - 3u, shift + base_row, row_stride, len,
                                std::min(eighth, out_lim - base_row));
                }
            }
            return;
        }
        if (q >= 2u) {
            const uint32_t quarter = sz >> 2;
            const uint32_t st_lo = q - 2u;
            const uint8_t tw01 = stage_tw_[st_lo][shift >> (q - 1u)];
            const uint8_t tw23 = stage_tw_[st_lo][(shift + half) >> (q - 1u)];
            kt_->gf8_r4_fwd_batch(slab, quarter, row_stride, len, tw, tw01, tw23);
            if (q > 2u) {
                fft_rec_sub(slab, q - 2u, shift, row_stride, len, quarter);
                fft_rec_sub(slab + static_cast<size_t>(quarter) * row_stride, q - 2u,
                            shift + quarter, row_stride, len, quarter);
                const uint32_t rem_hi = out_lim - half;
                fft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 2u,
                            shift + half, row_stride, len, std::min(quarter, rem_hi));
                if (rem_hi > quarter) {
                    fft_rec_sub(slab + static_cast<size_t>(half + quarter) * row_stride, q - 2u,
                                shift + half + quarter, row_stride, len, rem_hi - quarter);
                }
            }
            return;
        }
        for (uint32_t i = 0; i < half; ++i) {
            kt_->gf8_r2_fwd(slab + static_cast<size_t>(i) * row_stride,
                            slab + static_cast<size_t>(half + i) * row_stride, len, tw);
        }
        fft_rec_sub(slab, q - 1u, shift, row_stride, len, half);
        fft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 1u, shift + half,
                    row_stride, len, out_lim - half);
    }

    void ifft_rec_sub(uint8_t* slab, uint32_t q, uint32_t shift,
                      size_t row_stride, size_t len, uint32_t in_lim) const noexcept {
        if (q == 0u || q > 8u || in_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw_[st][shift >> q];
        if (in_lim <= half) {
            ifft_rec_sub(slab, q - 1u, shift, row_stride, len, in_lim);
            for (uint32_t i = 0; i < half; ++i) {
                kt_->gf8_r2_inv_zero_hi(slab + static_cast<size_t>(i) * row_stride,
                                        slab + static_cast<size_t>(half + i) * row_stride, len, tw);
            }
            return;
        }
        if ((q >= 5u || (q == 3u && !is_x86_avx2_kt())) && kt_->r2b32 != nullptr) {
            const uint32_t quarter = sz >> 2u;
            const uint32_t eighth = sz >> 3u;
            if (in_lim > sz - eighth) {
                if (q > 3u) {
                    for (uint32_t o = 0u; o < 7u; ++o) {
                        const uint32_t base_row = o * eighth;
                        ifft_rec_sub(slab + static_cast<size_t>(base_row) * row_stride,
                                     q - 3u, shift + base_row, row_stride, len, eighth);
                    }
                    ifft_rec_sub(slab + static_cast<size_t>(7u * eighth) * row_stride,
                                 q - 3u, shift + 7u * eighth, row_stride, len,
                                 in_lim - 7u * eighth);
                }
                const uint8_t tw7[7] = {
                    tw,
                    stage_tw_[q - 2u][shift >> (q - 1u)],
                    stage_tw_[q - 2u][(shift + half) >> (q - 1u)],
                    stage_tw_[q - 3u][shift >> (q - 2u)],
                    stage_tw_[q - 3u][(shift + quarter) >> (q - 2u)],
                    stage_tw_[q - 3u][(shift + half) >> (q - 2u)],
                    stage_tw_[q - 3u][(shift + half + quarter) >> (q - 2u)],
                };
                const size_t step8 = static_cast<size_t>(eighth) * row_stride;
                for (uint32_t r = 0u; r < eighth; ++r) {
                    kt_->r2b32->sub_r8_inv(slab + static_cast<size_t>(r) * row_stride, step8, tw7, len);
                }
                return;
            }
        }
        if (q >= 2u) {
            const uint32_t quarter = sz >> 2;
            if (in_lim > half + quarter) {
                if (q > 2u) {
                    ifft_rec_sub(slab, q - 2u, shift, row_stride, len, quarter);
                    ifft_rec_sub(slab + static_cast<size_t>(quarter) * row_stride, q - 2u,
                                 shift + quarter, row_stride, len, quarter);
                    ifft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 2u,
                                 shift + half, row_stride, len, quarter);
                    ifft_rec_sub(slab + static_cast<size_t>(half + quarter) * row_stride, q - 2u,
                                 shift + half + quarter, row_stride, len, in_lim - half - quarter);
                }
                const uint32_t st_lo = q - 2u;
                const uint8_t tw01 = stage_tw_[st_lo][shift >> (q - 1u)];
                const uint8_t tw23 = stage_tw_[st_lo][(shift + half) >> (q - 1u)];
                kt_->gf8_r4_inv_batch(slab, quarter, row_stride, len, tw, tw01, tw23);
                return;
            }
        }
        ifft_rec_sub(slab, q - 1u, shift, row_stride, len, half);
        ifft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 1u, shift + half,
                     row_stride, len, in_lim - half);
        for (uint32_t i = 0; i < half; ++i) {
            kt_->gf8_r2_inv(slab + static_cast<size_t>(i) * row_stride,
                            slab + static_cast<size_t>(half + i) * row_stride, len, tw);
        }
    }

    // Iterative (zero-recursion) upper FFT/IFFT helpers executing only stages st >= 2
    // (leaving bottom 2 stages st = 0, 1 for zero-copy pointer-fused gf8_r4_*_ptrs).
    void fft_above_q2(uint8_t* slab, uint32_t q_top, uint32_t shift_top,
                      size_t len, uint32_t out_lim_top) const noexcept {
        if (q_top <= 2u || q_top > 8u || out_lim_top == 0u) return;
        struct FftWork {
            uint32_t row0;
            uint32_t q;
            uint32_t shift;
            uint32_t lim;
        };
        FftWork stk[24];
        uint32_t sp = 0u;
        stk[sp++] = FftWork{0u, q_top, shift_top, out_lim_top};
        while (sp > 0u) {
            const FftWork w = stk[--sp];
            if (w.q <= 2u || w.q > 8u || w.lim == 0u) continue;
            uint8_t* sub = slab + static_cast<size_t>(w.row0) * len;
            const uint32_t sz = uint32_t{1} << w.q;
            const uint32_t half = sz >> 1u;
            const uint8_t tw = stage_tw_[w.q - 1u][w.shift >> w.q];
            if (w.lim <= half) {
                for (uint32_t i = 0u; i < half; ++i) {
                    kt_->scale_xor_buf(sub + static_cast<size_t>(i) * len,
                                       sub + static_cast<size_t>(half + i) * len, len, tw);
                }
                if (w.q > 3u) {
                    stk[sp++] = FftWork{w.row0, w.q - 1u, w.shift, w.lim};
                }
                continue;
            }
            if ((w.q == 5u || w.q >= 7u) && kt_->r2b32 != nullptr) {
                const uint32_t quarter = sz >> 2u;
                const uint32_t eighth = sz >> 3u;
                const uint8_t tw7[7] = {
                    tw,
                    stage_tw_[w.q - 2u][w.shift >> (w.q - 1u)],
                    stage_tw_[w.q - 2u][(w.shift + half) >> (w.q - 1u)],
                    stage_tw_[w.q - 3u][w.shift >> (w.q - 2u)],
                    stage_tw_[w.q - 3u][(w.shift + quarter) >> (w.q - 2u)],
                    stage_tw_[w.q - 3u][(w.shift + half) >> (w.q - 2u)],
                    stage_tw_[w.q - 3u][(w.shift + half + quarter) >> (w.q - 2u)],
                };
                const size_t step8 = static_cast<size_t>(eighth) * len;
                for (uint32_t r = 0u; r < eighth; ++r) {
                    kt_->r2b32->sub_r8_fwd(sub + static_cast<size_t>(r) * len, step8, tw7, len);
                }
                if (w.q > 5u) {
                    for (uint32_t o = 8u; o-- > 0u; ) {
                        const uint32_t base_row = o * eighth;
                        if (base_row >= w.lim) continue;
                        stk[sp++] = FftWork{w.row0 + base_row, w.q - 3u,
                                            w.shift + base_row,
                                            std::min(eighth, w.lim - base_row)};
                    }
                }
                continue;
            }
            if (w.q >= 4u) {
                const uint32_t quarter = sz >> 2u;
                const uint8_t tw01 = stage_tw_[w.q - 2u][w.shift >> (w.q - 1u)];
                const uint8_t tw23 = stage_tw_[w.q - 2u][(w.shift + half) >> (w.q - 1u)];
                kt_->gf8_r4_fwd_batch(sub, quarter, len, len, tw, tw01, tw23);
                if (w.q > 4u) {
                    const uint32_t rem_hi = w.lim - half;
                    if (rem_hi > quarter) {
                        stk[sp++] = FftWork{w.row0 + half + quarter, w.q - 2u,
                                            w.shift + half + quarter, rem_hi - quarter};
                    }
                    stk[sp++] = FftWork{w.row0 + half, w.q - 2u,
                                        w.shift + half, std::min(quarter, rem_hi)};
                    stk[sp++] = FftWork{w.row0 + quarter, w.q - 2u,
                                        w.shift + quarter, quarter};
                    stk[sp++] = FftWork{w.row0, w.q - 2u, w.shift, quarter};
                }
                continue;
            }
            // w.q == 3u: 1 remaining stage (st = 2).
            for (uint32_t i = 0u; i < half; ++i) {
                kt_->gf8_r2_fwd(sub + static_cast<size_t>(i) * len,
                                sub + static_cast<size_t>(half + i) * len, len, tw);
            }
        }
    }

    void ifft_above_q2(uint8_t* slab, uint32_t q_top, uint32_t shift_top,
                       size_t len, uint32_t in_lim_top) const noexcept {
        if (q_top <= 2u || q_top > 8u || in_lim_top == 0u) return;
        struct IfftWork {
            uint32_t row0;
            uint32_t q;
            uint32_t shift;
            uint32_t lim;
            uint32_t post;
        };
        IfftWork stk[32];
        uint32_t sp = 0u;
        stk[sp++] = IfftWork{0u, q_top, shift_top, in_lim_top, 0u};
        while (sp > 0u) {
            const IfftWork w = stk[--sp];
            if (w.q <= 2u || w.q > 8u || w.lim == 0u) continue;
            uint8_t* sub = slab + static_cast<size_t>(w.row0) * len;
            const uint32_t sz = uint32_t{1} << w.q;
            const uint32_t half = sz >> 1u;
            const uint8_t tw = stage_tw_[w.q - 1u][w.shift >> w.q];
            if (w.post == 0u) {
                if (w.lim <= half) {
                    stk[sp++] = IfftWork{w.row0, w.q, w.shift, w.lim, 1u};
                    if (w.q > 3u) {
                        stk[sp++] = IfftWork{w.row0, w.q - 1u, w.shift, w.lim, 0u};
                    }
                    continue;
                }
                if ((w.q == 5u || w.q >= 7u) && kt_->r2b32 != nullptr && w.lim > sz - (sz >> 3u)) {
                    stk[sp++] = IfftWork{w.row0, w.q, w.shift, w.lim, 2u};
                    if (w.q > 5u) {
                        const uint32_t eighth = sz >> 3u;
                        stk[sp++] = IfftWork{w.row0 + 7u * eighth, w.q - 3u,
                                             w.shift + 7u * eighth, w.lim - 7u * eighth, 0u};
                        for (uint32_t o = 7u; o-- > 0u; ) {
                            stk[sp++] = IfftWork{w.row0 + o * eighth, w.q - 3u,
                                                 w.shift + o * eighth, eighth, 0u};
                        }
                    }
                    continue;
                }
                if (w.q >= 4u && w.lim > half + (sz >> 2u)) {
                    stk[sp++] = IfftWork{w.row0, w.q, w.shift, w.lim, 3u};
                    if (w.q > 4u) {
                        const uint32_t quarter = sz >> 2u;
                        stk[sp++] = IfftWork{w.row0 + half + quarter, w.q - 2u,
                                             w.shift + half + quarter, w.lim - half - quarter, 0u};
                        stk[sp++] = IfftWork{w.row0 + half, w.q - 2u,
                                             w.shift + half, quarter, 0u};
                        stk[sp++] = IfftWork{w.row0 + quarter, w.q - 2u,
                                             w.shift + quarter, quarter, 0u};
                        stk[sp++] = IfftWork{w.row0, w.q - 2u, w.shift, quarter, 0u};
                    }
                    continue;
                }
                stk[sp++] = IfftWork{w.row0, w.q, w.shift, w.lim, 4u};
                if (w.q > 3u) {
                    stk[sp++] = IfftWork{w.row0 + half, w.q - 1u,
                                         w.shift + half, w.lim - half, 0u};
                    stk[sp++] = IfftWork{w.row0, w.q - 1u, w.shift, half, 0u};
                }
                continue;
            }
            if (w.post == 1u) {
                for (uint32_t i = 0u; i < half; ++i) {
                    kt_->gf8_r2_inv_zero_hi(sub + static_cast<size_t>(i) * len,
                                            sub + static_cast<size_t>(half + i) * len, len, tw);
                }
            } else if (w.post == 2u) {
                const uint32_t quarter = sz >> 2u;
                const uint32_t eighth = sz >> 3u;
                const uint8_t tw7[7] = {
                    tw,
                    stage_tw_[w.q - 2u][w.shift >> (w.q - 1u)],
                    stage_tw_[w.q - 2u][(w.shift + half) >> (w.q - 1u)],
                    stage_tw_[w.q - 3u][w.shift >> (w.q - 2u)],
                    stage_tw_[w.q - 3u][(w.shift + quarter) >> (w.q - 2u)],
                    stage_tw_[w.q - 3u][(w.shift + half) >> (w.q - 2u)],
                    stage_tw_[w.q - 3u][(w.shift + half + quarter) >> (w.q - 2u)],
                };
                const size_t step8 = static_cast<size_t>(eighth) * len;
                for (uint32_t r = 0u; r < eighth; ++r) {
                    kt_->r2b32->sub_r8_inv(sub + static_cast<size_t>(r) * len, step8, tw7, len);
                }
            } else if (w.post == 3u) {
                const uint32_t quarter = sz >> 2u;
                const uint8_t tw01 = stage_tw_[w.q - 2u][w.shift >> (w.q - 1u)];
                const uint8_t tw23 = stage_tw_[w.q - 2u][(w.shift + half) >> (w.q - 1u)];
                kt_->gf8_r4_inv_batch(sub, quarter, len, len, tw, tw01, tw23);
            } else {
                for (uint32_t i = 0u; i < half; ++i) {
                    kt_->gf8_r2_inv(sub + static_cast<size_t>(i) * len,
                                    sub + static_cast<size_t>(half + i) * len, len, tw);
                }
            }
        }
    }

    template <typename SrcFn>
    void ifft_block_from_ptrs_acc(uint8_t* acc,
                                  uint8_t* tmp,
                                  bool acc_initialized,
                                  uint32_t shift,
                                  size_t src_off,
                                  size_t len,
                                  uint32_t in_lim,
                                  SrcFn&& get_src) const noexcept {
        const uint32_t T = block_;
        const uint32_t half = T >> 1u;
        const bool half_only = (block_dim_ >= 3u) && (in_lim <= half);
        const uint32_t g_cap = half_only ? half : T;
        uint8_t* dst = acc_initialized ? tmp : acc;
        for (uint32_t g = 0u; g < g_cap; g += 4u) {
            if (g >= in_lim) {
                std::memset(dst + static_cast<size_t>(g) * len, 0, size_t{4u} * len);
                continue;
            }
            const uint8_t* s4[4] = {
                (g + 0u < in_lim) ? get_src(g + 0u) : nullptr,
                (g + 1u < in_lim) ? get_src(g + 1u) : nullptr,
                (g + 2u < in_lim) ? get_src(g + 2u) : nullptr,
                (g + 3u < in_lim) ? get_src(g + 3u) : nullptr,
            };
            const uint32_t sh = shift + g;
            kt_->gf8_r4_inv_from_ptrs(dst + static_cast<size_t>(g) * len, len,
                                      s4, src_off, len,
                                      stage_tw_[1][sh >> 2u],
                                      stage_tw_[0][sh >> 1u],
                                      stage_tw_[0][(sh + 2u) >> 1u]);
        }
        if (!acc_initialized) {
            ifft_above_q2(acc, block_dim_, shift, len, in_lim);
            return;
        }
        if (half_only) {
            ifft_above_q2(tmp, block_dim_ - 1u, shift, len, in_lim);
            const size_t half_bytes = static_cast<size_t>(half) * len;
            const uint8_t tw = stage_tw_[block_dim_ - 1u][shift >> block_dim_];
            kt_->xor_buf(acc + half_bytes, tmp, half_bytes);
            kt_->scale_xor_buf(acc, tmp, half_bytes, static_cast<uint8_t>(tw ^ 1u));
            return;
        }
        if (block_dim_ == 5u && in_lim > 28u && kt_->r2b32 != nullptr) {
            const uint8_t tw7[7] = {
                stage_tw_[4][shift >> 5u],
                stage_tw_[3][shift >> 4u],
                stage_tw_[3][(shift + 16u) >> 4u],
                stage_tw_[2][shift >> 3u],
                stage_tw_[2][(shift + 8u) >> 3u],
                stage_tw_[2][(shift + 16u) >> 3u],
                stage_tw_[2][(shift + 24u) >> 3u],
            };
            const size_t step8 = size_t{4u} * len;
            for (uint32_t r = 0u; r < 4u; ++r) {
                kt_->r2b32->sub_r8_inv_xor_acc(acc + static_cast<size_t>(r) * len,
                                               tmp + static_cast<size_t>(r) * len,
                                               step8, tw7, len);
            }
            return;
        }
        if (block_dim_ == 4u && in_lim > 12u && kt_->r2b32 != nullptr) {
            const uint8_t tw = stage_tw_[3][shift >> 4u];
            const uint8_t tw01 = stage_tw_[2][shift >> 3u];
            const uint8_t tw23 = stage_tw_[2][(shift + 8u) >> 3u];
            const size_t step4 = size_t{4u} * len;
            for (uint32_t r = 0u; r < 4u; ++r) {
                kt_->r2b32->sub_r4_inv_xor_acc(acc + static_cast<size_t>(r) * len,
                                               tmp + static_cast<size_t>(r) * len,
                                               step4, tw, tw01, tw23, len);
            }
            return;
        }
        ifft_above_q2(tmp, block_dim_, shift, len, in_lim);
        for (uint32_t i = 0u; i < T; ++i) {
            kt_->xor_buf(acc + static_cast<size_t>(i) * len,
                         tmp + static_cast<size_t>(i) * len, len);
        }
    }

    template <typename DstFn>
    void fft_block_to_ptrs(uint8_t* src_slab,
                           uint8_t* tmp_slab,
                           bool preserve_src,
                           uint32_t shift,
                           size_t dst_off,
                           size_t len,
                           uint32_t out_lim,
                           DstFn&& get_dst) const noexcept {
        if (out_lim == 0u) return;
        const uint32_t T = block_;
        uint8_t* work = src_slab;
        if (preserve_src) {
            work = tmp_slab;
            if (block_dim_ == 5u && out_lim > 16u && kt_->r2b32 != nullptr) {
                const uint8_t tw7[7] = {
                    stage_tw_[4][shift >> 5u],
                    stage_tw_[3][shift >> 4u],
                    stage_tw_[3][(shift + 16u) >> 4u],
                    stage_tw_[2][shift >> 3u],
                    stage_tw_[2][(shift + 8u) >> 3u],
                    stage_tw_[2][(shift + 16u) >> 3u],
                    stage_tw_[2][(shift + 24u) >> 3u],
                };
                const size_t step8 = size_t{4u} * len;
                for (uint32_t r = 0u; r < 4u; ++r) {
                    kt_->r2b32->sub_r8_fwd_oop(work + static_cast<size_t>(r) * len,
                                               src_slab + static_cast<size_t>(r) * len,
                                               step8, tw7, len);
                }
            } else {
                std::memcpy(work, src_slab, static_cast<size_t>(T) * len);
                fft_above_q2(work, block_dim_, shift, len, out_lim);
            }
        } else {
            fft_above_q2(work, block_dim_, shift, len, out_lim);
        }
        for (uint32_t g = 0u; g < out_lim; g += 4u) {
            uint8_t* d4[4] = {
                (g + 0u < out_lim) ? get_dst(g + 0u) : nullptr,
                (g + 1u < out_lim) ? get_dst(g + 1u) : nullptr,
                (g + 2u < out_lim) ? get_dst(g + 2u) : nullptr,
                (g + 3u < out_lim) ? get_dst(g + 3u) : nullptr,
            };
            if (!d4[0] && !d4[1] && !d4[2] && !d4[3]) continue;
            const uint32_t sh = shift + g;
            kt_->gf8_r4_fwd_to_ptrs(d4, dst_off,
                                    work + static_cast<size_t>(g) * len, len, len,
                                    stage_tw_[1][sh >> 2u],
                                    stage_tw_[0][sh >> 1u],
                                    stage_tw_[0][(sh + 2u) >> 1u]);
        }
    }

    void formal_deriv_sub(uint8_t* slab, uint32_t n,
                          size_t row_stride, size_t len) const noexcept {
        if (n == 0u) return;
        if (n == 1u) {
            std::memset(slab, 0, len);
            return;
        }
        const uint32_t log_n = std::min<uint32_t>(8u, log2_pow2_u32(n));
        for (uint32_t r = 0; r < n; ++r) {
            uint8_t* dst = slab + static_cast<size_t>(r) * row_stride;
            const uint8_t* srcs[8];
            uint8_t coefs[8];
            uint32_t cnt = 0u;
            for (uint32_t j = 0; j < log_n; ++j) {
                const uint32_t bit = uint32_t{1} << j;
                if ((r & bit) == 0u) {
                    srcs[cnt] = slab + static_cast<size_t>(r | bit) * row_stride;
                    coefs[cnt] = deriv_scale_[j];
                    ++cnt;
                }
            }
            if (cnt == 0u) {
                std::memset(dst, 0, len);
            } else if (cnt == 1u) {
                kt_->scale_buf(dst, srcs[0], len, coefs[0]);
            } else {
                uint8_t* dst1[1] = {dst};
                kt_->gf8_matmul_4out(dst1, 1u, srcs, cnt, coefs,
                                     /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                     size_t{0u}, len);
            }
        }
    }

    void fft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t out_lim) const noexcept {
        fft_rec_sub(slab, q, shift, stride, stride, out_lim);
    }
    void ifft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t in_lim) const noexcept {
        ifft_rec_sub(slab, q, shift, stride, stride, in_lim);
    }
    void formal_deriv(uint8_t* slab, uint32_t n, size_t stride) const noexcept {
        formal_deriv_sub(slab, n, stride, stride);
    }

    template <typename TileFn>
    CHEETAH_NOINLINE CodecStatus run_tiles(size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool, TileFn&& fn) const {
        const size_t meta = align64(4096u);
        const size_t rows = slab_rows();
        size_t min_raw = 0u, min_sb = 0u, min_need = 0u;
        if (!checked_mul_sz(rows, size_t{64u}, min_raw) ||
            !checked_align64_sz(min_raw, min_sb) ||
            !checked_add_sz(meta, min_sb, min_need) ||
            ws.capacity_bytes() < min_need) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (!ws.data() || !is_aligned64_ptr(ws.data())) return CodecStatus::UnalignedBuffer;
        uint8_t* slab_base = ws.data() + meta;
        const size_t avail = ws.capacity_bytes() - meta;
        uint32_t nt = (pool && pool->num_threads() > 1u) ? pool->num_threads() : 1u;

        const size_t max_nt_fit = (min_sb > 0u) ? (avail / min_sb) : size_t{1u};
        if (max_nt_fit < static_cast<size_t>(nt)) {
            nt = static_cast<uint32_t>(std::max<size_t>(size_t{1u}, max_nt_fit));
        }
        const size_t max_slab_per_t = avail / static_cast<size_t>(nt);
        const size_t max_tile_budget = (rows > 0u) ? ((max_slab_per_t / rows) & ~size_t{63u}) : size_t{64u};
        size_t tile = std::min<size_t>(shard_bytes, cache_tile_cap(nt));
        if (rows >= 64u) {
            // Keep active 2*T slab (e.g. T=32 -> 64*1024 = 64 KiB) inside L1d and prevent
            // 8-way Radix-8 stride step8 = (T/8)*tile from hitting 16 KiB 4-way L1d set aliasing.
            const size_t l1_tile =
                std::max<size_t>(size_t{512u}, (size_t{64u * 1024u} / rows) & ~size_t{63u});
            tile = std::min<size_t>(tile, l1_tile);
        } else if (rows == 32u) {
            // T=16 (rows=32): 1024 B keeps 32*1024 = 32 KiB <= 48 KiB L1d with exact power-of-2 worker division.
            tile = std::min<size_t>(tile, size_t{1024u});
        } else if (rows == 16u) {
            // T=8 (rows=16, e.g. RS(10+6)): keep 2048 B on <= 128 KiB stripes and allow
            // 4096 B page tiles on >= 256 KiB stripes.
            const size_t r16_cap =
                (shard_bytes <= size_t{131072u}) ? size_t{2048u} : size_t{4096u};
            tile = std::min<size_t>(tile, r16_cap);
        }
        if (nt > 1u && shard_bytes >= 128u) {
            size_t total_work = 0u;
            size_t desired_tiles = static_cast<size_t>(nt);
            if (checked_mul_sz(static_cast<size_t>(N_), shard_bytes, total_work)) {
                constexpr size_t kMinWorkPerThread = 64u * 1024u;
                desired_tiles = std::min<size_t>(
                    static_cast<size_t>(nt),
                    std::max<size_t>(size_t{1u}, total_work / kMinWorkPerThread));
            }
            if (desired_tiles > 1u) {
                const size_t par_tile = std::max<size_t>(
                    size_t{64u}, (shard_bytes / desired_tiles) & ~size_t{63u});
                if (tile > par_tile) tile = par_tile;
            }
        }
        if (tile > max_tile_budget) tile = std::max<size_t>(size_t{64u}, max_tile_budget);
        size_t raw_sb = 0u, sb = 0u;
        if (!checked_mul_sz(rows, tile, raw_sb) || !checked_align64_sz(raw_sb, sb) ||
            sb > max_slab_per_t) {
            tile = size_t{64u};
            sb = min_sb;
        }
        const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
        if (nt <= 1u || num_tiles <= 1u) {
            for (size_t t = 0; t < num_tiles; ++t) {
                const size_t off = t * tile;
                if constexpr (std::is_invocable_v<TileFn&, uint8_t*, size_t, size_t, bool>) {
                    fn(slab_base, off, std::min(tile, shard_bytes - off), false);
                } else {
                    fn(slab_base, off, std::min(tile, shard_bytes - off));
                }
            }
            return CodecStatus::Ok;
        }
        if (!pool->dispatch_subset_chunks(
                num_tiles, nt, [&](uint32_t rank, size_t tb, size_t te) noexcept {
                    if (tb >= te) return;
                    uint8_t* slab = slab_base + static_cast<size_t>(rank) * sb;
                    for (size_t t = tb; t < te; ++t) {
                        const size_t off = t * tile;
                        if constexpr (std::is_invocable_v<TileFn&, uint8_t*, size_t, size_t, bool>) {
                            fn(slab, off, std::min(tile, shard_bytes - off), true);
                        } else {
                            fn(slab, off, std::min(tile, shard_bytes - off));
                        }
                    }
                })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    template <typename PtrSlice>
    CodecStatus encode_internal_t(PtrSlice data_shards,
                                  size_t data_base_off,
                                  uint8_t* const* parity_shards,
                                  const uint8_t* write_mask,
                                  size_t shard_bytes,
                                  CodecWorkspace& ws,
                                  PinnedThreadPool* pool) const {
        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            if (write_mask && write_mask[0] == 0) return CodecStatus::Ok;
            if (!run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                const size_t src_off = data_base_off + off;
                bool first = true;
                for (uint32_t j = 0u; j < K_; ++j) {
                    const uint8_t* src = data_shards[j];
                    if (!src) continue;
                    if (first) {
                        std::memcpy(parity_shards[0] + off, src + src_off, len);
                        first = false;
                    } else {
                        kt_->xor_buf(parity_shards[0] + off, src + src_off, len);
                    }
                }
                if (first) std::memset(parity_shards[0] + off, 0, len);
            })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        if (profile_ == PortableProfile::HighRate) {
            uint32_t max_out = M_;
            if (write_mask) {
                max_out = 0;
                for (uint32_t r = 0; r < M_; ++r) if (write_mask[r]) max_out = r + 1u;
                if (max_out == 0u) return CodecStatus::Ok;
            }
            const bool is_avx2_kt = is_x86_avx2_kt();
            const uint32_t T = block_;
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len, bool is_mt) {
                // On multi-threaded x86 AVX2 stripes >= 256 KiB, 4-stream fused pointer butterfly
                // reads/writes across 8 workers open 32 concurrent DRAM streams and thrash 4-channel
                // DDR5 row buffers; sequential load_slice + L1D butterfly + store_slice avoids bank thrash.
                const bool allow_ptr_fusion =
                    !(is_avx2_kt && is_mt && shard_bytes >= size_t{262144u});
                const size_t src_off = data_base_off + off;
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                bool init = false;
                uint32_t pos = 0, shift = T;
                while (pos < bulk_k_) {
                    const uint32_t take = std::min(T, bulk_k_ - pos);
                    uint32_t in_lim = 0u;
                    for (uint32_t i = 0u; i < take; ++i) {
                        if (data_shards[pos + i] != nullptr) in_lim = i + 1u;
                    }
                    if (in_lim > 0u) {
                        if (allow_ptr_fusion && !has_gl8_ && block_dim_ >= 2u &&
                            kt_->gf8_r4_inv_from_ptrs != nullptr) {
                            ifft_block_from_ptrs_acc(
                                acc, tmp, init, shift, src_off, len, in_lim,
                                [&](uint32_t i) -> const uint8_t* { return data_shards[pos + i]; });
                            init = true;
                        } else {
                            uint8_t* dst = init ? tmp : acc;
                            for (uint32_t i = 0u; i < T; ++i) {
                                const uint8_t* src = (i < in_lim) ? data_shards[pos + i] : nullptr;
                                if (src) load_slice(dst + static_cast<size_t>(i) * len, src, src_off, len);
                                else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                            }
                            ifft_rec(dst, block_dim_, shift, len, in_lim);
                            if (init) {
                                for (uint32_t i = 0u; i < T; ++i) {
                                    kt_->xor_buf(acc + static_cast<size_t>(i) * len,
                                                 tmp + static_cast<size_t>(i) * len, len);
                                }
                            } else {
                                init = true;
                            }
                        }
                    }
                    pos += take;
                    shift += T;
                }
                if (!init) std::memset(acc, 0, static_cast<size_t>(T) * len);
                if (!has_spillover_) {
                    if (allow_ptr_fusion && !has_gl8_ && block_dim_ >= 2u &&
                        kt_->gf8_r4_fwd_to_ptrs != nullptr) {
                        fft_block_to_ptrs(acc, tmp, /*preserve_src=*/false, 0u, off, len, max_out,
                                          [&](uint32_t r) -> uint8_t* {
                                              return (!write_mask || write_mask[r]) ? parity_shards[r] : nullptr;
                                          });
                    } else {
                        fft_rec(acc, block_dim_, 0u, len, max_out);
                        for (uint32_t r = 0; r < max_out; ++r) {
                            if (!write_mask || write_mask[r]) {
                                store_slice(parity_shards[r], acc + static_cast<size_t>(r) * len, off, len);
                            }
                        }
                    }
                } else {
                    fft_rec(acc, block_dim_, 0u, len, T);
                    // Discrepancy delta[j] = h_0[M + j] ^ (data[bulk_k + j] if j < spill else 0) in acc[M + j].
                    for (uint32_t j = 0; j < spill_; ++j) {
                        const uint8_t* sp = data_shards[bulk_k_ + j];
                        if (sp) {
                            if (!has_gl8_) {
                                kt_->xor_buf(acc + static_cast<size_t>(M_ + j) * len, sp + src_off, len);
                            } else {
                                load_slice(tmp, sp, src_off, len);
                                kt_->xor_buf(acc + static_cast<size_t>(M_ + j) * len, tmp, len);
                            }
                        }
                    }
                    if (spill_use_cauchy_) {
                        if (!has_gl8_ && spill_d_ > 0u && spill_d_ <= 32u) {
                            const uint8_t* delta_srcs[32];
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                delta_srcs[j] = acc + static_cast<size_t>(M_ + j) * len;
                            }
                            uint32_t i = 0u;
                            while (i < max_out) {
                                uint8_t* out4[4];
                                uint32_t idx4[4];
                                uint8_t crow4[4u * 32u];
                                uint32_t rcnt = 0u;
                                for (; i < max_out && rcnt < 4u; ++i) {
                                    if (write_mask && !write_mask[i]) continue;
                                    out4[rcnt] = parity_shards[i] + off;
                                    idx4[rcnt] = i;
                                    std::memcpy(crow4 + static_cast<size_t>(rcnt) * spill_d_,
                                                spill_cauchy_.data() + static_cast<size_t>(i) * spill_d_,
                                                spill_d_);
                                    ++rcnt;
                                }
                                if (rcnt == 0u) break;
                                kt_->gf8_matmul_4out(out4, rcnt, delta_srcs, spill_d_, crow4,
                                                     /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                                     size_t{0u}, len);
                                for (uint32_t r = 0u; r < rcnt; ++r) {
                                    kt_->xor_buf(out4[r], acc + static_cast<size_t>(idx4[r]) * len, len);
                                }
                            }
                        } else {
                            for (uint32_t i = 0; i < max_out; ++i) {
                                if (write_mask && !write_mask[i]) continue;
                                uint8_t* dst = acc + static_cast<size_t>(i) * len;
                                const uint8_t* crow = spill_cauchy_.data() + static_cast<size_t>(i) * spill_d_;
                                for (uint32_t j = 0; j < spill_d_; ++j) {
                                    kt_->scale_xor_buf(dst, acc + static_cast<size_t>(M_ + j) * len, len, crow[j]);
                                }
                                store_slice(parity_shards[i], dst, off, len);
                            }
                        }
                    } else {
                        std::memset(tmp, 0, static_cast<size_t>(M_) * len);
                        for (uint32_t j = 0; j < spill_d_; ++j) {
                            kt_->scale_buf(tmp + static_cast<size_t>(M_ + j) * len,
                                           acc + static_cast<size_t>(M_ + j) * len, len, mini_lam_surv_[j]);
                        }
                        ifft_rec(tmp, block_dim_, 0u, len, T);
                        formal_deriv(tmp, T, len);
                        fft_rec(tmp, block_dim_, 0u, len, max_out);
                        for (uint32_t i = 0; i < max_out; ++i) {
                            if (write_mask && !write_mask[i]) continue;
                            uint8_t* dst = acc + static_cast<size_t>(i) * len;
                            kt_->scale_xor_buf(dst, tmp + static_cast<size_t>(i) * len, len, mini_inv_lam_d_[i]);
                            store_slice(parity_shards[i], dst, off, len);
                        }
                    }
                }
            });
        }
        // LowRate (Zero-Spillover & Spillover)
        const uint32_t P = block_;
        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            const size_t src_off = data_base_off + off;
            uint8_t* coeffs = slab;
            uint8_t* ev = slab + static_cast<size_t>(P) * len;
            uint32_t in_lim = 0u;
            if (!has_spillover_ && !has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_inv_from_ptrs != nullptr) {
                for (uint32_t i = 0u; i < K_; ++i) {
                    if (data_shards[i] != nullptr) in_lim = i + 1u;
                }
                if (in_lim > 0u) {
                    ifft_block_from_ptrs_acc(
                        coeffs, ev, /*acc_initialized=*/false, 0u, src_off, len, in_lim,
                        [&](uint32_t i) -> const uint8_t* {
                            return (i < K_) ? data_shards[i] : nullptr;
                        });
                }
            } else {
                for (uint32_t i = 0u; i < K_; ++i) {
                    const uint8_t* src = data_shards[i];
                    if (src) {
                        load_slice(coeffs + static_cast<size_t>(i) * len, src, src_off, len);
                        in_lim = i + 1u;
                    } else {
                        std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                    }
                }
                if (!has_spillover_) {
                    for (uint32_t i = K_; i < P; ++i) {
                        std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                    }
                    ifft_rec(coeffs, block_dim_, 0u, len, in_lim);
                }
            }
            if (has_spillover_) {
                if (in_lim == 0u) {
                    std::memset(coeffs + static_cast<size_t>(K_) * len, 0,
                                static_cast<size_t>(spill_d_) * len);
                } else if (spill_use_cauchy_) {
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        uint8_t* dst = coeffs + static_cast<size_t>(K_ + j) * len;
                        const uint8_t* crow = spill_cauchy_.data() + static_cast<size_t>(j) * K_;
                        kt_->scale_buf(dst, coeffs, len, crow[0]);
                        for (uint32_t i = 1u; i < in_lim; ++i) {
                            if (data_shards[i] != nullptr) {
                                kt_->scale_xor_buf(dst, coeffs + static_cast<size_t>(i) * len, len, crow[i]);
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < in_lim; ++i) {
                        if (data_shards[i] != nullptr) {
                            kt_->scale_buf(ev + static_cast<size_t>(i) * len,
                                           coeffs + static_cast<size_t>(i) * len, len, mini_lam_surv_[i]);
                        } else {
                            std::memset(ev + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (in_lim < P) {
                        std::memset(ev + static_cast<size_t>(in_lim) * len, 0,
                                    static_cast<size_t>(P - in_lim) * len);
                    }
                    ifft_rec(ev, block_dim_, 0u, len, in_lim);
                    formal_deriv(ev, P, len);
                    fft_rec(ev, block_dim_, 0u, len, P);
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        kt_->scale_buf(coeffs + static_cast<size_t>(K_ + j) * len,
                                       ev + static_cast<size_t>(K_ + j) * len, len, mini_inv_lam_d_[j]);
                    }
                }
                for (uint32_t s = 0; s < spill_; ++s) {
                    const uint32_t pidx = bulk_r_ + s;
                    if (!write_mask || write_mask[pidx]) {
                        uint8_t* src_row = coeffs + static_cast<size_t>(K_ + s) * len;
                        if (has_gl8_) {
                            std::memcpy(ev, src_row, len);
                            store_slice(parity_shards[pidx], ev, off, len);
                        } else {
                            store_slice(parity_shards[pidx], src_row, off, len);
                        }
                    }
                }
                ifft_rec(coeffs, block_dim_, 0u, len, (in_lim == 0u) ? 0u : P);
            }
            uint32_t p_done = 0, shift = P;
            while (p_done < bulk_r_) {
                const uint32_t take = std::min(P, bulk_r_ - p_done);
                uint32_t blk_out = take;
                if (write_mask) {
                    blk_out = 0;
                    for (uint32_t i = 0; i < take; ++i) if (write_mask[p_done + i]) blk_out = i + 1u;
                }
                if (blk_out > 0u) {
                    if (in_lim == 0u) {
                        for (uint32_t i = 0; i < blk_out; ++i) {
                            if (!write_mask || write_mask[p_done + i]) {
                                std::memset(parity_shards[p_done + i] + off, 0, len);
                            }
                        }
                    } else {
                        // Check if any later parity block also has unmasked outputs before copying coeffs!
                        bool need_preserve = false;
                        if (p_done + take < bulk_r_) {
                            if (!write_mask) {
                                need_preserve = true;
                            } else {
                                for (uint32_t r = p_done + take; r < bulk_r_; ++r) {
                                    if (write_mask[r]) { need_preserve = true; break; }
                                }
                            }
                        }
                        if (!has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_fwd_to_ptrs != nullptr) {
                            fft_block_to_ptrs(
                                coeffs, ev, need_preserve, shift, off, len, blk_out,
                                [&](uint32_t i) -> uint8_t* {
                                    return (!write_mask || write_mask[p_done + i])
                                        ? parity_shards[p_done + i]
                                        : nullptr;
                                });
                        } else {
                            uint8_t* work = coeffs;
                            if (need_preserve) {
                                std::memcpy(ev, coeffs, static_cast<size_t>(P) * len);
                                work = ev;
                            }
                            fft_rec(work, block_dim_, shift, len, blk_out);
                            for (uint32_t i = 0; i < blk_out; ++i) {
                                if (!write_mask || write_mask[p_done + i]) {
                                    store_slice(parity_shards[p_done + i],
                                                work + static_cast<size_t>(i) * len, off, len);
                                }
                            }
                        }
                    }
                }
                p_done += take;
                shift += P;
            }
        });
    }

    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& ws,
                                PinnedThreadPool* pool) const {
        return encode_internal_t(data_shards, size_t{0u}, parity_shards, write_mask,
                                 shard_bytes, ws, pool);
    }

    inline uint32_t coord_of_shard_lch(uint32_t s) const noexcept {
        if (M_ == 0u) return s;
        if (profile_ == PortableProfile::HighRate) {
            if (s < K_) {
                if (has_spillover_ && s >= bulk_k_) return M_ + (s - bulk_k_);
                return block_ + s;
            }
            return s - K_;
        }
        if (s < K_) return s;
        const uint32_t r = s - K_;
        if (has_spillover_ && r >= bulk_r_) return K_ + (r - bulk_r_);
        return block_ + r;
    }

    CHEETAH_NOINLINE CodecStatus decode_direct_bary_small(uint8_t* const* shards,
                                                          const uint8_t* erased_mask,
                                                          uint32_t ed_cnt,
                                                          size_t shard_bytes,
                                                          CodecWorkspace& ws,
                                                          PinnedThreadPool* pool) const {
        const size_t min_ws = workspace_bytes(size_t{64u});
        if (ws.capacity_bytes() < min_ws) return CodecStatus::WorkspaceTooSmall;
        if (!ws.data() || !is_aligned64_ptr(ws.data())) return CodecStatus::UnalignedBuffer;

        uint32_t c_erased[8];
        uint8_t* dst_ptrs[8];
        uint32_t di = 0u;
        for (uint32_t j = 0u; j < K_ && di < ed_cnt; ++j) {
            if (erased_mask[j] != 0u) {
                dst_ptrs[di] = shards[j];
                c_erased[di] = coord_of_shard_lch(j);
                ++di;
            }
        }
        uint32_t c_psurv[8];
        uint32_t pi = 0u;
        for (uint32_t r = 0u; r < M_ && pi < ed_cnt; ++r) {
            if (erased_mask[K_ + r] == 0u) {
                c_psurv[pi] = coord_of_shard_lch(K_ + r);
                ++pi;
            }
        }
        auto sub_log = [&](uint32_t cdiff) noexcept -> uint32_t {
            return static_cast<uint32_t>(kGF256Tables.log_table[subspace_pt_[cdiff]]);
        };
        uint32_t log_N[8];
        for (uint32_t m = 0u; m < ed_cnt; ++m) {
            const uint32_t ce = c_erased[m];
            uint32_t sum = bary_w_logs_[ce];
            for (uint32_t u = 0u; u < ed_cnt; ++u) sum += sub_log(ce ^ c_psurv[u]);
            for (uint32_t t = 0u; t < ed_cnt; ++t) {
                if (t != m) sum += (kModulus8 - sub_log(ce ^ c_erased[t]));
            }
            log_N[m] = sum % kModulus8;
        }
        auto compute_log_D = [&](uint32_t cs, bool is_parity) noexcept -> uint32_t {
            uint32_t sum = bary_w_logs_[cs];
            for (uint32_t u = 0u; u < ed_cnt; ++u) {
                if (!is_parity || c_psurv[u] != cs) sum += sub_log(cs ^ c_psurv[u]);
            }
            for (uint32_t m = 0u; m < ed_cnt; ++m) {
                sum += (kModulus8 - sub_log(cs ^ c_erased[m]));
            }
            return sum % kModulus8;
        };
        const uint8_t* surv_ptrs[32];
        uint32_t surv_coords[32];
        uint32_t inv_log_D[32];
        uint32_t s_pos = 0u;
        for (uint32_t j = 0u; j < K_; ++j) {
            if (erased_mask[j] != 0u) continue;
            const uint32_t cs = coord_of_shard_lch(j);
            surv_ptrs[s_pos] = shards[j];
            surv_coords[s_pos] = cs;
            inv_log_D[s_pos] = (kModulus8 - compute_log_D(cs, false)) % kModulus8;
            ++s_pos;
        }
        uint32_t p_added = 0u;
        for (uint32_t r = 0u; r < M_ && p_added < ed_cnt; ++r) {
            if (erased_mask[K_ + r] != 0u) continue;
            const uint32_t cs = c_psurv[p_added];
            surv_ptrs[s_pos] = shards[K_ + r];
            surv_coords[s_pos] = cs;
            inv_log_D[s_pos] = (kModulus8 - compute_log_D(cs, true)) % kModulus8;
            ++s_pos;
            ++p_added;
        }
        alignas(64) uint8_t bary_mat[8u * 32u];
        for (uint32_t m = 0u; m < ed_cnt; ++m) {
            const uint32_t ce = c_erased[m];
            const uint32_t lnm = log_N[m];
            uint8_t* mrow = bary_mat + static_cast<size_t>(m) * s_pos;
            for (uint32_t s = 0u; s < s_pos; ++s) {
                const uint32_t lg =
                    (lnm + inv_log_D[s] + (kModulus8 - sub_log(ce ^ surv_coords[s]))) % kModulus8;
                mrow[s] = kGF256Tables.exp_table[lg];
            }
        }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool is_avx2_kt = (kt_ == &get_portable_kernels_avx2());
#else
        constexpr bool is_avx2_kt = false;
#endif
        const bool stripe_gt_1536k =
            (N_ > 0u) && (static_cast<uint64_t>(shard_bytes) >
                          (uint64_t{1572864u} / static_cast<uint64_t>(N_)));
        const size_t cb =
            (is_avx2_kt && shard_bytes > size_t{4096u} && stripe_gt_1536k)
                ? size_t{4608u}
                : size_t{4096u};
        PinnedThreadPool* eff_pool =
            (cfg_.parallel_strategy == ParallelStrategy::SingleThread) ? nullptr : pool;
        if (!run_stripe_parallel(shard_bytes, eff_pool, [&](size_t off, size_t len) {
            for (size_t sub = 0u; sub < len; sub += cb) {
                const size_t slen = std::min<size_t>(cb, len - sub);
                const size_t pos = off + sub;
                for (uint32_t r0 = 0u; r0 < ed_cnt; r0 += 4u) {
                    const uint32_t rcnt = std::min<uint32_t>(4u, ed_cnt - r0);
                    kt_->gf8_matmul_4out(dst_ptrs + r0, rcnt, surv_ptrs, s_pos,
                                         bary_mat + static_cast<size_t>(r0) * s_pos,
                                         /*row0_is_ones=*/false, /*col0_is_ones=*/false,
                                         pos, slen);
                }
            }
        })) {
            return CodecStatus::InternalError;
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode_high_alg5(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t ep_cnt,
                                 size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                 DecodeMode mode) const {
        const size_t min_ws = workspace_bytes(size_t{64u});
        if (ws.capacity_bytes() < min_ws) return CodecStatus::WorkspaceTooSmall;
        if (!ws.data() || !is_aligned64_ptr(ws.data())) return CodecStatus::UnalignedBuffer;

        if (!has_spillover_ && !has_gl8_ && M_ >= 32u && K_ >= 96u && block_ >= 32u &&
            kt_ && kt_->quotient_strip_gf8 != nullptr) {
            uint32_t ed_cnt = 0u;
            for (uint32_t j = 0u; j < K_ && ed_cnt <= 5u; ++j) {
                if (erased_mask[j] != 0u) ++ed_cnt;
            }
            if (ed_cnt >= 1u && ed_cnt <= quotient_repair::kMaxQuotientTargets) {
                quotient_repair::QuotientScratchBuffers qbuf{};
                quotient_repair::QuotientScheduleView qv{};
                if (quotient_repair::carve_quotient_workspace(
                        ws.data(), ws.capacity_bytes(), K_, 8u, /*need_tw16=*/false, qbuf) &&
                    quotient_repair::build_quotient_schedule_gf8(
                        K_, M_, block_, n_par_, n_dim_, block_dim_, erased_mask, ed_cnt, ep_cnt,
                        mode == DecodeMode::RecoverAllErased, subspace_pt_.data(), qbuf, qv)) {
                    PinnedThreadPool* eff_pool =
                        (cfg_.parallel_strategy == ParallelStrategy::SingleThread) ? nullptr : pool;
                    if (!run_stripe_parallel(shard_bytes, eff_pool, [&](size_t roff, size_t rlen) {
                            uint8_t* dsts[4] = {
                                shards[qv.target_slots[0]],
                                (qv.e_target > 1u) ? shards[qv.target_slots[1]] : nullptr,
                                (qv.e_target > 2u) ? shards[qv.target_slots[2]] : nullptr,
                                (qv.e_target > 3u) ? shards[qv.target_slots[3]] : nullptr,
                            };
                            const uint8_t* const* s_ro = shards;
                            constexpr size_t kQStrip = 4096u;
                            for (size_t sub = 0u; sub < rlen; sub += kQStrip) {
                                const size_t slen = std::min<size_t>(kQStrip, rlen - sub);
                                kt_->quotient_strip_gf8(
                                    dsts, qv.e_target, s_ro, qv.dirty_slots, qv.dirty_off,
                                    qv.dirty_cnt, qv.clean_slots, qv.batch_off, qv.batch_cnt,
                                    qv.q_byte_col4, qv.num_batches, roff + sub, slen);
                            }
                        })) {
                        return CodecStatus::InternalError;
                    }
                    if (mode == DecodeMode::RecoverAllErased && ep_cnt > 0u &&
                        qv.needs_parity_reencode) {
                        return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes,
                                               ws, pool);
                    }
                    return CodecStatus::Ok;
                }
            }
        }
        const uint32_t T = block_;
        const uint32_t num_blocks = n_par_ / T;
        uint8_t* erased_parent = ws.data();
        uint8_t* loc_logs = ws.data() + 256u;
        uint8_t* blk0_lam = ws.data() + 512u;
        std::memset(erased_parent, 0, 768u);
        for (uint32_t r = 0; r < M_; ++r) {
            if (erased_mask[K_ + r]) erased_parent[r] = 1u;
        }
        if (!has_spillover_) {
            for (uint32_t i = M_; i < T; ++i) erased_parent[i] = 1u;
        } else {
            for (uint32_t s = 0; s < spill_; ++s) {
                if (erased_mask[bulk_k_ + s]) erased_parent[M_ + s] = 1u;
            }
        }
        for (uint32_t j = 0; j < bulk_k_; ++j) {
            if (erased_mask[j]) erased_parent[T + j] = 1u;
        }
        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in_full = 0u;
        uint32_t blk0_in_no_h = 0u;
        uint32_t blk0_rec_lim = 0u;
        for (uint32_t i = 0; i < T; ++i) {
            if (!erased_parent[i]) {
                blk0_lam[i] = kGF256Tables.exp_table[loc_logs[i]];
                blk0_in_full = i + 1u;
                if (i < M_ || (has_spillover_ && i < M_ + spill_)) blk0_in_no_h = i + 1u;
            } else {
                const bool is_rec_par = (mode == DecodeMode::RecoverAllErased && i < M_);
                const bool is_rec_spill = (has_spillover_ && i >= M_ && i < M_ + spill_);
                if (is_rec_par || is_rec_spill) blk0_rec_lim = i + 1u;
            }
        }
        const bool need_blk0_rec = (blk0_rec_lim > 0u);
        uint32_t last_bulk_rec_blk = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t boff = blk * T;
            if (boff >= T + bulk_k_) break;
            const uint32_t take = std::min(T, (T + bulk_k_) - boff);
            for (uint32_t i = 0u; i < take; ++i) {
                if (erased_mask[boff + i - T]) { last_bulk_rec_blk = blk; break; }
            }
        }

        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            uint8_t* h_later = slab;
            uint8_t* tmp = slab + static_cast<size_t>(T) * len;
            bool acc_init = false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * T;
                if (boff >= T + bulk_k_) break;
                const uint32_t take = std::min(T, (T + bulk_k_) - boff);
                uint32_t in_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (!erased_parent[boff + i]) in_lim = i + 1u;
                if (in_lim == 0u) continue;
                if (!has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_inv_from_ptrs != nullptr) {
                    ifft_block_from_ptrs_acc(
                        h_later, tmp, acc_init, boff, off, len, in_lim,
                        [&](uint32_t i) -> const uint8_t* {
                            return !erased_parent[boff + i] ? shards[boff + i - T] : nullptr;
                        });
                    acc_init = true;
                } else {
                    uint8_t* dst = acc_init ? tmp : h_later;
                    for (uint32_t i = 0; i < T; ++i) {
                        if (i < in_lim && !erased_parent[boff + i]) {
                            load_slice(dst + static_cast<size_t>(i) * len, shards[boff + i - T], off, len);
                        } else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                    }
                    ifft_rec(dst, block_dim_, boff, len, in_lim);
                    if (acc_init) {
                        for (uint32_t i = 0; i < T; ++i) {
                            kt_->xor_buf(h_later + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len);
                        }
                    } else acc_init = true;
                }
            }

            const uint32_t blk0_eval_lim = std::max(blk0_in_full, blk0_rec_lim);
            if (acc_init) {
                fft_rec(h_later, block_dim_, 0u, len, blk0_eval_lim);
                // Preserve h_on_vt[coord] into each Block-0 target's writable output buffer before Step 3!
                if (need_blk0_rec) {
                    for (uint32_t i = 0; i < blk0_rec_lim; ++i) {
                        if (!erased_parent[i]) continue;
                        if (mode == DecodeMode::RecoverAllErased && i < M_) {
                            std::memcpy(shards[K_ + i] + off, h_later + static_cast<size_t>(i) * len, len);
                        } else if (has_spillover_ && i >= M_ && i < M_ + spill_) {
                            std::memcpy(shards[bulk_k_ + (i - M_)] + off,
                                        h_later + static_cast<size_t>(i) * len, len);
                        }
                    }
                }
            }

            const uint32_t z_in_lim = acc_init ? blk0_in_full : blk0_in_no_h;
            for (uint32_t i = 0; i < T; ++i) {
                uint8_t* row = h_later + static_cast<size_t>(i) * len;
                if (i < z_in_lim && !erased_parent[i]) {
                    if (i < M_) {
                        if (acc_init) {
                            if (!has_gl8_) {
                                kt_->xor_buf(row, shards[K_ + i] + off, len);
                            } else {
                                load_slice(tmp, shards[K_ + i], off, len);
                                kt_->xor_buf(row, tmp, len);
                            }
                            kt_->scale_buf(row, row, len, blk0_lam[i]);
                        } else {
                            load_scale_slice(row, shards[K_ + i], off, len, blk0_lam[i]);
                        }
                    } else if (has_spillover_ && i < M_ + spill_) {
                        const uint32_t d_idx = bulk_k_ + (i - M_);
                        if (acc_init) {
                            if (!has_gl8_) {
                                kt_->xor_buf(row, shards[d_idx] + off, len);
                            } else {
                                load_slice(tmp, shards[d_idx], off, len);
                                kt_->xor_buf(row, tmp, len);
                            }
                            kt_->scale_buf(row, row, len, blk0_lam[i]);
                        } else {
                            load_scale_slice(row, shards[d_idx], off, len, blk0_lam[i]);
                        }
                    } else {
                        // Shortened zero [M + spill .. T - 1]: f_0 = 0 -> z_eval0 = h_on_vt * lam.
                        if (acc_init) kt_->scale_buf(row, row, len, blk0_lam[i]);
                        else std::memset(row, 0, len);
                    }
                } else {
                    std::memset(row, 0, len);
                }
            }
            ifft_rec(h_later, block_dim_, 0u, len, z_in_lim);

            // Step 4a: Bulk blocks (preserve z_coeffs in h_later only when needed by later blk or 4b!).
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * T;
                if (boff >= T + bulk_k_) break;
                const uint32_t take = std::min(T, (T + bulk_k_) - boff);
                uint32_t out_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (erased_mask[boff + i - T]) out_lim = i + 1u;
                if (out_lim == 0u) continue;
                const bool preserve_h = need_blk0_rec || (blk < last_bulk_rec_blk);
                uint8_t* work = h_later;
                if (preserve_h) {
                    work = tmp;
                    if (block_dim_ == 5u && out_lim > 16u && kt_->r2b32 != nullptr) {
                        const uint8_t tw7[7] = {
                            stage_tw_[4][boff >> 5u],
                            stage_tw_[3][boff >> 4u],
                            stage_tw_[3][(boff + 16u) >> 4u],
                            stage_tw_[2][boff >> 3u],
                            stage_tw_[2][(boff + 8u) >> 3u],
                            stage_tw_[2][(boff + 16u) >> 3u],
                            stage_tw_[2][(boff + 24u) >> 3u],
                        };
                        const size_t step8 = size_t{4u} * len;
                        for (uint32_t r = 0u; r < 4u; ++r) {
                            kt_->r2b32->sub_r8_fwd_oop(work + static_cast<size_t>(r) * len,
                                                       h_later + static_cast<size_t>(r) * len,
                                                       step8, tw7, len);
                        }
                        for (uint32_t o = 0u; o < 8u; ++o) {
                            const uint32_t base_row = o * 4u;
                            if (base_row >= out_lim) break;
                            fft_rec_sub(work + static_cast<size_t>(base_row) * len,
                                        2u, boff + base_row, len, len,
                                        std::min<uint32_t>(4u, out_lim - base_row));
                        }
                    } else {
                        std::memcpy(work, h_later, static_cast<size_t>(T) * len);
                        fft_rec(work, block_dim_, boff, len, out_lim);
                    }
                } else {
                    fft_rec(work, block_dim_, boff, len, out_lim);
                }
                const uint8_t bf = block_factor_[blk];
                for (uint32_t i = 0; i < out_lim; ++i) {
                    const uint32_t coord = boff + i;
                    if (erased_mask[coord - T]) {
                        const uint8_t rev = gf256_mul(bf, kGF256Tables.exp_table[kModulus8 - loc_logs[coord]]);
                        scale_store_slice(shards[coord - T], work + static_cast<size_t>(i) * len, off, len, rev);
                    }
                }
            }

            // Step 4b: Block-0 recovery (erased spillover data + erased parities under RecoverAllErased).
            if (need_blk0_rec) {
                formal_deriv(h_later, T, len);
                fft_rec(h_later, block_dim_, 0u, len, blk0_rec_lim);
                for (uint32_t i = 0; i < blk0_rec_lim; ++i) {
                    if (!erased_parent[i]) continue;
                    uint8_t* dst_shard = nullptr;
                    if (mode == DecodeMode::RecoverAllErased && i < M_) {
                        dst_shard = shards[K_ + i];
                    } else if (has_spillover_ && i >= M_ && i < M_ + spill_) {
                        dst_shard = shards[bulk_k_ + (i - M_)];
                    }
                    if (!dst_shard) continue;
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                    kt_->scale_buf(tmp, h_later + static_cast<size_t>(i) * len, len, inv_ld);
                    if (acc_init) kt_->xor_buf(tmp, dst_shard + off, len);
                    store_slice(dst_shard, tmp, off, len);
                }
            }
        });
    }

    CodecStatus decode_low_alg4(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t /*ep_cnt*/,
                                size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                DecodeMode mode) const {
        const uint32_t P = block_;
        const uint32_t num_blocks = n_par_ / P;

        // Clean full bulk parity block fastpath: 0 FWHT, 0 scaling!
        uint32_t clean_blk = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t p_start = (blk - 1u) * P;
            if (p_start + P > bulk_r_) break;
            bool all_clean = true;
            for (uint32_t i = 0; i < P; ++i) {
                if (erased_mask[K_ + p_start + i] != 0) { all_clean = false; break; }
            }
            if (all_clean) { clean_blk = blk; break; }
        }
        if (clean_blk > 0u) {
            uint32_t blk0_out = 0u;
            for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) blk0_out = j + 1u;
            if (mode == DecodeMode::RecoverAllErased && has_spillover_) {
                for (uint32_t s = 0; s < spill_; ++s) {
                    if (erased_mask[K_ + bulk_r_ + s]) blk0_out = K_ + s + 1u;
                }
            }
            uint32_t last_rec_blk = 0u;
            if (mode == DecodeMode::RecoverAllErased) {
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    if (blk == clean_blk) continue;
                    const uint32_t p_start = (blk - 1u) * P;
                    if (p_start >= bulk_r_) break;
                    const uint32_t take = std::min(P, bulk_r_ - p_start);
                    for (uint32_t i = 0; i < take; ++i) {
                        if (erased_mask[K_ + p_start + i]) { last_rec_blk = blk; break; }
                    }
                }
            }
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
                uint8_t* coeffs = slab;
                uint8_t* tmp = slab + static_cast<size_t>(P) * len;
                const uint32_t p_clean = (clean_blk - 1u) * P;
                if (!has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_inv_from_ptrs != nullptr) {
                    ifft_block_from_ptrs_acc(
                        coeffs, tmp, /*acc_initialized=*/false, clean_blk * P, off, len, P,
                        [&](uint32_t i) -> const uint8_t* { return shards[K_ + p_clean + i]; });
                } else {
                    for (uint32_t i = 0; i < P; ++i) {
                        load_slice(coeffs + static_cast<size_t>(i) * len, shards[K_ + p_clean + i], off, len);
                    }
                    ifft_rec(coeffs, block_dim_, clean_blk * P, len, P);
                }
                if (blk0_out > 0u) {
                    const bool preserve_blk0 = (last_rec_blk != 0u);
                    if (!has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_fwd_to_ptrs != nullptr) {
                        fft_block_to_ptrs(
                            coeffs, tmp, preserve_blk0, 0u, off, len, blk0_out,
                            [&](uint32_t idx) -> uint8_t* {
                                if (idx < K_) return erased_mask[idx] ? shards[idx] : nullptr;
                                if (mode == DecodeMode::RecoverAllErased && has_spillover_ &&
                                    (idx - K_) < spill_) {
                                    const uint32_t pidx = K_ + bulk_r_ + (idx - K_);
                                    return erased_mask[pidx] ? shards[pidx] : nullptr;
                                }
                                return nullptr;
                            });
                    } else {
                        uint8_t* work = coeffs;
                        if (preserve_blk0) {
                            std::memcpy(tmp, coeffs, static_cast<size_t>(P) * len);
                            work = tmp;
                        }
                        fft_rec(work, block_dim_, 0u, len, blk0_out);
                        for (uint32_t j = 0; j < K_ && j < blk0_out; ++j) {
                            if (erased_mask[j]) store_slice(shards[j], work + static_cast<size_t>(j) * len, off, len);
                        }
                        if (mode == DecodeMode::RecoverAllErased && has_spillover_) {
                            for (uint32_t s = 0; s < spill_ && (K_ + s) < blk0_out; ++s) {
                                if (erased_mask[K_ + bulk_r_ + s]) {
                                    store_slice(shards[K_ + bulk_r_ + s],
                                                work + static_cast<size_t>(K_ + s) * len, off, len);
                                }
                            }
                        }
                    }
                }
                if (last_rec_blk != 0u) {
                    for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                        if (blk == clean_blk) continue;
                        const uint32_t p_start = (blk - 1u) * P;
                        if (p_start >= bulk_r_) break;
                        const uint32_t take = std::min(P, bulk_r_ - p_start);
                        uint32_t out_lim = 0u;
                        for (uint32_t i = 0; i < take; ++i) {
                            if (erased_mask[K_ + p_start + i]) out_lim = i + 1u;
                        }
                        if (out_lim == 0u) continue;
                        const bool preserve_blk = (blk < last_rec_blk);
                        if (!has_gl8_ && block_dim_ >= 2u && kt_->gf8_r4_fwd_to_ptrs != nullptr) {
                            fft_block_to_ptrs(
                                coeffs, tmp, preserve_blk, blk * P, off, len, out_lim,
                                [&](uint32_t i) -> uint8_t* {
                                    return erased_mask[K_ + p_start + i]
                                        ? shards[K_ + p_start + i]
                                        : nullptr;
                                });
                        } else {
                            uint8_t* work = coeffs;
                            if (preserve_blk) {
                                std::memcpy(tmp, coeffs, static_cast<size_t>(P) * len);
                                work = tmp;
                            }
                            fft_rec(work, block_dim_, blk * P, len, out_lim);
                            for (uint32_t i = 0; i < out_lim; ++i) {
                                if (erased_mask[K_ + p_start + i]) {
                                    store_slice(shards[K_ + p_start + i],
                                                work + static_cast<size_t>(i) * len, off, len);
                                }
                            }
                        }
                    }
                }
            });
        }

        const size_t min_ws = workspace_bytes(size_t{64u});
        if (ws.capacity_bytes() < min_ws) return CodecStatus::WorkspaceTooSmall;
        if (!ws.data() || !is_aligned64_ptr(ws.data())) return CodecStatus::UnalignedBuffer;
        uint8_t* erased_parent = ws.data();
        uint8_t* loc_logs = ws.data() + 256u;
        uint8_t* surv_lam = ws.data() + 512u;
        std::memset(erased_parent, 0, 768u);
        for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) erased_parent[j] = 1u;
        if (has_spillover_) {
            for (uint32_t s = 0; s < spill_; ++s) {
                if (erased_mask[K_ + bulk_r_ + s]) erased_parent[K_ + s] = 1u;
            }
            for (uint32_t i = K_ + spill_; i < P; ++i) erased_parent[i] = 1u;
        } else {
            for (uint32_t i = P + bulk_r_; i < n_par_; ++i) erased_parent[i] = 1u;
        }
        bool has_erased_bulk_par = false;
        for (uint32_t r = 0; r < bulk_r_; ++r) {
            if (erased_mask[K_ + r]) {
                erased_parent[P + r] = 1u;
                has_erased_bulk_par = true;
            }
        }
        eval_locator_logs(erased_parent, loc_logs);

        const bool need_bulk_par_rec = (mode == DecodeMode::RecoverAllErased && has_erased_bulk_par);
        const uint32_t blk0_shard_lim = has_spillover_ ? (K_ + spill_) : K_;
        uint32_t blk0_in = 0u, blk0_out = 0u;
        for (uint32_t i = 0; i < blk0_shard_lim; ++i) {
            if (!erased_parent[i]) {
                surv_lam[i] = kGF256Tables.exp_table[loc_logs[i]];
                blk0_in = i + 1u;
            } else if (i < K_ || mode == DecodeMode::RecoverAllErased) {
                blk0_out = i + 1u;
            }
        }
        if (need_bulk_par_rec && has_spillover_) {
            blk0_out = P;  // Recover punctured Block-0 suffix too for zero-re-encode IFFT_0!
        }
        for (uint32_t r = 0; r < bulk_r_; ++r) {
            if (!erased_parent[P + r]) surv_lam[P + r] = kGF256Tables.exp_table[loc_logs[P + r]];
        }

        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            uint8_t* g = slab;
            uint8_t* tmp = slab + static_cast<size_t>(P) * len;
            if (blk0_in > 0u) {
                for (uint32_t i = 0; i < P; ++i) {
                    if (i < blk0_in && !erased_parent[i]) {
                        const uint8_t* src_sh = (i < K_) ? shards[i] : shards[K_ + bulk_r_ + (i - K_)];
                        load_scale_slice(g + static_cast<size_t>(i) * len, src_sh, off, len, surv_lam[i]);
                    } else std::memset(g + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(g, block_dim_, 0u, len, blk0_in);
                formal_deriv(g, P, len);
            } else {
                std::memset(g, 0, static_cast<size_t>(P) * len);
            }
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * P;
                if (boff >= P + bulk_r_) break;
                const uint32_t take = std::min(P, (P + bulk_r_) - boff);
                uint32_t in_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (!erased_parent[boff + i]) in_lim = i + 1u;
                if (in_lim == 0u) continue;
                for (uint32_t i = 0; i < P; ++i) {
                    const uint32_t coord = boff + i;
                    if (i < in_lim && !erased_parent[coord]) {
                        load_scale_slice(tmp + static_cast<size_t>(i) * len, shards[K_ + (coord - P)],
                                         off, len, surv_lam[coord]);
                    } else std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(tmp, block_dim_, boff, len, in_lim);
                const uint8_t factor = block_factor_[blk];
                for (uint32_t i = 0; i < P; ++i) {
                    kt_->scale_xor_buf(g + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len, factor);
                }
            }
            fft_rec(g, block_dim_, 0u, len, blk0_out);
            for (uint32_t j = 0; j < K_; ++j) {
                if (j < blk0_out && erased_mask[j]) {
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[j]];
                    if (need_bulk_par_rec) {
                        kt_->scale_buf(tmp + static_cast<size_t>(j) * len,
                                       g + static_cast<size_t>(j) * len, len, inv_ld);
                        if (has_gl8_) {
                            std::memcpy(g + static_cast<size_t>(j) * len,
                                        tmp + static_cast<size_t>(j) * len, len);
                            store_slice(shards[j], g + static_cast<size_t>(j) * len, off, len);
                        } else {
                            store_slice(shards[j], tmp + static_cast<size_t>(j) * len, off, len);
                        }
                    } else {
                        scale_store_slice(shards[j], g + static_cast<size_t>(j) * len, off, len, inv_ld);
                    }
                } else if (need_bulk_par_rec) {
                    load_slice(tmp + static_cast<size_t>(j) * len, shards[j], off, len);
                }
            }
            if (has_spillover_) {
                for (uint32_t s = 0; s < spill_; ++s) {
                    const uint32_t coord = K_ + s;
                    const uint32_t pidx = bulk_r_ + s;
                    if (coord < blk0_out && erased_mask[K_ + pidx]) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[coord]];
                        if (need_bulk_par_rec) {
                            kt_->scale_buf(tmp + static_cast<size_t>(coord) * len,
                                           g + static_cast<size_t>(coord) * len, len, inv_ld);
                            if (has_gl8_) {
                                std::memcpy(g + static_cast<size_t>(coord) * len,
                                            tmp + static_cast<size_t>(coord) * len, len);
                                store_slice(shards[K_ + pidx], g + static_cast<size_t>(coord) * len, off, len);
                            } else {
                                store_slice(shards[K_ + pidx], tmp + static_cast<size_t>(coord) * len, off, len);
                            }
                        } else if (mode == DecodeMode::RecoverAllErased) {
                            scale_store_slice(shards[K_ + pidx], g + static_cast<size_t>(coord) * len,
                                              off, len, inv_ld);
                        }
                    } else if (need_bulk_par_rec) {
                        load_slice(tmp + static_cast<size_t>(coord) * len, shards[K_ + pidx], off, len);
                    }
                }
                if (need_bulk_par_rec) {
                    for (uint32_t i = K_ + spill_; i < P; ++i) {
                        const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[i]];
                        kt_->scale_buf(tmp + static_cast<size_t>(i) * len,
                                       g + static_cast<size_t>(i) * len, len, inv_ld);
                    }
                }
            } else if (need_bulk_par_rec) {
                for (uint32_t i = K_; i < P; ++i) {
                    std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                }
            }
            if (need_bulk_par_rec) {
                ifft_rec(tmp, block_dim_, 0u, len, has_spillover_ ? P : K_);
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const uint32_t p_start = (blk - 1u) * P;
                    if (p_start >= bulk_r_) break;
                    const uint32_t take = std::min(P, bulk_r_ - p_start);
                    uint32_t out_lim = 0u;
                    for (uint32_t i = 0; i < take; ++i) {
                        if (erased_mask[K_ + p_start + i]) out_lim = i + 1u;
                    }
                    if (out_lim == 0u) continue;
                    std::memcpy(g, tmp, static_cast<size_t>(P) * len);
                    fft_rec(g, block_dim_, blk * P, len, out_lim);
                    for (uint32_t i = 0; i < out_lim; ++i) {
                        if (erased_mask[K_ + p_start + i]) {
                            store_slice(shards[K_ + p_start + i], g + static_cast<size_t>(i) * len, off, len);
                        }
                    }
                }
            }
        });
    }

    ScheduleConfig cfg_{};
    const PortableKernelTable* kt_ = nullptr;
    uint32_t N_ = 0, K_ = 0, M_ = 0;
    uint8_t gamma_ = 0;
    bool has_gl8_ = false;
    uint64_t gl8_fwd_ = kGF256AffineIdentity;
    uint64_t gl8_inv_ = kGF256AffineIdentity;
    PortableProfile profile_ = PortableProfile::HighRate;
    uint32_t n_par_ = 1, n_dim_ = 0, block_ = 1, block_dim_ = 0;
    uint32_t bulk_k_ = 0, bulk_r_ = 0, spill_ = 0, spill_d_ = 0;
    bool is_x86_avx2_kt() const noexcept {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        return is_x86_avx2_kt_;
#else
        return false;
#endif
    }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    bool is_x86_avx2_kt_ = false;
#endif
    bool has_spillover_ = false;
    bool has_zero_punctured_ = false;
    bool spill_use_cauchy_ = false;
    std::array<uint8_t, 8> basis_v_{}, b_{}, b_inv_{}, deriv_scale_{}, sbar_gamma_{};
    std::array<uint8_t, 9> c_{};
    std::array<std::array<uint8_t, 8>, 8> sbar_basis_{};
    std::array<std::array<uint8_t, 128>, 8> stage_tw_{};
    std::array<uint8_t, 256> subspace_pt_{};
    std::array<uint8_t, 256> bary_w_logs_{};
    std::array<int64_t, 256> fwht_log_g_{};
    std::array<int32_t, 256> fwht_log_g32_{};
    NothrowVec<uint8_t> spill_cauchy_, mini_lam_surv_, mini_inv_lam_d_, block_factor_;
};

// ============================================================================
// 4. PortableTowerLCH (Wire-Exact with Regime2BTowerLCH, High/Low/MidRate)
// ============================================================================

class PortableTowerLCH final : public IErasureCodec {
    bool valid_ = true;
    bool oom_ = false;
public:
    bool init_valid() const noexcept override { return valid_ && kt_ != nullptr; }
    bool init_oom() const noexcept override { return oom_; }

    PortableTowerLCH(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (!kt_ || sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > kOrder16) {
            valid_ = false;
            return;
        }
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime2B_TowerLCH;
        cfg_.symbol_bits = 16;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        cfg_.num_threads = std::max<uint32_t>(1u, sc.num_threads);
        N_ = cfg_.N;
        K_ = cfg_.K;
        M_ = cfg_.M;
        alpha_ = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
        gamma_ = static_cast<uint16_t>(sc.basis.affine_shift & 0xFFFFu);
        use_planar_ = sc.use_planar_layout;
        if (sc.basis.gl8_conjugation != 0u && sc.basis.gl8_conjugation != kGF256AffineIdentity) {
            gl8_fwd_ = sc.basis.gl8_conjugation;
            if (!gf256_affine_invert(gl8_fwd_, gl8_inv_)) {
                valid_ = false; return;
            }
            has_gl8_ = true;
        }

        // Complete 16-dim F_2 basis identically to Regime2BTowerLCH (PhiLCH16 default)
        std::array<uint16_t, 16> echelon{};
        auto try_ins = [&](uint16_t vec) -> bool {
            uint16_t x = vec;
            for (int bit = 15; bit >= 0; --bit) {
                if (((x >> bit) & 1u) == 0u) continue;
                if (echelon[static_cast<size_t>(bit)] != 0u) x ^= echelon[static_cast<size_t>(bit)];
                else { echelon[static_cast<size_t>(bit)] = x; return true; }
            }
            return false;
        };
        uint32_t raw_dim = (sc.basis.dim > 0 && sc.basis.dim <= 16 && sc.basis.basis_vectors[0] != 0)
                               ? sc.basis.dim : 0u;
        uint32_t cur_dim = 0u;
        for (uint32_t j = 0; j < raw_dim; ++j) {
            const uint16_t v16 = static_cast<uint16_t>(sc.basis.basis_vectors[j] & 0xFFFFu);
            if (v16 != 0u && try_ins(v16)) basis_v_[cur_dim++] = v16;
        }
        for (uint32_t j = 0; j < 8u && cur_dim < 16u; ++j) {
            if (try_ins(kCantor8[j])) basis_v_[cur_dim++] = kCantor8[j];
        }
        for (uint32_t j = 0; j < 8u && cur_dim < 16u; ++j) {
            const uint16_t uv = static_cast<uint16_t>(static_cast<uint16_t>(kCantor8[j]) << 8);
            if (try_ins(uv)) basis_v_[cur_dim++] = uv;
        }
        for (uint32_t cand = 1u; cand < kOrder16 && cur_dim < 16u; ++cand) {
            if (try_ins(static_cast<uint16_t>(cand))) basis_v_[cur_dim++] = static_cast<uint16_t>(cand);
        }

        uint16_t c_cur = 1u;
        for (uint32_t j = 0; j < 16u; ++j) {
            const uint16_t bj = eval_s(j, basis_v_[j]);
            b_[j] = bj;
            b_inv_[j] = tower_inv(bj, alpha_);
            c_[j] = c_cur;
            deriv_tw_[j] = make_tower_twiddle(tower_mul(c_cur, b_inv_[j], alpha_), alpha_);
            c_cur = tower_mul(c_cur, bj, alpha_);
        }
        c_[16] = c_cur;
        for (uint32_t j = 0; j < 16u; ++j) {
            sbar_gamma_[j] = eval_s_bar(j, gamma_);
            for (uint32_t k = 0; k < 16u; ++k) sbar_basis_[j][k] = eval_s_bar(j, basis_v_[k]);
        }

        if (M_ == 0u) {
            profile_ = PortableProfile::HighRate;
            block_ = 1u;
            n_par_ = next_pow2_u32(std::max<uint32_t>(1u, N_));
            bulk_k_ = K_;
            bulk_r_ = 0u;
            spill_ = 0u;
            spill_d_ = 0u;
            has_spillover_ = false;
            has_zero_punctured_ = true;
        } else {
            profile_ = choose_profile_auto(K_, M_);
            if (profile_ == PortableProfile::HighRate) {
                block_ = next_pow2_u32(M_);
                n_par_ = std::min<uint32_t>(kOrder16, next_pow2_u32(block_ + K_));
                bulk_k_ = std::min<uint32_t>(K_, n_par_ - block_);
                bulk_r_ = 0u;
                spill_ = K_ - bulk_k_;
                spill_d_ = block_ - M_;
                has_spillover_ = (spill_ > 0u);
                has_zero_punctured_ = has_spillover_ || (M_ == block_);
            } else {
                block_ = next_pow2_u32(K_);
                n_par_ = std::min<uint32_t>(kOrder16, next_pow2_u32(block_ + M_));
                bulk_r_ = std::min<uint32_t>(M_, n_par_ - block_);
                bulk_k_ = 0u;
                spill_ = M_ - bulk_r_;
                spill_d_ = block_ - K_;
                has_spillover_ = (spill_ > 0u);
                has_zero_punctured_ = has_spillover_ ? (K_ + M_ == n_par_) : (block_ + M_ == n_par_);
            }
        }
        n_dim_ = log2_pow2_u32(n_par_);
        block_dim_ = log2_pow2_u32(block_);

        if (!subspace_pt_.try_assign(n_par_, uint16_t{0u})) {
            oom_ = true;
            valid_ = false;
            return;
        }
        for (uint32_t bit = 0; bit < n_dim_; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint16_t vb = basis_v_[bit];
            for (uint32_t i = 0; i < w; ++i) subspace_pt_[i + w] = static_cast<uint16_t>(subspace_pt_[i] ^ vb);
        }

        for (uint32_t st = 0; st < n_dim_; ++st) {
            const uint32_t num_cosets = n_par_ >> (st + 1u);
            NothrowVec<uint16_t> raw;
            if (!raw.try_assign(num_cosets, uint16_t{0u}) || !stage_tw_[st].try_resize(num_cosets)) {
                oom_ = true;
                valid_ = false;
                return;
            }
            raw[0] = sbar_gamma_[st];
            for (uint32_t b_idx = 0; b_idx < (n_dim_ - st - 1u); ++b_idx) {
                const uint32_t w = uint32_t{1} << b_idx;
                const uint16_t delta = sbar_basis_[st][st + 1u + b_idx];
                for (uint32_t i = 0; i < w; ++i) raw[i + w] = static_cast<uint16_t>(raw[i] ^ delta);
            }
            for (uint32_t i = 0; i < num_cosets; ++i) stage_tw_[st][i] = make_tower_twiddle(raw[i], alpha_);
        }

        // Precompute bounded q <= 128 pure-GF(2^8) deferred-shear eligibility flags (C-3c;
        // strictly bounded to block_dim_ <= 7, i.e., q <= 128 — NEVER q >= 256!).
        auto check_pure_gf8 = [&](uint32_t st_b, uint32_t gbits) noexcept -> bool {
            if (gamma_ != 0u || block_dim_ < 2u || block_dim_ <= st_b || block_dim_ > 7u) return false;
            const uint32_t span = uint32_t{1} << gbits;
            for (uint32_t st = st_b; st < block_dim_; ++st) {
                const uint32_t max_g = std::min<uint32_t>(
                    static_cast<uint32_t>(stage_tw_[st].size()), span >> (st + 1u));
                for (uint32_t g = 0u; g < max_g; ++g) {
                    const TwiddleKind k = stage_tw_[st][g].kind;
                    if (k != TwiddleKind::Zero && k != TwiddleKind::One && k != TwiddleKind::Subfield) {
                        return false;
                    }
                }
            }
            return true;
        };
        pure_gf8_st0_lo256_ = check_pure_gf8(0u, 8u);
        pure_gf8_st1_lo512_ = check_pure_gf8(1u, 9u);
        pure_gf8_st2_lo1024_ = check_pure_gf8(2u, 10u);

        log_exp_ = get_portable_tower_log_exp(alpha_);
        if (!log_exp_) {
            oom_ = true;
            valid_ = false;
            return;
        }
        if (M_ > 0u && !(profile_ == PortableProfile::HighRate && M_ == 1u)) {
            if (!subspace_log_.try_assign(n_par_, uint16_t{0u}) ||
                !active_walsh_kernel_.try_assign(n_par_, uint16_t{0u})) {
                oom_ = true;
                valid_ = false;
                return;
            }
            for (uint32_t i = 1u; i < n_par_; ++i) {
                const uint16_t lg = log_exp_->log_tbl[subspace_pt_[i]];
                subspace_log_[i] = lg;
                active_walsh_kernel_[i] = lg;
            }
            run_fwht_65535(active_walsh_kernel_.data(), n_par_);
            const uint16_t inv_n = static_cast<uint16_t>((kOrder16 / n_par_) % kModulus16);
            for (uint32_t i = 0; i < n_par_; ++i) {
                active_walsh_kernel_[i] = mul_mod_65535(active_walsh_kernel_[i], inv_n);
            }
        }
        if (M_ > 0u && has_spillover_) {
            const uint32_t primary_dim = (profile_ == PortableProfile::HighRate) ? M_ : K_;
            spill_use_cauchy_ =
                (spill_d_ <= 32u) &&
                (static_cast<uint64_t>(primary_dim) * static_cast<uint64_t>(spill_d_) <= 131072u);
            if (profile_ == PortableProfile::HighRate) {
                if (spill_use_cauchy_) {
                    const size_t total = static_cast<size_t>(M_) * spill_d_;
                    NothrowVec<uint16_t> diffs, inv_diffs;
                    if (!spill_cauchy_tw_.try_resize(total) ||
                        !diffs.try_resize(total) || !inv_diffs.try_resize(total)) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    std::array<uint16_t, 32> den_j{}, inv_den_j{};
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        uint16_t prod = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            if (l != j) prod = tower_mul(prod, subspace_pt_[(M_ + j) ^ (M_ + l)], alpha_);
                        }
                        den_j[j] = prod;
                    }
                    gf16_montgomery_batch_inv(den_j.data(), inv_den_j.data(), spill_d_, alpha_);
                    for (uint32_t i = 0; i < M_; ++i) {
                        for (uint32_t j = 0; j < spill_d_; ++j) {
                            diffs[static_cast<size_t>(i) * spill_d_ + j] = subspace_pt_[i ^ (M_ + j)];
                        }
                    }
                    gf16_montgomery_batch_inv(diffs.data(), inv_diffs.data(), total, alpha_);
                    for (uint32_t i = 0; i < M_; ++i) {
                        uint16_t num_i = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            num_i = tower_mul(num_i, subspace_pt_[i ^ (M_ + l)], alpha_);
                        }
                        for (uint32_t j = 0; j < spill_d_; ++j) {
                            const size_t idx = static_cast<size_t>(i) * spill_d_ + j;
                            const uint16_t c_ij =
                                tower_mul(num_i, tower_mul(inv_diffs[idx], inv_den_j[j], alpha_), alpha_);
                            spill_cauchy_tw_[idx] = make_tower_twiddle(c_ij, alpha_);
                        }
                    }
                } else {
                    NothrowVec<uint16_t> blk_kernel, logs;
                    if (!blk_kernel.try_assign(block_, uint16_t{0u}) ||
                        !logs.try_assign(block_, uint16_t{0u}) ||
                        !mini_lam_surv_tw_.try_resize(spill_d_) ||
                        !mini_inv_lam_d_tw_.try_resize(M_)) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    for (uint32_t i = 1u; i < block_; ++i) blk_kernel[i] = subspace_log_[i];
                    run_fwht_65535(blk_kernel.data(), block_);
                    const uint16_t inv_b = static_cast<uint16_t>((kOrder16 / block_) % kModulus16);
                    for (uint32_t i = 0; i < block_; ++i) blk_kernel[i] = mul_mod_65535(blk_kernel[i], inv_b);
                    for (uint32_t i = 0; i < M_; ++i) logs[i] = 1u;
                    run_fwht_65535(logs.data(), block_);
                    run_fwht_mul_65535(logs.data(), blk_kernel.data(), block_);
                    run_fwht_65535(logs.data(), block_);
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        mini_lam_surv_tw_[j] = make_tower_twiddle(log_exp_->exp_tbl[logs[M_ + j]], alpha_);
                    }
                    for (uint32_t i = 0; i < M_; ++i) {
                        mini_inv_lam_d_tw_[i] =
                            make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - logs[i]], alpha_);
                    }
                }
            } else {
                if (spill_use_cauchy_) {
                    const size_t total = static_cast<size_t>(spill_d_) * K_;
                    NothrowVec<uint16_t> num_i, diffs, inv_diffs;
                    if (!spill_cauchy_tw_.try_resize(total) ||
                        !num_i.try_assign(K_, uint16_t{1u}) ||
                        !diffs.try_resize(total) || !inv_diffs.try_resize(total)) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    std::array<uint16_t, 32> den_j{}, inv_den_j{};
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        uint16_t prod = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            if (l != j) prod = tower_mul(prod, subspace_pt_[(K_ + j) ^ (K_ + l)], alpha_);
                        }
                        den_j[j] = prod;
                    }
                    gf16_montgomery_batch_inv(den_j.data(), inv_den_j.data(), spill_d_, alpha_);
                    for (uint32_t i = 0; i < K_; ++i) {
                        uint16_t p = 1u;
                        for (uint32_t l = 0; l < spill_d_; ++l) {
                            p = tower_mul(p, subspace_pt_[i ^ (K_ + l)], alpha_);
                        }
                        num_i[i] = p;
                    }
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        for (uint32_t i = 0; i < K_; ++i) {
                            diffs[static_cast<size_t>(j) * K_ + i] = subspace_pt_[(K_ + j) ^ i];
                        }
                    }
                    gf16_montgomery_batch_inv(diffs.data(), inv_diffs.data(), total, alpha_);
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        for (uint32_t i = 0; i < K_; ++i) {
                            const size_t idx = static_cast<size_t>(j) * K_ + i;
                            const uint16_t c_ji =
                                tower_mul(num_i[i], tower_mul(inv_diffs[idx], inv_den_j[j], alpha_), alpha_);
                            spill_cauchy_tw_[idx] = make_tower_twiddle(c_ji, alpha_);
                        }
                    }
                } else {
                    NothrowVec<uint16_t> blk_kernel, logs;
                    if (!blk_kernel.try_assign(block_, uint16_t{0u}) ||
                        !logs.try_assign(block_, uint16_t{0u}) ||
                        !mini_lam_surv_tw_.try_resize(K_) ||
                        !mini_inv_lam_d_tw_.try_resize(spill_d_)) {
                        oom_ = true;
                        valid_ = false;
                        return;
                    }
                    for (uint32_t i = 1u; i < block_; ++i) blk_kernel[i] = subspace_log_[i];
                    run_fwht_65535(blk_kernel.data(), block_);
                    const uint16_t inv_b = static_cast<uint16_t>((kOrder16 / block_) % kModulus16);
                    for (uint32_t i = 0; i < block_; ++i) blk_kernel[i] = mul_mod_65535(blk_kernel[i], inv_b);
                    for (uint32_t i = K_; i < block_; ++i) logs[i] = 1u;
                    run_fwht_65535(logs.data(), block_);
                    run_fwht_mul_65535(logs.data(), blk_kernel.data(), block_);
                    run_fwht_65535(logs.data(), block_);
                    for (uint32_t i = 0; i < K_; ++i) {
                        mini_lam_surv_tw_[i] = make_tower_twiddle(log_exp_->exp_tbl[logs[i]], alpha_);
                    }
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        mini_inv_lam_d_tw_[j] =
                            make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - logs[K_ + j]], alpha_);
                    }
                }
            }
        }
        // Precompute per-block scaling factors c[block_dim_] / s_{block_dim_}(omega_{blk*block_})
        // once via Montgomery batch inversion instead of per-tile inside decode (XFER-14).
        if (M_ > 0u) {
            const uint32_t num_blocks = n_par_ / block_;
            if (!block_factor_.try_assign(num_blocks, uint16_t{0u}) ||
                !block_factor_tw_.try_resize(num_blocks)) {
                oom_ = true;
                valid_ = false;
                return;
            }
            if (num_blocks > 1u) {
                NothrowVec<uint16_t> dens, inv_dens;
                if (!dens.try_resize(num_blocks - 1u) || !inv_dens.try_resize(num_blocks - 1u)) {
                    oom_ = true;
                    valid_ = false;
                    return;
                }
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    dens[blk - 1u] = eval_s(block_dim_, subspace_pt_[blk * block_]);
                }
                gf16_montgomery_batch_inv(dens.data(), inv_dens.data(), num_blocks - 1u, alpha_);
                const uint16_t cb_val = c_[block_dim_];
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const uint16_t f = tower_mul(cb_val, inv_dens[blk - 1u], alpha_);
                    block_factor_[blk] = f;
                    block_factor_tw_[blk] = make_tower_twiddle(f, alpha_);
                }
            }
        }
    }

    const char* name() const noexcept override { return "Portable_TowerLCH_GF65536"; }
    overlap::ByteSpan object_span() const noexcept override {
        return overlap::make_span(this, sizeof(*this));
    }
    CodecFamily family() const noexcept override { return CodecFamily::Regime2B_TowerLCH; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }

    size_t meta_bytes() const noexcept {
        return align64(static_cast<size_t>(n_par_) * sizeof(uint8_t)) +
               align64(static_cast<size_t>(n_par_) * sizeof(uint16_t)) +
               align64(static_cast<size_t>(n_par_) * sizeof(TowerTwiddle));
    }

    size_t slab_rows() const noexcept {
        return 2u * static_cast<size_t>(block_);
    }

    size_t cache_tile_cap_for(uint32_t nt, uint32_t chunk_bytes) const noexcept {
        const size_t rows = slab_rows();
        const size_t base = static_cast<size_t>(chunk_bytes);
        if (rows == 0u) return base;
        const size_t active_rows = std::max<size_t>(size_t{1u}, rows >> 1u);
        const size_t l2_cap = ((512u * 1024u) / active_rows) & ~size_t{63u};
        size_t cache_tile = base;
        if (nt <= 1u) {
            if (l2_cap >= 256u) {
                cache_tile = l2_cap;
            } else {
                const size_t l3_cap = ((8u * 1024u * 1024u) / active_rows) & ~size_t{63u};
                cache_tile = std::max<size_t>(size_t{256u}, l3_cap);
            }
        } else {
            const size_t mt_target = (active_rows <= 1024u) ? (512u * 1024u) : (1024u * 1024u);
            cache_tile = std::max<size_t>(size_t{64u}, (mt_target / active_rows) & ~size_t{63u});
        }
        return std::min<size_t>(base, std::max<size_t>(size_t{64u}, cache_tile));
    }

    size_t cache_tile_cap(uint32_t nt) const noexcept {
        return cache_tile_cap_for(nt, cfg_.chunk_bytes);
    }

    size_t workspace_bytes_for(size_t shard_bytes, uint32_t nt, uint32_t chunk_bytes) const noexcept {
        const uint32_t plan_nt = std::max<uint32_t>(1u, nt);
        const size_t s_phys = phys_bytes64(shard_bytes);
        const size_t tile = std::min<size_t>(s_phys, cache_tile_cap_for(plan_nt, chunk_bytes));
        const size_t slabs = static_cast<size_t>(plan_nt);
        size_t raw_slab = 0u, aligned_slab = 0u, slabs_bytes = 0u, total = 0u;
        if (!checked_mul_sz(slab_rows(), tile, raw_slab) ||
            !checked_align64_sz(raw_slab, aligned_slab) ||
            !checked_mul_sz(slabs, aligned_slab, slabs_bytes) ||
            !checked_add_sz(meta_bytes(), slabs_bytes, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (M_ == 0u || shard_bytes == 0u) return 0u;
        if ((shard_bytes & size_t{1u}) != 0u) return kWorkspaceOverflow;
        const size_t raw_ws = workspace_bytes_for(shard_bytes, cfg_.num_threads, cfg_.chunk_bytes);

        return raw_ws;
    }

    size_t verify_workspace_bytes(size_t shard_bytes) const noexcept override {
        if (M_ == 0u || shard_bytes == 0u) return 0u;
        if ((shard_bytes & size_t{1u}) != 0u) return kWorkspaceOverflow;
        if (profile_ == PortableProfile::HighRate && M_ == 1u) return 0u;
        const size_t v_tile_cap = compute_verify_tile_cap(
            static_cast<size_t>(M_), size_t{64u}, static_cast<size_t>(block_));
        const size_t v_tile = std::min(shard_bytes, v_tile_cap);
        const size_t enc_ws = workspace_bytes(v_tile);
        if (enc_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
        size_t aligned = 0u;
        if (!checked_align64_sz(enc_ws, aligned)) return kWorkspaceOverflow;
        return aligned;
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool) const override {
        if ((shard_bytes & 1u) != 0u) return CodecStatus::InvalidArguments;
        if (M_ == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < K_; ++j) {
            if (!data_shards[j]) return CodecStatus::InvalidArguments;
        }
        for (uint32_t r = 0; r < M_; ++r) {
            if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        }
        return encode_internal(data_shards, parity_shards, nullptr, shard_bytes, workspace, pool);
    }

    CodecStatus encode_prevalidated(const uint8_t* const* data_u8,
                                    const void* const*,
                                    uint8_t* const* par_u8,
                                    void* const*,
                                    size_t shard_bytes,
                                    CodecWorkspace& workspace,
                                    PinnedThreadPool* pool) const override {
        if ((shard_bytes & 1u) != 0u) return CodecStatus::InvalidArguments;
        if (!data_u8 || !par_u8) return CodecStatus::UnsupportedConfig;
        if (M_ == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        return encode_internal(data_u8, par_u8, nullptr, shard_bytes, workspace, pool);
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        if ((shard_bytes & 1u) != 0u || !shards || !erased_mask) return CodecStatus::InvalidArguments;
        if (mode != DecodeMode::RecoverAllErased && mode != DecodeMode::RecoverDataOnly) {
            return CodecStatus::InvalidArguments;
        }
        uint32_t ed_cnt = 0, ep_cnt = 0;
        for (uint32_t i = 0; i < N_; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < K_);
            if (need) {
                if (!shards[i]) return CodecStatus::InvalidArguments;
            }
            if (erased_mask[i] != 0) {
                if (i < K_) ++ed_cnt; else ++ep_cnt;
            }
        }
        const uint32_t tot = ed_cnt + ep_cnt;
        if (tot > M_) return CodecStatus::TooManyErasures;
        if (tot == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;
        if (has_zero_punctured_ && tot == 1u) {
            uint32_t eidx = 0u;
            for (uint32_t i = 0; i < N_; ++i) if (erased_mask[i] != 0) { eidx = i; break; }
            if (!run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                bool first = true;
                for (uint32_t i = 0; i < N_; ++i) {
                    if (i == eidx) continue;
                    if (first) { std::memcpy(shards[eidx] + off, shards[i] + off, len); first = false; }
                    else kt_->xor_buf(shards[eidx] + off, shards[i] + off, len);
                }
            })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        if (ed_cnt == 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, workspace, pool);
        }
        if (profile_ == PortableProfile::HighRate) {
            return decode_high_alg5(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
        }
        return decode_low_alg4(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
    }

    ShardECWireDescriptor describe_shard_ec() const noexcept override {
        ShardECWireDescriptor d{};
        d.family = ShardECFamily::PhiLCH16;
        d.supports_verify = (M_ > 0u);
        d.supports_correct = (M_ > 0u && !has_gl8_);
        d.field_bits = 16u;
        d.sym_bytes = 2u;
        d.packet_bytes = 64u;
        d.planar_altmap = use_planar_;
        d.tower_alpha = alpha_;
        d.K = K_;
        d.R = M_;
        d.N = N_;
        d.T = block_;
        d.n_par = n_par_;
        d.eff_cap = kOrder16;
        d.bulk_k = bulk_k_;
        d.bulk_r = bulk_r_;
        d.spill_count = spill_;
        d.is_highrate = (profile_ == PortableProfile::HighRate);
        d.is_midrate_full = false;
        d.has_spillover = has_spillover_;
        d.has_zero_punctured = has_zero_punctured_;
        d.use_minilch = (has_spillover_ && !spill_use_cauchy_);
        d.is_raid5 = (profile_ == PortableProfile::HighRate && M_ == 1u);
        bool is_std = (gamma_ == 0u);
        for (uint32_t j = 0u; j < 8u; ++j) {
            if (basis_v_[j] != kCantor8[j] ||
                basis_v_[8u + j] != (static_cast<uint16_t>(kCantor8[j]) << 8u)) {
                is_std = false;
                break;
            }
        }
        d.use_standard_cantor = is_std;
        d.gamma = gamma_;
        d.has_gl8_conj = has_gl8_;
        d.max_threads = std::max<uint32_t>(1u, cfg_.num_threads);
        d.hw_ccds = 1u;
        d.spill_mini_lam_surv_16_tw =
            mini_lam_surv_tw_.empty() ? nullptr : mini_lam_surv_tw_.data();
        d.spill_mini_inv_lam_d_16_tw =
            mini_inv_lam_d_tw_.empty() ? nullptr : mini_inv_lam_d_tw_.data();
        return d;
    }

    CodecStatus verify_fused(const void* const* original_data,
                             const void* const* recovery_data,
                             size_t shard_bytes,
                             CodecWorkspace& workspace,
                             bool& out_match,
                             PinnedThreadPool* pool,
                             bool prevalidated = false) const override {
        return exec_check_ptlch(original_data, recovery_data, shard_bytes, workspace, out_match, pool, prevalidated);
    }

    CHEETAH_NOINLINE CodecStatus exec_check_ptlch(const void* const* original_data,
                                                  const void* const* recovery_data,
                                                  size_t shard_bytes,
                                                  CodecWorkspace& workspace,
                                                  bool& out_match,
                                                  PinnedThreadPool* pool,
                                                  bool prevalidated) const {
        out_match = false;
        if ((shard_bytes & 1u) != 0u || !original_data || !recovery_data) {
            return CodecStatus::InvalidArguments;
        }
        if (M_ == 0u) return CodecStatus::UnsupportedConfig;
        if (shard_bytes == 0u) {
            out_match = true;
            return CodecStatus::Ok;
        }
        if (!prevalidated) {
            for (uint32_t j = 0u; j < K_; ++j) {
                if (!original_data[j]) return CodecStatus::InvalidArguments;
            }
            for (uint32_t r = 0u; r < M_; ++r) {
                if (!recovery_data[r]) return CodecStatus::InvalidArguments;
            }
        }

        const auto& sec = get_shard_ec_for_portable(kt_);
        std::atomic<uint32_t> mismatch{0u};

        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            const auto* rec0 = static_cast<const uint8_t*>(recovery_data[0]);
            const size_t cb = std::min<size_t>(cfg_.chunk_bytes, size_t{4096u});
            if (!run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                if (K_ == 1u) {
                    const auto* d0 = static_cast<const uint8_t*>(original_data[0]);
                    for (size_t sub = 0u; sub < len; ) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const size_t slen = std::min(cb, len - sub);
                        if (sec.xor_cmp_or_reduce(d0 + off + sub, rec0 + off + sub, slen) != 0u) {
                            mismatch.store(1u, std::memory_order_relaxed);
                            return;
                        }
                        sub += slen;
                    }
                    return;
                }
                alignas(64) uint8_t acc[2048];
                for (size_t sub = 0u; sub < len; ) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t slen = std::min<size_t>(size_t{2048u}, len - sub);
                    const size_t pos = off + sub;
                    sec.mem_xor3(acc, static_cast<const uint8_t*>(original_data[0]) + pos,
                                 static_cast<const uint8_t*>(original_data[1]) + pos, slen);
                    for (uint32_t j = 2u; j < K_; ++j) {
                        kt_->xor_buf(acc, static_cast<const uint8_t*>(original_data[j]) + pos, slen);
                    }
                    if (sec.xor_cmp_or_reduce(acc, rec0 + pos, slen) != 0u) {
                        mismatch.store(1u, std::memory_order_relaxed);
                        return;
                    }
                    sub += slen;
                }
            })) {
                return CodecStatus::InternalError;
            }
            out_match = (mismatch.load(std::memory_order_acquire) == 0u);
            return CodecStatus::Ok;
        }

        const size_t req_ws = verify_workspace_bytes(shard_bytes);
        if (req_ws == kWorkspaceOverflow || workspace.capacity_bytes() < req_ws) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (req_ws > 0u && (!workspace.data() || !is_aligned64_ptr(workspace.data()))) {
            return CodecStatus::UnalignedBuffer;
        }

        const size_t kVTile = compute_verify_tile_cap(
            static_cast<size_t>(M_), size_t{64u}, static_cast<size_t>(block_));
        for (size_t base = 0u; base < shard_bytes; ) {
            if (mismatch.load(std::memory_order_acquire) != 0u) break;
            const size_t cur_len = std::min(kVTile, shard_bytes - base);
            CodecStatus st = CodecStatus::Ok;
            if (profile_ == PortableProfile::HighRate) {
                const uint32_t T = block_;
                st = run_tiles(cur_len, workspace, pool, [&](uint8_t* slab, size_t off, size_t len, bool, const ShardTailLayout* tail_tl) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t abs_off = base + off;
                    uint8_t* acc = slab;
                    uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                    bool init = false;
                    uint32_t pos = 0u, shift = T;
                    while (pos < bulk_k_) {
                        const uint32_t take = std::min(T, bulk_k_ - pos);
                        uint8_t* dst = init ? tmp : acc;
                        for (uint32_t i = 0u; i < T; ++i) {
                            if (i < take) {
                                load_slice(dst + static_cast<size_t>(i) * len,
                                           static_cast<const uint8_t*>(original_data[pos + i]),
                                           abs_off, len, tail_tl);
                            } else {
                                std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                            }
                        }
                        ifft_rec(dst, block_dim_, shift, len, take);
                        if (init) {
                            for (uint32_t i = 0u; i < T; ++i) {
                                kt_->xor_buf(acc + static_cast<size_t>(i) * len,
                                             tmp + static_cast<size_t>(i) * len, len);
                            }
                        } else {
                            init = true;
                        }
                        pos += take;
                        shift += T;
                    }
                    if (!init) std::memset(acc, 0, static_cast<size_t>(T) * len);
                    if (!has_spillover_) {
                        fft_rec(acc, block_dim_, 0u, len, M_);
                        for (uint32_t r = 0u; r < M_; ++r) {
                            if (!cmp_slice_planar_vs_wire(
                                    acc + static_cast<size_t>(r) * len,
                                    static_cast<const uint8_t*>(recovery_data[r]) + abs_off,
                                    len, sec, tail_tl)) {
                                mismatch.store(1u, std::memory_order_release);
                                return;
                            }
                        }
                    } else {
                        fft_rec(acc, block_dim_, 0u, len, T);
                        for (uint32_t j = 0u; j < spill_; ++j) {
                            load_slice(tmp, static_cast<const uint8_t*>(original_data[bulk_k_ + j]),
                                       abs_off, len, tail_tl);
                            kt_->xor_buf(acc + static_cast<size_t>(M_ + j) * len, tmp, len);
                        }
                        if (spill_use_cauchy_) {
                            for (uint32_t i = 0u; i < M_; ++i) {
                                uint8_t* dst = acc + static_cast<size_t>(i) * len;
                                const TowerTwiddle* crow =
                                    spill_cauchy_tw_.data() + static_cast<size_t>(i) * spill_d_;
                                for (uint32_t j = 0u; j < spill_d_; ++j) {
                                    kt_->tower_scale_xor_planar(
                                        dst, acc + static_cast<size_t>(M_ + j) * len, crow[j], len);
                                }
                                if (!cmp_slice_planar_vs_wire(
                                        dst,
                                        static_cast<const uint8_t*>(recovery_data[i]) + abs_off,
                                        len, sec, tail_tl)) {
                                    mismatch.store(1u, std::memory_order_release);
                                    return;
                                }
                            }
                        } else {
                            std::memset(tmp, 0, static_cast<size_t>(M_) * len);
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                kt_->tower_scale_planar(
                                    tmp + static_cast<size_t>(M_ + j) * len,
                                    acc + static_cast<size_t>(M_ + j) * len,
                                    mini_lam_surv_tw_[j], len);
                            }
                            ifft_rec(tmp, block_dim_, 0u, len, T);
                            formal_deriv(tmp, T, len);
                            fft_rec(tmp, block_dim_, 0u, len, M_);
                            for (uint32_t i = 0u; i < M_; ++i) {
                                uint8_t* dst = acc + static_cast<size_t>(i) * len;
                                kt_->tower_scale_xor_planar(dst, tmp + static_cast<size_t>(i) * len,
                                                            mini_inv_lam_d_tw_[i], len);
                                if (!cmp_slice_planar_vs_wire(
                                        dst,
                                        static_cast<const uint8_t*>(recovery_data[i]) + abs_off,
                                        len, sec, tail_tl)) {
                                    mismatch.store(1u, std::memory_order_release);
                                    return;
                                }
                            }
                        }
                    }
                });
            } else {
                const uint32_t P = block_;
                st = run_tiles(cur_len, workspace, pool, [&](uint8_t* slab, size_t off, size_t len, bool, const ShardTailLayout* tail_tl) {
                    if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                    const size_t abs_off = base + off;
                    uint8_t* coeffs = slab;
                    uint8_t* ev = slab + static_cast<size_t>(P) * len;
                    for (uint32_t i = 0u; i < K_; ++i) {
                        load_slice(coeffs + static_cast<size_t>(i) * len,
                                   static_cast<const uint8_t*>(original_data[i]), abs_off, len, tail_tl);
                    }
                    if (!has_spillover_) {
                        for (uint32_t i = K_; i < P; ++i) {
                            std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                        }
                        ifft_rec(coeffs, block_dim_, 0u, len, K_);
                    } else {
                        if (spill_use_cauchy_) {
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                uint8_t* dst = coeffs + static_cast<size_t>(K_ + j) * len;
                                const TowerTwiddle* crow =
                                    spill_cauchy_tw_.data() + static_cast<size_t>(j) * K_;
                                kt_->tower_scale_planar(dst, coeffs, crow[0], len);
                                for (uint32_t i = 1u; i < K_; ++i) {
                                    kt_->tower_scale_xor_planar(
                                        dst, coeffs + static_cast<size_t>(i) * len, crow[i], len);
                                }
                            }
                        } else {
                            for (uint32_t i = 0u; i < K_; ++i) {
                                kt_->tower_scale_planar(
                                    ev + static_cast<size_t>(i) * len,
                                    coeffs + static_cast<size_t>(i) * len,
                                    mini_lam_surv_tw_[i], len);
                            }
                            std::memset(ev + static_cast<size_t>(K_) * len, 0,
                                        static_cast<size_t>(spill_d_) * len);
                            ifft_rec(ev, block_dim_, 0u, len, K_);
                            formal_deriv(ev, P, len);
                            fft_rec(ev, block_dim_, 0u, len, P);
                            for (uint32_t j = 0u; j < spill_d_; ++j) {
                                kt_->tower_scale_planar(
                                    coeffs + static_cast<size_t>(K_ + j) * len,
                                    ev + static_cast<size_t>(K_ + j) * len,
                                    mini_inv_lam_d_tw_[j], len);
                            }
                        }
                        for (uint32_t s = 0u; s < spill_; ++s) {
                            const uint32_t pidx = bulk_r_ + s;
                            if (!cmp_slice_planar_vs_wire(
                                    coeffs + static_cast<size_t>(K_ + s) * len,
                                    static_cast<const uint8_t*>(recovery_data[pidx]) + abs_off,
                                    len, sec, tail_tl)) {
                                mismatch.store(1u, std::memory_order_release);
                                return;
                            }
                        }
                        ifft_rec(coeffs, block_dim_, 0u, len, P);
                    }
                    uint32_t p_done = 0u, shift = P;
                    while (p_done < bulk_r_) {
                        if (mismatch.load(std::memory_order_relaxed) != 0u) return;
                        const uint32_t take = std::min(P, bulk_r_ - p_done);
                        std::memcpy(ev, coeffs, static_cast<size_t>(P) * len);
                        fft_rec(ev, block_dim_, shift, len, take);
                        for (uint32_t i = 0u; i < take; ++i) {
                            if (!cmp_slice_planar_vs_wire(
                                    ev + static_cast<size_t>(i) * len,
                                    static_cast<const uint8_t*>(recovery_data[p_done + i]) + abs_off,
                                    len, sec, tail_tl)) {
                                mismatch.store(1u, std::memory_order_release);
                                return;
                            }
                        }
                        p_done += take;
                        shift += P;
                    }
                });
            }
            if (st != CodecStatus::Ok) return st;
            base += cur_len;
        }
        out_match = (mismatch.load(std::memory_order_acquire) == 0u);
        return CodecStatus::Ok;
    }

    CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                       size_t byte_offset,
                                       uint8_t* const* parity_out,
                                       size_t slice_bytes,
                                       CodecWorkspace& workspace,
                                       PinnedThreadPool* pool) const override {
        size_t slice_end = 0u;
        if ((byte_offset & 63u) != 0u || (slice_bytes & 1u) != 0u ||
            !checked_add_sz(byte_offset, slice_bytes, slice_end)) {
            return CodecStatus::InvalidArguments;
        }
        if (M_ == 0u || slice_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_out) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0u; r < M_; ++r) {
            if (!parity_out[r]) return CodecStatus::InvalidArguments;
        }
        return encode_internal_t(PortPtrSlice{data_shards}, byte_offset, parity_out, nullptr,
                                 slice_bytes, workspace, pool);
    }

    bool lch_block_fft(uint8_t* slab,
                       uint32_t block_idx,
                       size_t stride,
                       bool inverse,
                       PinnedThreadPool* pool) const noexcept override {
        if (!slab || (stride & 63u) != 0u || M_ == 0u || !use_planar_ || has_gl8_) return false;
        if (static_cast<uint64_t>(block_idx) * static_cast<uint64_t>(block_) >= n_par_) {
            return false;
        }
        if (block_ <= 1u || stride == 0u) return true;
        const uint32_t shift = block_idx * block_;
        return run_stripe_parallel(stride, pool, [&](size_t off, size_t len) {
            if (inverse) ifft_rec_sub(slab + off, block_dim_, shift, stride, len, block_);
            else fft_rec_sub(slab + off, block_dim_, shift, stride, len, block_);
        });
    }

    bool lch_subblock_fft(uint8_t* slab,
                          uint32_t sub_size,
                          uint32_t shift,
                          size_t stride,
                          bool inverse) const noexcept override {
        if (!slab || (stride & 63u) != 0u || M_ == 0u || !use_planar_ || has_gl8_) return false;
        if (sub_size == 0u || (sub_size & (sub_size - 1u)) != 0u || sub_size > block_ ||
            (shift & (sub_size - 1u)) != 0u ||
            static_cast<uint64_t>(shift) + static_cast<uint64_t>(sub_size) > n_par_) {
            return false;
        }
        if (sub_size <= 1u || stride == 0u) return true;
        uint32_t sub_dim = 0u;
        for (uint32_t x = sub_size; x > 1u; x >>= 1u) ++sub_dim;
        if (inverse) ifft_rec_sub(slab, sub_dim, shift, stride, stride, sub_size);
        else fft_rec_sub(slab, sub_dim, shift, stride, stride, sub_size);
        return true;
    }

    bool lch_formal_deriv(uint8_t* slab,
                          size_t stride,
                          PinnedThreadPool* pool) const noexcept override {
        if (!slab || (stride & 63u) != 0u || M_ == 0u || !use_planar_ || has_gl8_) return false;
        if (stride == 0u) return true;
        if (block_ <= 1u) {
            std::memset(slab, 0, stride);
            return true;
        }
        return run_stripe_parallel(stride, pool, [&](size_t off, size_t len) {
            formal_deriv_sub(slab + off, block_, stride, len);
        });
    }

private:
    uint16_t eval_s(uint32_t j, uint16_t x) const noexcept {
        uint16_t y = x;
        for (uint32_t r = 0; r < j; ++r) {
            y = static_cast<uint16_t>(tower_square(y, alpha_) ^ tower_mul(b_[r], y, alpha_));
        }
        return y;
    }
    uint16_t eval_s_bar(uint32_t j, uint16_t x) const noexcept {
        return tower_mul(eval_s(j, x), b_inv_[j], alpha_);
    }

    void run_fwht_65535(uint16_t* data, uint32_t n) const noexcept {
        if (kt_->fwht_mod65535_u16) kt_->fwht_mod65535_u16(data, n);
        else fwht_mod_65535_u16(data, n);
    }

    void run_fwht_mul_65535(uint16_t* dst, const uint16_t* ker, uint32_t n) const noexcept {
        if (kt_->fwht_mul_mod65535_u16) {
            kt_->fwht_mul_mod65535_u16(dst, ker, n);
        } else {
            for (uint32_t i = 0u; i < n; ++i) dst[i] = mul_mod_65535(dst[i], ker[i]);
        }
    }

    void eval_locator_logs(const uint8_t* erased_parent, uint16_t* out_logs) const noexcept {
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < n_par_; ++i) cnt += (erased_parent[i] != 0);
        const uint32_t scalar_thresh =
            (kt_->fwht_mod65535_u16 != nullptr && n_par_ >= 256u) ? 4u : 16u;
        if (cnt <= scalar_thresh || n_par_ <= 16u) {
            std::memset(out_logs, 0, static_cast<size_t>(n_par_) * sizeof(uint16_t));
            for (uint32_t e = 0; e < n_par_; ++e) {
                if (!erased_parent[e]) continue;
                for (uint32_t i = 0; i < n_par_; ++i) {
                    if (i != e) out_logs[i] = static_cast<uint16_t>(add_mod_65535(out_logs[i], subspace_log_[i ^ e]));
                }
            }
            return;
        }
        for (uint32_t i = 0; i < n_par_; ++i) out_logs[i] = erased_parent[i] ? uint16_t{1} : uint16_t{0};
        run_fwht_65535(out_logs, n_par_);
        run_fwht_mul_65535(out_logs, active_walsh_kernel_.data(), n_par_);
        run_fwht_65535(out_logs, n_par_);
    }

    void load_slice(uint8_t* dst, const uint8_t* src, size_t off, size_t len,
                    const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tail_tl != nullptr) [[unlikely]] {
            if (!use_planar_) {
                alignas(64) uint8_t tmp_pkt[64];
                stage_tail_in(tmp_pkt, src + off, *tail_tl);
                kt_->deinterleave_64B(dst, tmp_pkt, size_t{64u});
            } else {
                stage_tail_in(dst, src + off, *tail_tl);
            }
            if (has_gl8_) kt_->affine_inplace(dst, gl8_fwd_, size_t{64u});
            return;
        }
        if (use_planar_) std::memcpy(dst, src + off, len);
        else kt_->deinterleave_64B(dst, src + off, len);
        if (has_gl8_) kt_->affine_inplace(dst, gl8_fwd_, len);
    }
    void load_scale_slice(uint8_t* dst, const uint8_t* src, size_t off, size_t len,
                          const TowerTwiddle& tw, const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tw.kind == TwiddleKind::Zero) { std::memset(dst, 0, len); return; }
        if (tail_tl == nullptr && use_planar_ && !has_gl8_) {
            kt_->tower_scale_planar(dst, src + off, tw, len);
            return;
        }
        load_slice(dst, src, off, len, tail_tl);
        if (tw.kind != TwiddleKind::One) kt_->tower_scale_planar(dst, dst, tw, len);
    }
    void store_slice(uint8_t* dst, uint8_t* src, size_t off, size_t len,
                     const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tail_tl != nullptr) [[unlikely]] {
            if (has_gl8_) kt_->affine_inplace(src, gl8_inv_, size_t{64u});
            if (!use_planar_) {
                alignas(64) uint8_t il_pkt[64];
                kt_->interleave_64B(il_pkt, src, size_t{64u});
                commit_tail_out(dst + off, il_pkt, *tail_tl);
            } else {
                commit_tail_out(dst + off, src, *tail_tl);
            }
            return;
        }
        if (has_gl8_) kt_->affine_inplace(src, gl8_inv_, len);
        if (use_planar_) std::memcpy(dst + off, src, len);
        else kt_->interleave_64B(dst + off, src, len);
    }
    void scale_store_slice(uint8_t* dst, uint8_t* src, size_t off, size_t len,
                           const TowerTwiddle& tw, const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tail_tl == nullptr && use_planar_ && !has_gl8_) {
            kt_->tower_scale_planar(dst + off, src, tw, len);
            return;
        }
        kt_->tower_scale_planar(src, src, tw, len);
        store_slice(dst, src, off, len, tail_tl);
    }
    bool cmp_slice_planar_vs_wire(const uint8_t* planar_row,
                                  const uint8_t* wire_rec,
                                  size_t len,
                                  const shard_ec::ShardECKernelTable& sec,
                                  const ShardTailLayout* tail_tl = nullptr) const noexcept {
        if (tail_tl != nullptr) [[unlikely]] {
            alignas(64) uint8_t pkt[64];
            alignas(64) uint8_t wire_tail[64];
            std::memcpy(pkt, planar_row, size_t{64u});
            if (has_gl8_) kt_->affine_inplace(pkt, gl8_inv_, size_t{64u});
            if (!use_planar_) {
                alignas(64) uint8_t il_pkt[64];
                kt_->interleave_64B(il_pkt, pkt, size_t{64u});
                commit_tail_out(wire_tail, il_pkt, *tail_tl);
            } else {
                commit_tail_out(wire_tail, pkt, *tail_tl);
            }
            return sec.xor_cmp_or_reduce(wire_tail, wire_rec, tail_tl->tail_bytes) == 0u;
        }
        if (use_planar_ && !has_gl8_) {
            return sec.xor_cmp_or_reduce(planar_row, wire_rec, len) == 0u;
        }
        alignas(64) uint8_t tmp_a[256];
        alignas(64) uint8_t tmp_b[256];
        for (size_t pos = 0u; pos < len; pos += size_t{256u}) {
            const size_t slen = std::min<size_t>(size_t{256u}, len - pos);
            const uint8_t* cur = planar_row + pos;
            if (has_gl8_) {
                std::memcpy(tmp_a, cur, slen);
                kt_->affine_inplace(tmp_a, gl8_inv_, slen);
                cur = tmp_a;
            }
            if (!use_planar_) {
                kt_->interleave_64B(tmp_b, cur, slen);
                cur = tmp_b;
            }
            if (sec.xor_cmp_or_reduce(cur, wire_rec + pos, slen) != 0u) return false;
        }
        return true;
    }

    void fft_rec_sub(uint8_t* slab, uint32_t q, uint32_t shift,
                     size_t row_stride, size_t len, uint32_t out_lim) const noexcept {
        if (q == 0u || q > 16u || out_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw_[st][shift >> q];
        if (out_lim <= half) {
            for (uint32_t i = 0; i < half; ++i) {
                kt_->tower_scale_xor_planar(slab + static_cast<size_t>(i) * row_stride,
                                            slab + static_cast<size_t>(half + i) * row_stride, tw, len);
            }
            fft_rec_sub(slab, q - 1u, shift, row_stride, len, out_lim);
            return;
        }
        // For odd q > 8 (e.g. q = 15 in 43690+21846), peel one cheap subfield radix-2 stage
        // at the top so the subfield stages (st >= 8) and general stages (st <= 7) pair cleanly
        // into pure subfield R4 and pure general R4 without crossing the st=8 / st=7 boundary!
        if (q >= 2u && ((q & 1u) == 0u || q <= 8u)) {
            const uint32_t quarter = sz >> 2;
            const uint32_t st_lo = q - 2u;
            const TowerTwiddle& tw01 = stage_tw_[st_lo][shift >> (q - 1u)];
            const TowerTwiddle& tw23 = stage_tw_[st_lo][(shift + half) >> (q - 1u)];
            kt_->tower_r4_fwd_planar_batch(slab, quarter, row_stride, len, tw, tw01, tw23);
            if (q > 2u) {
                fft_rec_sub(slab, q - 2u, shift, row_stride, len, quarter);
                fft_rec_sub(slab + static_cast<size_t>(quarter) * row_stride, q - 2u,
                            shift + quarter, row_stride, len, quarter);
                const uint32_t rem_hi = out_lim - half;
                fft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 2u,
                            shift + half, row_stride, len, std::min(quarter, rem_hi));
                if (rem_hi > quarter) {
                    fft_rec_sub(slab + static_cast<size_t>(half + quarter) * row_stride, q - 2u,
                                shift + half + quarter, row_stride, len, rem_hi - quarter);
                }
            }
            return;
        }
        for (uint32_t i = 0; i < half; ++i) {
            kt_->tower_r2_fwd_planar(slab + static_cast<size_t>(i) * row_stride,
                                     slab + static_cast<size_t>(half + i) * row_stride, tw, len);
        }
        fft_rec_sub(slab, q - 1u, shift, row_stride, len, half);
        fft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 1u, shift + half,
                    row_stride, len, out_lim - half);
    }

    void ifft_rec_sub(uint8_t* slab, uint32_t q, uint32_t shift,
                      size_t row_stride, size_t len, uint32_t in_lim) const noexcept {
        if (q == 0u || q > 16u || in_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw_[st][shift >> q];
        if (in_lim <= half) {
            ifft_rec_sub(slab, q - 1u, shift, row_stride, len, in_lim);
            for (uint32_t i = 0; i < half; ++i) {
                kt_->tower_r2_inv_zero_hi_planar(slab + static_cast<size_t>(i) * row_stride,
                                                 slab + static_cast<size_t>(half + i) * row_stride, tw, len);
            }
            return;
        }
        if (q >= 2u && ((q & 1u) == 0u || q <= 8u)) {
            const uint32_t quarter = sz >> 2;
            if (in_lim > half + quarter) {
                if (q > 2u) {
                    ifft_rec_sub(slab, q - 2u, shift, row_stride, len, quarter);
                    ifft_rec_sub(slab + static_cast<size_t>(quarter) * row_stride, q - 2u,
                                 shift + quarter, row_stride, len, quarter);
                    ifft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 2u,
                                 shift + half, row_stride, len, quarter);
                    ifft_rec_sub(slab + static_cast<size_t>(half + quarter) * row_stride, q - 2u,
                                 shift + half + quarter, row_stride, len, in_lim - half - quarter);
                }
                const uint32_t st_lo = q - 2u;
                const TowerTwiddle& tw01 = stage_tw_[st_lo][shift >> (q - 1u)];
                const TowerTwiddle& tw23 = stage_tw_[st_lo][(shift + half) >> (q - 1u)];
                kt_->tower_r4_inv_planar_batch(slab, quarter, row_stride, len, tw, tw01, tw23);
                return;
            }
        }
        ifft_rec_sub(slab, q - 1u, shift, row_stride, len, half);
        ifft_rec_sub(slab + static_cast<size_t>(half) * row_stride, q - 1u, shift + half,
                     row_stride, len, in_lim - half);
        for (uint32_t i = 0; i < half; ++i) {
            kt_->tower_r2_inv_planar(slab + static_cast<size_t>(i) * row_stride,
                                     slab + static_cast<size_t>(half + i) * row_stride, tw, len);
        }
    }

    void formal_deriv_sub(uint8_t* slab, uint32_t n,
                          size_t row_stride, size_t len) const noexcept {
        if (n == 0u) return;
        if (n == 1u) {
            std::memset(slab, 0, len);
            return;
        }
        const uint32_t log_n = log2_pow2_u32(n);
        for (uint32_t r = 0; r < n; ++r) {
            uint8_t* dst = slab + static_cast<size_t>(r) * row_stride;
            std::memset(dst, 0, len);
            for (uint32_t j = 0; j < log_n; ++j) {
                const uint32_t bit = uint32_t{1} << j;
                if ((r & bit) == 0u) {
                    kt_->tower_scale_xor_planar(dst, slab + static_cast<size_t>(r | bit) * row_stride,
                                                deriv_tw_[j], len);
                }
            }
        }
    }

    void fft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t out_lim) const noexcept {
        fft_rec_sub(slab, q, shift, stride, stride, out_lim);
    }
    void ifft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t in_lim) const noexcept {
        ifft_rec_sub(slab, q, shift, stride, stride, in_lim);
    }
    void formal_deriv(uint8_t* slab, uint32_t n, size_t stride) const noexcept {
        formal_deriv_sub(slab, n, stride, stride);
    }

    template <typename TileFn>
    CHEETAH_NOINLINE CodecStatus run_tiles(size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool, TileFn&& fn) const {
        const size_t meta = meta_bytes();
        const size_t rows = slab_rows();
        size_t min_raw = 0u, min_sb = 0u, min_need = 0u;
        if (!checked_mul_sz(rows, size_t{64u}, min_raw) ||
            !checked_align64_sz(min_raw, min_sb) ||
            !checked_add_sz(meta, min_sb, min_need) ||
            ws.capacity_bytes() < min_need) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (!ws.data() || !is_aligned64_ptr(ws.data())) return CodecStatus::UnalignedBuffer;
        uint8_t* slab_base = ws.data() + meta;
        const size_t avail = ws.capacity_bytes() - meta;
        uint32_t nt = (pool && pool->num_threads() > 1u) ? pool->num_threads() : 1u;

        const size_t max_nt_fit = (min_sb > 0u) ? (avail / min_sb) : size_t{1u};
        if (max_nt_fit < static_cast<size_t>(nt)) {
            nt = static_cast<uint32_t>(std::max<size_t>(size_t{1u}, max_nt_fit));
        }
        const size_t bulk_bytes = shard_bytes & ~size_t{63u};
        const size_t tail_bytes = shard_bytes & size_t{63u};
        auto run_tail = [&]() {
            if (tail_bytes > 0u) [[unlikely]] {
                const ShardTailLayout tl = make_shard_tail_layout(tail_bytes, uint8_t{2u}, uint8_t{64u}, use_planar_);
                fn(slab_base, bulk_bytes, size_t{64u}, false, &tl);
            }
        };
        if (bulk_bytes == 0u) {
            run_tail();
            return CodecStatus::Ok;
        }
        const size_t max_slab_per_t = avail / static_cast<size_t>(nt);
        const size_t max_tile_budget = (rows > 0u) ? ((max_slab_per_t / rows) & ~size_t{63u}) : size_t{64u};
        size_t tile = std::min<size_t>(bulk_bytes, cache_tile_cap(nt));
        if (nt > 1u && bulk_bytes >= 128u) {
            size_t total_work = 0u;
            size_t desired_tiles = static_cast<size_t>(nt);
            if (checked_mul_sz(static_cast<size_t>(N_), bulk_bytes, total_work)) {
                constexpr size_t kMinWorkPerThread = 64u * 1024u;
                desired_tiles = std::min<size_t>(
                    static_cast<size_t>(nt),
                    std::max<size_t>(size_t{1u}, total_work / kMinWorkPerThread));
            }
            if (desired_tiles > 1u) {
                const size_t par_tile = std::max<size_t>(
                    size_t{64u}, (bulk_bytes / desired_tiles) & ~size_t{63u});
                if (tile > par_tile) tile = par_tile;
            }
        }
        if (tile > max_tile_budget) tile = std::max<size_t>(size_t{64u}, max_tile_budget);
        size_t raw_sb = 0u, sb = 0u;
        if (!checked_mul_sz(rows, tile, raw_sb) || !checked_align64_sz(raw_sb, sb) ||
            sb > max_slab_per_t) {
            tile = size_t{64u};
            sb = min_sb;
        }
        const size_t num_tiles = ceil_div_sz(bulk_bytes, tile);
        if (nt <= 1u || num_tiles <= 1u) {
            for (size_t t = 0; t < num_tiles; ++t) {
                const size_t off = t * tile;
                fn(slab_base, off, std::min(tile, bulk_bytes - off), false,
                   static_cast<const ShardTailLayout*>(nullptr));
            }
            run_tail();
            return CodecStatus::Ok;
        }
        if (!pool->dispatch_subset_chunks(
                num_tiles, nt, [&](uint32_t rank, size_t tb, size_t te) noexcept {
                    if (tb >= te) return;
                    uint8_t* slab = slab_base + static_cast<size_t>(rank) * sb;
                    for (size_t t = tb; t < te; ++t) {
                        const size_t off = t * tile;
                        fn(slab, off, std::min(tile, bulk_bytes - off), true,
                           static_cast<const ShardTailLayout*>(nullptr));
                    }
                })) {
            return CodecStatus::InternalError;
        }
        run_tail();
        return CodecStatus::Ok;
    }

    void apply_gf8_stages_inv_inplace(uint8_t* buf, uint32_t st_begin,
                                      uint32_t lo_shift, size_t cur_sub) const noexcept {
        const uint32_t T = block_;
        const uint32_t bdim = std::min<uint32_t>(block_dim_, 16u);
        const auto* r2b = kt_->r2b32;
        uint32_t st = st_begin;
        while (st < bdim && st < 16u) {
            const uint32_t rem = bdim - st;
            if (rem == 1u) {
                const uint32_t half = uint32_t{1} << st;
                const uint32_t gstep = half << 1u;
                const uint32_t num_g = T >> (st + 1u);
                const size_t half_bytes = static_cast<size_t>(half) * cur_sub;
                for (uint32_t g = 0u; g < num_g; ++g) {
                    const uint32_t glo = lo_shift + (g * gstep);
                    const uint8_t tw8 = stage_tw_[st][glo >> (st + 1u)].k0;
                    uint8_t* gx = buf + static_cast<size_t>(g * gstep) * cur_sub;
                    kt_->gf8_r2_inv(gx, gx + half_bytes, half_bytes, tw8);
                }
                st += 1u;
            } else if (rem >= 3u && rem != 4u && st <= 13u && r2b != nullptr &&
                       ((static_cast<size_t>(uint32_t{1} << st) * cur_sub) & size_t{127u}) == 0u) {
                const uint32_t eighth = uint32_t{1} << st;
                const uint32_t gstep = eighth << 3u;
                const uint32_t num_g = T >> (st + 3u);
                const size_t row_step = static_cast<size_t>(eighth) * cur_sub;
                for (uint32_t g = 0u; g < num_g; ++g) {
                    const uint32_t glo = lo_shift + (g * gstep);
                    const uint8_t tw7[7] = {
                        stage_tw_[st + 2u][glo >> (st + 3u)].k0,
                        stage_tw_[st + 1u][glo >> (st + 2u)].k0,
                        stage_tw_[st + 1u][(glo + 4u * eighth) >> (st + 2u)].k0,
                        stage_tw_[st][glo >> (st + 1u)].k0,
                        stage_tw_[st][(glo + 2u * eighth) >> (st + 1u)].k0,
                        stage_tw_[st][(glo + 4u * eighth) >> (st + 1u)].k0,
                        stage_tw_[st][(glo + 6u * eighth) >> (st + 1u)].k0,
                    };
                    r2b->sub_r8_inv(buf + static_cast<size_t>(g * gstep) * cur_sub, row_step, tw7, row_step);
                }
                st += 3u;
            } else {
                if (st >= 15u) break;
                const uint32_t quarter = uint32_t{1} << st;
                const uint32_t gstep = quarter << 2u;
                const uint32_t num_g = T >> (st + 2u);
                const size_t q_bytes = static_cast<size_t>(quarter) * cur_sub;
                for (uint32_t g = 0u; g < num_g; ++g) {
                    const uint32_t glo = lo_shift + (g * gstep);
                    const uint8_t tw02 = stage_tw_[st + 1u][glo >> (st + 2u)].k0;
                    const uint8_t tw01 = stage_tw_[st][glo >> (st + 1u)].k0;
                    const uint8_t tw23 = stage_tw_[st][(glo + (quarter << 1u)) >> (st + 1u)].k0;
                    uint8_t* p0 = buf + static_cast<size_t>(g * gstep) * cur_sub;
                    kt_->gf8_r4_inv(p0, p0 + q_bytes, p0 + 2u * q_bytes, p0 + 3u * q_bytes,
                                    q_bytes, tw02, tw01, tw23);
                }
                st += 2u;
            }
        }
    }

    void apply_gf8_stages_inv_xor_acc(uint8_t* hi_buf, uint8_t* leaf_buf, uint32_t st_begin,
                                      uint32_t lo_shift, size_t cur_sub) const noexcept {
        const uint32_t T = block_;
        const uint32_t bdim = std::min<uint32_t>(block_dim_, 16u);
        const auto* r2b = kt_->r2b32;
        if (st_begin >= bdim) {
            kt_->xor_buf(hi_buf, leaf_buf, static_cast<size_t>(T) * cur_sub);
            return;
        }
        uint32_t st = st_begin;
        while (st < bdim && st < 16u) {
            const uint32_t rem = bdim - st;
            if (rem == 1u) {
                const uint32_t half = uint32_t{1} << st;
                const size_t half_bytes = static_cast<size_t>(half) * cur_sub;
                const uint8_t tw8 = stage_tw_[st][lo_shift >> (st + 1u)].k0;
                if (r2b != nullptr && (half_bytes & size_t{127u}) == 0u) {
                    r2b->tower16_r2_inv_xor_acc(hi_buf, hi_buf + half_bytes,
                                                leaf_buf, leaf_buf + half_bytes,
                                                make_tower_twiddle(tw8, alpha_), half_bytes);
                } else {
                    kt_->gf8_r2_inv(leaf_buf, leaf_buf + half_bytes, half_bytes, tw8);
                    kt_->xor_buf(hi_buf, leaf_buf, static_cast<size_t>(T) * cur_sub);
                }
                return;
            }
            if (rem == 2u && st <= 14u) {
                const uint32_t quarter = uint32_t{1} << st;
                const size_t row_step = static_cast<size_t>(quarter) * cur_sub;
                const uint8_t tw02 = stage_tw_[st + 1u][lo_shift >> (st + 2u)].k0;
                const uint8_t tw01 = stage_tw_[st][lo_shift >> (st + 1u)].k0;
                const uint8_t tw23 = stage_tw_[st][(lo_shift + (quarter << 1u)) >> (st + 1u)].k0;
                if (r2b != nullptr && (row_step & size_t{127u}) == 0u) {
                    r2b->sub_r4_inv_xor_acc(hi_buf, leaf_buf, row_step, tw02, tw01, tw23, row_step);
                } else {
                    kt_->gf8_r4_inv(leaf_buf, leaf_buf + row_step,
                                    leaf_buf + 2u * row_step, leaf_buf + 3u * row_step,
                                    row_step, tw02, tw01, tw23);
                    kt_->xor_buf(hi_buf, leaf_buf, static_cast<size_t>(T) * cur_sub);
                }
                return;
            }
            if (rem == 3u && st <= 13u) {
                const uint32_t eighth = uint32_t{1} << st;
                const size_t row_step = static_cast<size_t>(eighth) * cur_sub;
                if (r2b != nullptr && (row_step & size_t{127u}) == 0u) {
                    const uint8_t tw7[7] = {
                        stage_tw_[st + 2u][lo_shift >> (st + 3u)].k0,
                        stage_tw_[st + 1u][lo_shift >> (st + 2u)].k0,
                        stage_tw_[st + 1u][(lo_shift + 4u * eighth) >> (st + 2u)].k0,
                        stage_tw_[st][lo_shift >> (st + 1u)].k0,
                        stage_tw_[st][(lo_shift + 2u * eighth) >> (st + 1u)].k0,
                        stage_tw_[st][(lo_shift + 4u * eighth) >> (st + 1u)].k0,
                        stage_tw_[st][(lo_shift + 6u * eighth) >> (st + 1u)].k0,
                    };
                    r2b->sub_r8_inv_xor_acc(hi_buf, leaf_buf, row_step, tw7, row_step);
                    return;
                }
            }
            // Intermediate stages (rem >= 4 or fallback): run 2 stages in-place on leaf_buf.
            if (st >= 15u) break;
            const uint32_t quarter = uint32_t{1} << st;
            const uint32_t gstep = quarter << 2u;
            const uint32_t num_g = T >> (st + 2u);
            const size_t q_bytes = static_cast<size_t>(quarter) * cur_sub;
            for (uint32_t g = 0u; g < num_g; ++g) {
                const uint32_t glo = lo_shift + (g * gstep);
                const uint8_t tw02 = stage_tw_[st + 1u][glo >> (st + 2u)].k0;
                const uint8_t tw01 = stage_tw_[st][glo >> (st + 1u)].k0;
                const uint8_t tw23 = stage_tw_[st][(glo + (quarter << 1u)) >> (st + 1u)].k0;
                uint8_t* p0 = leaf_buf + static_cast<size_t>(g * gstep) * cur_sub;
                kt_->gf8_r4_inv(p0, p0 + q_bytes, p0 + 2u * q_bytes, p0 + 3u * q_bytes,
                                q_bytes, tw02, tw01, tw23);
            }
            st += 2u;
        }
    }

    void apply_ds_shear_inplace(uint8_t* hi_buf, uint32_t ds_st_begin,
                                uint32_t hi_shift, size_t cur_sub) const noexcept {
        if (hi_shift == 0u) return;
        const uint32_t T = block_;
        const uint16_t hi_pt = subspace_pt_[hi_shift];
        for (uint32_t st = ds_st_begin; st < block_dim_; ++st) {
            const uint16_t raw_hi = eval_s_bar(st, hi_pt);
            if (raw_hi == 0u) continue;
            const TowerTwiddle tw_hi = make_tower_twiddle(raw_hi, alpha_);
            const uint32_t half = uint32_t{1} << st;
            const uint32_t gstep = half << 1u;
            const uint32_t num_g = T >> (st + 1u);
            const size_t half_bytes = static_cast<size_t>(half) * cur_sub;
            for (uint32_t g = 0u; g < num_g; ++g) {
                uint8_t* gx = hi_buf + static_cast<size_t>(g * gstep) * cur_sub;
                kt_->tower_scale_xor_planar(gx, gx + half_bytes, tw_hi, half_bytes);
            }
        }
    }

    template <typename PtrSlice>
    bool accumulate_bulk_deferred_shear(uint8_t* acc, uint8_t* tmp,
                                        const PtrSlice& data_shards,
                                        size_t src_off,
                                        const uint8_t* bulk_erased,
                                        size_t len,
                                        uint32_t ds_st_begin,
                                        uint32_t ds_grp_bits) const noexcept {
        const uint32_t T = block_;
        const uint32_t grp_span = uint32_t{1} << ds_grp_bits;
        const uint32_t num_data_blks = (bulk_k_ + T - 1u) / T;
        const uint32_t end_shift = T + num_data_blks * T;
        const bool can_ptr_r4 = (ds_st_begin == 0u && kt_->gf8_r4_inv_from_ptrs != nullptr);

        auto process_block = [&](uint8_t* hi_buf, uint8_t* leaf_buf, bool& hi_has_data,
                                 uint32_t bshift, uint32_t in_lim,
                                 size_t sub_off, size_t cur_sub) noexcept {
            const uint32_t pos = bshift - T;
            const uint32_t lo_shift = bshift & (grp_span - 1u);
            if (can_ptr_r4) {
                uint8_t* work = hi_has_data ? leaf_buf : hi_buf;
                for (uint32_t g = 0u; g < T; g += 4u) {
                    const uint8_t* s4[4] = {nullptr, nullptr, nullptr, nullptr};
                    bool any = false;
                    for (uint32_t j = 0u; j < 4u; ++j) {
                        const uint32_t idx = g + j;
                        if (idx < in_lim && (!bulk_erased || !bulk_erased[pos + idx])) {
                            const uint8_t* p = data_shards[pos + idx];
                            if (p != nullptr) { s4[j] = p; any = true; }
                        }
                    }
                    uint8_t* dst = work + static_cast<size_t>(g) * cur_sub;
                    if (!any) {
                        std::memset(dst, 0, size_t{4u} * cur_sub);
                    } else {
                        const uint32_t glo = lo_shift + g;
                        const uint8_t tw02 = stage_tw_[1u][glo >> 2u].k0;
                        const uint8_t tw01 = stage_tw_[0u][glo >> 1u].k0;
                        const uint8_t tw23 = stage_tw_[0u][(glo + 2u) >> 1u].k0;
                        kt_->gf8_r4_inv_from_ptrs(dst, cur_sub, s4, src_off + sub_off, cur_sub,
                                                  tw02, tw01, tw23);
                    }
                }
                if (block_dim_ == 2u) {
                    if (hi_has_data) kt_->xor_buf(hi_buf, leaf_buf, static_cast<size_t>(T) * cur_sub);
                } else if (!hi_has_data) {
                    apply_gf8_stages_inv_inplace(hi_buf, 2u, lo_shift, cur_sub);
                } else {
                    apply_gf8_stages_inv_xor_acc(hi_buf, leaf_buf, 2u, lo_shift, cur_sub);
                }
                hi_has_data = true;
                return;
            }
            uint8_t* work = hi_has_data ? leaf_buf : hi_buf;
            for (uint32_t i = 0u; i < T; ++i) {
                const uint8_t* src = (i < in_lim && (!bulk_erased || !bulk_erased[pos + i]))
                                         ? data_shards[pos + i]
                                         : nullptr;
                uint8_t* dst_r = work + static_cast<size_t>(i) * cur_sub;
                if (src) std::memcpy(dst_r, src + src_off + sub_off, cur_sub);
                else std::memset(dst_r, 0, cur_sub);
            }
            if (ds_st_begin > 0u) {
                const uint32_t sub_sz = uint32_t{1} << ds_st_begin;
                const uint32_t sub_cnt = T >> ds_st_begin;
                for (uint32_t g = 0u; g < sub_cnt; ++g) {
                    const uint32_t row0 = g << ds_st_begin;
                    if (row0 >= in_lim) break;
                    const uint32_t sub_lim = std::min(sub_sz, in_lim - row0);
                    ifft_rec_sub(work + static_cast<size_t>(row0) * cur_sub,
                                 ds_st_begin, bshift + row0, cur_sub, cur_sub, sub_lim);
                }
            }
            if (!hi_has_data) {
                apply_gf8_stages_inv_inplace(hi_buf, ds_st_begin, lo_shift, cur_sub);
                hi_has_data = true;
            } else {
                apply_gf8_stages_inv_xor_acc(hi_buf, leaf_buf, ds_st_begin, lo_shift, cur_sub);
            }
        };

        bool acc_init = false;
        for (uint32_t hi_shift = 0u; hi_shift < end_shift; hi_shift += grp_span) {
            const uint32_t blk_beg = std::max<uint32_t>(T, hi_shift);
            const uint32_t blk_end = std::min<uint32_t>(end_shift, hi_shift + grp_span);
            uint32_t blk_in_lim[64];
            uint32_t active_cnt = 0u;
            uint32_t first_active_gi = 0u;
            const uint32_t g_cnt = (blk_end - blk_beg) / T;
            for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                const uint32_t pos = (blk_beg + gi * T) - T;
                const uint32_t take = std::min(T, bulk_k_ - pos);
                uint32_t in_lim = 0u;
                for (uint32_t i = 0u; i < take; ++i) {
                    if ((!bulk_erased || !bulk_erased[pos + i]) && data_shards[pos + i] != nullptr) {
                        in_lim = i + 1u;
                    }
                }
                blk_in_lim[gi] = in_lim;
                if (in_lim > 0u) {
                    if (active_cnt == 0u) first_active_gi = gi;
                    ++active_cnt;
                }
            }
            if (active_cnt == 0u) continue;

            if (!acc_init) {
                // Fast Case 1: `acc` is free -> accumulate FULL `len` directly into `acc` (0 copy, 0 split!).
                bool hi_has_data = false;
                for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                    if (blk_in_lim[gi] == 0u) continue;
                    process_block(acc, tmp, hi_has_data, blk_beg + gi * T, blk_in_lim[gi], 0u, len);
                }
                apply_ds_shear_inplace(acc, ds_st_begin, hi_shift, len);
                acc_init = true;
            } else if (active_cnt == 1u) {
                // Fast Case 2: Single active block -> transform FULL `len` in `tmp`, shear, XOR into `acc`!
                bool hi_has_data = false;
                process_block(tmp, tmp, hi_has_data, blk_beg + first_active_gi * T,
                              blk_in_lim[first_active_gi], 0u, len);
                apply_ds_shear_inplace(tmp, ds_st_begin, hi_shift, len);
                kt_->xor_buf(acc, tmp, static_cast<size_t>(T) * len);
            } else if (len >= 128u) {
                // Fast Case 3: Multi-block non-zero group -> split `tmp` into `leaf_buf` + `hi_buf` (+0 B WS!).
                const size_t sub_cap = (len >> 1u) & ~size_t{63u};
                for (size_t sub_off = 0u; sub_off < len; sub_off += sub_cap) {
                    const size_t cur_sub = std::min(sub_cap, len - sub_off);
                    uint8_t* leaf_buf = tmp;
                    uint8_t* hi_buf = tmp + static_cast<size_t>(T) * cur_sub;
                    bool hi_has_data = false;
                    for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                        if (blk_in_lim[gi] == 0u) continue;
                        process_block(hi_buf, leaf_buf, hi_has_data, blk_beg + gi * T,
                                      blk_in_lim[gi], sub_off, cur_sub);
                    }
                    apply_ds_shear_inplace(hi_buf, ds_st_begin, hi_shift, cur_sub);
                    for (uint32_t r = 0u; r < T; ++r) {
                        kt_->xor_buf(acc + static_cast<size_t>(r) * len + sub_off,
                                     hi_buf + static_cast<size_t>(r) * cur_sub, cur_sub);
                    }
                }
            } else {
                // 64B single-packet multi-block group: per-block transform + shear into `acc`.
                for (uint32_t gi = 0u; gi < g_cnt; ++gi) {
                    if (blk_in_lim[gi] == 0u) continue;
                    bool hi_has_data = false;
                    process_block(tmp, tmp, hi_has_data, blk_beg + gi * T, blk_in_lim[gi], 0u, len);
                    apply_ds_shear_inplace(tmp, ds_st_begin, hi_shift, len);
                    kt_->xor_buf(acc, tmp, static_cast<size_t>(T) * len);
                }
            }
        }
        return acc_init;
    }

    bool fft_zero_shift_to_ptrs(uint8_t* acc, uint8_t* const* parity_shards,
                                const uint8_t* write_mask, uint32_t max_out,
                                size_t off, size_t len, bool seq_store) const noexcept {
        if (!use_planar_ || has_gl8_ || !pure_gf8_st0_lo256_ ||
            block_dim_ < 2u || block_dim_ > 7u ||
            kt_->gf8_r4_fwd_to_ptrs == nullptr) {
            return false;
        }
        const uint32_t T = block_;
        const auto* r2b = kt_->r2b32;
        uint32_t st_top = std::min<uint32_t>(block_dim_, 7u);
        while (st_top > 2u && st_top <= 7u) {
            const uint32_t rem = st_top - 2u;
            if (rem >= 3u && rem != 4u && r2b != nullptr &&
                ((static_cast<size_t>(uint32_t{1} << (st_top - 3u)) * len) & size_t{127u}) == 0u) {
                const uint32_t st = st_top - 3u;
                const uint32_t eighth = uint32_t{1} << st;
                const uint32_t gstep = eighth << 3u;
                const uint32_t num_g = T >> (st + 3u);
                const size_t row_step = static_cast<size_t>(eighth) * len;
                for (uint32_t g = 0u; g < num_g; ++g) {
                    const uint32_t glo = g * gstep;
                    const uint8_t tw7[7] = {
                        stage_tw_[st + 2u][glo >> (st + 3u)].k0,
                        stage_tw_[st + 1u][glo >> (st + 2u)].k0,
                        stage_tw_[st + 1u][(glo + 4u * eighth) >> (st + 2u)].k0,
                        stage_tw_[st][glo >> (st + 1u)].k0,
                        stage_tw_[st][(glo + 2u * eighth) >> (st + 1u)].k0,
                        stage_tw_[st][(glo + 4u * eighth) >> (st + 1u)].k0,
                        stage_tw_[st][(glo + 6u * eighth) >> (st + 1u)].k0,
                    };
                    r2b->sub_r8_fwd(acc + static_cast<size_t>(glo) * len, row_step, tw7, row_step);
                }
                st_top -= 3u;
            } else if (rem >= 2u) {
                const uint32_t st = st_top - 2u;
                const uint32_t quarter = uint32_t{1} << st;
                const uint32_t gstep = quarter << 2u;
                const uint32_t num_g = T >> (st + 2u);
                const size_t q_bytes = static_cast<size_t>(quarter) * len;
                for (uint32_t g = 0u; g < num_g; ++g) {
                    const uint32_t glo = g * gstep;
                    const uint8_t tw02 = stage_tw_[st + 1u][glo >> (st + 2u)].k0;
                    const uint8_t tw01 = stage_tw_[st][glo >> (st + 1u)].k0;
                    const uint8_t tw23 = stage_tw_[st][(glo + (quarter << 1u)) >> (st + 1u)].k0;
                    uint8_t* p0 = acc + static_cast<size_t>(glo) * len;
                    kt_->gf8_r4_fwd(p0, p0 + q_bytes, p0 + 2u * q_bytes, p0 + 3u * q_bytes,
                                    q_bytes, tw02, tw01, tw23);
                }
                st_top -= 2u;
            } else {
                const uint32_t st = st_top - 1u;
                const uint32_t half = uint32_t{1} << st;
                const uint32_t gstep = half << 1u;
                const uint32_t num_g = T >> (st + 1u);
                const size_t half_bytes = static_cast<size_t>(half) * len;
                for (uint32_t g = 0u; g < num_g; ++g) {
                    const uint32_t glo = g * gstep;
                    const uint8_t tw8 = stage_tw_[st][glo >> (st + 1u)].k0;
                    uint8_t* gx = acc + static_cast<size_t>(glo) * len;
                    kt_->gf8_r2_fwd(gx, gx + half_bytes, half_bytes, tw8);
                }
                st_top -= 1u;
            }
        }
        // Final stages 1 and 0: under MT egress (`seq_store`), run in-place inside L1d and
        // stream 1 contiguous parity shard at a time via memcpy to eliminate partial-cacheline
        // cross-CCD write contention and 4K-aliased interleaved stores across d[0..3].
        for (uint32_t g = 0u; g < T; g += 4u) {
            if (g >= max_out) break;
            uint8_t* d4[4] = {nullptr, nullptr, nullptr, nullptr};
            bool any = false;
            for (uint32_t j = 0u; j < 4u; ++j) {
                const uint32_t r = g + j;
                if (r < max_out && (!write_mask || write_mask[r])) {
                    d4[j] = parity_shards[r];
                    any = true;
                }
            }
            if (!any) continue;
            const uint8_t tw02 = stage_tw_[1u][g >> 2u].k0;
            const uint8_t tw01 = stage_tw_[0u][g >> 1u].k0;
            const uint8_t tw23 = stage_tw_[0u][(g + 2u) >> 1u].k0;
            uint8_t* base = acc + static_cast<size_t>(g) * len;
            if (seq_store) {
                kt_->gf8_r4_fwd(base, base + len, base + 2u * len, base + 3u * len,
                                len, tw02, tw01, tw23);
                for (uint32_t j = 0u; j < 4u; ++j) {
                    if (d4[j]) std::memcpy(d4[j] + off, base + static_cast<size_t>(j) * len, len);
                }
            } else {
                kt_->gf8_r4_fwd_to_ptrs(d4, off, base, len, len, tw02, tw01, tw23);
            }
        }
        return true;
    }

    template <typename PtrSlice>
    CodecStatus encode_internal_t(PtrSlice data_shards,
                                  size_t data_base_off,
                                  uint8_t* const* parity_shards,
                                  const uint8_t* write_mask,
                                  size_t shard_bytes,
                                  CodecWorkspace& ws,
                                  PinnedThreadPool* pool) const {
        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            if (write_mask && write_mask[0] == 0) return CodecStatus::Ok;
            if (!run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                const size_t src_off = data_base_off + off;
                bool first = true;
                for (uint32_t j = 0u; j < K_; ++j) {
                    const uint8_t* src = data_shards[j];
                    if (!src) continue;
                    if (first) {
                        std::memcpy(parity_shards[0] + off, src + src_off, len);
                        first = false;
                    } else {
                        kt_->xor_buf(parity_shards[0] + off, src + src_off, len);
                    }
                }
                if (first) std::memset(parity_shards[0] + off, 0, len);
            })) {
                return CodecStatus::InternalError;
            }
            return CodecStatus::Ok;
        }
        if (profile_ == PortableProfile::HighRate) {
            uint32_t max_out = M_;
            if (write_mask) {
                max_out = 0;
                for (uint32_t r = 0; r < M_; ++r) if (write_mask[r]) max_out = r + 1u;
                if (max_out == 0u) return CodecStatus::Ok;
            }
            const uint32_t T = block_;
            // Bounded q <= 128 deferred-shear eligibility (C-3c; strictly block_dim_ in [2..7]).
            uint32_t ds_st_begin = 0u;
            uint32_t ds_grp_bits = 8u;
            bool ds_eligible = !has_spillover_ && use_planar_ && !has_gl8_ &&
                               (block_dim_ >= 2u && block_dim_ <= 7u) && (bulk_k_ >= 2u * T);
            if (ds_eligible) {
                if (block_dim_ <= 5u) {
                    ds_st_begin = 0u;
                    ds_grp_bits = 8u;
                    ds_eligible = pure_gf8_st0_lo256_;
                } else if (block_dim_ == 6u) {
                    ds_st_begin = 1u;
                    ds_grp_bits = 9u;
                    ds_eligible = pure_gf8_st1_lo512_;
                } else {
                    ds_st_begin = 2u;
                    ds_grp_bits = 10u;
                    ds_eligible = pure_gf8_st2_lo1024_;
                }
            }
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len, bool is_parallel, const ShardTailLayout* tail_tl) {
                const size_t src_off = data_base_off + off;
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                if (ds_eligible && tail_tl == nullptr) {
                    const bool acc_init = accumulate_bulk_deferred_shear(
                        acc, tmp, data_shards, src_off, nullptr, len, ds_st_begin, ds_grp_bits);
                    if (!acc_init) {
                        for (uint32_t r = 0u; r < max_out; ++r) {
                            if (!write_mask || write_mask[r]) std::memset(parity_shards[r] + off, 0, len);
                        }
                        return;
                    }
                    if (!fft_zero_shift_to_ptrs(acc, parity_shards, write_mask, max_out, off, len,
                                                is_parallel)) {
                        fft_rec(acc, block_dim_, 0u, len, max_out);
                        for (uint32_t r = 0u; r < max_out; ++r) {
                            if (!write_mask || write_mask[r]) {
                                store_slice(parity_shards[r], acc + static_cast<size_t>(r) * len, off, len);
                            }
                        }
                    }
                    return;
                }
                bool init = false;
                uint32_t pos = 0, shift = T;
                while (pos < bulk_k_) {
                    const uint32_t take = std::min(T, bulk_k_ - pos);
                    uint32_t in_lim = 0u;
                    for (uint32_t i = 0u; i < take; ++i) {
                        if (data_shards[pos + i] != nullptr) in_lim = i + 1u;
                    }
                    if (in_lim > 0u) {
                        uint8_t* dst = init ? tmp : acc;
                        for (uint32_t i = 0u; i < T; ++i) {
                            const uint8_t* src = (i < in_lim) ? data_shards[pos + i] : nullptr;
                            if (src) load_slice(dst + static_cast<size_t>(i) * len, src, src_off, len, tail_tl);
                            else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                        }
                        ifft_rec(dst, block_dim_, shift, len, in_lim);
                        if (init) {
                            for (uint32_t i = 0u; i < T; ++i) {
                                kt_->xor_buf(acc + static_cast<size_t>(i) * len,
                                             tmp + static_cast<size_t>(i) * len, len);
                            }
                        } else {
                            init = true;
                        }
                    }
                    pos += take;
                    shift += T;
                }
                if (!init) std::memset(acc, 0, static_cast<size_t>(T) * len);
                if (!has_spillover_) {
                    fft_rec(acc, block_dim_, 0u, len, max_out);
                    for (uint32_t r = 0; r < max_out; ++r) {
                        if (!write_mask || write_mask[r]) {
                            store_slice(parity_shards[r], acc + static_cast<size_t>(r) * len, off, len, tail_tl);
                        }
                    }
                } else {
                    fft_rec(acc, block_dim_, 0u, len, T);
                    for (uint32_t j = 0; j < spill_; ++j) {
                        const uint8_t* sp = data_shards[bulk_k_ + j];
                        if (sp) {
                            load_slice(tmp, sp, src_off, len, tail_tl);
                            kt_->xor_buf(acc + static_cast<size_t>(M_ + j) * len, tmp, len);
                        }
                    }
                    if (spill_use_cauchy_) {
                        for (uint32_t i = 0; i < max_out; ++i) {
                            if (write_mask && !write_mask[i]) continue;
                            uint8_t* dst = acc + static_cast<size_t>(i) * len;
                            const TowerTwiddle* crow =
                                spill_cauchy_tw_.data() + static_cast<size_t>(i) * spill_d_;
                            for (uint32_t j = 0; j < spill_d_; ++j) {
                                kt_->tower_scale_xor_planar(
                                    dst, acc + static_cast<size_t>(M_ + j) * len, crow[j], len);
                            }
                            store_slice(parity_shards[i], dst, off, len, tail_tl);
                        }
                    } else {
                        std::memset(tmp, 0, static_cast<size_t>(M_) * len);
                        for (uint32_t j = 0; j < spill_d_; ++j) {
                            kt_->tower_scale_planar(tmp + static_cast<size_t>(M_ + j) * len,
                                                    acc + static_cast<size_t>(M_ + j) * len,
                                                    mini_lam_surv_tw_[j], len);
                        }
                        ifft_rec(tmp, block_dim_, 0u, len, T);
                        formal_deriv(tmp, T, len);
                        fft_rec(tmp, block_dim_, 0u, len, max_out);
                        for (uint32_t i = 0; i < max_out; ++i) {
                            if (write_mask && !write_mask[i]) continue;
                            uint8_t* dst = acc + static_cast<size_t>(i) * len;
                            kt_->tower_scale_xor_planar(dst, tmp + static_cast<size_t>(i) * len,
                                                        mini_inv_lam_d_tw_[i], len);
                            store_slice(parity_shards[i], dst, off, len, tail_tl);
                        }
                    }
                }
            });
        }
        // LowRate (Zero-Spillover & Spillover)
        const uint32_t P = block_;
        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len, bool, const ShardTailLayout* tail_tl) {
            const size_t src_off = data_base_off + off;
            uint8_t* coeffs = slab;
            uint8_t* ev = slab + static_cast<size_t>(P) * len;
            uint32_t in_lim = 0u;
            for (uint32_t i = 0u; i < K_; ++i) {
                const uint8_t* src = data_shards[i];
                if (src) {
                    load_slice(coeffs + static_cast<size_t>(i) * len, src, src_off, len, tail_tl);
                    in_lim = i + 1u;
                } else {
                    std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                }
            }
            if (!has_spillover_) {
                for (uint32_t i = K_; i < P; ++i) {
                    std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(coeffs, block_dim_, 0u, len, in_lim);
            } else {
                if (in_lim == 0u) {
                    std::memset(coeffs + static_cast<size_t>(K_) * len, 0,
                                static_cast<size_t>(spill_d_) * len);
                } else if (spill_use_cauchy_) {
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        uint8_t* dst = coeffs + static_cast<size_t>(K_ + j) * len;
                        const TowerTwiddle* crow =
                            spill_cauchy_tw_.data() + static_cast<size_t>(j) * K_;
                        kt_->tower_scale_planar(dst, coeffs, crow[0], len);
                        for (uint32_t i = 1u; i < in_lim; ++i) {
                            if (data_shards[i] != nullptr) {
                                kt_->tower_scale_xor_planar(dst, coeffs + static_cast<size_t>(i) * len,
                                                            crow[i], len);
                            }
                        }
                    }
                } else {
                    for (uint32_t i = 0u; i < in_lim; ++i) {
                        if (data_shards[i] != nullptr) {
                            kt_->tower_scale_planar(ev + static_cast<size_t>(i) * len,
                                                    coeffs + static_cast<size_t>(i) * len,
                                                    mini_lam_surv_tw_[i], len);
                        } else {
                            std::memset(ev + static_cast<size_t>(i) * len, 0, len);
                        }
                    }
                    if (in_lim < P) {
                        std::memset(ev + static_cast<size_t>(in_lim) * len, 0,
                                    static_cast<size_t>(P - in_lim) * len);
                    }
                    ifft_rec(ev, block_dim_, 0u, len, in_lim);
                    formal_deriv(ev, P, len);
                    fft_rec(ev, block_dim_, 0u, len, P);
                    for (uint32_t j = 0; j < spill_d_; ++j) {
                        kt_->tower_scale_planar(coeffs + static_cast<size_t>(K_ + j) * len,
                                                ev + static_cast<size_t>(K_ + j) * len,
                                                mini_inv_lam_d_tw_[j], len);
                    }
                }
                for (uint32_t s = 0; s < spill_; ++s) {
                    const uint32_t pidx = bulk_r_ + s;
                    if (!write_mask || write_mask[pidx]) {
                        uint8_t* src_row = coeffs + static_cast<size_t>(K_ + s) * len;
                        if (has_gl8_) {
                            std::memcpy(ev, src_row, len);
                            store_slice(parity_shards[pidx], ev, off, len, tail_tl);
                        } else {
                            store_slice(parity_shards[pidx], src_row, off, len, tail_tl);
                        }
                    }
                }
                ifft_rec(coeffs, block_dim_, 0u, len, (in_lim == 0u) ? 0u : P);
            }
            uint32_t p_done = 0, shift = P;
            while (p_done < bulk_r_) {
                const uint32_t take = std::min(P, bulk_r_ - p_done);
                uint32_t blk_out = take;
                if (write_mask) {
                    blk_out = 0;
                    for (uint32_t i = 0; i < take; ++i) if (write_mask[p_done + i]) blk_out = i + 1u;
                }
                if (blk_out > 0u) {
                    if (in_lim == 0u) {
                        const size_t zbytes = (tail_tl != nullptr) ? static_cast<size_t>(tail_tl->tail_bytes) : len;
                        for (uint32_t i = 0; i < blk_out; ++i) {
                            if (!write_mask || write_mask[p_done + i]) {
                                std::memset(parity_shards[p_done + i] + off, 0, zbytes);
                            }
                        }
                    } else {
                        std::memcpy(ev, coeffs, static_cast<size_t>(P) * len);
                        fft_rec(ev, block_dim_, shift, len, blk_out);
                        for (uint32_t i = 0; i < blk_out; ++i) {
                            if (!write_mask || write_mask[p_done + i]) {
                                store_slice(parity_shards[p_done + i], ev + static_cast<size_t>(i) * len, off, len, tail_tl);
                            }
                        }
                    }
                }
                p_done += take;
                shift += P;
            }
        });
    }

    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& ws,
                                PinnedThreadPool* pool) const {
        return encode_internal_t(data_shards, size_t{0u}, parity_shards, write_mask,
                                 shard_bytes, ws, pool);
    }

    CodecStatus decode_high_alg5(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t ep_cnt,
                                 size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                 DecodeMode mode) const {
        if (ws.capacity_bytes() < meta_bytes() + align64(slab_rows() * 64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (!ws.data() || !is_aligned64_ptr(ws.data())) {
            return CodecStatus::UnalignedBuffer;
        }

        if (!has_spillover_ && !has_gl8_ && use_planar_ && log_exp_ != nullptr &&
            !subspace_pt_.empty() && M_ >= 32u && K_ >= 96u && block_ >= 32u &&
            kt_ && kt_->quotient_strip_gf8 != nullptr &&
            kt_->quotient_strip_tower_planar != nullptr) {
            uint32_t ed_cnt = 0u;
            for (uint32_t j = 0u; j < K_ && ed_cnt <= 5u; ++j) {
                if (erased_mask[j] != 0u) ++ed_cnt;
            }
            if (ed_cnt >= 1u && ed_cnt <= quotient_repair::kMaxQuotientTargets) {
                const uint32_t max_e =
                    (mode == DecodeMode::RecoverAllErased &&
                     (ed_cnt + ep_cnt) <= quotient_repair::kMaxQuotientTargets)
                        ? (ed_cnt + ep_cnt)
                        : ed_cnt;
                const uint32_t qd =
                    quotient_repair::choose_quotient_fiber_dim(K_, M_, block_, n_dim_, max_e);
                if (qd >= 3u) {
                    quotient_repair::QuotientScratchBuffers qbuf{};
                    quotient_repair::QuotientScheduleView qv{};
                    if (quotient_repair::carve_quotient_workspace(
                            ws.data(), ws.capacity_bytes(), K_, 1u << qd, /*need_tw16=*/true,
                            qbuf) &&
                        quotient_repair::build_quotient_schedule_gf16(
                            K_, M_, block_, n_par_, n_dim_, block_dim_, erased_mask, ed_cnt,
                            ep_cnt, mode == DecodeMode::RecoverAllErased, /*max_batch_ptrs=*/16u,
                            subspace_pt_.data(), log_exp_->log_tbl.data(),
                            log_exp_->exp_tbl.data(), alpha_, qbuf, qv)) {
                        PinnedThreadPool* eff_pool =
                            (cfg_.parallel_strategy == ParallelStrategy::SingleThread) ? nullptr
                                                                                       : pool;
                        if (!run_stripe_parallel(shard_bytes, eff_pool, [&](size_t roff, size_t rlen) {
                                uint8_t* dsts[4] = {
                                    shards[qv.target_slots[0]],
                                    (qv.e_target > 1u) ? shards[qv.target_slots[1]] : nullptr,
                                    (qv.e_target > 2u) ? shards[qv.target_slots[2]] : nullptr,
                                    (qv.e_target > 3u) ? shards[qv.target_slots[3]] : nullptr,
                                };
                                const uint8_t* const* s_ro = shards;
                                const size_t bulk = rlen & ~size_t{63u};
                                constexpr size_t kQStrip = 4096u;
                                for (size_t sub = 0u; sub < bulk; sub += kQStrip) {
                                    const size_t slen = std::min<size_t>(kQStrip, bulk - sub);
                                    if (qv.all_byte) {
                                        kt_->quotient_strip_gf8(
                                            dsts, qv.e_target, s_ro, qv.dirty_slots, qv.dirty_off,
                                            qv.dirty_cnt, qv.clean_slots, qv.batch_off,
                                            qv.batch_cnt, qv.q_byte_col4, qv.num_batches,
                                            roff + sub, slen);
                                    } else {
                                        kt_->quotient_strip_tower_planar(
                                            dsts, qv.e_target, s_ro, qv.dirty_slots, qv.dirty_off,
                                            qv.dirty_cnt, qv.clean_slots, qv.batch_off,
                                            qv.batch_cnt, qv.q_tw_col4, qv.num_batches,
                                            roff + sub, slen);
                                    }
                                }
                                if (const size_t tlen = rlen & size_t{63u}; tlen > 0u) {
                                    const size_t toff = roff + bulk;
                                    const ShardTailLayout tl = make_shard_tail_layout(
                                        tlen, uint8_t{2u}, uint8_t{64u}, use_planar_);
                                    alignas(64) uint8_t dst_pkts[4][64]{};
                                    alignas(64) uint8_t raw_tail[64];
                                    alignas(64) uint8_t f_pkt[64];
                                    for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
                                        const uint32_t dcnt = qv.dirty_cnt[ei];
                                        if (dcnt == 0u) continue;
                                        const uint32_t bd = qv.dirty_off[ei];
                                        std::memcpy(raw_tail,
                                                    shards[qv.dirty_slots[bd]] + toff, tlen);
                                        for (uint32_t k = 1u; k < dcnt; ++k) {
                                            const uint8_t* sp =
                                                shards[qv.dirty_slots[bd + k]] + toff;
                                            for (size_t j = 0u; j < tlen; ++j) raw_tail[j] ^= sp[j];
                                        }
                                        stage_tail_in(dst_pkts[ei], raw_tail, tl);
                                    }
                                    for (uint32_t b = 0u; b < qv.num_batches; ++b) {
                                        const uint32_t cnt = qv.batch_cnt[b];
                                        if (cnt == 0u) continue;
                                        const uint32_t bo = qv.batch_off[b];
                                        std::memcpy(raw_tail,
                                                    shards[qv.clean_slots[bo]] + toff, tlen);
                                        for (uint32_t k = 1u; k < cnt; ++k) {
                                            const uint8_t* sp =
                                                shards[qv.clean_slots[bo + k]] + toff;
                                            for (size_t j = 0u; j < tlen; ++j) raw_tail[j] ^= sp[j];
                                        }
                                        stage_tail_in(f_pkt, raw_tail, tl);
                                        if (qv.all_byte) {
                                            const uint8_t* qb =
                                                qv.q_byte_col4 + static_cast<size_t>(b) * 4u;
                                            for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
                                                kt_->scale_xor_buf(dst_pkts[ei], f_pkt,
                                                                   size_t{64u}, qb[ei]);
                                            }
                                        } else {
                                            const TowerTwiddle* tw =
                                                qv.q_tw_col4 + static_cast<size_t>(b) * 4u;
                                            for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
                                                kt_->tower_scale_xor_planar(dst_pkts[ei], f_pkt,
                                                                            tw[ei], size_t{64u});
                                            }
                                        }
                                    }
                                    for (uint32_t ei = 0u; ei < qv.e_target; ++ei) {
                                        commit_tail_out(dsts[ei] + toff, dst_pkts[ei], tl);
                                    }
                                }
                            })) {
                            return CodecStatus::InternalError;
                        }
                        if (mode == DecodeMode::RecoverAllErased && ep_cnt > 0u &&
                            qv.needs_parity_reencode) {
                            return encode_internal(shards, shards + K_, erased_mask + K_,
                                                   shard_bytes, ws, pool);
                        }
                        return CodecStatus::Ok;
                    }
                }
            }
        }
        uint8_t* cur = ws.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint8_t));
        uint16_t* loc_logs = start_lifetime_array<uint16_t>(cur, n_par_);
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint16_t));
        TowerTwiddle* blk0_lam = start_lifetime_array<TowerTwiddle>(cur, block_);

        const uint32_t T = block_;
        const uint32_t num_blocks = n_par_ / T;
        std::memset(erased_parent, 0, n_par_);
        for (uint32_t r = 0; r < M_; ++r) {
            if (erased_mask[K_ + r]) erased_parent[r] = 1u;
        }
        if (!has_spillover_) {
            for (uint32_t i = M_; i < T; ++i) erased_parent[i] = 1u;
        } else {
            for (uint32_t s = 0; s < spill_; ++s) {
                if (erased_mask[bulk_k_ + s]) erased_parent[M_ + s] = 1u;
            }
        }
        for (uint32_t j = 0; j < bulk_k_; ++j) {
            if (erased_mask[j]) erased_parent[T + j] = 1u;
        }
        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in_full = 0u;
        uint32_t blk0_in_no_h = 0u;
        uint32_t blk0_rec_lim = 0u;
        for (uint32_t i = 0; i < T; ++i) {
            if (!erased_parent[i]) {
                blk0_lam[i] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[i]], alpha_);
                blk0_in_full = i + 1u;
                if (i < M_ || (has_spillover_ && i < M_ + spill_)) blk0_in_no_h = i + 1u;
            } else {
                const bool is_rec_par = (mode == DecodeMode::RecoverAllErased && i < M_);
                const bool is_rec_spill = (has_spillover_ && i >= M_ && i < M_ + spill_);
                if (is_rec_par || is_rec_spill) blk0_rec_lim = i + 1u;
            }
        }
        const bool need_blk0_rec = (blk0_rec_lim > 0u);

        // Count total parent erasures (deg(Z_0) < e_total) & bulk erasures for cropped q < T
        // and direct gf16_matmul Step 4a recovery (+0 B workspace!).
        uint32_t e_total = 0u;
        for (uint32_t i = 0u; i < n_par_; ++i) e_total += (erased_parent[i] != 0u) ? 1u : 0u;
        uint32_t e_bulk = 0u;
        uint32_t num_dirty_blks = 0u;
        uint32_t bulk_coords[32];
        alignas(64) uint8_t* bulk_dsts[32];
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t boff = blk * T;
            if (boff >= T + bulk_k_) break;
            const uint32_t take = std::min(T, (T + bulk_k_) - boff);
            bool blk_dirty = false;
            for (uint32_t i = 0u; i < take; ++i) {
                const uint32_t coord = boff + i;
                if (erased_mask[coord - T]) {
                    blk_dirty = true;
                    if (e_bulk < 32u) {
                        bulk_coords[e_bulk] = coord;
                        bulk_dsts[e_bulk] = shards[coord - T];
                    }
                    ++e_bulk;
                }
            }
            if (blk_dirty) ++num_dirty_blks;
        }

        // Bounded q <= 128 pure-GF(2^8) deferred-shear eligibility for Step 2a bulk IFFT.
        uint32_t ds_st_begin = 0u;
        uint32_t ds_grp_bits = 8u;
        bool ds_eligible = !has_spillover_ && use_planar_ && !has_gl8_ &&
                           (block_dim_ >= 2u && block_dim_ <= 7u) && (bulk_k_ >= 2u * T);
        if (ds_eligible) {
            if (block_dim_ <= 5u) {
                ds_st_begin = 0u; ds_grp_bits = 8u; ds_eligible = pure_gf8_st0_lo256_;
            } else if (block_dim_ == 6u) {
                ds_st_begin = 1u; ds_grp_bits = 9u; ds_eligible = pure_gf8_st1_lo512_;
            } else {
                ds_st_begin = 2u; ds_grp_bits = 10u; ds_eligible = pure_gf8_st2_lo1024_;
            }
        }

        // Cropped q = next_pow2(e_total) < T for Step 2b + Step 3 (deg(Z_0) < e_total <= q
        // holds strictly for Zero-Spillover codes where deg(C) < n_par - T!).
        uint32_t crop_q = 1u;
        uint32_t crop_dim = 0u;
        while (crop_q < e_total) { crop_q <<= 1u; ++crop_dim; }
        const bool can_crop_q = (!has_spillover_ && !need_blk0_rec && e_total > 0u && crop_q < T);

        // Direct gf16_matmul Step 4a: evaluates ALL e_bulk erased shards in 1 single pass!
        // M[r, d] = (block_factor[blk] / Lambda(omega_coord)) * X_bar_d(omega_coord).
        // Requires !has_spillover_ so deg(Z_0) < e_total (under Spillover deg(Z_0) < e_total + spill).
        const uint64_t matmul_mul_cost = (pure_gf8_st0_lo256_ && bulk_k_ <= 256u) ? 4u : 2u;
        const bool use_matmul_4a =
            !has_spillover_ && use_planar_ && !has_gl8_ && kt_->gf16_matmul != nullptr &&
            e_bulk > 0u && e_bulk <= 4u && e_total > 0u && e_total <= 4u &&
            matmul_mul_cost * static_cast<uint64_t>(e_bulk) * static_cast<uint64_t>(e_total) <=
                static_cast<uint64_t>(num_dirty_blks) * static_cast<uint64_t>(T) *
                static_cast<uint32_t>(std::max<uint32_t>(1u, block_dim_));
        alignas(64) TowerTwiddle tw_mat_4a[4u * 4u];
        if (use_matmul_4a) {
            uint32_t basis_bits = 0u;
            while ((uint32_t{1} << basis_bits) < e_total) ++basis_bits;
            for (uint32_t r = 0u; r < e_bulk; ++r) {
                const uint32_t coord = bulk_coords[r];
                const uint32_t blk = coord / T;
                const uint16_t bf = block_factor_[blk];
                const uint16_t rev = tower_mul(bf, log_exp_->exp_tbl[kModulus16 - loc_logs[coord]], alpha_);
                const uint16_t x = static_cast<uint16_t>(subspace_pt_[coord] ^ gamma_);
                uint16_t sb[6]{};
                for (uint32_t b = 0u; b < basis_bits; ++b) sb[b] = eval_s_bar(b, x);
                uint16_t vals[32];
                vals[0] = rev;
                for (uint32_t d = 1u; d < e_total; ++d) {
                    const uint32_t low = d & (0u - d);
                    const uint32_t b = log2_pow2_u32(low);
                    vals[d] = tower_mul(vals[d ^ low], sb[b], alpha_);
                }
                TowerTwiddle* dst_row = tw_mat_4a + static_cast<size_t>(r) * e_total;
                for (uint32_t d = 0u; d < e_total; ++d) {
                    dst_row[d] = make_tower_twiddle(vals[d], alpha_);
                }
            }
        }

        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len, bool, const ShardTailLayout* tail_tl) {
            uint8_t* h_later = slab;
            uint8_t* tmp = slab + static_cast<size_t>(T) * len;
            bool acc_init = false;
            if (ds_eligible && tail_tl == nullptr) {
                acc_init = accumulate_bulk_deferred_shear(
                    h_later, tmp, shards, off, erased_parent + T, len, ds_st_begin, ds_grp_bits);
            } else {
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const uint32_t boff = blk * T;
                    if (boff >= T + bulk_k_) break;
                    const uint32_t take = std::min(T, (T + bulk_k_) - boff);
                    uint32_t in_lim = 0;
                    for (uint32_t i = 0; i < take; ++i) if (!erased_parent[boff + i]) in_lim = i + 1u;
                    if (in_lim == 0u) continue;
                    uint8_t* dst = acc_init ? tmp : h_later;
                    for (uint32_t i = 0; i < T; ++i) {
                        if (i < in_lim && !erased_parent[boff + i]) {
                            load_slice(dst + static_cast<size_t>(i) * len, shards[boff + i - T], off, len, tail_tl);
                        } else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                    }
                    ifft_rec(dst, block_dim_, boff, len, in_lim);
                    if (acc_init) {
                        for (uint32_t i = 0; i < T; ++i) {
                            kt_->xor_buf(h_later + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len);
                        }
                    } else acc_init = true;
                }
            }

            const bool use_cropped_q = (can_crop_q && acc_init && tail_tl == nullptr);
            const uint32_t step3_rows = use_cropped_q ? crop_q : T;
            const uint32_t blk0_eval_lim = use_cropped_q ? crop_q : std::max(blk0_in_full, blk0_rec_lim);
            if (acc_init) {
                fft_rec(h_later, block_dim_, 0u, len, blk0_eval_lim);
                if (need_blk0_rec) {
                    for (uint32_t i = 0; i < blk0_rec_lim; ++i) {
                        if (!erased_parent[i]) continue;
                        uint8_t* stash_dst = nullptr;
                        if (mode == DecodeMode::RecoverAllErased && i < M_) {
                            stash_dst = shards[K_ + i] + off;
                        } else if (has_spillover_ && i >= M_ && i < M_ + spill_) {
                            stash_dst = shards[bulk_k_ + (i - M_)] + off;
                        }
                        if (stash_dst != nullptr) {
                            if (tail_tl != nullptr) {
                                const ShardTailLayout stash_tl =
                                    make_shard_tail_layout(tail_tl->tail_bytes, uint8_t{2u}, uint8_t{64u}, true);
                                commit_tail_out(stash_dst, h_later + static_cast<size_t>(i) * len, stash_tl);
                            } else {
                                std::memcpy(stash_dst, h_later + static_cast<size_t>(i) * len, len);
                            }
                        }
                    }
                }
            }

            const uint32_t z_in_lim = use_cropped_q
                                          ? std::min(crop_q, blk0_in_full)
                                          : (acc_init ? blk0_in_full : blk0_in_no_h);
            for (uint32_t i = 0; i < step3_rows; ++i) {
                uint8_t* row = h_later + static_cast<size_t>(i) * len;
                if (i < z_in_lim && !erased_parent[i]) {
                    if (i < M_) {
                        if (acc_init) {
                            if (tail_tl == nullptr && use_planar_ && !has_gl8_) {
                                kt_->xor_buf(row, shards[K_ + i] + off, len);
                            } else {
                                load_slice(tmp, shards[K_ + i], off, len, tail_tl);
                                kt_->xor_buf(row, tmp, len);
                            }
                            kt_->tower_scale_planar(row, row, blk0_lam[i], len);
                        } else {
                            load_scale_slice(row, shards[K_ + i], off, len, blk0_lam[i], tail_tl);
                        }
                    } else if (has_spillover_ && i < M_ + spill_) {
                        const uint32_t d_idx = bulk_k_ + (i - M_);
                        if (acc_init) {
                            if (tail_tl == nullptr && use_planar_ && !has_gl8_) {
                                kt_->xor_buf(row, shards[d_idx] + off, len);
                            } else {
                                load_slice(tmp, shards[d_idx], off, len, tail_tl);
                                kt_->xor_buf(row, tmp, len);
                            }
                            kt_->tower_scale_planar(row, row, blk0_lam[i], len);
                        } else {
                            load_scale_slice(row, shards[d_idx], off, len, blk0_lam[i], tail_tl);
                        }
                    } else {
                        if (acc_init) kt_->tower_scale_planar(row, row, blk0_lam[i], len);
                        else std::memset(row, 0, len);
                    }
                } else {
                    std::memset(row, 0, len);
                }
            }
            if (use_cropped_q) {
                if (crop_dim > 0u) ifft_rec(h_later, crop_dim, 0u, len, z_in_lim);
            } else {
                ifft_rec(h_later, block_dim_, 0u, len, z_in_lim);
            }

            // Step 4a: Bulk blocks (keep z_coeffs immutable in h_later for Step 4b!).
            if (use_matmul_4a && tail_tl == nullptr) {
                alignas(64) const uint8_t* z_srcs[32];
                for (uint32_t d = 0u; d < e_total; ++d) {
                    z_srcs[d] = h_later + static_cast<size_t>(d) * len;
                }
                kt_->gf16_matmul(bulk_dsts, e_bulk, off, z_srcs, e_total, size_t{0u},
                                 tw_mat_4a, len, /*src_planar=*/true, /*dst_planar=*/true,
                                 /*xor_acc=*/false);
            } else {
                if (use_cropped_q) {
                    std::memset(h_later + static_cast<size_t>(crop_q) * len, 0,
                                static_cast<size_t>(T - crop_q) * len);
                }
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const uint32_t boff = blk * T;
                    if (boff >= T + bulk_k_) break;
                    const uint32_t take = std::min(T, (T + bulk_k_) - boff);
                    uint32_t out_lim = 0;
                    for (uint32_t i = 0; i < take; ++i) if (erased_mask[boff + i - T]) out_lim = i + 1u;
                    if (out_lim == 0u) continue;
                    std::memcpy(tmp, h_later, static_cast<size_t>(T) * len);
                    fft_rec(tmp, block_dim_, boff, len, out_lim);
                    const uint16_t bf = block_factor_[blk];
                    for (uint32_t i = 0; i < out_lim; ++i) {
                        const uint32_t coord = boff + i;
                        if (erased_mask[coord - T]) {
                            const uint16_t rev = tower_mul(bf, log_exp_->exp_tbl[kModulus16 - loc_logs[coord]], alpha_);
                            scale_store_slice(shards[coord - T], tmp + static_cast<size_t>(i) * len,
                                              off, len, make_tower_twiddle(rev, alpha_), tail_tl);
                        }
                    }
                }
            }

            // Step 4b: Block-0 recovery (erased spillover data + erased parities under RecoverAllErased).
            if (need_blk0_rec) {
                formal_deriv(h_later, T, len);
                fft_rec(h_later, block_dim_, 0u, len, blk0_rec_lim);
                for (uint32_t i = 0; i < blk0_rec_lim; ++i) {
                    if (!erased_parent[i]) continue;
                    uint8_t* dst_shard = nullptr;
                    if (mode == DecodeMode::RecoverAllErased && i < M_) {
                        dst_shard = shards[K_ + i];
                    } else if (has_spillover_ && i >= M_ && i < M_ + spill_) {
                        dst_shard = shards[bulk_k_ + (i - M_)];
                    }
                    if (!dst_shard) continue;
                    const TowerTwiddle inv_tw =
                        make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - loc_logs[i]], alpha_);
                    kt_->tower_scale_planar(tmp, h_later + static_cast<size_t>(i) * len, inv_tw, len);
                    if (acc_init) {
                        if (tail_tl != nullptr) {
                            const ShardTailLayout stash_tl =
                                make_shard_tail_layout(tail_tl->tail_bytes, uint8_t{2u}, uint8_t{64u}, true);
                            alignas(64) uint8_t saved_pkt[64];
                            stage_tail_in(saved_pkt, dst_shard + off, stash_tl);
                            kt_->xor_buf(tmp, saved_pkt, len);
                        } else {
                            kt_->xor_buf(tmp, dst_shard + off, len);
                        }
                    }
                    store_slice(dst_shard, tmp, off, len, tail_tl);
                }
            }
        });
    }

    CodecStatus decode_low_alg4(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t /*ep_cnt*/,
                                size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                DecodeMode mode) const {
        if (ws.capacity_bytes() < meta_bytes() + align64(slab_rows() * 64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        if (!ws.data() || !is_aligned64_ptr(ws.data())) {
            return CodecStatus::UnalignedBuffer;
        }
        const uint32_t P = block_;
        const uint32_t num_blocks = n_par_ / P;

        // Clean full bulk parity block fastpath: 0 FWHT, 0 scaling!
        uint32_t clean_blk = 0u;
        for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
            const uint32_t p_start = (blk - 1u) * P;
            if (p_start + P > bulk_r_) break;
            bool all_clean = true;
            for (uint32_t i = 0; i < P; ++i) {
                if (erased_mask[K_ + p_start + i] != 0) { all_clean = false; break; }
            }
            if (all_clean) { clean_blk = blk; break; }
        }
        if (clean_blk > 0u) {
            uint32_t blk0_out = 0u;
            for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) blk0_out = j + 1u;
            if (mode == DecodeMode::RecoverAllErased && has_spillover_) {
                for (uint32_t s = 0; s < spill_; ++s) {
                    if (erased_mask[K_ + bulk_r_ + s]) blk0_out = K_ + s + 1u;
                }
            }
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len, bool, const ShardTailLayout* tail_tl) {
                uint8_t* coeffs = slab;
                uint8_t* tmp = slab + static_cast<size_t>(P) * len;
                const uint32_t p_clean = (clean_blk - 1u) * P;
                for (uint32_t i = 0; i < P; ++i) {
                    load_slice(coeffs + static_cast<size_t>(i) * len, shards[K_ + p_clean + i], off, len, tail_tl);
                }
                ifft_rec(coeffs, block_dim_, clean_blk * P, len, P);
                if (blk0_out > 0u) {
                    std::memcpy(tmp, coeffs, static_cast<size_t>(P) * len);
                    fft_rec(tmp, block_dim_, 0u, len, blk0_out);
                    for (uint32_t j = 0; j < K_ && j < blk0_out; ++j) {
                        if (erased_mask[j]) store_slice(shards[j], tmp + static_cast<size_t>(j) * len, off, len, tail_tl);
                    }
                    if (mode == DecodeMode::RecoverAllErased && has_spillover_) {
                        for (uint32_t s = 0; s < spill_ && (K_ + s) < blk0_out; ++s) {
                            if (erased_mask[K_ + bulk_r_ + s]) {
                                store_slice(shards[K_ + bulk_r_ + s],
                                            tmp + static_cast<size_t>(K_ + s) * len, off, len, tail_tl);
                            }
                        }
                    }
                }
                if (mode == DecodeMode::RecoverAllErased) {
                    for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                        if (blk == clean_blk) continue;
                        const uint32_t p_start = (blk - 1u) * P;
                        if (p_start >= bulk_r_) break;
                        const uint32_t take = std::min(P, bulk_r_ - p_start);
                        uint32_t out_lim = 0u;
                        for (uint32_t i = 0; i < take; ++i) {
                            if (erased_mask[K_ + p_start + i]) out_lim = i + 1u;
                        }
                        if (out_lim == 0u) continue;
                        std::memcpy(tmp, coeffs, static_cast<size_t>(P) * len);
                        fft_rec(tmp, block_dim_, blk * P, len, out_lim);
                        for (uint32_t i = 0; i < out_lim; ++i) {
                            if (erased_mask[K_ + p_start + i]) {
                                store_slice(shards[K_ + p_start + i], tmp + static_cast<size_t>(i) * len, off, len, tail_tl);
                            }
                        }
                    }
                }
            });
        }

        uint8_t* cur = ws.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint8_t));
        uint16_t* loc_logs = start_lifetime_array<uint16_t>(cur, n_par_);
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint16_t));
        TowerTwiddle* surv_lam = start_lifetime_array<TowerTwiddle>(cur, n_par_);

        std::memset(erased_parent, 0, n_par_);
        for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) erased_parent[j] = 1u;
        if (has_spillover_) {
            for (uint32_t s = 0; s < spill_; ++s) {
                if (erased_mask[K_ + bulk_r_ + s]) erased_parent[K_ + s] = 1u;
            }
            for (uint32_t i = K_ + spill_; i < P; ++i) erased_parent[i] = 1u;
        } else {
            for (uint32_t i = P + bulk_r_; i < n_par_; ++i) erased_parent[i] = 1u;
        }
        bool has_erased_bulk_par = false;
        for (uint32_t r = 0; r < bulk_r_; ++r) {
            if (erased_mask[K_ + r]) {
                erased_parent[P + r] = 1u;
                has_erased_bulk_par = true;
            }
        }
        eval_locator_logs(erased_parent, loc_logs);

        const bool need_bulk_par_rec = (mode == DecodeMode::RecoverAllErased && has_erased_bulk_par);
        const uint32_t blk0_shard_lim = has_spillover_ ? (K_ + spill_) : K_;
        uint32_t blk0_in = 0u, blk0_out = 0u;
        for (uint32_t i = 0; i < blk0_shard_lim; ++i) {
            if (!erased_parent[i]) {
                surv_lam[i] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[i]], alpha_);
                blk0_in = i + 1u;
            } else if (i < K_ || mode == DecodeMode::RecoverAllErased) {
                blk0_out = i + 1u;
            }
        }
        if (need_bulk_par_rec && has_spillover_) {
            blk0_out = P;
        }
        for (uint32_t r = 0; r < bulk_r_; ++r) {
            if (!erased_parent[P + r]) {
                surv_lam[P + r] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[P + r]], alpha_);
            }
        }

        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len, bool, const ShardTailLayout* tail_tl) {
            uint8_t* g = slab;
            uint8_t* tmp = slab + static_cast<size_t>(P) * len;
            if (blk0_in > 0u) {
                for (uint32_t i = 0; i < P; ++i) {
                    if (i < blk0_in && !erased_parent[i]) {
                        const uint8_t* src_sh = (i < K_) ? shards[i] : shards[K_ + bulk_r_ + (i - K_)];
                        load_scale_slice(g + static_cast<size_t>(i) * len, src_sh, off, len, surv_lam[i], tail_tl);
                    } else std::memset(g + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(g, block_dim_, 0u, len, blk0_in);
                formal_deriv(g, P, len);
            } else {
                std::memset(g, 0, static_cast<size_t>(P) * len);
            }
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * P;
                if (boff >= P + bulk_r_) break;
                const uint32_t take = std::min(P, (P + bulk_r_) - boff);
                uint32_t in_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (!erased_parent[boff + i]) in_lim = i + 1u;
                if (in_lim == 0u) continue;
                for (uint32_t i = 0; i < P; ++i) {
                    const uint32_t coord = boff + i;
                    if (i < in_lim && !erased_parent[coord]) {
                        load_scale_slice(tmp + static_cast<size_t>(i) * len, shards[K_ + (coord - P)],
                                         off, len, surv_lam[coord], tail_tl);
                    } else std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(tmp, block_dim_, boff, len, in_lim);
                const TowerTwiddle& ftw = block_factor_tw_[blk];
                for (uint32_t i = 0; i < P; ++i) {
                    kt_->tower_scale_xor_planar(g + static_cast<size_t>(i) * len,
                                                tmp + static_cast<size_t>(i) * len, ftw, len);
                }
            }
            fft_rec(g, block_dim_, 0u, len, blk0_out);
            for (uint32_t j = 0; j < K_; ++j) {
                if (j < blk0_out && erased_mask[j]) {
                    const TowerTwiddle inv_tw =
                        make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - loc_logs[j]], alpha_);
                    if (need_bulk_par_rec) {
                        kt_->tower_scale_planar(tmp + static_cast<size_t>(j) * len,
                                                g + static_cast<size_t>(j) * len, inv_tw, len);
                        if (has_gl8_) {
                            std::memcpy(g + static_cast<size_t>(j) * len,
                                        tmp + static_cast<size_t>(j) * len, len);
                            store_slice(shards[j], g + static_cast<size_t>(j) * len, off, len, tail_tl);
                        } else {
                            store_slice(shards[j], tmp + static_cast<size_t>(j) * len, off, len, tail_tl);
                        }
                    } else {
                        scale_store_slice(shards[j], g + static_cast<size_t>(j) * len, off, len, inv_tw, tail_tl);
                    }
                } else if (need_bulk_par_rec) {
                    load_slice(tmp + static_cast<size_t>(j) * len, shards[j], off, len, tail_tl);
                }
            }
            if (has_spillover_) {
                for (uint32_t s = 0; s < spill_; ++s) {
                    const uint32_t coord = K_ + s;
                    const uint32_t pidx = bulk_r_ + s;
                    if (coord < blk0_out && erased_mask[K_ + pidx]) {
                        const TowerTwiddle inv_tw =
                            make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - loc_logs[coord]], alpha_);
                        if (need_bulk_par_rec) {
                            kt_->tower_scale_planar(tmp + static_cast<size_t>(coord) * len,
                                                    g + static_cast<size_t>(coord) * len, inv_tw, len);
                            if (has_gl8_) {
                                std::memcpy(g + static_cast<size_t>(coord) * len,
                                            tmp + static_cast<size_t>(coord) * len, len);
                                store_slice(shards[K_ + pidx], g + static_cast<size_t>(coord) * len, off, len, tail_tl);
                            } else {
                                store_slice(shards[K_ + pidx], tmp + static_cast<size_t>(coord) * len, off, len, tail_tl);
                            }
                        } else if (mode == DecodeMode::RecoverAllErased) {
                            scale_store_slice(shards[K_ + pidx], g + static_cast<size_t>(coord) * len,
                                              off, len, inv_tw, tail_tl);
                        }
                    } else if (need_bulk_par_rec) {
                        load_slice(tmp + static_cast<size_t>(coord) * len, shards[K_ + pidx], off, len, tail_tl);
                    }
                }
                if (need_bulk_par_rec) {
                    for (uint32_t i = K_ + spill_; i < P; ++i) {
                        const TowerTwiddle inv_tw =
                            make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - loc_logs[i]], alpha_);
                        kt_->tower_scale_planar(tmp + static_cast<size_t>(i) * len,
                                                g + static_cast<size_t>(i) * len, inv_tw, len);
                    }
                }
            } else if (need_bulk_par_rec) {
                for (uint32_t i = K_; i < P; ++i) {
                    std::memset(tmp + static_cast<size_t>(i) * len, 0, len);
                }
            }
            if (need_bulk_par_rec) {
                ifft_rec(tmp, block_dim_, 0u, len, has_spillover_ ? P : K_);
                for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                    const uint32_t p_start = (blk - 1u) * P;
                    if (p_start >= bulk_r_) break;
                    const uint32_t take = std::min(P, bulk_r_ - p_start);
                    uint32_t out_lim = 0u;
                    for (uint32_t i = 0; i < take; ++i) {
                        if (erased_mask[K_ + p_start + i]) out_lim = i + 1u;
                    }
                    if (out_lim == 0u) continue;
                    std::memcpy(g, tmp, static_cast<size_t>(P) * len);
                    fft_rec(g, block_dim_, blk * P, len, out_lim);
                    for (uint32_t i = 0; i < out_lim; ++i) {
                        if (erased_mask[K_ + p_start + i]) {
                            store_slice(shards[K_ + p_start + i], g + static_cast<size_t>(i) * len, off, len, tail_tl);
                        }
                    }
                }
            }
        });
    }

    ScheduleConfig cfg_{};
    const PortableKernelTable* kt_ = nullptr;
    uint32_t N_ = 0, K_ = 0, M_ = 0;
    uint8_t alpha_ = kDefaultTowerAlpha;
    uint16_t gamma_ = 0;
    bool use_planar_ = true;
    bool has_gl8_ = false;
    uint64_t gl8_fwd_ = kGF256AffineIdentity;
    uint64_t gl8_inv_ = kGF256AffineIdentity;
    PortableProfile profile_ = PortableProfile::HighRate;
    uint32_t n_par_ = 1, n_dim_ = 0, block_ = 1, block_dim_ = 0;
    uint32_t bulk_k_ = 0, bulk_r_ = 0, spill_ = 0, spill_d_ = 0;
    bool has_spillover_ = false;
    bool has_zero_punctured_ = false;
    bool spill_use_cauchy_ = false;
    bool pure_gf8_st0_lo256_ = false;
    bool pure_gf8_st1_lo512_ = false;
    bool pure_gf8_st2_lo1024_ = false;
    std::array<uint16_t, 16> basis_v_{}, b_{}, b_inv_{}, sbar_gamma_{};
    std::array<uint16_t, 17> c_{};
    std::array<TowerTwiddle, 16> deriv_tw_{};
    std::array<std::array<uint16_t, 16>, 16> sbar_basis_{};
    std::array<NothrowVec<TowerTwiddle>, 16> stage_tw_{};
    NothrowVec<uint16_t> subspace_pt_, subspace_log_, active_walsh_kernel_, block_factor_;
    const PortableTowerLogExp* log_exp_ = nullptr;
    NothrowVec<TowerTwiddle> spill_cauchy_tw_, mini_lam_surv_tw_, mini_inv_lam_d_tw_, block_factor_tw_;
};

}  // namespace

const PortableKernelTable* get_portable_kernels_for_isa(CheetahCpuIsa isa) noexcept {
    switch (isa) {
        case CHEETAH_ISA_SCALAR:
            return &get_portable_kernels_scalar();
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        case CHEETAH_ISA_SSSE3:
            return &get_portable_kernels_ssse3();
        case CHEETAH_ISA_AVX2:
            return &get_portable_kernels_avx2();
# if defined(CHEETAH_HAS_AVX512_PORTABLE)
        case CHEETAH_ISA_AVX512:
            return &get_portable_kernels_avx512();
# endif
#endif
#if (defined(CHEETAH_HAS_NEON) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
# if (defined(CHEETAH_HAS_ARM64_PMULL) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
            if (cheetah_internal::arm64_has_pmull()) {
                return &get_portable_kernels_neon_pmull();
            }
# endif
            return &get_portable_kernels_neon_armv80();
# if (defined(CHEETAH_HAS_ARM64_SHA3) || defined(CHEETAH_SWIFTPM_BUILD)) && (defined(__aarch64__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON_SHA3:
            return cheetah_internal::arm64_has_sha3() ? &get_portable_kernels_neon_sha3() : nullptr;
# endif
# if defined(CHEETAH_HAS_ARM64_SVE2) && defined(__aarch64__)
        case CHEETAH_ISA_SVE2:
            return cheetah_internal::arm64_has_sve2() ? &get_portable_kernels_sve2() : nullptr;
# endif
#endif
#if defined(__wasm__) && (defined(CHEETAH_HAS_WASM_SIMD128) || defined(__wasm_simd128__))
        case CHEETAH_ISA_WASM_SIMD128:
            return &get_portable_kernels_wasm_simd128();
#endif
        default:
            return nullptr;
    }
}

std::unique_ptr<IErasureCodec> make_portable_codec(const ScheduleConfig& sc,
                                                   CheetahCpuIsa isa,
                                                   bool* out_oom,
                                                   bool* out_invalid) {
    if (out_oom) *out_oom = false;
    if (out_invalid) *out_invalid = false;
    const PortableKernelTable* kt = get_portable_kernels_for_isa(isa);
    if (!kt) {
        return nullptr;
    }
    std::unique_ptr<IErasureCodec> codec;
    switch (sc.family) {
        case CodecFamily::Regime0_AffineGFNI:
            if (sc.N <= 256u && sc.symbol_bits != 16u) {
                codec.reset(new (std::nothrow) PortableDirectGF256(sc, kt));
            } else {
                codec.reset(new (std::nothrow) PortableDirectGF65536(sc, kt));
            }
            break;
        case CodecFamily::Regime1_LCH_GF256:
            codec.reset(new (std::nothrow) PortableLCHGF256(sc, kt));
            break;
        case CodecFamily::Regime2B_TowerLCH:
            if (sc.N > 65536u || sc.symbol_bits == 32u) {
                if (!kt->r2b32) return nullptr;
                codec.reset(new (std::nothrow) Regime2BTowerLCH32(
                    sc, kt->r2b32, /*allow_parent_bump=*/true, /*max_capacity=*/16777216u));
            } else {
                codec.reset(new (std::nothrow) PortableTowerLCH(sc, kt));
            }
            break;
        default:
            if (out_invalid) *out_invalid = true;
            return nullptr;
    }
    if (!codec) {
        if (out_oom) *out_oom = true;
        return nullptr;
    }
    if (!codec->init_valid()) {
        if (codec->init_oom()) {
            if (out_oom) *out_oom = true;
        } else {
            if (out_invalid) *out_invalid = true;
        }
        return nullptr;
    }
    return codec;
}

}  // namespace cheetah_core::portable
