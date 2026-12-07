#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "fafft/topology.hpp"

namespace fafft {

// ============================================================================
// Overflow-Checked Workspace Sizing & Layout Helpers (Shared Across All Codecs)
// ============================================================================

inline constexpr size_t kWorkspaceOverflow = std::numeric_limits<size_t>::max();

inline constexpr bool checked_add_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a > std::numeric_limits<size_t>::max() - b) return false;
    out = a + b;
    return true;
}

inline constexpr bool checked_mul_sz(size_t a, size_t b, size_t& out) noexcept {
    if (a != 0u && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

inline constexpr bool checked_align64_sz(size_t n, size_t& out) noexcept {
    if (n > std::numeric_limits<size_t>::max() - size_t{63u}) return false;
    out = (n + size_t{63u}) & ~size_t{63u};
    return true;
}

// Monotone verify tile cap shared by `verify_workspace_bytes` and `verify_fused`
// across all codecs (independent of `shard_bytes`, always a positive multiple of
// `pkt_bytes`, keeping total scratch bounded while avoiding small-tile stalls at high R):
//   align_down_pkt(max(16 MiB / R, min(4096, 256 MiB / max(1, 2 * slab_rows))))
inline constexpr size_t compute_verify_tile_cap(size_t R,
                                                size_t pkt_bytes,
                                                size_t slab_rows) noexcept {
    const size_t pkt = (pkt_bytes >= size_t{64u}) ? pkt_bytes : size_t{64u};
    const size_t r_eff = (R > size_t{0u}) ? R : size_t{1u};
    const size_t by_r = (size_t{16u} * 1024u * 1024u) / r_eff;
    const size_t denom = (slab_rows == size_t{0u})
                             ? size_t{1u}
                             : ((slab_rows > (std::numeric_limits<size_t>::max() / size_t{2u}))
                                    ? std::numeric_limits<size_t>::max()
                                    : (size_t{2u} * slab_rows));
    const size_t by_slab = (size_t{256u} * 1024u * 1024u) / denom;
    const size_t floor_cap = (by_slab < size_t{4096u}) ? by_slab : size_t{4096u};
    const size_t raw = (by_r > floor_cap) ? by_r : floor_cap;
    return (raw >= pkt) ? ((raw / pkt) * pkt) : pkt;
}

inline constexpr size_t ceil_div_sz(size_t a, size_t b) noexcept {
    return (b == 0u) ? 0u : (a / b + ((a % b) != 0u ? size_t{1u} : size_t{0u}));
}

// Overflow-safe `(total * num) / den` for any `size_t total` and `uint32_t num <= den`
// across both 32-bit ILP32 and 64-bit LP64 targets.
inline constexpr size_t mul_div_size_safe(size_t total, uint32_t num, uint32_t den) noexcept {
    if (den == 0u) return 0u;
    const size_t q = total / static_cast<size_t>(den);
    const size_t r = total % static_cast<size_t>(den);
    return q * static_cast<size_t>(num) +
           static_cast<size_t>((static_cast<uint64_t>(r) * static_cast<uint64_t>(num)) /
                               static_cast<uint64_t>(den));
}

// ============================================================================
// Zero-Alloc Runtime Address-Wraparound & Buffer-Overlap Validation Helpers
// ============================================================================
namespace overlap {

struct ByteSpan {
    uintptr_t lo = 0u;
    size_t    len = 0u;
};

inline bool span_valid(const void* p, size_t len) noexcept {
    if (len == 0u) return true;
    if (!p) return false;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(p);
    return len <= (std::numeric_limits<uintptr_t>::max() - addr);
}

inline ByteSpan make_span(const void* p, size_t len) noexcept {
    return ByteSpan{reinterpret_cast<uintptr_t>(p), len};
}

// True iff non-empty half-open intervals [a.lo, a.lo + a.len) and [b.lo, b.lo + b.len) overlap.
// Precondition: both spans already validated with span_valid().
inline bool spans_overlap(ByteSpan a, ByteSpan b) noexcept {
    if (a.len == 0u || b.len == 0u) return false;
    return (a.lo < b.lo) ? (a.len > (b.lo - a.lo)) : (b.len > (a.lo - b.lo));
}

inline bool ptr_array_span(const void* arr, uint32_t count, ByteSpan& out) noexcept {
    if (!arr || count == 0u) {
        out = ByteSpan{};
        return true;
    }
    size_t bytes = 0u;
    if (!checked_mul_sz(static_cast<size_t>(count), sizeof(void*), bytes) ||
        !span_valid(arr, bytes)) {
        return false;
    }
    out = make_span(arr, bytes);
    return true;
}

// Iterative O(1)-stack worst-case O(n log n) heapsort on `uintptr_t` arrays (0 heap allocs).
inline void heapsort_uptr(uintptr_t* a, size_t n) noexcept {
    if (n <= 1u) return;
    auto sift_down = [&](size_t start, size_t end) noexcept {
        size_t root = start;
        while (true) {
            const size_t child = root * size_t{2u} + size_t{1u};
            if (child >= end) break;
            size_t swap_idx = root;
            if (a[swap_idx] < a[child]) swap_idx = child;
            if (child + size_t{1u} < end && a[swap_idx] < a[child + size_t{1u}]) {
                swap_idx = child + size_t{1u};
            }
            if (swap_idx == root) break;
            const uintptr_t tmp = a[root];
            a[root] = a[swap_idx];
            a[swap_idx] = tmp;
            root = swap_idx;
        }
    };
    for (size_t i = n / size_t{2u}; i > 0u; --i) {
        sift_down(i - size_t{1u}, n);
    }
    for (size_t end = n; end > 1u; --end) {
        const uintptr_t tmp = a[0];
        a[0] = a[end - size_t{1u}];
        a[end - size_t{1u}] = tmp;
        sift_down(0u, end - size_t{1u});
    }
}

// True iff uniform-length `shard_bytes` interval [x, x + shard_bytes) overlaps any interval in
// strictly ascending mutually-disjoint `sorted_w[0..w_cnt)` (each of length `shard_bytes`).
inline bool sorted_overlaps_point(const uintptr_t* sorted_w,
                                  size_t w_cnt,
                                  size_t shard_bytes,
                                  uintptr_t x) noexcept {
    if (w_cnt == 0u || shard_bytes == 0u) return false;
    const uintptr_t w_min = sorted_w[0];
    if (x < w_min) {
        return (w_min - x) < shard_bytes;
    }
    const uintptr_t w_max = sorted_w[w_cnt - size_t{1u}];
    if (x >= w_max) {
        return (x - w_max) < shard_bytes;
    }
    // Binary search for smallest index `lo` with `sorted_w[lo] >= x`.
    size_t lo = 0u;
    size_t hi = w_cnt;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (sorted_w[mid] < x) {
            lo = mid + size_t{1u};
        } else {
            hi = mid;
        }
    }
    if (lo < w_cnt && (sorted_w[lo] - x) < shard_bytes) return true;
    if (lo > 0u && (x - sorted_w[lo - size_t{1u}]) < shard_bytes) return true;
    return false;
}

// True iff uniform-length `shard_bytes` interval [x, x + shard_bytes) overlaps any interval in
// strictly descending mutually-disjoint `desc_w[0..w_cnt)` (each of length `shard_bytes`).
inline bool desc_overlaps_point(const void* const* desc_w,
                                size_t w_cnt,
                                size_t shard_bytes,
                                uintptr_t x) noexcept {
    if (w_cnt == 0u || shard_bytes == 0u) return false;
    const uintptr_t w_max = reinterpret_cast<uintptr_t>(desc_w[0]);
    if (x >= w_max) {
        return (x - w_max) < shard_bytes;
    }
    const uintptr_t w_min = reinterpret_cast<uintptr_t>(desc_w[w_cnt - size_t{1u}]);
    if (x < w_min) {
        return (w_min - x) < shard_bytes;
    }
    // Binary search for smallest index `lo` with `addr(desc_w[lo]) <= x`.
    size_t lo = 0u;
    size_t hi = w_cnt;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (reinterpret_cast<uintptr_t>(desc_w[mid]) > x) {
            lo = mid + size_t{1u};
        } else {
            hi = mid;
        }
    }
    if (lo < w_cnt && (x - reinterpret_cast<uintptr_t>(desc_w[lo])) < shard_bytes) return true;
    if (lo > 0u && (reinterpret_cast<uintptr_t>(desc_w[lo - size_t{1u}]) - x) < shard_bytes) return true;
    return false;
}

inline bool asc_overlaps_point(const void* const* asc_w,
                               size_t w_cnt,
                               size_t shard_bytes,
                               uintptr_t x) noexcept {
    if (w_cnt == 0u || shard_bytes == 0u) return false;
    const uintptr_t w_min = reinterpret_cast<uintptr_t>(asc_w[0]);
    if (x < w_min) {
        return (w_min - x) < shard_bytes;
    }
    const uintptr_t w_max = reinterpret_cast<uintptr_t>(asc_w[w_cnt - size_t{1u}]);
    if (x >= w_max) {
        return (x - w_max) < shard_bytes;
    }
    size_t lo = 0u;
    size_t hi = w_cnt;
    while (lo < hi) {
        const size_t mid = lo + ((hi - lo) >> 1u);
        if (reinterpret_cast<uintptr_t>(asc_w[mid]) < x) {
            lo = mid + size_t{1u};
        } else {
            hi = mid;
        }
    }
    if (lo < w_cnt && (reinterpret_cast<uintptr_t>(asc_w[lo]) - x) < shard_bytes) return true;
    if (lo > 0u && (x - reinterpret_cast<uintptr_t>(asc_w[lo - size_t{1u}])) < shard_bytes) return true;
    return false;
}

}  // namespace overlap

// Single-source-of-truth overflow-checked bump allocator for codec workspaces.
//   - Sizing mode (`base == nullptr`): accumulates 64B-aligned byte offsets;
//     sets `overflow = true` on any arithmetic wrap.
//   - Carving mode (`base != nullptr`): enforces `offset <= capacity`;
//     sets `overflow = true` on overflow or insufficient capacity.
struct CheckedWorkspaceLayout {
    uint8_t* base = nullptr;
    size_t capacity = 0u;
    size_t offset = 0u;
    bool overflow = false;

    CheckedWorkspaceLayout() noexcept = default;
    CheckedWorkspaceLayout(uint8_t* ptr, size_t cap) noexcept : base(ptr), capacity(cap) {}

    uint8_t* alloc_bytes(size_t bytes) noexcept {
        if (overflow) return nullptr;
        size_t aligned = 0u;
        size_t next = 0u;
        if (!checked_align64_sz(bytes, aligned) || !checked_add_sz(offset, aligned, next)) {
            overflow = true;
            return nullptr;
        }
        if (base != nullptr) {
            if (next > capacity) {
                overflow = true;
                return nullptr;
            }
            uint8_t* p = base + offset;
            offset = next;
            return p;
        }
        offset = next;
        return nullptr;
    }

    template <typename T>
    T* alloc_array(size_t count) noexcept {
        size_t bytes = 0u;
        if (!checked_mul_sz(count, sizeof(T), bytes)) {
            overflow = true;
            return nullptr;
        }
        return reinterpret_cast<T*>(alloc_bytes(bytes));
    }

    template <typename T>
    T* alloc_matrix(size_t rows, size_t cols) noexcept {
        size_t elems = 0u;
        if (!checked_mul_sz(rows, cols, elems)) {
            overflow = true;
            return nullptr;
        }
        return alloc_array<T>(elems);
    }

    size_t total_bytes() const noexcept {
        return overflow ? kWorkspaceOverflow : offset;
    }
};

// ============================================================================
// Common Codec Enums, Schedule Descriptors, and Erasure Codec Interface
// ============================================================================

enum class CodecFamily : uint8_t {
    ReferenceOracleGF256 = 0,
    ReferenceOracleGF65536,
    ReferenceOracleFrobeniusARS,  // Pure-scalar GF(2^8)-linear CRT + Hasse oracle (Regime 2A ground truth)
    Regime0_AffineGFNI,      // N <= 64, direct GFNI matrix / pruned affine
    Regime1_LCH_GF256,       // N <= 256, GF(2^8) LCH-AFFT
    Regime2A_FrobeniusARS,   // N <= 32,896, GF(2^16)/GF(2^8) Frobenius-Folded ARS + Hasse
    Regime2A_FrobeniusDeg4,  // N <= 65,536+, GF(2^32)/GF(2^8) Degree-4 Frobenius + LCH
    Regime2B_TowerLCH,       // N <= 65,536, GF(2^16) quadratic tower LCH-AFFT
    Baseline_SplitNibble,    // Leopard / PSHUFB split-nibble baseline
    Baseline_GFNI_Standard,  // Standard Cantor GFNI baseline
    Baseline_ISAL            // Intel ISA-L (when available)
};

enum class StageRadix : uint8_t {
    Radix2 = 0,
    Radix4_Cantor,
    Radix4_DecoupledF4,  // Stage-Decoupled Depth-1 F_4-Endomorphism Radix-4
    Radix8,
    Radix16,
    DirectMatrix
};

enum class ParallelStrategy : uint8_t {
    SingleThread = 0,
    ShardChunkParallel,  // Zero-barrier chunk partitioning across threads
    ButterflyParallel,   // Intra-CCD spin-barrier butterfly parallelism
    Hybrid2DCCD          // 2D CCD-local hybrid (chunks across CCDs, butterflies within CCD)
};

enum class ErasurePattern : uint8_t {
    AllParity = 0,             // (a) All M = N - K parity shards erased
    MaxDataErasures,           // (b) E = min(N - K, K) erasures purely on data shards
    UniformRandom,             // (c) Uniform random erasures (E <= N - K)
    BurstAcrossCoset,          // (d) Contiguous burst straddling an affine coset boundary
    AdversarialFrobeniusHasse  // (e) Adversarial Frobenius-pair / Hasse-point mixes
};

enum class DecodeMode : uint8_t {
    RecoverDataOnly = 0,   // Guarantee byte-exact recovery of erased data shards [0..K)
    RecoverAllErased = 1,  // Guarantee byte-exact recovery of ALL erased shards [0..N)
};

enum class CodecStatus : int32_t {
    Ok = 0,
    InvalidArguments = -1,
    TooManyErasures = -2,
    UnalignedBuffer = -3,
    WorkspaceTooSmall = -4,
    UnsupportedConfig = -5,
    InternalError = -6
};

// Encoding mode for AlgebraicBasis::deg4_extension_poly when frobenius_degree == 4.
enum class Deg4Representation : uint8_t {
    None = 0,
    // Monic quartic z^4 + c3*z^3 + c2*z^2 + c1*z + c0 over GF(2^8) (implicit z^4 term):
    //   deg4_extension_poly = c0 | (c1 << 8) | (c2 << 16) | (c3 << 24).
    MonicQuarticOverGF256 = 1,
    // Iterated quadratic tower GF(2^32) = GF(2^16)[v] / (v^2 + v + beta) over
    // GF(2^16) = GF(2^8)[u] / (u^2 + u + tower_alpha), with Tr_{GF(2^16)/F_2}(beta) = 1:
    //   deg4_extension_poly = uint32_t(beta0) | (uint32_t(beta1) << 8)  (upper 16 bits zero).
    IteratedQuadraticTower = 2,
};

// Describes an ordered F_2-basis (v_0..v_{dim-1}), affine shift gamma,
// tower extension parameter(s), optional GL_8(F_2) conjugation, and Frobenius /
// Hasse metadata. Uses uint32_t elements so GF(2^8), GF(2^16), and Degree-4
// GF(2^32)/GF(2^8) bases share one uniform layout.
struct AlgebraicBasis {
    uint8_t field_bits = 8;                     // 8, 16, or 32
    uint8_t frobenius_degree = 1;               // 1 (plain), 2 (GF(2^16)/GF(2^8)), 4 (GF(2^32)/GF(2^8))
    uint8_t tower_alpha = 0x20;                 // alpha in GF(2^8) with Tr(alpha) = 1 (deg-2 tower)
    uint8_t dim = 8;                            // Subspace dimension m (2^m >= N)
    uint8_t phi8_invariant_dim = 0;             // Dimension of phi_8-invariant subspace (e.g., 14 for W_14)
    Deg4Representation deg4_repr = Deg4Representation::None;
    // See Deg4Representation above: packs either monic quartic (c0..c3, implicit z^4)
    // or iterated quadratic tower parameter beta = beta0 + beta1*u in low 16 bits.
    uint32_t deg4_extension_poly = 0;
    uint32_t affine_shift = 0;                  // Affine shift gamma
    std::array<uint32_t, 32> basis_vectors{};   // Ordered F_2-basis (v_0 .. v_{dim-1})
    uint64_t gl8_conjugation = 0x0102040810204080ULL;  // VGF2P8AFFINEQB matrix (identity default)
    uint32_t f4_stage_pair_mask = 0;            // Bit j set iff stage pair (2j, 2j+1) is F_4-decoupled
    uint16_t num_hasse_points = 0;              // Count of multiplicity-2 Hasse points (0..256)
    bool is_standard_cantor = false;
};

struct ScheduleConfig {
    CodecFamily family = CodecFamily::Regime2A_FrobeniusARS;
    uint32_t N = 0;                       // Total shards (K + M)
    uint32_t K = 0;                       // Systematic data shards
    uint32_t M = 0;                       // Parity shards (N - K)
    uint32_t symbol_bits = 16;            // 8 (GF(2^8)), 16 (GF(2^16)), or 32 (GF(2^32)/GF(2^8))
    std::array<StageRadix, 32> stage_radices{};  // Sized to 32 for up to 32 stages in GF(2^32)
    uint8_t num_stages = 0;
    uint32_t chunk_bytes = 4096;          // L1/L2 tile width per shard in bytes (multiple of 64)
    uint32_t l2_tile_shards = 0;          // 0 = auto
    uint32_t l3_tile_shards = 0;          // 0 = auto
    uint8_t unroll_factor = 1;            // 1, 2, or 4
    uint8_t prefetch_distance = 0;        // Cache lines ahead (0 = disabled)
    bool use_planar_layout = true;
    bool use_hugepages = true;
    bool use_smt = false;
    uint32_t num_threads = 1;
    ParallelStrategy parallel_strategy = ParallelStrategy::ShardChunkParallel;
    AlgebraicBasis basis{};
};

// Reusable 64-byte aligned scratch workspace owned by the caller so hot encode/decode
// loops perform zero dynamic allocations.
struct CodecWorkspace {
    AlignedBuffer storage;

    size_t capacity_bytes() const noexcept { return storage.size; }
    uint8_t* data() noexcept { return storage.ptr; }
    const uint8_t* data() const noexcept { return storage.ptr; }

    void ensure(size_t required_bytes, bool use_hugepage = true, bool populate = true) {
        if (required_bytes > storage.size) {
            storage = allocate_aligned_buffer(required_bytes, use_hugepage, populate);
        }
    }
};

// ============================================================================
// Shard-Level Errors-and-Erasures Wire Descriptor (Shared Across All Engines)
// ============================================================================

struct TowerTwiddle;

enum class ShardECFamily : uint8_t {
    Unsupported = 0,
    DirectGF8,        // Regime0DirectGF256 / PortableDirectGF256
    DirectGF16,       // Regime0DirectGF65536 / PortableDirectGF65536
    Regime1GF8LCH,    // Regime1GF256LCH / PortableLCHGF256
    PhiLCH16,         // Regime2BTowerLCH / PortableTowerLCH
    PhiLCH32,         // Regime2BTowerLCH32 (GF(2^32) up to 2^24)
    FafftVerifyOnly   // Regime2A FAFFT 3A/3B/4B/4C (verify supported; correct/locate -> UNSUPPORTED)
};

// Complete read-only wire descriptor exposed by IErasureCodec::describe_shard_ec().
// Every table pointer is owned by the codec for the lifetime of the CheetahPlan (zero copying).
struct ShardECWireDescriptor {
    ShardECFamily family = ShardECFamily::Unsupported;
    bool     supports_verify = false;
    bool     supports_correct = false;

    uint8_t  field_bits = 8u;           // 8, 16, or 32
    uint8_t  sym_bytes = 1u;            // 1, 2, or 4
    uint16_t packet_bytes = 64u;        // 64 (GF8/GF16) or 128 (GF32: PhiLCH32 / FAFFT 4B/4C)
    bool     planar_altmap = true;      // true: 64B [32B lo|32B hi] GF16 or 128B [32B b0..b3] GF32
    uint8_t  tower_alpha = 0x20u;       // GF(2^16) tower parameter alpha (Tr(alpha) == 1)
    uint16_t tower_beta = 0x2000u;      // GF(2^32) tower parameter beta (Tr_{GF16/F2}(beta) == 1)

    // Shape & LCH profile geometry
    uint32_t K = 0u;                    // Systematic data shards
    uint32_t R = 0u;                    // Parity shards (M)
    uint32_t N = 0u;                    // Total shards (K + R)
    uint32_t T = 1u;                    // LCH block size (next_pow2(R) HR, next_pow2(K) LR, n_par MidRate)
    uint32_t n_par = 1u;                // LCH parent FFT domain size (power of 2)
    uint32_t eff_cap = 0u;              // Effective domain cap (256 / 65536 / 4194304 / 16777216)
    uint32_t bulk_k = 0u;               // HighRate bulk data count in [T..n_par)
    uint32_t bulk_r = 0u;               // LowRate bulk parity count in [T..n_par)
    uint32_t spill_count = 0u;          // d spillover shards inside Block 0
    bool     is_highrate = true;        // true => HighRate (R <= K); false => LowRate (K < R)
    bool     is_midrate_full = false;   // Legacy MidRateFull if explicitly forced
    bool     has_spillover = false;     // Spillover Block-0 Interpolation active
    bool     has_zero_punctured = false;// Zero punctured coordinates in parent domain
    bool     use_minilch = false;       // true => MiniLCH spillover static locator; false => Cauchy/none
    bool     is_raid5 = false;          // R == 1 XOR fastpath
    bool     is_raid6 = false;          // DirectGF8 R == 2 (P = XOR, Q = g^j * D_j)

    // Ordered F_2-basis & affine shift (for all LCH engines; standard Cantor by default)
    bool     use_standard_cantor = true;
    uint32_t gamma = 0u;                // Affine shift gamma
    uint32_t basis_dim = 0u;            // 8 (GF8), 16 (GF16), or 24 (GF32)
    std::array<uint32_t, 24> basis_v{}; // Ordered F_2 basis vectors v_0..v_{basis_dim-1}
    bool     has_gl8_conj = false;      // Non-identity GL_8(F_2) conjugation (always false in C API)
    uint64_t gl8_fwd = 0x0102040810204080ULL;
    uint64_t gl8_inv = 0x0102040810204080ULL;

    // Hardware & schedule metadata
    uint32_t max_threads = 1u;
    uint32_t hw_ccds = 1u;

    // Immutable plan-owned table pointers (valid for lifetime of IErasureCodec):
    //   - DirectGF8:  direct_parity_mat_8 (R*K row-major, or nullptr for R<=2),
    //                 raid6_q_coefs_8 (K bytes: g^j for R==2).
    //   - DirectGF16: direct_parity_mat_16 (R*K row-major, or nullptr for R==1).
    //   - LCH MiniLCH spillover static locator tables (indexed by Block-0 slot in [0..T)):
    //       spill_mini_lam_surv_{8,16,32}:  1 / Q'_d(w_u) for Block-0 spillover slots u
    //       spill_mini_inv_lam_d_{8,16,32}: Q_d(w_r)      for Block-0 non-spillover slots r
    //     On GF16, codecs storing TowerTwiddle arrays may populate *_16_tw instead of *_16
    //     (each TowerTwiddle encodes exact w0 = k0, w1 = k0 ^ k2).
    const uint8_t*      direct_parity_mat_8 = nullptr;
    const uint8_t*      raid6_q_coefs_8 = nullptr;
    const uint16_t*     direct_parity_mat_16 = nullptr;

    const uint8_t*      spill_mini_lam_surv_8 = nullptr;
    const uint8_t*      spill_mini_inv_lam_d_8 = nullptr;
    const uint16_t*     spill_mini_lam_surv_16 = nullptr;
    const uint16_t*     spill_mini_inv_lam_d_16 = nullptr;
    const TowerTwiddle* spill_mini_lam_surv_16_tw = nullptr;
    const TowerTwiddle* spill_mini_inv_lam_d_16_tw = nullptr;
    const uint32_t*     spill_mini_lam_surv_32 = nullptr;
    const uint32_t*     spill_mini_inv_lam_d_32 = nullptr;
};

// Abstract systematic erasure codec interface shared by all regimes, baselines,
// reference oracles, optimizers, and verification suites.
class IErasureCodec {
public:
    virtual ~IErasureCodec() = default;

    virtual const char* name() const noexcept = 0;
    virtual CodecFamily family() const noexcept = 0;
    virtual const ScheduleConfig& config() const noexcept = 0;

    // Required pointer alignment and shard size granularity (typically 64 bytes).
    virtual size_t min_shard_alignment() const noexcept { return 64; }
    virtual size_t shard_size_granularity() const noexcept { return 64; }

    // Minimum workspace size in bytes required for encode/decode at `shard_bytes`.
    virtual size_t workspace_bytes(size_t shard_bytes) const noexcept = 0;

    // Systematic encode:
    //   data_shards:   array of K pointers (each `shard_bytes` bytes)
    //   parity_shards: array of M = N - K output pointers (each `shard_bytes` bytes)
    //   workspace:     reusable caller-owned scratch (>= workspace_bytes(shard_bytes))
    //   pool:          optional pinned thread pool (nullptr => single-threaded)
    virtual CodecStatus encode(const uint8_t* const* data_shards,
                               uint8_t* const* parity_shards,
                               size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool = nullptr) const = 0;

    // Systematic erasure decode (in-place reconstruction):
    //   shards:      array of N pointers ([0..K-1] data, [K..N-1] parity)
    //   erased_mask: array of N bytes (0 = present/valid, non-zero = erased)
    //                Total erased count E must satisfy E <= N - K.
    //   mode:        RecoverAllErased restores every erased shard in [0..N);
    //                RecoverDataOnly guarantees all erased data shards in [0..K).
    virtual CodecStatus decode(uint8_t* const* shards,
                               const uint8_t* erased_mask,
                               size_t shard_bytes,
                               CodecWorkspace& workspace,
                               PinnedThreadPool* pool = nullptr,
                               DecodeMode mode = DecodeMode::RecoverAllErased) const = 0;

    // ------------------------------------------------------------------------
    // Optional Shard-Level Verification & Errors-and-Erasures Hooks (v1.1+)
    // Safe defaults allow existing codecs to compile unmodified; concrete
    // engines override for fused verify, zero-skip slice encode, and LCH slabs.
    // ------------------------------------------------------------------------

    // Read-only wire & geometry descriptor for Shard-EC orchestration.
    virtual ShardECWireDescriptor describe_shard_ec() const noexcept {
        return ShardECWireDescriptor{};
    }

    // Exact minimum workspace bytes required for `verify_fused(shard_bytes)`.
    // Returns `kWorkspaceOverflow` on overflow; returns `0` for valid 0-byte XOR-only codecs.
    virtual size_t verify_workspace_bytes(size_t shard_bytes) const noexcept {
        const uint32_t R = config().M;
        if (R == 0u || shard_bytes == 0u) return 0u;
        const size_t pkt = (config().symbol_bits == 32u) ? size_t{128u} : size_t{64u};
        const size_t v_tile_cap = compute_verify_tile_cap(static_cast<size_t>(R),
                                                          pkt,
                                                          static_cast<size_t>(R));
        const size_t v_tile = (shard_bytes < v_tile_cap) ? shard_bytes : v_tile_cap;
        const size_t enc_ws = workspace_bytes(v_tile);
        if (enc_ws == kWorkspaceOverflow) return kWorkspaceOverflow;
        size_t aligned = 0u;
        if (!checked_align64_sz(enc_ws, aligned)) return kWorkspaceOverflow;
        return aligned;
    }

    // Fused intact-stripe parity verification (zero external R * v_tile syndrome buffer,
    // zero K-pointer staging, zero heap allocations).
    // If `prevalidated == false`, concrete overrides MUST validate every entry in
    // `original_data[0..K-1]` and `recovery_data[0..R-1]` (non-NULL and `min_shard_alignment()`
    // aligned) before dispatch. If `prevalidated == true`, caller guarantees all entries are
    // already validated non-NULL and 64B-aligned.
    // Sets `out_match = true` iff all parity bytes match.
    // On mismatch, workers synchronize cleanly at tile boundaries before early exit.
    virtual CodecStatus verify_fused(const void* const* original_data,
                                     const void* const* recovery_data,
                                     size_t shard_bytes,
                                     CodecWorkspace& workspace,
                                     bool& out_match,
                                     PinnedThreadPool* pool = nullptr,
                                     bool prevalidated = false) const {
        (void)original_data;
        (void)recovery_data;
        (void)shard_bytes;
        (void)workspace;
        (void)pool;
        (void)prevalidated;
        out_match = false;
        return CodecStatus::UnsupportedConfig;
    }

    // Zero-skip slice systematic encode (zero K-pointer staging, zero heap allocations):
    //   - `data_shards[0..K-1]`: caller pointers to START of each original shard; any NULL
    //     entry represents a known erasure and MUST be treated as all-zero bytes!
    //   - Reads `[byte_offset, byte_offset + slice_bytes)` from each non-NULL `data_shards[j]`.
    //   - Writes computed parities directly to `parity_out[r][0 .. slice_bytes)` (64B-aligned).
    //   - `byte_offset % packet_bytes == 0`; `slice_bytes % 64 == 0`.
    //   - Terminal-tail precondition on GF32 (`packet_bytes == 128`): every non-terminal slice
    //     MUST have `slice_bytes % 128 == 0`; `slice_bytes % 128 == 64` is ONLY valid for the
    //     genuine terminal 64B quarter-lane tail (`[16B b0 | 16B b1 | 16B b2 | 16B b3]`) at the
    //     physical end of a shard (`byte_offset + slice_bytes == total_shard_bytes`).
    //   - `workspace` has capacity >= `workspace_bytes(slice_bytes)`.
    //   - Infallible Deterministic Replay Contract: once `encode_slice_zero_null` succeeds
    //     (`CodecStatus::Ok`) on a pre-validated `(data_shards, byte_offset, parity_out,
    //     slice_bytes, workspace, pool)` slice during Pass 1 of Mode-2 Shard-EC, replaying
    //     that exact pre-validated slice in Pass 2 MUST be deterministic, allocation-free,
    //     non-throwing, and infallible (`CodecStatus::Ok`) so Pass-2 commit upholds atomicity.
    virtual CodecStatus encode_slice_zero_null(const void* const* data_shards,
                                               size_t byte_offset,
                                               uint8_t* const* parity_out,
                                               size_t slice_bytes,
                                               CodecWorkspace& workspace,
                                               PinnedThreadPool* pool = nullptr) const {
        (void)data_shards;
        (void)byte_offset;
        (void)parity_out;
        (void)slice_bytes;
        (void)workspace;
        (void)pool;
        return CodecStatus::UnsupportedConfig;
    }

    // Optional native-speed LCH block FFT / IFFT hook for Shard-EC Paths B & C:
    //   - Operates in-place on a 64B-aligned slab of `T` rows x `stride` bytes
    //     (`stride % packet_bytes == 0`, row `i` at `slab + i * stride`).
    //   - `inverse == false` => forward FFT_{block_idx}; `inverse == true` => inverse IFFT_{block_idx}.
    //   - Returns `true` if handled natively; `false` instructs Shard-EC to use its built-in
    //     portable radix-2 LCH transform over `ShardECKernelTable`.
    virtual bool lch_block_fft(uint8_t* slab,
                               uint32_t block_idx,
                               size_t stride,
                               bool inverse,
                               PinnedThreadPool* pool = nullptr) const noexcept {
        (void)slab;
        (void)block_idx;
        (void)stride;
        (void)inverse;
        (void)pool;
        return false;
    }

    // Optional native-speed LCH formal derivative hook on a `T` x `stride` slab
    // (`stride % packet_bytes == 0`). Returns `true` if handled natively; `false` falls back
    // to Shard-EC's built-in formal derivative over `ShardECKernelTable`.
    virtual bool lch_formal_deriv(uint8_t* slab,
                                  size_t stride,
                                  PinnedThreadPool* pool = nullptr) const noexcept {
        (void)slab;
        (void)stride;
        (void)pool;
        return false;
    }
};

inline CodecWorkspace make_workspace(const IErasureCodec& codec,
                                     size_t shard_bytes,
                                     bool use_hugepage = true,
                                     bool populate = true) {
    CodecWorkspace ws;
    const size_t req = codec.workspace_bytes(shard_bytes);
    if (req == kWorkspaceOverflow) {
        throw std::bad_alloc();
    }
    if (req > 0) {
        ws.storage = allocate_aligned_buffer(req, use_hugepage, populate);
    }
    return ws;
}

inline const char* to_string(CodecFamily f) noexcept {
    switch (f) {
        case CodecFamily::ReferenceOracleGF256: return "ReferenceOracleGF256";
        case CodecFamily::ReferenceOracleGF65536: return "ReferenceOracleGF65536";
        case CodecFamily::ReferenceOracleFrobeniusARS: return "ReferenceOracleFrobeniusARS";
        case CodecFamily::Regime0_AffineGFNI: return "Regime0_AffineGFNI";
        case CodecFamily::Regime1_LCH_GF256: return "Regime1_LCH_GF256";
        case CodecFamily::Regime2A_FrobeniusARS: return "Regime2A_FrobeniusARS";
        case CodecFamily::Regime2A_FrobeniusDeg4: return "Regime2A_FrobeniusDeg4";
        case CodecFamily::Regime2B_TowerLCH: return "Regime2B_TowerLCH";
        case CodecFamily::Baseline_SplitNibble: return "Baseline_SplitNibble";
        case CodecFamily::Baseline_GFNI_Standard: return "Baseline_GFNI_Standard";
        case CodecFamily::Baseline_ISAL: return "Baseline_ISAL";
    }
    return "Unknown";
}

inline const char* to_string(StageRadix r) noexcept {
    switch (r) {
        case StageRadix::Radix2: return "Radix2";
        case StageRadix::Radix4_Cantor: return "Radix4_Cantor";
        case StageRadix::Radix4_DecoupledF4: return "Radix4_DecoupledF4";
        case StageRadix::Radix8: return "Radix8";
        case StageRadix::Radix16: return "Radix16";
        case StageRadix::DirectMatrix: return "DirectMatrix";
    }
    return "Unknown";
}

inline const char* to_string(ParallelStrategy p) noexcept {
    switch (p) {
        case ParallelStrategy::SingleThread: return "SingleThread";
        case ParallelStrategy::ShardChunkParallel: return "ShardChunkParallel";
        case ParallelStrategy::ButterflyParallel: return "ButterflyParallel";
        case ParallelStrategy::Hybrid2DCCD: return "Hybrid2DCCD";
    }
    return "Unknown";
}

inline const char* to_string(ErasurePattern e) noexcept {
    switch (e) {
        case ErasurePattern::AllParity: return "AllParity";
        case ErasurePattern::MaxDataErasures: return "MaxDataErasures";
        case ErasurePattern::UniformRandom: return "UniformRandom";
        case ErasurePattern::BurstAcrossCoset: return "BurstAcrossCoset";
        case ErasurePattern::AdversarialFrobeniusHasse: return "AdversarialFrobeniusHasse";
    }
    return "Unknown";
}

inline const char* to_string(CodecStatus s) noexcept {
    switch (s) {
        case CodecStatus::Ok: return "Ok";
        case CodecStatus::InvalidArguments: return "InvalidArguments";
        case CodecStatus::TooManyErasures: return "TooManyErasures";
        case CodecStatus::UnalignedBuffer: return "UnalignedBuffer";
        case CodecStatus::WorkspaceTooSmall: return "WorkspaceTooSmall";
        case CodecStatus::UnsupportedConfig: return "UnsupportedConfig";
        case CodecStatus::InternalError: return "InternalError";
    }
    return "Unknown";
}

}  // namespace fafft
