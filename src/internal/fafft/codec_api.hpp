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

inline constexpr size_t ceil_div_sz(size_t a, size_t b) noexcept {
    return (b == 0u) ? 0u : (a / b + ((a % b) != 0u ? size_t{1u} : size_t{0u}));
}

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
};

inline CodecWorkspace make_workspace(const IErasureCodec& codec,
                                     size_t shard_bytes,
                                     bool use_hugepage = true,
                                     bool populate = true) {
    CodecWorkspace ws;
    const size_t req = codec.workspace_bytes(shard_bytes);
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
