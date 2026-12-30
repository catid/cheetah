#pragma once

// Internal Prepared Repair Plan & Shared Immutable Decode-Plan Contracts (Track 0 / T0.2).
//
// Strictly internal `cheetah_core` C++ engine API (`src/internal/core/repair_contract.hpp`,
// zero public CHEETAH_2.0 C ABI exposure; exercised directly by internal multi-stripe C++ tests):
//   - Defines `RepairPlanDescriptor`, engine-private `IPreparedRepairPayload`,
//     immutable thread-safe `PreparedRepairPlan`, and lockstep multi-stripe
//     `SharedDecodePlan` (`7.5a`).
//   - Defines `RepairPlanVtable` so frozen-header engines (Regime0/1/2B/2B32) can
//     install specialized ALGO-01/ALGO-08/POLISH-05 repair implementations strictly
//     from their `.cpp` TUs without editing Track-0 headers.
//   - Ownership & Concurrency Contract:
//       * A `PreparedRepairPlan` (and `SharedDecodePlan`) is 100% immutable after
//         `prepare_repair_plan()` returns `CodecStatus::Ok`.
//       * It borrows NO caller shard or workspace pointers and holds ONLY its own
//         coordinate/survivor metadata and immutable `payload`.
//       * Any number of threads / lockstep stripes may concurrently invoke
//         `IErasureCodec::execute_repair_plan(plan, ...)` on the SAME `const IErasureCodec`
//         and SAME `const PreparedRepairPlan` (or `SharedDecodePlan`), provided each call
//         uses disjoint writable output buffers, a disjoint `CodecWorkspace`, AND either
//         `pool == nullptr` or a disjoint / externally-serialized `PinnedThreadPool*`
//         (`PinnedThreadPool` is a single-dispatcher pool and is NOT concurrent-safe across
//         overlapping dispatches).
//       * A `PreparedRepairPlan` MUST only be executed on the exact `IErasureCodec`
//         instance that created it (`plan.matches_codec(this)` with matching family/K/M).

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

namespace cheetah_core {

class IErasureCodec;
class PinnedThreadPool;
struct CodecWorkspace;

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

// Classification of the concrete recovery strategy chosen by an engine when preparing
// a `PreparedRepairPlan`. Strictly internal diagnostic/dispatch metadata (wire-neutral).
enum class RepairStrategy : uint8_t {
    FallbackDecode = 0,       // Delegates to `IErasureCodec::decode()` with snapshotted mask
    ZeroLoss = 1,             // No required recovery work (e == 0, or DataOnly with ed == 0)
    SingleXor = 2,            // 1-erasure pure XOR fastpath (0 field multiplications)
    DirectRow0Fast = 3,       // Direct M >= 3 surviving row-0 fastpath (e == 1 pure XOR / e == 2 1-MAC+XOR)
    ScaledCauchy = 4,         // Prepared O(e^2) scaled-Cauchy / barycentric matrix repair (ALGO-01)
    SubfieldBarycentric = 5,  // GF(2^16)-subfield-factored GF(2^32) residual repair (ALGO-08)
    CroppedLch = 6,           // Cropped inverse-transform parity recovery (ALGO-02)
    ReducedQuotientLch = 7,   // Reduced-degree quotient locator HighRate Alg-5 (ALGO-03)
    FullLch = 8               // General LCH decode plan (e.g., precomputed FWHT/locator state)
};

// Immutable metadata describing the erasure geometry, coordinate layout, selected
// survivors, and coefficient footprint of a prepared repair plan.
struct RepairPlanDescriptor {
    uint32_t K = 0u;
    uint32_t M = 0u;
    uint32_t N = 0u;

    uint8_t  field_bits = 8u;         // 8, 16, or 32
    uint16_t packet_bytes = 64u;      // 64 (GF8/GF16) or 128 (GF32)
    bool     planar_altmap = true;    // 64B [32B lo|32B hi] (GF16) or 128B [32B x 4] (GF32)

    DecodeMode     decode_mode = DecodeMode::RecoverAllErased;
    RepairStrategy strategy = RepairStrategy::FallbackDecode;

    uint32_t erased_data_count = 0u;
    uint32_t erased_parity_count = 0u;
    uint32_t total_erased_count = 0u;
    uint32_t survivor_count = 0u;

    // Approximate byte footprint of precomputed engine coefficient / locator tables
    // retained inside `PreparedRepairPlan::payload` (0 for FallbackDecode / ZeroLoss).
    size_t coeff_bytes = 0u;

    // True iff the plan is strictly read-only during execution and safe to share across
    // concurrent lockstep multi-chunk stripes (7.5a) with disjoint outputs & workspaces.
    bool immutable_shared_safe = true;

    // Sorted ascending shard indices:
    //   - erased_data_indices:       entries in [0, K)
    //   - erased_parity_indices:     parity-relative entries in [0, M)
    //   - selected_survivor_indices: canonical shard indices in [0, N) participating in repair
    //   - erased_mask:               normalized 0/1 mask of length N
    std::vector<uint32_t> erased_data_indices;
    std::vector<uint32_t> erased_parity_indices;
    std::vector<uint32_t> selected_survivor_indices;
    std::vector<uint8_t>  erased_mask;
};

// Polymorphic base for engine-private immutable coefficient/locator payloads attached
// to a `PreparedRepairPlan`. Concrete engines subclass this privately in their `.cpp` TUs.
class IPreparedRepairPayload {
public:
    virtual ~IPreparedRepairPayload() = default;
};

// Immutable, copyable, thread-safe prepared repair handle (ALGO-01 / POLISH-05 / 7.5a).
// Zero caller buffer pointers are stored; all precomputed algebraic state lives inside
// `desc` and read-only `payload`.
struct PreparedRepairPlan {
    const void* owner_codec = nullptr;
    uint64_t    codec_tag = 0u;
    RepairPlanDescriptor desc{};
    std::shared_ptr<const IPreparedRepairPayload> payload;

    bool valid() const noexcept {
        if (owner_codec == nullptr || desc.K == 0u) {
            return false;
        }
        const uint64_t sum_n = static_cast<uint64_t>(desc.K) + static_cast<uint64_t>(desc.M);
        if (sum_n != static_cast<uint64_t>(desc.N) || sum_n > uint64_t{16777216u}) {
            return false;
        }
        if (desc.decode_mode != DecodeMode::RecoverDataOnly &&
            desc.decode_mode != DecodeMode::RecoverAllErased) {
            return false;
        }
        if (desc.erased_mask.size() != static_cast<size_t>(desc.N)) {
            return false;
        }
        const uint64_t sum_e = static_cast<uint64_t>(desc.erased_data_count) +
                               static_cast<uint64_t>(desc.erased_parity_count);
        if (sum_e != static_cast<uint64_t>(desc.total_erased_count) ||
            desc.total_erased_count > desc.M) {
            return false;
        }
        if (desc.erased_data_indices.size() != static_cast<size_t>(desc.erased_data_count) ||
            desc.erased_parity_indices.size() != static_cast<size_t>(desc.erased_parity_count)) {
            return false;
        }
        return true;
    }

    bool matches_codec(const void* codec_ptr) const noexcept {
        return codec_ptr != nullptr && owner_codec == codec_ptr;
    }

    bool matches_mask(const uint8_t* mask, uint32_t n) const noexcept {
        if (!mask || n != desc.N || desc.erased_mask.size() != static_cast<size_t>(n)) {
            return false;
        }
        for (uint32_t i = 0u; i < n; ++i) {
            const uint8_t bit = (mask[i] != 0u) ? uint8_t{1u} : uint8_t{0u};
            if (desc.erased_mask[i] != bit) {
                return false;
            }
        }
        return true;
    }

    const RepairPlanDescriptor& descriptor() const noexcept {
        return desc;
    }

    template <typename PayloadT>
    const PayloadT* payload_as() const noexcept {
        return static_cast<const PayloadT*>(payload.get());
    }
};

// 7.5a Shared Immutable Multi-Stripe Decode Plan handle:
//   A read-only `std::shared_ptr<const PreparedRepairPlan>` intended to be shared
//   across lockstep multi-chunk stripes without per-stripe erasure-locator inversion
//   (except GF(2^16) shapes whose coefficient/twiddle tables exceed the 4 MiB cap
//   `kPreparedDirectMaxCoeffBytes`, which fall back to workspace-resident `FallbackDecode`
//   or streaming twiddle reconstruction to bound persistent plan memory) and zero synchronization
//   overhead on the plan itself. Concurrent callers MUST pass disjoint writable outputs,
//   disjoint `CodecWorkspace` instances, and `pool == nullptr` (or disjoint /
//   externally-serialized `PinnedThreadPool*` instances).
using SharedDecodePlan = std::shared_ptr<const PreparedRepairPlan>;

// Validate `erased_mask` and populate canonical geometry & index vectors in `out`.
// Self-reprepare safe: reads `erased_mask` completely into a local temporary before
// replacing `out` (safe even when `erased_mask == out.erased_mask.data()`).
// Selects canonical default survivors (all surviving data + first `erased_data_count`
// surviving parities); engines may refine `out.selected_survivor_indices` as needed.
inline CodecStatus build_repair_descriptor(uint32_t K,
                                           uint32_t M,
                                           uint8_t field_bits,
                                           uint16_t packet_bytes,
                                           bool planar_altmap,
                                           const uint8_t* erased_mask,
                                           DecodeMode mode,
                                           RepairPlanDescriptor& out) {
    if (K == 0u || !erased_mask) {
        out = RepairPlanDescriptor{};
        return CodecStatus::InvalidArguments;
    }
    if (mode != DecodeMode::RecoverDataOnly && mode != DecodeMode::RecoverAllErased) {
        out = RepairPlanDescriptor{};
        return CodecStatus::InvalidArguments;
    }
    if (static_cast<uint64_t>(K) + static_cast<uint64_t>(M) > uint64_t{16777216u}) {
        out = RepairPlanDescriptor{};
        return CodecStatus::InvalidArguments;
    }
    const uint32_t N = K + M;
    RepairPlanDescriptor tmp{};
    tmp.K = K;
    tmp.M = M;
    tmp.N = N;
    tmp.field_bits = field_bits;
    tmp.packet_bytes = packet_bytes;
    tmp.planar_altmap = planar_altmap;
    tmp.decode_mode = mode;
    tmp.immutable_shared_safe = true;

    tmp.erased_mask.resize(N);
    uint32_t ed = 0u;
    uint32_t ep = 0u;
    for (uint32_t i = 0u; i < N; ++i) {
        const uint8_t bit = (erased_mask[i] != 0u) ? uint8_t{1u} : uint8_t{0u};
        tmp.erased_mask[i] = bit;
        if (bit != 0u) {
            if (i < K) ++ed;
            else ++ep;
        }
    }
    if (ed + ep > M) {
        out = RepairPlanDescriptor{};
        return CodecStatus::TooManyErasures;
    }

    tmp.erased_data_count = ed;
    tmp.erased_parity_count = ep;
    tmp.total_erased_count = ed + ep;
    tmp.erased_data_indices.reserve(ed);
    tmp.erased_parity_indices.reserve(ep);
    tmp.selected_survivor_indices.reserve(K);

    for (uint32_t i = 0u; i < K; ++i) {
        if (tmp.erased_mask[i] != 0u) {
            tmp.erased_data_indices.push_back(i);
        } else {
            tmp.selected_survivor_indices.push_back(i);
        }
    }
    uint32_t chosen_par = 0u;
    for (uint32_t r = 0u; r < M; ++r) {
        if (tmp.erased_mask[K + r] != 0u) {
            tmp.erased_parity_indices.push_back(r);
        } else if (chosen_par < ed) {
            tmp.selected_survivor_indices.push_back(K + r);
            ++chosen_par;
        }
    }
    tmp.survivor_count = static_cast<uint32_t>(tmp.selected_survivor_indices.size());
    out = std::move(tmp);
    return CodecStatus::Ok;
}

// Optional static dispatch table installed via `IErasureCodec::set_repair_plan_vtable()`
// so frozen-header engines (Regime0/1/2B/2B32) can implement specialized prepared repair
// purely inside their `.cpp` TUs without modifying Track-0 headers.
// Contract for custom `prepare` hooks:
//   - On `CodecStatus::Ok`, MUST set `out_plan.owner_codec = static_cast<const void*>(codec)`
//     and `out_plan.codec_tag = static_cast<uint64_t>(codec->family())` with `out_plan.valid() == true`.
//   - `IErasureCodec::prepare_repair_plan()` resets only `owner_codec`/`codec_tag`/`payload` before
//     invoking `prepare` (leaving `out_plan.desc.erased_mask` intact until `build_repair_descriptor()`
//     snapshots `erased_mask` into a local temporary and replaces `out_plan.desc`), preserving self-reprepare safety.
struct RepairPlanVtable {
    size_t (*workspace_bytes)(const IErasureCodec* codec,
                              const void* ctx,
                              const PreparedRepairPlan& plan,
                              size_t shard_bytes) noexcept = nullptr;
    CodecStatus (*prepare)(const IErasureCodec* codec,
                           const void* ctx,
                           const uint8_t* erased_mask,
                           DecodeMode mode,
                           PreparedRepairPlan& out_plan) = nullptr;
    CodecStatus (*execute)(const IErasureCodec* codec,
                           const void* ctx,
                           const PreparedRepairPlan& plan,
                           uint8_t* const* shards,
                           size_t shard_bytes,
                           CodecWorkspace& workspace,
                           PinnedThreadPool* pool) = nullptr;
};

}  // namespace cheetah_core
