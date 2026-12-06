// Baseline-ISA portable codec orchestration for Cheetah:
//   - PortableDirectGF256   (wire-exact with Regime0DirectGF256)
//   - PortableDirectGF65536 (wire-exact with Regime0DirectGF65536)
//   - PortableLCHGF256      (wire-exact with Regime1GF256LCH, High/Low/MidRate)
//   - PortableTowerLCH      (wire-exact with Regime2BTowerLCH, High/Low/MidRate)
//   - Regime2A FAFFT 3A/3B/4B routed directly via R2AKernelTable!
//
// Compiles with ZERO non-baseline SIMD flags on every CPU architecture.
// Zero heap allocations in encode()/decode(); strict const-safety on surviving
// shards; full PinnedThreadPool parallelism.

#include "portable_factory.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "fafft/gf256.hpp"
#include "fafft/gf65536_tower.hpp"
#include "fafft/regime2a_frobenius_ars.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"

namespace fafft::portable {

namespace {

constexpr size_t kMinTileBytes = 64u;
constexpr size_t kDefaultChunkBytes = 4096u;
constexpr uint32_t kOrder8 = 256u;
constexpr uint32_t kModulus8 = 255u;
constexpr uint32_t kOrder16 = 65536u;
constexpr uint32_t kModulus16 = 65535u;
constexpr std::array<uint8_t, 8> kCantor8 = {
    0x01, 0xBC, 0x5C, 0x0C, 0xAE, 0x5A, 0x0E, 0x84
};

inline constexpr size_t align64(size_t n) noexcept {
    return (n + 63u) & ~size_t(63u);
}

inline size_t clamp_tile_bytes(size_t req) noexcept {
    size_t c = (req == 0u) ? kDefaultChunkBytes : req;
    c = align64(c);
    return std::max<size_t>(kMinTileBytes, c);
}

inline uint32_t next_pow2_u32(uint32_t x) noexcept {
    if (x <= 1u) return 1u;
    return uint32_t{1} << (32u - static_cast<uint32_t>(std::countl_zero(x - 1u)));
}

inline uint32_t log2_pow2_u32(uint32_t x) noexcept {
    return (x <= 1u) ? 0u : static_cast<uint32_t>(std::countr_zero(x));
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

struct PortableTowerLogExp {
    uint8_t alpha = kDefaultTowerAlpha;
    std::vector<uint16_t> exp_tbl;
    std::vector<uint16_t> log_tbl;

    explicit PortableTowerLogExp(uint8_t alpha_in)
        : alpha(alpha_in), exp_tbl(kOrder16, 0), log_tbl(kOrder16, 0) {
        constexpr std::array<uint32_t, 4> kFactors = {3u, 5u, 17u, 257u};
        uint16_t gen = 0;
        for (uint32_t cand = 256u; cand < kOrder16; ++cand) {
            bool ok = true;
            for (uint32_t p : kFactors) {
                if (tower_pow(static_cast<uint16_t>(cand), kModulus16 / p, alpha) == 1u) {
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
        for (uint32_t i = 0u; i < kModulus16; ++i) {
            exp_tbl[i] = cur;
            log_tbl[cur] = static_cast<uint16_t>(i);
            cur = tower_mul(cur, gen, alpha);
        }
        exp_tbl[kModulus16] = 1u;
        log_tbl[0] = 0u;
    }
};

const PortableTowerLogExp* get_portable_tower_log_exp(uint8_t alpha) {
    static std::mutex mu;
    static std::array<std::shared_ptr<const PortableTowerLogExp>, 256> cache{};
    std::lock_guard<std::mutex> lk(mu);
    auto& slot = cache[alpha];
    if (!slot) slot = std::make_shared<PortableTowerLogExp>(alpha);
    return slot.get();
}

enum class PortableProfile : uint8_t {
    HighRate = 1,
    LowRate = 2,
    MidRateFull = 3
};

inline PortableProfile choose_profile_auto(uint32_t K, uint32_t R, uint32_t capacity) noexcept {
    const uint32_t t_hi = next_pow2_u32(R);
    const uint32_t p_lo = next_pow2_u32(K);
    const bool high_fits = (static_cast<uint64_t>(t_hi) + K) <= capacity;
    const bool low_fits = (static_cast<uint64_t>(p_lo) + R) <= capacity;
    if (R <= K) {
        if (high_fits) return PortableProfile::HighRate;
        if (low_fits) return PortableProfile::LowRate;
        return PortableProfile::MidRateFull;
    } else {
        if (low_fits) return PortableProfile::LowRate;
        if (high_fits) return PortableProfile::HighRate;
        return PortableProfile::MidRateFull;
    }
}

template <typename Fn>
void run_stripe_parallel(size_t shard_bytes, PinnedThreadPool* pool, Fn&& fn) {
    if (shard_bytes == 0u) return;
    const size_t num_stripes = shard_bytes / 64u;
    if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u) {
        fn(size_t{0}, shard_bytes);
        return;
    }
    pool->dispatch_shard_chunk_parallel(num_stripes, [&](const ThreadContext&, size_t sb, size_t se) {
        if (sb < se) fn(sb * 64u, (se - sb) * 64u);
    });
}

template <typename Fn>
void run_stripe_parallel_tid(size_t shard_bytes, size_t max_slots, PinnedThreadPool* pool, Fn&& fn) {
    if (shard_bytes == 0u) return;
    const size_t num_stripes = shard_bytes / 64u;
    const size_t need_slots =
        (pool && pool->num_threads() > 1u) ? std::min<size_t>(pool->num_threads(), num_stripes) : size_t{1u};
    if (!pool || pool->num_threads() <= 1u || num_stripes <= 1u || need_slots > max_slots) {
        fn(size_t{0}, size_t{0}, shard_bytes);
        return;
    }
    pool->dispatch_shard_chunk_parallel(num_stripes, [&](const ThreadContext& ctx, size_t sb, size_t se) {
        if (sb < se) fn(static_cast<size_t>(ctx.global_tid), sb * 64u, (se - sb) * 64u);
    });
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
public:
    PortableDirectGF256(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > 256u) {
            throw std::invalid_argument("PortableDirectGF256 requires 1 <= K <= N <= 256");
        }
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime0_AffineGFNI;
        cfg_.symbol_bits = 8;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        parity_mat_.assign(static_cast<size_t>(cfg_.M) * cfg_.K, 0u);
        if (cfg_.M == 1u) {
            std::fill(parity_mat_.begin(), parity_mat_.end(), uint8_t{1});
        } else if (cfg_.M == 2u) {
            for (uint32_t j = 0; j < cfg_.K; ++j) {
                parity_mat_[j] = 1u;
                parity_mat_[cfg_.K + j] = kGF256Tables.exp_table[j];
            }
        } else {
            for (uint32_t r = 0; r < cfg_.M; ++r) {
                const uint8_t xr = static_cast<uint8_t>(cfg_.K + r);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    parity_mat_[static_cast<size_t>(r) * cfg_.K + j] =
                        gf256_inv(static_cast<uint8_t>(xr ^ static_cast<uint8_t>(j)));
                }
            }
        }
    }

    const char* name() const noexcept override { return "Portable_Direct_GF256"; }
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
        uint8_t* syn_buf = nullptr;
        size_t tile_cap = 0u;
        size_t slot_stride = 0u;
        size_t num_slots = 1u;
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

        s.tile_cap = std::min<size_t>(shard_bytes, static_cast<size_t>(cfg_.chunk_bytes));
        size_t raw_slot = 0u;
        if (!checked_mul_sz(max_ed, s.tile_cap, raw_slot) ||
            !checked_align64_sz(raw_slot, s.slot_stride)) {
            lay.overflow = true;
            return s;
        }
        const size_t stripes = std::max<size_t>(1u, shard_bytes / 64u);
        s.num_slots = std::min<size_t>(std::max<size_t>(1u, cfg_.num_threads), stripes);
        s.syn_buf = lay.alloc_matrix<uint8_t>(s.num_slots, s.slot_stride);
        return s;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
        CheckedWorkspaceLayout lay;
        (void)layout_ws(lay, shard_bytes);
        return lay.total_bytes();
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace&,
                       PinnedThreadPool* pool) const override {
        if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
        if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < cfg_.K; ++j) if (!data_shards[j]) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0; r < cfg_.M; ++r) if (!parity_shards[r]) return CodecStatus::InvalidArguments;

        const size_t cb = cfg_.chunk_bytes;
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                const size_t cur = off + sub;
                for (uint32_t r = 0; r < cfg_.M; ++r) {
                    uint8_t* dst = parity_shards[r] + cur;
                    const uint8_t* row = parity_mat_.data() + static_cast<size_t>(r) * cfg_.K;
                    kt_->scale_buf(dst, data_shards[0] + cur, slen, row[0]);
                    for (uint32_t j = 1; j < cfg_.K; ++j) {
                        kt_->scale_xor_buf(dst, data_shards[j] + cur, slen, row[j]);
                    }
                }
            }
        });
        return CodecStatus::Ok;
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        if ((shard_bytes & 63u) != 0u || !shards || !erased_mask) return CodecStatus::InvalidArguments;
        uint32_t total_erased = 0, ed_cnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
            if (need && !shards[i]) return CodecStatus::InvalidArguments;
            if (erased_mask[i] != 0) {
                ++total_erased;
                if (i < cfg_.K) ++ed_cnt;
            }
        }
        if (total_erased > cfg_.M) return CodecStatus::TooManyErasures;
        if (total_erased == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;

        const size_t req_ws = workspace_bytes(shard_bytes);
        if (req_ws == kWorkspaceOverflow ||
            (req_ws > 0u && (!workspace.data() || workspace.capacity_bytes() < req_ws))) {
            return CodecStatus::WorkspaceTooSmall;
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
        if (ed > 0u) {
            for (uint32_t a = 0; a < ed; ++a) {
                const uint32_t p = surv_par[a];
                for (uint32_t b = 0; b < ed; ++b) {
                    b_mat[static_cast<size_t>(a) * ed + b] =
                        parity_mat_[static_cast<size_t>(p) * cfg_.K + erased_data[b]];
                }
                for (uint32_t j = 0; j < sd; ++j) {
                    syn_mat[static_cast<size_t>(a) * sd + j] =
                        parity_mat_[static_cast<size_t>(p) * cfg_.K + surv_data[j]];
                }
                dst_ptrs[a] = shards[erased_data[a]];
            }
            for (uint32_t j = 0; j < sd; ++j) sd_srcs[j] = shards[surv_data[j]];
            if (!gf256_invert_matrix(b_mat, b_inv, ed)) return CodecStatus::InternalError;

            run_stripe_parallel_tid(shard_bytes, s.num_slots, pool,
                                    [&](size_t tid, size_t off, size_t len) {
                uint8_t* slot_syn = syn_buf + tid * s.slot_stride;
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t a = 0; a < ed; ++a) {
                        uint8_t* syn = slot_syn + static_cast<size_t>(a) * cb;
                        std::memcpy(syn, shards[cfg_.K + surv_par[a]] + pos, slen);
                        const uint8_t* srow = syn_mat + static_cast<size_t>(a) * sd;
                        for (uint32_t j = 0; j < sd; ++j) {
                            kt_->scale_xor_buf(syn, sd_srcs[j] + pos, slen, srow[j]);
                        }
                    }
                    for (uint32_t a = 0; a < ed; ++a) {
                        uint8_t* dst = dst_ptrs[a] + pos;
                        const uint8_t* irow = b_inv + static_cast<size_t>(a) * ed;
                        kt_->scale_buf(dst, slot_syn, slen, irow[0]);
                        for (uint32_t b = 1; b < ed; ++b) {
                            kt_->scale_xor_buf(dst, slot_syn + static_cast<size_t>(b) * cb, slen, irow[b]);
                        }
                    }
                }
            });
        }

        if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t r = 0; r < ep; ++r) {
                        const uint32_t pidx = erased_par[r];
                        uint8_t* dst = shards[cfg_.K + pidx] + pos;
                        const uint8_t* row = parity_mat_.data() + static_cast<size_t>(pidx) * cfg_.K;
                        kt_->scale_buf(dst, shards[0] + pos, slen, row[0]);
                        for (uint32_t j = 1; j < cfg_.K; ++j) {
                            kt_->scale_xor_buf(dst, shards[j] + pos, slen, row[j]);
                        }
                    }
                }
            });
        }
        return CodecStatus::Ok;
    }

private:
    ScheduleConfig cfg_{};
    const PortableKernelTable* kt_ = nullptr;
    std::vector<uint8_t> parity_mat_;
};

// ============================================================================
// 2. PortableDirectGF65536 (Wire-Exact with Regime0DirectGF65536)
// ============================================================================

class PortableDirectGF65536 final : public IErasureCodec {
public:
    PortableDirectGF65536(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > 65536u) {
            throw std::invalid_argument("PortableDirectGF65536 requires 1 <= K <= N <= 65536");
        }
        alpha_ = gf65536_is_valid_alpha(sc.basis.tower_alpha) ? sc.basis.tower_alpha : kDefaultTowerAlpha;
        planar_ = sc.use_planar_layout;
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime0_AffineGFNI;
        cfg_.symbol_bits = 16;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        cfg_.basis.tower_alpha = alpha_;
        parity_mat_.assign(static_cast<size_t>(cfg_.M) * cfg_.K, 0u);
        parity_tw_.resize(static_cast<size_t>(cfg_.M) * cfg_.K);
        if (cfg_.M == 1u) {
            std::fill(parity_mat_.begin(), parity_mat_.end(), uint16_t{1});
        } else {
            for (uint32_t r = 0; r < cfg_.M; ++r) {
                const uint16_t xr = static_cast<uint16_t>(cfg_.K + r);
                for (uint32_t j = 0; j < cfg_.K; ++j) {
                    parity_mat_[static_cast<size_t>(r) * cfg_.K + j] =
                        tower_inv(static_cast<uint16_t>(xr ^ static_cast<uint16_t>(j)), alpha_);
                }
            }
        }
        for (size_t i = 0; i < parity_mat_.size(); ++i) {
            parity_tw_[i] = make_tower_twiddle(parity_mat_[i], alpha_);
        }
    }

    const char* name() const noexcept override { return "Portable_Direct_GF65536"; }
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
        TowerTwiddle* b_inv_tw = nullptr;
        TowerTwiddle* syn_tw = nullptr;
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
        s.b_inv_tw = lay.alloc_matrix<TowerTwiddle>(max_ed, max_ed);
        s.syn_tw = lay.alloc_matrix<TowerTwiddle>(max_ed, K);
        s.dst_ptrs = lay.alloc_array<uint8_t*>(max_ed);

        const size_t cb = std::min<size_t>(static_cast<size_t>(cfg_.chunk_bytes), size_t{4096u});
        s.tile_cap = std::min<size_t>(shard_bytes, cb);
        size_t raw_slot = 0u;
        if (!checked_mul_sz(max_ed, s.tile_cap, raw_slot) ||
            !checked_align64_sz(raw_slot, s.slot_stride)) {
            lay.overflow = true;
            return s;
        }
        const size_t stripes = std::max<size_t>(1u, shard_bytes / 64u);
        s.num_slots = std::min<size_t>(std::max<size_t>(1u, cfg_.num_threads), stripes);
        s.syn_buf = lay.alloc_matrix<uint8_t>(s.num_slots, s.slot_stride);
        return s;
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (cfg_.M == 0u || shard_bytes == 0u) return 0u;
        CheckedWorkspaceLayout lay;
        (void)layout_ws(lay, shard_bytes);
        return lay.total_bytes();
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace&,
                       PinnedThreadPool* pool) const override {
        if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
        if (cfg_.M == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < cfg_.K; ++j) if (!data_shards[j]) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0; r < cfg_.M; ++r) if (!parity_shards[r]) return CodecStatus::InvalidArguments;

        const size_t cb = std::min<size_t>(cfg_.chunk_bytes, 4096u);
        run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
            alignas(64) uint8_t src_tmp[4096];
            alignas(64) uint8_t dst_tmp[4096];
            for (size_t sub = 0; sub < len; sub += cb) {
                const size_t slen = std::min(cb, len - sub);
                const size_t pos = off + sub;
                for (uint32_t r = 0; r < cfg_.M; ++r) {
                    const TowerTwiddle* row = parity_tw_.data() + static_cast<size_t>(r) * cfg_.K;
                    uint8_t* dst = planar_ ? (parity_shards[r] + pos) : dst_tmp;
                    for (uint32_t j = 0; j < cfg_.K; ++j) {
                        const uint8_t* s = data_shards[j] + pos;
                        if (!planar_) {
                            kt_->deinterleave_64B(src_tmp, s, slen);
                            s = src_tmp;
                        }
                        if (j == 0u) kt_->tower_scale_planar(dst, s, row[0], slen);
                        else kt_->tower_scale_xor_planar(dst, s, row[j], slen);
                    }
                    if (!planar_) kt_->interleave_64B(parity_shards[r] + pos, dst_tmp, slen);
                }
            }
        });
        return CodecStatus::Ok;
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        if ((shard_bytes & 63u) != 0u || !shards || !erased_mask) return CodecStatus::InvalidArguments;
        uint32_t total_erased = 0, ed_cnt = 0;
        for (uint32_t i = 0; i < cfg_.N; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < cfg_.K);
            if (need && !shards[i]) return CodecStatus::InvalidArguments;
            if (erased_mask[i] != 0) {
                ++total_erased;
                if (i < cfg_.K) ++ed_cnt;
            }
        }
        if (total_erased > cfg_.M) return CodecStatus::TooManyErasures;
        if (total_erased == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;

        const size_t req_ws = workspace_bytes(shard_bytes);
        if (req_ws == kWorkspaceOverflow ||
            (req_ws > 0u && (!workspace.data() || workspace.capacity_bytes() < req_ws))) {
            return CodecStatus::WorkspaceTooSmall;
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
        TowerTwiddle* b_inv_tw = s.b_inv_tw;
        TowerTwiddle* syn_tw = s.syn_tw;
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
        if (ed > 0u) {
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

            run_stripe_parallel_tid(shard_bytes, s.num_slots, pool,
                                    [&](size_t tid, size_t off, size_t len) {
                alignas(64) uint8_t src_tmp[4096];
                alignas(64) uint8_t dst_tmp[4096];
                uint8_t* slot_syn = syn_buf + tid * s.slot_stride;
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t a = 0; a < ed; ++a) {
                        uint8_t* syn = slot_syn + static_cast<size_t>(a) * cb;
                        if (planar_) std::memcpy(syn, shards[cfg_.K + surv_par[a]] + pos, slen);
                        else kt_->deinterleave_64B(syn, shards[cfg_.K + surv_par[a]] + pos, slen);
                        const TowerTwiddle* srow = syn_tw + static_cast<size_t>(a) * sd;
                        for (uint32_t j = 0; j < sd; ++j) {
                            const uint8_t* src_p = sd_srcs[j] + pos;
                            if (!planar_) {
                                kt_->deinterleave_64B(src_tmp, src_p, slen);
                                src_p = src_tmp;
                            }
                            kt_->tower_scale_xor_planar(syn, src_p, srow[j], slen);
                        }
                    }
                    for (uint32_t a = 0; a < ed; ++a) {
                        uint8_t* dst = planar_ ? (dst_ptrs[a] + pos) : dst_tmp;
                        const TowerTwiddle* irow = b_inv_tw + static_cast<size_t>(a) * ed;
                        kt_->tower_scale_planar(dst, slot_syn, irow[0], slen);
                        for (uint32_t b = 1; b < ed; ++b) {
                            kt_->tower_scale_xor_planar(
                                dst, slot_syn + static_cast<size_t>(b) * cb, irow[b], slen);
                        }
                        if (!planar_) kt_->interleave_64B(dst_ptrs[a] + pos, dst_tmp, slen);
                    }
                }
            });
        }

        if (mode == DecodeMode::RecoverAllErased && ep > 0u) {
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                alignas(64) uint8_t src_tmp[4096];
                alignas(64) uint8_t dst_tmp[4096];
                for (size_t sub = 0; sub < len; sub += cb) {
                    const size_t slen = std::min(cb, len - sub);
                    const size_t pos = off + sub;
                    for (uint32_t r = 0; r < ep; ++r) {
                        const uint32_t pidx = erased_par[r];
                        const TowerTwiddle* row = parity_tw_.data() + static_cast<size_t>(pidx) * cfg_.K;
                        uint8_t* dst = planar_ ? (shards[cfg_.K + pidx] + pos) : dst_tmp;
                        for (uint32_t j = 0; j < cfg_.K; ++j) {
                            const uint8_t* s = shards[j] + pos;
                            if (!planar_) {
                                kt_->deinterleave_64B(src_tmp, s, slen);
                                s = src_tmp;
                            }
                            if (j == 0u) kt_->tower_scale_planar(dst, s, row[0], slen);
                            else kt_->tower_scale_xor_planar(dst, s, row[j], slen);
                        }
                        if (!planar_) kt_->interleave_64B(shards[cfg_.K + pidx] + pos, dst_tmp, slen);
                    }
                }
            });
        }
        return CodecStatus::Ok;
    }

private:
    ScheduleConfig cfg_{};
    const PortableKernelTable* kt_ = nullptr;
    uint8_t alpha_ = kDefaultTowerAlpha;
    bool planar_ = true;
    std::vector<uint16_t> parity_mat_;
    std::vector<TowerTwiddle> parity_tw_;
};

// ============================================================================
// 3. PortableLCHGF256 (Wire-Exact with Regime1GF256LCH, High/Low/MidRate)
// ============================================================================

class PortableLCHGF256 final : public IErasureCodec {
public:
    PortableLCHGF256(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > kOrder8) {
            throw std::invalid_argument("PortableLCHGF256 requires 1 <= K <= N <= 256");
        }
        cfg_.M = sc.N - sc.K;
        cfg_.family = CodecFamily::Regime1_LCH_GF256;
        cfg_.symbol_bits = 8;
        cfg_.chunk_bytes = static_cast<uint32_t>(clamp_tile_bytes(sc.chunk_bytes));
        cfg_.num_threads = std::max<uint32_t>(1u, sc.num_threads);
        N_ = cfg_.N;
        K_ = cfg_.K;
        M_ = cfg_.M;
        gamma_ = static_cast<uint8_t>(sc.basis.affine_shift & 0xFFu);
        if (sc.basis.gl8_conjugation != 0u && sc.basis.gl8_conjugation != kGF256AffineIdentity) {
            gl8_fwd_ = sc.basis.gl8_conjugation;
            if (!gf256_affine_invert(gl8_fwd_, gl8_inv_)) {
                throw std::invalid_argument("PortableLCHGF256: singular gl8_conjugation");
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
        } else {
            profile_ = choose_profile_auto(K_, M_, kOrder8);
            if (profile_ == PortableProfile::HighRate) {
                block_ = next_pow2_u32(M_);
                n_par_ = next_pow2_u32(block_ + K_);
            } else if (profile_ == PortableProfile::LowRate) {
                block_ = next_pow2_u32(K_);
                n_par_ = next_pow2_u32(block_ + M_);
            } else {
                n_par_ = next_pow2_u32(N_);
                block_ = n_par_;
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

        if (M_ > 0u && profile_ == PortableProfile::MidRateFull) {
            uint8_t enc_erased[256]{};
            uint8_t enc_logs[256]{};
            for (uint32_t i = K_; i < n_par_; ++i) enc_erased[i] = 1u;
            eval_locator_logs(enc_erased, enc_logs);
            for (uint32_t j = 0; j < K_; ++j) mid_enc_lam_[j] = kGF256Tables.exp_table[enc_logs[j]];
            for (uint32_t r = 0; r < M_; ++r) mid_enc_inv_ld_[r] = kGF256Tables.exp_table[kModulus8 - enc_logs[K_ + r]];
        }
    }

    const char* name() const noexcept override { return "Portable_LCH_GF256"; }
    CodecFamily family() const noexcept override { return CodecFamily::Regime1_LCH_GF256; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }

    size_t slab_rows() const noexcept {
        return (profile_ == PortableProfile::MidRateFull) ? static_cast<size_t>(n_par_)
                                                          : (2u * static_cast<size_t>(block_));
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (M_ == 0u || shard_bytes == 0u) return 0u;
        const size_t tile = std::min<size_t>(shard_bytes, cfg_.chunk_bytes);
        const size_t slabs = std::max<size_t>(1u, cfg_.num_threads);
        size_t raw_slab = 0u, aligned_slab = 0u, slabs_bytes = 0u, total = 0u;
        if (!checked_mul_sz(slab_rows(), tile, raw_slab) ||
            !checked_align64_sz(raw_slab, aligned_slab) ||
            !checked_mul_sz(slabs, aligned_slab, slabs_bytes) ||
            !checked_add_sz(align64(4096u), slabs_bytes, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool) const override {
        if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
        if (M_ == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < K_; ++j) if (!data_shards[j]) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0; r < M_; ++r) if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        return encode_internal(data_shards, parity_shards, nullptr, shard_bytes, workspace, pool);
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        if ((shard_bytes & 63u) != 0u || !shards || !erased_mask) return CodecStatus::InvalidArguments;
        uint32_t ed_cnt = 0, ep_cnt = 0;
        for (uint32_t i = 0; i < N_; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < K_);
            if (need && !shards[i]) return CodecStatus::InvalidArguments;
            if (erased_mask[i] != 0) {
                if (i < K_) ++ed_cnt; else ++ep_cnt;
            }
        }
        const uint32_t tot = ed_cnt + ep_cnt;
        if (tot > M_) return CodecStatus::TooManyErasures;
        if (tot == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;
        if (ed_cnt == 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, workspace, pool);
        }
        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            uint32_t eidx = 0;
            for (uint32_t i = 0; i < N_; ++i) if (erased_mask[i] != 0) { eidx = i; break; }
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                bool first = true;
                for (uint32_t i = 0; i < N_; ++i) {
                    if (i == eidx) continue;
                    if (first) { std::memcpy(shards[eidx] + off, shards[i] + off, len); first = false; }
                    else kt_->xor_buf(shards[eidx] + off, shards[i] + off, len);
                }
            });
            return CodecStatus::Ok;
        }
        if (profile_ == PortableProfile::HighRate) {
            return decode_high_alg5(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
        }
        if (profile_ == PortableProfile::LowRate) {
            return decode_low_alg4(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
        }
        return decode_mid_generic(shards, erased_mask, shard_bytes, workspace, pool, mode);
    }

private:
    uint8_t eval_s(uint32_t j, uint8_t x) const noexcept {
        uint8_t y = x;
        for (uint32_t r = 0; r < j; ++r) y = static_cast<uint8_t>(gf256_square(y) ^ gf256_mul(b_[r], y));
        return y;
    }
    uint8_t eval_s_bar(uint32_t j, uint8_t x) const noexcept { return gf256_mul(eval_s(j, x), b_inv_[j]); }
    uint8_t normalizer_p(uint32_t idx) const noexcept {
        uint8_t res = 1u;
        for (uint32_t j = 0; j < 8u && idx != 0u; ++j, idx >>= 1) {
            if (idx & 1u) res = gf256_mul(res, b_[j]);
        }
        return res;
    }

    void eval_locator_logs(const uint8_t* erased_parent, uint8_t* out_logs) const noexcept {
        int64_t f[256];
        for (uint32_t i = 0; i < n_par_; ++i) f[i] = (erased_parent[i] != 0) ? 1 : 0;
        for (uint32_t len = 1u; len < n_par_; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par_; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int64_t u = f[i + j], v = f[i + j + len];
                    f[i + j] = u + v;
                    f[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < n_par_; ++i) f[i] *= fwht_log_g_[i];
        for (uint32_t len = 1u; len < n_par_; len <<= 1) {
            const uint32_t step = len << 1;
            for (uint32_t i = 0; i < n_par_; i += step) {
                for (uint32_t j = 0; j < len; ++j) {
                    const int64_t u = f[i + j], v = f[i + j + len];
                    f[i + j] = u + v;
                    f[i + j + len] = u - v;
                }
            }
        }
        for (uint32_t i = 0; i < n_par_; ++i) {
            const int64_t val = f[i] >> n_dim_;
            out_logs[i] = static_cast<uint8_t>(val % kModulus8);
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

    void fft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t out_lim) const noexcept {
        if (q == 0u || q > 8u || out_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw_[st][shift >> q];
        if (out_lim <= half) {
            for (uint32_t i = 0; i < half; ++i) {
                kt_->scale_xor_buf(slab + static_cast<size_t>(i) * stride,
                                   slab + static_cast<size_t>(half + i) * stride, stride, tw);
            }
            fft_rec(slab, q - 1u, shift, stride, out_lim);
            return;
        }
        for (uint32_t i = 0; i < half; ++i) {
            kt_->gf8_r2_fwd(slab + static_cast<size_t>(i) * stride,
                            slab + static_cast<size_t>(half + i) * stride, stride, tw);
        }
        fft_rec(slab, q - 1u, shift, stride, half);
        fft_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride, out_lim - half);
    }

    void ifft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t in_lim) const noexcept {
        if (q == 0u || q > 8u || in_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const uint8_t tw = stage_tw_[st][shift >> q];
        if (in_lim <= half) {
            ifft_rec(slab, q - 1u, shift, stride, in_lim);
            for (uint32_t i = 0; i < half; ++i) {
                kt_->gf8_r2_inv_zero_hi(slab + static_cast<size_t>(i) * stride,
                                        slab + static_cast<size_t>(half + i) * stride, stride, tw);
            }
            return;
        }
        ifft_rec(slab, q - 1u, shift, stride, half);
        ifft_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride, in_lim - half);
        for (uint32_t i = 0; i < half; ++i) {
            kt_->gf8_r2_inv(slab + static_cast<size_t>(i) * stride,
                            slab + static_cast<size_t>(half + i) * stride, stride, tw);
        }
    }

    void formal_deriv(uint8_t* slab, uint32_t n, size_t stride) const noexcept {
        if (n <= 1u) return;
        const uint32_t log_n = log2_pow2_u32(n);
        for (uint32_t r = 0; r < n; ++r) {
            uint8_t* dst = slab + static_cast<size_t>(r) * stride;
            std::memset(dst, 0, stride);
            for (uint32_t j = 0; j < log_n; ++j) {
                const uint32_t bit = uint32_t{1} << j;
                if ((r & bit) == 0u) {
                    kt_->scale_xor_buf(dst, slab + static_cast<size_t>(r | bit) * stride,
                                       stride, deriv_scale_[j]);
                }
            }
        }
    }

    template <typename TileFn>
    CodecStatus run_tiles(size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool, TileFn&& fn) const {
        const size_t meta = align64(4096u);
        const size_t rows = slab_rows();
        const size_t min_sb = align64(rows * 64u);
        if (!ws.data() || ws.capacity_bytes() < meta + min_sb) return CodecStatus::WorkspaceTooSmall;
        uint8_t* slab_base = ws.data() + meta;
        const size_t avail = ws.capacity_bytes() - meta;
        uint32_t nt = (pool && pool->num_threads() > 1u) ? pool->num_threads() : 1u;
        if (avail < static_cast<size_t>(nt) * min_sb) nt = 1u;
        size_t tile = std::min<size_t>(shard_bytes, cfg_.chunk_bytes);
        while (tile > 64u && static_cast<size_t>(nt) * align64(rows * tile) > avail) {
            tile = align64(tile / 2u);
            if (tile < 64u) tile = 64u;
        }
        const size_t sb = align64(rows * tile);
        const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
        if (nt <= 1u || num_tiles <= 1u) {
            for (size_t t = 0; t < num_tiles; ++t) {
                const size_t off = t * tile;
                fn(slab_base, off, std::min(tile, shard_bytes - off));
            }
            return CodecStatus::Ok;
        }
        pool->dispatch_shard_chunk_parallel(num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) {
            if (tb >= te) return;
            uint8_t* slab = slab_base + static_cast<size_t>(ctx.global_tid) * sb;
            for (size_t t = tb; t < te; ++t) {
                const size_t off = t * tile;
                fn(slab, off, std::min(tile, shard_bytes - off));
            }
        });
        return CodecStatus::Ok;
    }

    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& ws,
                                PinnedThreadPool* pool) const {
        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            if (write_mask && write_mask[0] == 0) return CodecStatus::Ok;
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                std::memcpy(parity_shards[0] + off, data_shards[0] + off, len);
                for (uint32_t j = 1; j < K_; ++j) kt_->xor_buf(parity_shards[0] + off, data_shards[j] + off, len);
            });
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
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                bool init = false;
                uint32_t pos = 0, shift = T;
                while (pos < K_) {
                    const uint32_t take = std::min(T, K_ - pos);
                    uint8_t* dst = init ? tmp : acc;
                    for (uint32_t i = 0; i < T; ++i) {
                        if (i < take) load_slice(dst + static_cast<size_t>(i) * len, data_shards[pos + i], off, len);
                        else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                    }
                    ifft_rec(dst, block_dim_, shift, len, take);
                    if (init) {
                        for (uint32_t i = 0; i < T; ++i) {
                            kt_->xor_buf(acc + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len);
                        }
                    } else init = true;
                    pos += take;
                    shift += T;
                }
                fft_rec(acc, block_dim_, 0u, len, max_out);
                for (uint32_t r = 0; r < max_out; ++r) {
                    if (!write_mask || write_mask[r]) {
                        store_slice(parity_shards[r], acc + static_cast<size_t>(r) * len, off, len);
                    }
                }
            });
        }
        if (profile_ == PortableProfile::LowRate) {
            const uint32_t P = block_;
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
                uint8_t* coeffs = slab;
                uint8_t* ev = slab + static_cast<size_t>(P) * len;
                for (uint32_t i = 0; i < P; ++i) {
                    if (i < K_) load_slice(coeffs + static_cast<size_t>(i) * len, data_shards[i], off, len);
                    else std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(coeffs, block_dim_, 0u, len, K_);
                uint32_t p_done = 0, shift = P;
                while (p_done < M_) {
                    const uint32_t take = std::min(P, M_ - p_done);
                    uint32_t blk_out = take;
                    if (write_mask) {
                        blk_out = 0;
                        for (uint32_t i = 0; i < take; ++i) if (write_mask[p_done + i]) blk_out = i + 1u;
                    }
                    if (blk_out > 0u) {
                        std::memcpy(ev, coeffs, static_cast<size_t>(P) * len);
                        fft_rec(ev, block_dim_, shift, len, blk_out);
                        for (uint32_t i = 0; i < blk_out; ++i) {
                            if (!write_mask || write_mask[p_done + i]) {
                                store_slice(parity_shards[p_done + i], ev + static_cast<size_t>(i) * len, off, len);
                            }
                        }
                    }
                    p_done += take;
                    shift += P;
                }
            });
        }
        uint32_t max_out = N_;
        if (write_mask) {
            max_out = 0;
            for (uint32_t r = 0; r < M_; ++r) if (write_mask[r]) max_out = K_ + r + 1u;
            if (max_out == 0u) return CodecStatus::Ok;
        }
        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            for (uint32_t i = 0; i < n_par_; ++i) {
                if (i < K_) load_scale_slice(slab + static_cast<size_t>(i) * len, data_shards[i], off, len, mid_enc_lam_[i]);
                else std::memset(slab + static_cast<size_t>(i) * len, 0, len);
            }
            ifft_rec(slab, n_dim_, 0u, len, K_);
            formal_deriv(slab, n_par_, len);
            fft_rec(slab, n_dim_, 0u, len, max_out);
            for (uint32_t r = 0; r < M_; ++r) {
                if (!write_mask || write_mask[r]) {
                    scale_store_slice(parity_shards[r], slab + static_cast<size_t>(K_ + r) * len,
                                      off, len, mid_enc_inv_ld_[r]);
                }
            }
        });
    }

    CodecStatus decode_high_alg5(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t ep_cnt,
                                 size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                 DecodeMode mode) const {
        const uint32_t T = block_;
        const uint32_t num_blocks = n_par_ / T;
        uint8_t virt_erased[256]{};
        uint8_t loc_logs[256]{};
        uint8_t blk0_lam[256]{};
        uint32_t v_cnt = 0;
        for (uint32_t r = 0; r < M_; ++r) if (erased_mask[K_ + r]) { virt_erased[r] = 1; ++v_cnt; }
        for (uint32_t i = M_; i < T; ++i) { virt_erased[i] = 1; ++v_cnt; }
        for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) { virt_erased[T + j] = 1; ++v_cnt; }
        if (v_cnt > T) return CodecStatus::TooManyErasures;
        for (uint32_t r = 0; r < M_ && v_cnt < T; ++r) if (!virt_erased[r]) { virt_erased[r] = 1; ++v_cnt; }
        for (uint32_t j = K_; j > 0u && v_cnt < T; --j) if (!virt_erased[T + j - 1u]) { virt_erased[T + j - 1u] = 1; ++v_cnt; }
        eval_locator_logs(virt_erased, loc_logs);

        uint32_t blk0_lim = 0;
        for (uint32_t i = 0; i < T; ++i) {
            if (!virt_erased[i]) { blk0_lam[i] = kGF256Tables.exp_table[loc_logs[i]]; blk0_lim = i + 1u; }
        }
        const uint8_t c_n = c_[n_dim_];
        const uint8_t p_nt = normalizer_p(n_par_ - T);

        const CodecStatus st = run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            uint8_t* h_later = slab;
            uint8_t* tmp = slab + static_cast<size_t>(T) * len;
            bool init = false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * T;
                if (boff >= T + K_) break;
                const uint32_t take = std::min(T, (T + K_) - boff);
                uint32_t in_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (!virt_erased[boff + i]) in_lim = i + 1u;
                if (in_lim == 0u) continue;
                uint8_t* dst = init ? tmp : h_later;
                for (uint32_t i = 0; i < T; ++i) {
                    if (i < in_lim && !virt_erased[boff + i]) {
                        load_slice(dst + static_cast<size_t>(i) * len, shards[boff + i - T], off, len);
                    } else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(dst, block_dim_, boff, len, in_lim);
                if (init) {
                    for (uint32_t i = 0; i < T; ++i) {
                        kt_->xor_buf(h_later + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len);
                    }
                } else init = true;
            }
            if (!init) std::memset(h_later, 0, static_cast<size_t>(T) * len);
            fft_rec(h_later, block_dim_, 0u, len, blk0_lim);
            for (uint32_t i = 0; i < T; ++i) {
                uint8_t* row = h_later + static_cast<size_t>(i) * len;
                if (i < blk0_lim && !virt_erased[i]) {
                    uint8_t* ptmp = tmp + static_cast<size_t>(i) * len;
                    load_slice(ptmp, shards[K_ + i], off, len);
                    kt_->xor_buf(row, ptmp, len);
                    kt_->scale_buf(row, row, len, blk0_lam[i]);
                } else std::memset(row, 0, len);
            }
            ifft_rec(h_later, block_dim_, 0u, len, blk0_lim);
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * T;
                if (boff >= T + K_) break;
                const uint32_t take = std::min(T, (T + K_) - boff);
                uint32_t out_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (erased_mask[boff + i - T]) out_lim = i + 1u;
                if (out_lim == 0u) continue;
                std::memcpy(tmp, h_later, static_cast<size_t>(T) * len);
                fft_rec(tmp, block_dim_, boff, len, out_lim);
                const uint8_t bf = gf256_div(c_n, gf256_mul(p_nt, eval_s(block_dim_, subspace_pt_[boff])));
                for (uint32_t i = 0; i < out_lim; ++i) {
                    const uint32_t coord = boff + i;
                    if (erased_mask[coord - T]) {
                        const uint8_t rev = gf256_mul(bf, kGF256Tables.exp_table[kModulus8 - loc_logs[coord]]);
                        scale_store_slice(shards[coord - T], tmp + static_cast<size_t>(i) * len, off, len, rev);
                    }
                }
            }
        });
        if (st != CodecStatus::Ok) return st;
        if (mode == DecodeMode::RecoverAllErased && ep_cnt > 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, ws, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode_low_alg4(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t ep_cnt,
                                size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                DecodeMode mode) const {
        const uint32_t P = block_;
        const uint32_t num_blocks = n_par_ / P;
        uint8_t erased_parent[256]{};
        uint8_t loc_logs[256]{};
        uint8_t surv_lam[256]{};
        for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) erased_parent[j] = 1;
        for (uint32_t r = 0; r < M_; ++r) if (erased_mask[K_ + r]) erased_parent[P + r] = 1;
        for (uint32_t i = P + M_; i < n_par_; ++i) erased_parent[i] = 1;
        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in = 0, blk0_out = 0;
        for (uint32_t j = 0; j < K_; ++j) {
            if (!erased_parent[j]) { surv_lam[j] = kGF256Tables.exp_table[loc_logs[j]]; blk0_in = j + 1u; }
            else blk0_out = j + 1u;
        }
        for (uint32_t r = 0; r < M_; ++r) {
            if (!erased_parent[P + r]) surv_lam[P + r] = kGF256Tables.exp_table[loc_logs[P + r]];
        }
        const uint8_t c_k = c_[block_dim_];

        const CodecStatus st = run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            uint8_t* g = slab;
            uint8_t* tmp = slab + static_cast<size_t>(P) * len;
            if (blk0_in > 0u) {
                for (uint32_t i = 0; i < P; ++i) {
                    if (i < blk0_in && !erased_parent[i]) {
                        load_scale_slice(g + static_cast<size_t>(i) * len, shards[i], off, len, surv_lam[i]);
                    } else std::memset(g + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(g, block_dim_, 0u, len, blk0_in);
                formal_deriv(g, P, len);
            } else {
                std::memset(g, 0, static_cast<size_t>(P) * len);
            }
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * P;
                if (boff >= P + M_) break;
                const uint32_t take = std::min(P, (P + M_) - boff);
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
                const uint8_t factor = gf256_div(c_k, eval_s(block_dim_, subspace_pt_[boff]));
                for (uint32_t i = 0; i < P; ++i) {
                    kt_->scale_xor_buf(g + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len, factor);
                }
            }
            fft_rec(g, block_dim_, 0u, len, blk0_out);
            for (uint32_t j = 0; j < blk0_out; ++j) {
                if (erased_mask[j]) {
                    const uint8_t inv_ld = kGF256Tables.exp_table[kModulus8 - loc_logs[j]];
                    scale_store_slice(shards[j], g + static_cast<size_t>(j) * len, off, len, inv_ld);
                }
            }
        });
        if (st != CodecStatus::Ok) return st;
        if (mode == DecodeMode::RecoverAllErased && ep_cnt > 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, ws, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode_mid_generic(uint8_t* const* shards, const uint8_t* erased_mask,
                                   size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                   DecodeMode mode) const {
        uint8_t erased_parent[256]{};
        uint8_t loc_logs[256]{};
        for (uint32_t i = 0; i < N_; ++i) if (erased_mask[i]) erased_parent[i] = 1;
        for (uint32_t i = N_; i < n_par_; ++i) erased_parent[i] = 1;
        eval_locator_logs(erased_parent, loc_logs);
        const uint32_t rec_lim = (mode == DecodeMode::RecoverAllErased) ? N_ : K_;
        uint32_t in_lim = 0, out_lim = 0;
        for (uint32_t i = 0; i < N_; ++i) {
            if (!erased_parent[i]) in_lim = i + 1u;
            else if (i < rec_lim) out_lim = i + 1u;
        }
        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            for (uint32_t i = 0; i < n_par_; ++i) {
                if (i < in_lim && !erased_parent[i]) {
                    load_scale_slice(slab + static_cast<size_t>(i) * len, shards[i], off, len,
                                     kGF256Tables.exp_table[loc_logs[i]]);
                } else std::memset(slab + static_cast<size_t>(i) * len, 0, len);
            }
            ifft_rec(slab, n_dim_, 0u, len, in_lim);
            formal_deriv(slab, n_par_, len);
            fft_rec(slab, n_dim_, 0u, len, out_lim);
            for (uint32_t i = 0; i < out_lim; ++i) {
                if (erased_mask[i]) {
                    scale_store_slice(shards[i], slab + static_cast<size_t>(i) * len, off, len,
                                      kGF256Tables.exp_table[kModulus8 - loc_logs[i]]);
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
    std::array<uint8_t, 8> basis_v_{}, b_{}, b_inv_{}, deriv_scale_{}, sbar_gamma_{};
    std::array<uint8_t, 9> c_{};
    std::array<std::array<uint8_t, 8>, 8> sbar_basis_{};
    std::array<std::array<uint8_t, 128>, 8> stage_tw_{};
    std::array<uint8_t, 256> subspace_pt_{};
    std::array<int64_t, 256> fwht_log_g_{};
    std::array<uint8_t, 256> mid_enc_lam_{}, mid_enc_inv_ld_{};
};

// ============================================================================
// 4. PortableTowerLCH (Wire-Exact with Regime2BTowerLCH, High/Low/MidRate)
// ============================================================================

class PortableTowerLCH final : public IErasureCodec {
public:
    PortableTowerLCH(const ScheduleConfig& sc, const PortableKernelTable* kt)
        : cfg_(sc), kt_(kt) {
        if (sc.N == 0u || sc.K == 0u || sc.K > sc.N || sc.N > kOrder16) {
            throw std::invalid_argument("PortableTowerLCH requires 1 <= K <= N <= 65536");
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
                throw std::invalid_argument("PortableLCHGF256: singular gl8_conjugation");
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
        } else {
            profile_ = choose_profile_auto(K_, M_, kOrder16);
            if (profile_ == PortableProfile::HighRate) {
                block_ = next_pow2_u32(M_);
                n_par_ = next_pow2_u32(block_ + K_);
            } else if (profile_ == PortableProfile::LowRate) {
                block_ = next_pow2_u32(K_);
                n_par_ = next_pow2_u32(block_ + M_);
            } else {
                n_par_ = next_pow2_u32(N_);
                block_ = n_par_;
            }
        }
        n_dim_ = log2_pow2_u32(n_par_);
        block_dim_ = log2_pow2_u32(block_);

        subspace_pt_.assign(n_par_, 0u);
        for (uint32_t bit = 0; bit < n_dim_; ++bit) {
            const uint32_t w = uint32_t{1} << bit;
            const uint16_t vb = basis_v_[bit];
            for (uint32_t i = 0; i < w; ++i) subspace_pt_[i + w] = static_cast<uint16_t>(subspace_pt_[i] ^ vb);
        }

        for (uint32_t st = 0; st < n_dim_; ++st) {
            const uint32_t num_cosets = n_par_ >> (st + 1u);
            std::vector<uint16_t> raw(num_cosets, 0u);
            raw[0] = sbar_gamma_[st];
            for (uint32_t b_idx = 0; b_idx < (n_dim_ - st - 1u); ++b_idx) {
                const uint32_t w = uint32_t{1} << b_idx;
                const uint16_t delta = sbar_basis_[st][st + 1u + b_idx];
                for (uint32_t i = 0; i < w; ++i) raw[i + w] = static_cast<uint16_t>(raw[i] ^ delta);
            }
            stage_tw_[st].resize(num_cosets);
            for (uint32_t i = 0; i < num_cosets; ++i) stage_tw_[st][i] = make_tower_twiddle(raw[i], alpha_);
        }

        log_exp_ = get_portable_tower_log_exp(alpha_);
        if (M_ > 0u && !(profile_ == PortableProfile::HighRate && M_ == 1u)) {
            subspace_log_.assign(n_par_, 0u);
            active_walsh_kernel_.assign(n_par_, 0u);
            for (uint32_t i = 1u; i < n_par_; ++i) {
                const uint16_t lg = log_exp_->log_tbl[subspace_pt_[i]];
                subspace_log_[i] = lg;
                active_walsh_kernel_[i] = lg;
            }
            fwht_mod_65535_u16(active_walsh_kernel_.data(), n_par_);
            const uint16_t inv_n = static_cast<uint16_t>((kOrder16 / n_par_) % kModulus16);
            for (uint32_t i = 0; i < n_par_; ++i) {
                active_walsh_kernel_[i] = mul_mod_65535(active_walsh_kernel_[i], inv_n);
            }
        }
        if (M_ > 0u && profile_ == PortableProfile::MidRateFull) {
            std::vector<uint8_t> enc_er(n_par_, 0u);
            for (uint32_t i = K_; i < n_par_; ++i) enc_er[i] = 1u;
            std::vector<uint16_t> logs(n_par_, 0u);
            eval_locator_logs(enc_er.data(), logs.data());
            mid_enc_lam_tw_.resize(K_);
            for (uint32_t j = 0; j < K_; ++j) mid_enc_lam_tw_[j] = make_tower_twiddle(log_exp_->exp_tbl[logs[j]], alpha_);
            mid_enc_inv_ld_tw_.resize(M_);
            for (uint32_t r = 0; r < M_; ++r) {
                mid_enc_inv_ld_tw_[r] = make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - logs[K_ + r]], alpha_);
            }
        }
    }

    const char* name() const noexcept override { return "Portable_TowerLCH_GF65536"; }
    CodecFamily family() const noexcept override { return CodecFamily::Regime2B_TowerLCH; }
    const ScheduleConfig& config() const noexcept override { return cfg_; }

    size_t meta_bytes() const noexcept {
        return align64(static_cast<size_t>(n_par_) * sizeof(uint8_t)) +
               align64(static_cast<size_t>(n_par_) * sizeof(uint16_t)) +
               align64(static_cast<size_t>(n_par_) * sizeof(TowerTwiddle));
    }

    size_t slab_rows() const noexcept {
        return (profile_ == PortableProfile::MidRateFull) ? static_cast<size_t>(n_par_)
                                                          : (2u * static_cast<size_t>(block_));
    }

    size_t workspace_bytes(size_t shard_bytes) const noexcept override {
        if (M_ == 0u || shard_bytes == 0u) return 0u;
        const size_t tile = std::min<size_t>(shard_bytes, cfg_.chunk_bytes);
        const size_t slabs = std::max<size_t>(1u, cfg_.num_threads);
        size_t raw_slab = 0u, aligned_slab = 0u, slabs_bytes = 0u, total = 0u;
        if (!checked_mul_sz(slab_rows(), tile, raw_slab) ||
            !checked_align64_sz(raw_slab, aligned_slab) ||
            !checked_mul_sz(slabs, aligned_slab, slabs_bytes) ||
            !checked_add_sz(meta_bytes(), slabs_bytes, total)) {
            return kWorkspaceOverflow;
        }
        return total;
    }

    CodecStatus encode(const uint8_t* const* data_shards,
                       uint8_t* const* parity_shards,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool) const override {
        if ((shard_bytes & 63u) != 0u) return CodecStatus::InvalidArguments;
        if (M_ == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (!data_shards || !parity_shards) return CodecStatus::InvalidArguments;
        for (uint32_t j = 0; j < K_; ++j) if (!data_shards[j]) return CodecStatus::InvalidArguments;
        for (uint32_t r = 0; r < M_; ++r) if (!parity_shards[r]) return CodecStatus::InvalidArguments;
        return encode_internal(data_shards, parity_shards, nullptr, shard_bytes, workspace, pool);
    }

    CodecStatus decode(uint8_t* const* shards,
                       const uint8_t* erased_mask,
                       size_t shard_bytes,
                       CodecWorkspace& workspace,
                       PinnedThreadPool* pool,
                       DecodeMode mode) const override {
        if ((shard_bytes & 63u) != 0u || !shards || !erased_mask) return CodecStatus::InvalidArguments;
        uint32_t ed_cnt = 0, ep_cnt = 0;
        for (uint32_t i = 0; i < N_; ++i) {
            const bool need = (erased_mask[i] == 0) || (mode == DecodeMode::RecoverAllErased) || (i < K_);
            if (need && !shards[i]) return CodecStatus::InvalidArguments;
            if (erased_mask[i] != 0) {
                if (i < K_) ++ed_cnt; else ++ep_cnt;
            }
        }
        const uint32_t tot = ed_cnt + ep_cnt;
        if (tot > M_) return CodecStatus::TooManyErasures;
        if (tot == 0u || shard_bytes == 0u) return CodecStatus::Ok;
        if (mode == DecodeMode::RecoverDataOnly && ed_cnt == 0u) return CodecStatus::Ok;
        if (ed_cnt == 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, workspace, pool);
        }
        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            uint32_t eidx = 0;
            for (uint32_t i = 0; i < N_; ++i) if (erased_mask[i] != 0) { eidx = i; break; }
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                bool first = true;
                for (uint32_t i = 0; i < N_; ++i) {
                    if (i == eidx) continue;
                    if (first) { std::memcpy(shards[eidx] + off, shards[i] + off, len); first = false; }
                    else kt_->xor_buf(shards[eidx] + off, shards[i] + off, len);
                }
            });
            return CodecStatus::Ok;
        }
        if (profile_ == PortableProfile::HighRate) {
            return decode_high_alg5(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
        }
        if (profile_ == PortableProfile::LowRate) {
            return decode_low_alg4(shards, erased_mask, ep_cnt, shard_bytes, workspace, pool, mode);
        }
        return decode_mid_generic(shards, erased_mask, shard_bytes, workspace, pool, mode);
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
    uint16_t normalizer_p(uint32_t idx) const noexcept {
        uint16_t res = 1u;
        for (uint32_t j = 0; j < 16u && idx != 0u; ++j, idx >>= 1) {
            if (idx & 1u) res = tower_mul(res, b_[j], alpha_);
        }
        return res;
    }

    void eval_locator_logs(const uint8_t* erased_parent, uint16_t* out_logs) const noexcept {
        uint32_t cnt = 0;
        for (uint32_t i = 0; i < n_par_; ++i) cnt += (erased_parent[i] != 0);
        if (cnt <= 16u || n_par_ <= 16u) {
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
        fwht_mod_65535_u16(out_logs, n_par_);
        for (uint32_t i = 0; i < n_par_; ++i) out_logs[i] = mul_mod_65535(out_logs[i], active_walsh_kernel_[i]);
        fwht_mod_65535_u16(out_logs, n_par_);
    }

    void load_slice(uint8_t* dst, const uint8_t* src, size_t off, size_t len) const noexcept {
        if (use_planar_) std::memcpy(dst, src + off, len);
        else kt_->deinterleave_64B(dst, src + off, len);
        if (has_gl8_) kt_->affine_inplace(dst, gl8_fwd_, len);
    }
    void load_scale_slice(uint8_t* dst, const uint8_t* src, size_t off, size_t len, const TowerTwiddle& tw) const noexcept {
        if (tw.kind == TwiddleKind::Zero) { std::memset(dst, 0, len); return; }
        if (use_planar_ && !has_gl8_) { kt_->tower_scale_planar(dst, src + off, tw, len); return; }
        load_slice(dst, src, off, len);
        if (tw.kind != TwiddleKind::One) kt_->tower_scale_planar(dst, dst, tw, len);
    }
    void store_slice(uint8_t* dst, uint8_t* src, size_t off, size_t len) const noexcept {
        if (has_gl8_) kt_->affine_inplace(src, gl8_inv_, len);
        if (use_planar_) std::memcpy(dst + off, src, len);
        else kt_->interleave_64B(dst + off, src, len);
    }
    void scale_store_slice(uint8_t* dst, uint8_t* src, size_t off, size_t len, const TowerTwiddle& tw) const noexcept {
        if (use_planar_ && !has_gl8_) { kt_->tower_scale_planar(dst + off, src, tw, len); return; }
        kt_->tower_scale_planar(src, src, tw, len);
        store_slice(dst, src, off, len);
    }

    void fft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t out_lim) const noexcept {
        if (q == 0u || q > 16u || out_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw_[st][shift >> q];
        if (out_lim <= half) {
            for (uint32_t i = 0; i < half; ++i) {
                kt_->tower_scale_xor_planar(slab + static_cast<size_t>(i) * stride,
                                            slab + static_cast<size_t>(half + i) * stride, tw, stride);
            }
            fft_rec(slab, q - 1u, shift, stride, out_lim);
            return;
        }
        for (uint32_t i = 0; i < half; ++i) {
            kt_->tower_r2_fwd_planar(slab + static_cast<size_t>(i) * stride,
                                     slab + static_cast<size_t>(half + i) * stride, tw, stride);
        }
        fft_rec(slab, q - 1u, shift, stride, half);
        fft_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride, out_lim - half);
    }

    void ifft_rec(uint8_t* slab, uint32_t q, uint32_t shift, size_t stride, uint32_t in_lim) const noexcept {
        if (q == 0u || q > 16u || in_lim == 0u) return;
        const uint32_t sz = uint32_t{1} << q;
        const uint32_t half = sz >> 1;
        const uint32_t st = q - 1u;
        const TowerTwiddle& tw = stage_tw_[st][shift >> q];
        if (in_lim <= half) {
            ifft_rec(slab, q - 1u, shift, stride, in_lim);
            for (uint32_t i = 0; i < half; ++i) {
                kt_->tower_r2_inv_zero_hi_planar(slab + static_cast<size_t>(i) * stride,
                                                 slab + static_cast<size_t>(half + i) * stride, tw, stride);
            }
            return;
        }
        ifft_rec(slab, q - 1u, shift, stride, half);
        ifft_rec(slab + static_cast<size_t>(half) * stride, q - 1u, shift + half, stride, in_lim - half);
        for (uint32_t i = 0; i < half; ++i) {
            kt_->tower_r2_inv_planar(slab + static_cast<size_t>(i) * stride,
                                     slab + static_cast<size_t>(half + i) * stride, tw, stride);
        }
    }

    void formal_deriv(uint8_t* slab, uint32_t n, size_t stride) const noexcept {
        if (n <= 1u) return;
        const uint32_t log_n = log2_pow2_u32(n);
        for (uint32_t r = 0; r < n; ++r) {
            uint8_t* dst = slab + static_cast<size_t>(r) * stride;
            std::memset(dst, 0, stride);
            for (uint32_t j = 0; j < log_n; ++j) {
                const uint32_t bit = uint32_t{1} << j;
                if ((r & bit) == 0u) {
                    kt_->tower_scale_xor_planar(dst, slab + static_cast<size_t>(r | bit) * stride,
                                                deriv_tw_[j], stride);
                }
            }
        }
    }

    template <typename TileFn>
    CodecStatus run_tiles(size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool, TileFn&& fn) const {
        const size_t meta = meta_bytes();
        const size_t rows = slab_rows();
        const size_t min_sb = align64(rows * 64u);
        if (!ws.data() || ws.capacity_bytes() < meta + min_sb) return CodecStatus::WorkspaceTooSmall;
        uint8_t* slab_base = ws.data() + meta;
        const size_t avail = ws.capacity_bytes() - meta;
        uint32_t nt = (pool && pool->num_threads() > 1u) ? pool->num_threads() : 1u;
        if (avail < static_cast<size_t>(nt) * min_sb) nt = 1u;
        size_t tile = std::min<size_t>(shard_bytes, cfg_.chunk_bytes);
        while (tile > 64u && static_cast<size_t>(nt) * align64(rows * tile) > avail) {
            tile = align64(tile / 2u);
            if (tile < 64u) tile = 64u;
        }
        const size_t sb = align64(rows * tile);
        const size_t num_tiles = ceil_div_sz(shard_bytes, tile);
        if (nt <= 1u || num_tiles <= 1u) {
            for (size_t t = 0; t < num_tiles; ++t) {
                const size_t off = t * tile;
                fn(slab_base, off, std::min(tile, shard_bytes - off));
            }
            return CodecStatus::Ok;
        }
        pool->dispatch_shard_chunk_parallel(num_tiles, [&](const ThreadContext& ctx, size_t tb, size_t te) {
            if (tb >= te) return;
            uint8_t* slab = slab_base + static_cast<size_t>(ctx.global_tid) * sb;
            for (size_t t = tb; t < te; ++t) {
                const size_t off = t * tile;
                fn(slab, off, std::min(tile, shard_bytes - off));
            }
        });
        return CodecStatus::Ok;
    }

    CodecStatus encode_internal(const uint8_t* const* data_shards,
                                uint8_t* const* parity_shards,
                                const uint8_t* write_mask,
                                size_t shard_bytes,
                                CodecWorkspace& ws,
                                PinnedThreadPool* pool) const {
        if (profile_ == PortableProfile::HighRate && M_ == 1u) {
            if (write_mask && write_mask[0] == 0) return CodecStatus::Ok;
            run_stripe_parallel(shard_bytes, pool, [&](size_t off, size_t len) {
                std::memcpy(parity_shards[0] + off, data_shards[0] + off, len);
                for (uint32_t j = 1; j < K_; ++j) kt_->xor_buf(parity_shards[0] + off, data_shards[j] + off, len);
            });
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
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
                uint8_t* acc = slab;
                uint8_t* tmp = slab + static_cast<size_t>(T) * len;
                bool init = false;
                uint32_t pos = 0, shift = T;
                while (pos < K_) {
                    const uint32_t take = std::min(T, K_ - pos);
                    uint8_t* dst = init ? tmp : acc;
                    for (uint32_t i = 0; i < T; ++i) {
                        if (i < take) load_slice(dst + static_cast<size_t>(i) * len, data_shards[pos + i], off, len);
                        else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                    }
                    ifft_rec(dst, block_dim_, shift, len, take);
                    if (init) {
                        for (uint32_t i = 0; i < T; ++i) {
                            kt_->xor_buf(acc + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len);
                        }
                    } else init = true;
                    pos += take;
                    shift += T;
                }
                fft_rec(acc, block_dim_, 0u, len, max_out);
                for (uint32_t r = 0; r < max_out; ++r) {
                    if (!write_mask || write_mask[r]) {
                        store_slice(parity_shards[r], acc + static_cast<size_t>(r) * len, off, len);
                    }
                }
            });
        }
        if (profile_ == PortableProfile::LowRate) {
            const uint32_t P = block_;
            return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
                uint8_t* coeffs = slab;
                uint8_t* ev = slab + static_cast<size_t>(P) * len;
                for (uint32_t i = 0; i < P; ++i) {
                    if (i < K_) load_slice(coeffs + static_cast<size_t>(i) * len, data_shards[i], off, len);
                    else std::memset(coeffs + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(coeffs, block_dim_, 0u, len, K_);
                uint32_t p_done = 0, shift = P;
                while (p_done < M_) {
                    const uint32_t take = std::min(P, M_ - p_done);
                    uint32_t blk_out = take;
                    if (write_mask) {
                        blk_out = 0;
                        for (uint32_t i = 0; i < take; ++i) if (write_mask[p_done + i]) blk_out = i + 1u;
                    }
                    if (blk_out > 0u) {
                        std::memcpy(ev, coeffs, static_cast<size_t>(P) * len);
                        fft_rec(ev, block_dim_, shift, len, blk_out);
                        for (uint32_t i = 0; i < blk_out; ++i) {
                            if (!write_mask || write_mask[p_done + i]) {
                                store_slice(parity_shards[p_done + i], ev + static_cast<size_t>(i) * len, off, len);
                            }
                        }
                    }
                    p_done += take;
                    shift += P;
                }
            });
        }
        uint32_t max_out = N_;
        if (write_mask) {
            max_out = 0;
            for (uint32_t r = 0; r < M_; ++r) if (write_mask[r]) max_out = K_ + r + 1u;
            if (max_out == 0u) return CodecStatus::Ok;
        }
        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            for (uint32_t i = 0; i < n_par_; ++i) {
                if (i < K_) load_scale_slice(slab + static_cast<size_t>(i) * len, data_shards[i], off, len, mid_enc_lam_tw_[i]);
                else std::memset(slab + static_cast<size_t>(i) * len, 0, len);
            }
            ifft_rec(slab, n_dim_, 0u, len, K_);
            formal_deriv(slab, n_par_, len);
            fft_rec(slab, n_dim_, 0u, len, max_out);
            for (uint32_t r = 0; r < M_; ++r) {
                if (!write_mask || write_mask[r]) {
                    scale_store_slice(parity_shards[r], slab + static_cast<size_t>(K_ + r) * len,
                                      off, len, mid_enc_inv_ld_tw_[r]);
                }
            }
        });
    }

    CodecStatus decode_high_alg5(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t ep_cnt,
                                 size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                 DecodeMode mode) const {
        if (!ws.data() || ws.capacity_bytes() < meta_bytes() + align64(slab_rows() * 64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        uint8_t* cur = ws.data();
        uint8_t* virt_erased = cur;
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint16_t));
        TowerTwiddle* blk0_lam = reinterpret_cast<TowerTwiddle*>(cur);

        const uint32_t T = block_;
        const uint32_t num_blocks = n_par_ / T;
        std::memset(virt_erased, 0, n_par_);
        uint32_t v_cnt = 0;
        for (uint32_t r = 0; r < M_; ++r) if (erased_mask[K_ + r]) { virt_erased[r] = 1; ++v_cnt; }
        for (uint32_t i = M_; i < T; ++i) { virt_erased[i] = 1; ++v_cnt; }
        for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) { virt_erased[T + j] = 1; ++v_cnt; }
        if (v_cnt > T) return CodecStatus::TooManyErasures;
        for (uint32_t r = 0; r < M_ && v_cnt < T; ++r) if (!virt_erased[r]) { virt_erased[r] = 1; ++v_cnt; }
        for (uint32_t j = K_; j > 0u && v_cnt < T; --j) if (!virt_erased[T + j - 1u]) { virt_erased[T + j - 1u] = 1; ++v_cnt; }
        eval_locator_logs(virt_erased, loc_logs);

        uint32_t blk0_lim = 0;
        for (uint32_t i = 0; i < T; ++i) {
            if (!virt_erased[i]) {
                blk0_lam[i] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[i]], alpha_);
                blk0_lim = i + 1u;
            }
        }
        const uint16_t c_n = c_[n_dim_];
        const uint16_t p_nt = normalizer_p(n_par_ - T);

        const CodecStatus st = run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            uint8_t* h_later = slab;
            uint8_t* tmp = slab + static_cast<size_t>(T) * len;
            bool init = false;
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * T;
                if (boff >= T + K_) break;
                const uint32_t take = std::min(T, (T + K_) - boff);
                uint32_t in_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (!virt_erased[boff + i]) in_lim = i + 1u;
                if (in_lim == 0u) continue;
                uint8_t* dst = init ? tmp : h_later;
                for (uint32_t i = 0; i < T; ++i) {
                    if (i < in_lim && !virt_erased[boff + i]) {
                        load_slice(dst + static_cast<size_t>(i) * len, shards[boff + i - T], off, len);
                    } else std::memset(dst + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(dst, block_dim_, boff, len, in_lim);
                if (init) {
                    for (uint32_t i = 0; i < T; ++i) {
                        kt_->xor_buf(h_later + static_cast<size_t>(i) * len, tmp + static_cast<size_t>(i) * len, len);
                    }
                } else init = true;
            }
            if (!init) std::memset(h_later, 0, static_cast<size_t>(T) * len);
            fft_rec(h_later, block_dim_, 0u, len, blk0_lim);
            for (uint32_t i = 0; i < T; ++i) {
                uint8_t* row = h_later + static_cast<size_t>(i) * len;
                if (i < blk0_lim && !virt_erased[i]) {
                    uint8_t* ptmp = tmp + static_cast<size_t>(i) * len;
                    load_slice(ptmp, shards[K_ + i], off, len);
                    kt_->xor_buf(row, ptmp, len);
                    kt_->tower_scale_planar(row, row, blk0_lam[i], len);
                } else std::memset(row, 0, len);
            }
            ifft_rec(h_later, block_dim_, 0u, len, blk0_lim);
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * T;
                if (boff >= T + K_) break;
                const uint32_t take = std::min(T, (T + K_) - boff);
                uint32_t out_lim = 0;
                for (uint32_t i = 0; i < take; ++i) if (erased_mask[boff + i - T]) out_lim = i + 1u;
                if (out_lim == 0u) continue;
                std::memcpy(tmp, h_later, static_cast<size_t>(T) * len);
                fft_rec(tmp, block_dim_, boff, len, out_lim);
                const uint16_t bf = tower_div(c_n, tower_mul(p_nt, eval_s(block_dim_, subspace_pt_[boff]), alpha_), alpha_);
                for (uint32_t i = 0; i < out_lim; ++i) {
                    const uint32_t coord = boff + i;
                    if (erased_mask[coord - T]) {
                        const uint16_t rev = tower_mul(bf, log_exp_->exp_tbl[kModulus16 - loc_logs[coord]], alpha_);
                        scale_store_slice(shards[coord - T], tmp + static_cast<size_t>(i) * len,
                                          off, len, make_tower_twiddle(rev, alpha_));
                    }
                }
            }
        });
        if (st != CodecStatus::Ok) return st;
        if (mode == DecodeMode::RecoverAllErased && ep_cnt > 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, ws, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode_low_alg4(uint8_t* const* shards, const uint8_t* erased_mask, uint32_t ep_cnt,
                                size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                DecodeMode mode) const {
        if (!ws.data() || ws.capacity_bytes() < meta_bytes() + align64(slab_rows() * 64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        uint8_t* cur = ws.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint16_t));
        TowerTwiddle* surv_lam = reinterpret_cast<TowerTwiddle*>(cur);

        const uint32_t P = block_;
        const uint32_t num_blocks = n_par_ / P;
        std::memset(erased_parent, 0, n_par_);
        for (uint32_t j = 0; j < K_; ++j) if (erased_mask[j]) erased_parent[j] = 1;
        for (uint32_t r = 0; r < M_; ++r) if (erased_mask[K_ + r]) erased_parent[P + r] = 1;
        for (uint32_t i = P + M_; i < n_par_; ++i) erased_parent[i] = 1;
        eval_locator_logs(erased_parent, loc_logs);

        uint32_t blk0_in = 0, blk0_out = 0;
        for (uint32_t j = 0; j < K_; ++j) {
            if (!erased_parent[j]) {
                surv_lam[j] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[j]], alpha_);
                blk0_in = j + 1u;
            } else blk0_out = j + 1u;
        }
        for (uint32_t r = 0; r < M_; ++r) {
            if (!erased_parent[P + r]) {
                surv_lam[P + r] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[P + r]], alpha_);
            }
        }
        const uint16_t c_k = c_[block_dim_];

        const CodecStatus st = run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            uint8_t* g = slab;
            uint8_t* tmp = slab + static_cast<size_t>(P) * len;
            if (blk0_in > 0u) {
                for (uint32_t i = 0; i < P; ++i) {
                    if (i < blk0_in && !erased_parent[i]) {
                        load_scale_slice(g + static_cast<size_t>(i) * len, shards[i], off, len, surv_lam[i]);
                    } else std::memset(g + static_cast<size_t>(i) * len, 0, len);
                }
                ifft_rec(g, block_dim_, 0u, len, blk0_in);
                formal_deriv(g, P, len);
            } else {
                std::memset(g, 0, static_cast<size_t>(P) * len);
            }
            for (uint32_t blk = 1u; blk < num_blocks; ++blk) {
                const uint32_t boff = blk * P;
                if (boff >= P + M_) break;
                const uint32_t take = std::min(P, (P + M_) - boff);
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
                const TowerTwiddle ftw = make_tower_twiddle(
                    tower_div(c_k, eval_s(block_dim_, subspace_pt_[boff]), alpha_), alpha_);
                for (uint32_t i = 0; i < P; ++i) {
                    kt_->tower_scale_xor_planar(g + static_cast<size_t>(i) * len,
                                                tmp + static_cast<size_t>(i) * len, ftw, len);
                }
            }
            fft_rec(g, block_dim_, 0u, len, blk0_out);
            for (uint32_t j = 0; j < blk0_out; ++j) {
                if (erased_mask[j]) {
                    const TowerTwiddle inv_tw =
                        make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - loc_logs[j]], alpha_);
                    scale_store_slice(shards[j], g + static_cast<size_t>(j) * len, off, len, inv_tw);
                }
            }
        });
        if (st != CodecStatus::Ok) return st;
        if (mode == DecodeMode::RecoverAllErased && ep_cnt > 0u) {
            return encode_internal(shards, shards + K_, erased_mask + K_, shard_bytes, ws, pool);
        }
        return CodecStatus::Ok;
    }

    CodecStatus decode_mid_generic(uint8_t* const* shards, const uint8_t* erased_mask,
                                   size_t shard_bytes, CodecWorkspace& ws, PinnedThreadPool* pool,
                                   DecodeMode mode) const {
        if (!ws.data() || ws.capacity_bytes() < meta_bytes() + align64(slab_rows() * 64u)) {
            return CodecStatus::WorkspaceTooSmall;
        }
        uint8_t* cur = ws.data();
        uint8_t* erased_parent = cur;
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint8_t));
        uint16_t* loc_logs = reinterpret_cast<uint16_t*>(cur);
        cur += align64(static_cast<size_t>(n_par_) * sizeof(uint16_t));
        TowerTwiddle* scale_tw = reinterpret_cast<TowerTwiddle*>(cur);

        std::memset(erased_parent, 0, n_par_);
        for (uint32_t i = 0; i < N_; ++i) if (erased_mask[i]) erased_parent[i] = 1;
        for (uint32_t i = N_; i < n_par_; ++i) erased_parent[i] = 1;
        eval_locator_logs(erased_parent, loc_logs);

        const uint32_t rec_lim = (mode == DecodeMode::RecoverAllErased) ? N_ : K_;
        uint32_t in_lim = 0, out_lim = 0;
        for (uint32_t i = 0; i < N_; ++i) {
            if (!erased_parent[i]) {
                scale_tw[i] = make_tower_twiddle(log_exp_->exp_tbl[loc_logs[i]], alpha_);
                in_lim = i + 1u;
            } else if (i < rec_lim) {
                scale_tw[i] = make_tower_twiddle(log_exp_->exp_tbl[kModulus16 - loc_logs[i]], alpha_);
                out_lim = i + 1u;
            }
        }
        return run_tiles(shard_bytes, ws, pool, [&](uint8_t* slab, size_t off, size_t len) {
            for (uint32_t i = 0; i < n_par_; ++i) {
                if (i < in_lim && !erased_parent[i]) {
                    load_scale_slice(slab + static_cast<size_t>(i) * len, shards[i], off, len, scale_tw[i]);
                } else std::memset(slab + static_cast<size_t>(i) * len, 0, len);
            }
            ifft_rec(slab, n_dim_, 0u, len, in_lim);
            formal_deriv(slab, n_par_, len);
            fft_rec(slab, n_dim_, 0u, len, out_lim);
            for (uint32_t i = 0; i < out_lim; ++i) {
                if (erased_mask[i]) {
                    scale_store_slice(shards[i], slab + static_cast<size_t>(i) * len, off, len, scale_tw[i]);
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
    std::array<uint16_t, 16> basis_v_{}, b_{}, b_inv_{}, sbar_gamma_{};
    std::array<uint16_t, 17> c_{};
    std::array<TowerTwiddle, 16> deriv_tw_{};
    std::array<std::array<uint16_t, 16>, 16> sbar_basis_{};
    std::array<std::vector<TowerTwiddle>, 16> stage_tw_{};
    std::vector<uint16_t> subspace_pt_, subspace_log_, active_walsh_kernel_;
    const PortableTowerLogExp* log_exp_ = nullptr;
    std::vector<TowerTwiddle> mid_enc_lam_tw_, mid_enc_inv_ld_tw_;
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
#endif
#if defined(CHEETAH_HAS_NEON) && (defined(__aarch64__) || defined(__arm__) || defined(_M_ARM64))
        case CHEETAH_ISA_NEON:
            return &get_portable_kernels_neon();
#endif
        default:
            return nullptr;
    }
}

std::unique_ptr<IErasureCodec> make_portable_codec(const ScheduleConfig& sc,
                                                   uint8_t variant_tag,
                                                   CheetahCpuIsa isa) {
    const PortableKernelTable* kt = get_portable_kernels_for_isa(isa);
    if (!kt) {
        throw std::invalid_argument("Requested portable CPU ISA is not compiled for this target");
    }
    switch (sc.family) {
        case CodecFamily::Regime0_AffineGFNI:
            if (sc.N <= 256u) {
                return std::make_unique<PortableDirectGF256>(sc, kt);
            }
            return std::make_unique<PortableDirectGF65536>(sc, kt);
        case CodecFamily::Regime1_LCH_GF256:
            return std::make_unique<PortableLCHGF256>(sc, kt);
        case CodecFamily::Regime2B_TowerLCH:
            if (sc.N > 65536u || sc.symbol_bits == 32u) {
                return std::make_unique<Regime2BTowerLCH32>(sc, kt->r2b32);
            }
            return std::make_unique<PortableTowerLCH>(sc, kt);
        case CodecFamily::Regime2A_FrobeniusARS:
        case CodecFamily::Regime2A_FrobeniusDeg4:
            return make_regime2a_codec_with_kernels(sc, variant_tag, kt->r2a);
        default:
            throw std::invalid_argument("Unsupported codec family for portable backend");
    }
}

}  // namespace fafft::portable
