// Guarded Cantor GF(2^16) Parity-Update Fast-Path Equivalence, Canary & Full-Stripe Oracle Tests
//   1. Exact caller workspace invariants (2,170,880 B bulk; 204,800 B compact; 0 B small tier).
//   2. 68 validation, canary, sentinel, untouched-on-error, tail, layout & multi-worker checks.
//   3. Exhaustive 41,664 C(64,3) untouched-triple mask check rotating 128 origins x 64 offsets.
//   4. Independent zero-Cheetah Cantor GF(2^16) full-stripe re-encoding + 48-symbol direct
//      Lagrange check + final-byte bit-flip negative controls across 3 fresh holdout seeds/shape.
//   5. C-1/C-2/C-4/C-9/W4-P0-01 fresh-encode oracles (chained duplicate/unsorted MT, partial-1024B tails, granularity=2).

#include "cheetah.h"

#include <cstdio>
#include <cstdlib>
#include <vector>

#define PU_REQUIRE(cond)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (false)

// --- CHEETAH_2.0 test migration helpers (fail-closed on sizing errors) ---
namespace cheetah_test_v2 {
inline size_t plan_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    PU_REQUIRE(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &out) == CHEETAH_SUCCESS);
    return out;
}
inline size_t plan_ver_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    PU_REQUIRE(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_VERIFY, 0u, &out) == CHEETAH_SUCCESS);
    return out;
}
inline size_t plan_cor_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    PU_REQUIRE(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &out) == CHEETAH_SUCCESS);
    return out;
}
inline size_t plan_upd_ws_bytes(const CheetahPlan* p, size_t s, uint32_t u) noexcept {
    size_t out = 0u;
    PU_REQUIRE(cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_UPDATE, u, &out) == CHEETAH_SUCCESS);
    return out;
}
inline CheetahResult plan_create_s(uint32_t k, uint32_t r, size_t s,
                                   const CheetahOptions* opts, CheetahPlan** out) noexcept {
    CheetahOptions o = opts ? *opts : cheetah_options_default();
    o.hint_shard_bytes = (s <= 0xFFFFFFFFu) ? static_cast<uint32_t>(s) : 0u;
    return ::cheetah_plan_create(k, r, &o, out);
}
inline CheetahResult plan_decode_s(const CheetahPlan* p, size_t s,
                                   const void* const* orig_in, const void* const* rec_in,
                                   void* const* out_orig, void* const* out_rec,
                                   uint32_t rflags, void* ws, size_t ws_bytes) noexcept {
    const uint32_t K = cheetah_plan_original_count(p);
    const uint32_t R = cheetah_plan_recovery_count(p);
    std::vector<void*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    for (uint32_t i = 0u; i < K; ++i) {
        if (orig_in[i] != nullptr) shards[i] = const_cast<void*>(orig_in[i]);
        else { shards[i] = out_orig ? out_orig[i] : nullptr; erased[i] = 1u; }
    }
    for (uint32_t r = 0u; r < R; ++r) {
        if (rec_in && rec_in[r] != nullptr) shards[K + r] = const_cast<void*>(rec_in[r]);
        else {
            shards[K + r] = ((rflags & CHEETAH_RECOVER_ALL) != 0u && out_rec) ? out_rec[r] : nullptr;
            erased[K + r] = 1u;
        }
    }
    return cheetah_plan_recover(p, s, shards.data(), erased.data(), rflags, ws, ws_bytes);
}
inline CheetahResult plan_decode_data(const CheetahPlan* p, size_t s,
                                      const void* const* orig_in, const void* const* rec_in,
                                      void* const* out_orig, void* ws, size_t ws_bytes) noexcept {
    return plan_decode_s(p, s, orig_in, rec_in, out_orig, nullptr, CHEETAH_RECOVER_DATA_ONLY, ws, ws_bytes);
}
}  // namespace cheetah_test_v2


#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <set>
#include <vector>

namespace {


// Independent zero-Cheetah GF(2^16) (u^2 = u + 0x20 over GF(2^8) 0x11D) Cantor LCH + Lagrange oracle
namespace independent_oracle {

using W = uint16_t;
using B = uint8_t;

static B g_mul8[256][256];
static constexpr uint32_t kCantorBasisLo[8] = {0x01u, 0xD7u, 0x4Eu, 0x0Au, 0xC5u, 0x48u, 0x09u, 0xFAu};

static W point(uint32_t idx) noexcept {
    W z = 0u;
    for (uint32_t j = 0u; j < 16u; ++j) {
        if (((idx >> j) & 1u) != 0u) {
            z = static_cast<W>(z ^ static_cast<W>(kCantorBasisLo[j & 7u] << (j & 8u)));
        }
    }
    return z;
}

static inline W mul16(W a, W b) noexcept {
    const uint32_t x = a & 0xFFu, y = a >> 8u;
    const uint32_t u = b & 0xFFu, v = b >> 8u;
    const B low  = static_cast<B>(g_mul8[x][u] ^ g_mul8[g_mul8[y][v]][0x20u]);
    const B high = static_cast<B>(g_mul8[x][v] ^ g_mul8[y][u] ^ g_mul8[y][v]);
    return static_cast<W>(static_cast<W>(low) | (static_cast<W>(high) << 8u));
}

static W inv16(W x) noexcept {
    PU_REQUIRE(x != 0u);
    W r = 1u, p = x;
    uint32_t e = 65534u;
    while (e > 0u) {
        if ((e & 1u) != 0u) r = mul16(r, p);
        p = mul16(p, p);
        e >>= 1u;
    }
    PU_REQUIRE(mul16(r, x) == 1u);
    return r;
}

static W vanish(uint32_t k, W x) noexcept {
    for (uint32_t j = 0u; j < k; ++j) {
        x = static_cast<W>(mul16(x, x) ^ x);
    }
    return x;
}

static void init() noexcept {
    for (uint32_t a = 0u; a < 256u; ++a) {
        for (uint32_t b = 0u; b < 256u; ++b) {
            uint32_t w = 0u, t = a;
            for (uint32_t j = 0u; j < 8u; ++j) {
                if ((b & (1u << j)) != 0u) w ^= t;
                t = (t << 1u) ^ ((t >> 7u) * 0x11Du);
            }
            g_mul8[a][b] = static_cast<B>(w);
        }
    }
    for (uint32_t j = 0u; j < 16u; ++j) {
        PU_REQUIRE(vanish(j, point(1u << j)) == 1u);
    }
}

static inline W get_planar_sym(const B* p, uint32_t lane) noexcept {
    const uint32_t off = (lane / 32u) * 64u + (lane % 32u);
    return static_cast<W>(static_cast<W>(p[off]) | (static_cast<W>(p[off + 32u]) << 8u));
}

static inline void put_planar_sym(B* p, uint32_t lane, W val) noexcept {
    const uint32_t off = (lane / 32u) * 64u + (lane % 32u);
    p[off]       = static_cast<B>(val & 0xFFu);
    p[off + 32u] = static_cast<B>(val >> 8u);
}

static uint32_t ctz_u32(uint32_t v) noexcept {
    uint32_t c = 0u;
    while (((v >> c) & 1u) == 0u) ++c;
    return c;
}

static void lch_transform(W* p, uint32_t id, uint32_t r, uint32_t w_lanes, bool inverse) noexcept {
    if (r == 1u) return;
    const uint32_t h = r >> 1u;
    const uint32_t n = h * w_lanes;
    const W c = vanish(ctz_u32(h), point(id));
    if (inverse) {
        lch_transform(p, id, h, w_lanes, true);
        lch_transform(p + n, id + h, h, w_lanes, true);
    }
    W lo[256], hi[256];
    for (uint32_t b = 0u; b < 256u; ++b) {
        lo[b] = mul16(c, static_cast<W>(b));
        hi[b] = mul16(c, static_cast<W>(b << 8u));
    }
    for (uint32_t j = 0u; j < n; ++j) {
        W a = p[j], b = p[n + j];
        if (inverse) b = static_cast<W>(b ^ a);
        a = static_cast<W>(a ^ lo[b & 0xFFu] ^ hi[b >> 8u]);
        if (!inverse) b = static_cast<W>(b ^ a);
        p[j]     = a;
        p[n + j] = b;
    }
    if (!inverse) {
        lch_transform(p, id, h, w_lanes, false);
        lch_transform(p + n, id + h, h, w_lanes, false);
    }
}

static std::vector<B> encode_full_stripe(const std::vector<B>& data,
                                         uint32_t K,
                                         uint32_t R,
                                         uint32_t S) {
    const uint32_t lanes = S / 2u;
    std::vector<W> acc(static_cast<size_t>(R) * lanes, 0u);
    std::vector<W> t(static_cast<size_t>(R) * lanes, 0u);
    for (uint32_t j = 0u; j < K; j += R) {
        for (uint32_t i = 0u; i < R; ++i) {
            const B* shard = data.data() + static_cast<size_t>(j + i) * S;
            for (uint32_t k = 0u; k < lanes; ++k) {
                t[static_cast<size_t>(i) * lanes + k] = get_planar_sym(shard, k);
            }
        }
        lch_transform(t.data(), R + j, R, lanes, true);
        for (size_t k = 0u; k < acc.size(); ++k) acc[k] = static_cast<W>(acc[k] ^ t[k]);
    }
    lch_transform(acc.data(), 0u, R, lanes, false);
    std::vector<B> out(static_cast<size_t>(R) * S, 0u);
    for (uint32_t i = 0u; i < R; ++i) {
        B* dst = out.data() + static_cast<size_t>(i) * S;
        for (uint32_t k = 0u; k < lanes; ++k) {
            put_planar_sym(dst, k, acc[static_cast<size_t>(i) * lanes + k]);
        }
    }
    return out;
}

static void check_direct_lagrange(const std::vector<B>& data,
                                  const std::vector<B>& parity,
                                  uint32_t K,
                                  uint32_t R,
                                  uint32_t S) {
    const uint32_t lanes[4] = {0u, 31u, 32u, S / 2u - 1u};
    const uint32_t targets[3] = {0u, R / 2u + 3u, R - 1u};
    for (uint32_t target : targets) {
        W v[4] = {0u, 0u, 0u, 0u};
        const W x = point(target);
        for (uint32_t j = 0u; j < K; j += R) {
            std::vector<W> y(R);
            for (uint32_t i = 0u; i < R; ++i) y[i] = point(R + j + i);
            for (uint32_t i = 0u; i < R; ++i) {
                W num = 1u, den = 1u;
                for (uint32_t k = 0u; k < R; ++k) {
                    if (i != k) {
                        num = mul16(num, static_cast<W>(x ^ y[k]));
                        den = mul16(den, static_cast<W>(y[i] ^ y[k]));
                    }
                }
                const W w = mul16(num, inv16(den));
                const B* shard = data.data() + static_cast<size_t>(j + i) * S;
                for (uint32_t q = 0u; q < 4u; ++q) {
                    v[q] = static_cast<W>(v[q] ^ mul16(w, get_planar_sym(shard, lanes[q])));
                }
            }
        }
        const B* p_row = parity.data() + static_cast<size_t>(target) * S;
        for (uint32_t q = 0u; q < 4u; ++q) {
            PU_REQUIRE(v[q] == get_planar_sym(p_row, lanes[q]));
        }
    }
}

}  // namespace independent_oracle

struct AlignedBuf64 {
    std::vector<uint8_t> storage;
    uint8_t* ptr = nullptr;
    explicit AlignedBuf64(size_t n, uint8_t fill = 0u) {
        const size_t sz = (n > 0u) ? n : 64u;
        storage.assign(sz + 64u, fill);
        const uintptr_t addr = reinterpret_cast<uintptr_t>(storage.data());
        ptr = reinterpret_cast<uint8_t*>((addr + 63u) & ~uintptr_t{63u});
    }
};

static CheetahCpuIsa select_stock_control_isa() {
    for (CheetahCpuIsa cand : {CHEETAH_ISA_AVX2, CHEETAH_ISA_NEON, CHEETAH_ISA_SSSE3, CHEETAH_ISA_SCALAR}) {
        CheetahOptions opts = cheetah_options_default();
        opts.cpu_isa = cand;
        opts.num_threads = 1u;
        CheetahPlan* p = nullptr;
        if (cheetah_test_v2::plan_create_s(16u, 4u, 64u, &opts, &p) == CHEETAH_SUCCESS && p != nullptr) {
            cheetah_plan_destroy(p);
            return cand;
        }
    }
    return CHEETAH_ISA_SCALAR;
}

static uint8_t* alloc_canary_ws(size_t ws_len, std::vector<uint8_t>& backing_out, uint8_t*& aligned_base_out) {
    const size_t padded = ((ws_len + 191u) & ~size_t{63u});
    backing_out.assign(padded + 64u, 0x53u);
    const uintptr_t addr = reinterpret_cast<uintptr_t>(backing_out.data());
    const uintptr_t aligned = (addr + 63u) & ~uintptr_t{63u};
    aligned_base_out = reinterpret_cast<uint8_t*>(aligned);
    return (ws_len > 0u) ? (aligned_base_out + 64u) : nullptr;
}

static void check_canary_ws(const uint8_t* raw, size_t ws_len) {
    for (size_t k = 0u; k < 64u; ++k) {
        PU_REQUIRE(raw[k] == 0x53u);
        PU_REQUIRE(raw[64u + ws_len + k] == 0x53u);
    }
}

static void run_validation_and_mutation_suite() {
    constexpr uint32_t K = 8192u;
    const CheetahCpuIsa ctrl_isa = select_stock_control_isa();
    uint32_t cases_run = 0u;
    auto run_case = [&](uint32_t k_in, uint32_t R, uint32_t U, uint32_t S,
                        bool aligned, int mutation, uint32_t n_threads) {
        CheetahOptions o_fast = cheetah_options_default();
        o_fast.cpu_isa     = CHEETAH_ISA_AUTO;
        o_fast.num_threads = n_threads;

        CheetahOptions o_ctrl = cheetah_options_default();
        o_ctrl.cpu_isa     = ctrl_isa;  // Guaranteed non-AVX512_GFNI stock parity_update route!
        o_ctrl.num_threads = 1u;

        CheetahPlan *p_fast = nullptr, *p_ctrl = nullptr;
        PU_REQUIRE(cheetah_test_v2::plan_create_s(k_in, R, S, &o_fast, &p_fast) == CHEETAH_SUCCESS);
        PU_REQUIRE(cheetah_test_v2::plan_create_s(k_in, R, S, &o_ctrl, &p_ctrl) == CHEETAH_SUCCESS);

        const size_t ws_fast = cheetah_test_v2::plan_upd_ws_bytes(p_fast, S, U);
        const size_t ws_ctrl = cheetah_test_v2::plan_upd_ws_bytes(p_ctrl, S, U);
        PU_REQUIRE(ws_fast == ws_ctrl);
        if (k_in == 8192u && R == 1024u && U == 32u && S == 65536u) {
            PU_REQUIRE(ws_fast == 2170880u);
        }
        if (k_in == 8192u && R == 64u && U == 61u && S == 1408u) {
            PU_REQUIRE(ws_fast == 204800u);
        }
        if (R <= 64u && U <= 4u) {
            PU_REQUIRE(ws_fast == 0u);
        }

        std::vector<uint8_t> backing_f, backing_c;
        uint8_t *raw_f = nullptr, *raw_c = nullptr;
        uint8_t* wf = alloc_canary_ws(ws_fast, backing_f, raw_f);
        uint8_t* wc = alloc_canary_ws(ws_ctrl, backing_c, raw_c);

        size_t cap_f = (mutation == 2 && ws_fast > 0u) ? (ws_fast - 1u) : ws_fast;
        size_t cap_c = (mutation == 2 && ws_ctrl > 0u) ? (ws_ctrl - 1u) : ws_ctrl;
        void* pass_wf = (mutation == 10 && wf != nullptr) ? static_cast<void*>(wf + 1u) : static_cast<void*>(wf);
        void* pass_wc = (mutation == 10 && wc != nullptr) ? static_cast<void*>(wc + 1u) : static_cast<void*>(wc);

        std::mt19937 rng(86534177u + S * 37u + R + U + static_cast<uint32_t>(mutation * 122) + n_threads * 19u);
        std::vector<uint8_t> x(static_cast<size_t>(S) * U + 16u);
        std::vector<uint8_t> z(x.size());
        for (auto& b : x) b = static_cast<uint8_t>(rng());
        for (auto& b : z) b = static_cast<uint8_t>(rng());

        std::vector<uint8_t> y0(static_cast<size_t>(S) * R + 64u);
        for (size_t i = 0u; i < y0.size(); ++i) y0[i] = static_cast<uint8_t>((i * 1113u) ^ (i >> 21u));
        std::vector<uint8_t> yf = y0, yc = y0;
        std::vector<void*> df(R), dc(R);
        for (uint32_t i = 0u; i < R; ++i) {
            df[i] = yf.data() + static_cast<size_t>(i) * S + 9u;
            dc[i] = yc.data() + static_cast<size_t>(i) * S + 9u;
        }

        std::set<uint32_t> ids;
        if (aligned) {
            const uint32_t first = 64u * (rng() % (k_in / 64u));
            while (ids.size() < U) ids.insert(first + (rng() % 64u));
        } else {
            while (ids.size() < U) ids.insert(rng() % k_in);
        }

        std::vector<CheetahParityUpdate> u(U);
        uint32_t idx_pos = 0u;
        for (uint32_t idx : ids) {
            CheetahParityUpdate& v = u[idx_pos];
            std::memset(&v, 0, sizeof(v));
            v.original_index = idx;
                        v.old_data       = x.data() + static_cast<size_t>(idx_pos) * S + 1u;
            v.new_data       = z.data() + static_cast<size_t>(idx_pos) * S + 2u;
            z[2u + static_cast<size_t>(idx_pos) * S + (rng() % S)] ^= static_cast<uint8_t>(1u << (rng() % 8u));
            ++idx_pos;
        }

        if (mutation == 1 && U >= 2u) u[1].original_index = u[0].original_index;     // duplicate ID
        if (mutation == 3) u[0].new_data = u[0].old_data;                             // unchanged ptr
        if (mutation == 4) {                                                          // mixed DELTA
            u[0].new_data = u[0].old_data;
            u[0].old_data = nullptr;
        }
        if (mutation == 5 && R >= 2u) { df[1] = df[0]; dc[1] = dc[0]; }               // aliased parity
        if (mutation == 6) u.back().original_index = k_in;                            // out of range
        if (mutation == 7 && U >= 3u) {                                               // triple mixed REPLACE+DELTA+REPLACE duplicate ID (valid!)
            u[1].original_index = u[0].original_index;
            u[1].new_data       = u[1].old_data;
            u[1].old_data       = nullptr;
            u[2].original_index = u[0].original_index;
        }
        if (mutation == 8) u.back().new_data = nullptr;                               // null new_data
        if (mutation == 9) {                                                          // reversed parity ptrs
            std::reverse(df.begin(), df.end());
            std::reverse(dc.begin(), dc.end());
        }
        if (mutation == 11 && U >= 2u) std::swap(u[0].original_index, u[1].original_index); // unsorted IDs (valid in CHEETAH_2.0!)
        if (mutation == 13 && R >= 2u && S > 8u) {                                    // partial +8 B parity overlap (invalid!)
            df[R - 1u] = static_cast<uint8_t*>(df[0]) + 8u;
            dc[R - 1u] = static_cast<uint8_t*>(dc[0]) + 8u;
        }

        std::vector<CheetahParityUpdate> u_ctrl = u;
        if (mutation == 12) {
            u[0].old_data      = df[0];  // old_data aliases recovery_data[0] (invalid!)
            u_ctrl[0].old_data = dc[0];
        }
        if (mutation == 14) {
            u[0].new_data      = df[0];  // new_data aliases recovery_data[0] (invalid!)
            u_ctrl[0].new_data = dc[0];
        }
        const CheetahResult rf =
            cheetah_plan_update_parity(p_fast, S, u.data(), U, df.data(), pass_wf, cap_f);
        const CheetahResult rc =
            cheetah_plan_update_parity(p_ctrl, S, u_ctrl.data(), U, dc.data(), pass_wc, cap_c);

        PU_REQUIRE(rf == rc);
        PU_REQUIRE(yf == yc);
        check_canary_ws(raw_f, ws_fast);
        check_canary_ws(raw_c, ws_ctrl);
        // Prefix (9 B) & suffix (55 B) parity buffer sentinels untouched
        for (size_t k = 0u; k < 9u; ++k) PU_REQUIRE(yf[k] == y0[k]);
        for (size_t k = 9u + static_cast<size_t>(R) * S; k < y0.size(); ++k) PU_REQUIRE(yf[k] == y0[k]);

        // Under CHEETAH_2.0 (C-27), mutations 1 (duplicate ID), 7 (triple mixed REPLACE+DELTA+REPLACE
        // duplicate ID), and 11 (unsorted IDs) are auto-sorted & wave-coalesced and MUST succeed!
        const bool expect_err =
            (mutation == 2 || mutation == 5 || mutation == 6 ||
             mutation == 8 || mutation == 10 || mutation == 12 ||
             mutation == 13 || mutation == 14);
        PU_REQUIRE((rf != CHEETAH_SUCCESS) == expect_err);
        if (rf != CHEETAH_SUCCESS) {
            PU_REQUIRE(yf == y0);  // Strictly untouched parity output on invalid input!
        }

        ++cases_run;
        cheetah_plan_destroy(p_fast);
        cheetah_plan_destroy(p_ctrl);
    };

    // 1. All 15 distinct mutations (0..14) across both target shapes
    for (int m : {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14}) {
        run_case(K, 64u, 61u, 1408u, true, m, 1u);
        run_case(K, 1024u, 32u, 65536u, false, m, 1u);
    }
    // 2. Nonlocal U=61, scattered U=64 negative boundary, 7 odd/unaligned tails, zero-ws U=4
    run_case(K, 64u, 61u, 1408u, false, 0, 1u);
    run_case(K, 64u, 64u, 1408u, false, 0, 1u);
    for (uint32_t s : {2u, 62u, 66u, 1406u, 1410u, 4098u, 65534u}) {
        run_case(K, 64u, 61u, s, true, 0, 1u);
    }
    run_case(K, 64u, 4u, 1408u, false, 0, 1u);
    run_case(K, 64u, 4u, 66u, false, 0, 1u);
    // 3. Mismatched layouts (K=4096, spillover R=96, GF(2^8) 128+64) & extra workers (2T, 4T, 8T)
    run_case(4096u, 64u, 61u, 1408u, true, 0, 1u);
    run_case(4096u, 96u, 32u, 1408u, false, 0, 1u);
    run_case(128u, 64u, 32u, 1408u, false, 0, 1u);
    for (uint32_t nt : {2u, 4u, 8u}) {
        for (int m : {0, 1, 7, 11}) {
            run_case(K, 64u, 61u, 1408u, true, m, nt);
            run_case(K, 1024u, 32u, 65536u, false, m, nt);
        }
    }
    PU_REQUIRE(cases_run == 68u);
    std::printf("[PASS] %u/%u validation, canary, sentinel, untouched-on-error, tail, layout & worker checks!\n", cases_run, cases_run);
}

static void run_exhaustive_41664_masks() {
    constexpr uint32_t K = 8192u, R = 64u, U = 61u, S = 1408u;
    CheetahOptions o_fast = cheetah_options_default();
    o_fast.cpu_isa     = CHEETAH_ISA_AUTO;
    o_fast.num_threads = 1u;
    CheetahOptions o_ctrl = cheetah_options_default();
    o_ctrl.cpu_isa     = select_stock_control_isa();
    o_ctrl.num_threads = 1u;

    CheetahPlan *p_fast = nullptr, *p_ctrl = nullptr;
    PU_REQUIRE(cheetah_test_v2::plan_create_s(K, R, S, &o_fast, &p_fast) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_test_v2::plan_create_s(K, R, S, &o_ctrl, &p_ctrl) == CHEETAH_SUCCESS);

    const size_t ws_len = cheetah_test_v2::plan_upd_ws_bytes(p_fast, S, U);
    PU_REQUIRE(ws_len == 204800u);
    AlignedBuf64 ws_buf(ws_len);
    void* ws = ws_buf.ptr;

    std::mt19937 rng(901411u);
    std::vector<uint8_t> x(static_cast<size_t>(S) * U + 16u);
    std::vector<uint8_t> z(static_cast<size_t>(S) * U + 16u);
    std::vector<uint8_t> a(static_cast<size_t>(S) * R + 64u);
    for (auto& v : x) v = static_cast<uint8_t>(rng());
    for (auto& v : z) v = static_cast<uint8_t>(rng());
    for (auto& v : a) v = static_cast<uint8_t>(rng());
    std::vector<uint8_t> b = a;

    void* da[R];
    void* db[R];
    CheetahParityUpdate u[U]{};
    uint32_t n = 0u;
    std::set<uint32_t> origins;
    std::vector<uint8_t> seen_origin_offset(128u * 64u, 0u);

    for (uint32_t i = 0u; i < 64u; ++i) {
        for (uint32_t j = i + 1u; j < 64u; ++j) {
            for (uint32_t k = j + 1u; k < 64u; ++k) {
                const uint32_t origin_idx = n % (K / 64u);
                const uint32_t origin = origin_idx * 64u;
                const uint32_t byte_off = ((n / (K / 64u)) + 17u * origin_idx) % 64u;
                origins.insert(origin);
                seen_origin_offset[origin_idx * 64u + byte_off] = 1u;
                uint32_t ptr = 0u;
                for (uint32_t c = 0u; c < 64u; ++c) {
                    if (c != i && c != j && c != k) {
                        CheetahParityUpdate& v = u[ptr];
                        std::memset(&v, 0, sizeof(v));
                        v.original_index = origin + c;
                                                v.old_data       = x.data() + static_cast<size_t>(ptr) * S + 3u;
                        v.new_data       = z.data() + static_cast<size_t>(ptr) * S + 1u;
                        ++ptr;
                    }
                }
                for (uint32_t r = 0u; r < R; ++r) {
                    const size_t offset = static_cast<size_t>(byte_off) + static_cast<size_t>((r + n) % R) * S;
                    da[r] = a.data() + offset;
                    db[r] = b.data() + offset;
                }
                PU_REQUIRE(cheetah_plan_update_parity(p_ctrl, S, u, U, da, ws, ws_len) == CHEETAH_SUCCESS);
                PU_REQUIRE(cheetah_plan_update_parity(p_fast, S, u, U, db, ws, ws_len) == CHEETAH_SUCCESS);
                PU_REQUIRE(a == b);
                ++n;
            }
        }
    }
    const size_t combo_cnt = static_cast<size_t>(
        std::count(seen_origin_offset.begin(), seen_origin_offset.end(), uint8_t{1u}));
    PU_REQUIRE(n == 41664u && origins.size() == 128u && combo_cnt == 8192u);
    cheetah_plan_destroy(p_fast);
    cheetah_plan_destroy(p_ctrl);
    std::printf("[PASS] Exhaustive 41,664/41,664 C(64,3) untouched-triple masks exact across all 8,192 (128 origins x 64 offsets) combinations!\n");
}

static void verify_full_stripe_seed(uint32_t U, uint32_t R, uint32_t S, uint64_t seed) {
    constexpr uint32_t K = 8192u;
    std::mt19937_64 rng(seed);
    auto fill_rand = [&](std::vector<uint8_t>& buf) {
        for (size_t i = 0u; i < buf.size(); i += 8u) {
            const uint64_t w = rng();
            std::memcpy(buf.data() + i, &w, 8u);
        }
    };

    std::vector<uint8_t> data(static_cast<size_t>(K) * S);
    std::vector<uint8_t> repl(static_cast<size_t>(U) * S);
    fill_rand(data);
    fill_rand(repl);

    // 1. Build initial parity via independent zero-Cheetah Cantor LCH + verify 12 Lagrange symbols
    std::vector<uint8_t> old_par = independent_oracle::encode_full_stripe(data, K, R, S);
    independent_oracle::check_direct_lagrange(data, old_par, K, R, S);

    // 2. Also verify public cheetah_plan_encode matches the independent oracle byte-for-byte!
    CheetahOptions o_fast = cheetah_options_default();
    o_fast.cpu_isa     = CHEETAH_ISA_AUTO;
    o_fast.num_threads = 1u;
    CheetahOptions o_ctrl = cheetah_options_default();
    o_ctrl.cpu_isa     = select_stock_control_isa();
    o_ctrl.num_threads = 1u;

    CheetahPlan *p_fast = nullptr, *p_ctrl = nullptr;
    PU_REQUIRE(cheetah_test_v2::plan_create_s(K, R, S, &o_fast, &p_fast) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_test_v2::plan_create_s(K, R, S, &o_ctrl, &p_ctrl) == CHEETAH_SUCCESS);

    {
        std::vector<const void*> d_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) d_ptrs[i] = data.data() + static_cast<size_t>(i) * S;
        std::vector<uint8_t> enc_par(static_cast<size_t>(R) * S);
        std::vector<void*> r_ptrs(R);
        for (uint32_t r = 0u; r < R; ++r) r_ptrs[r] = enc_par.data() + static_cast<size_t>(r) * S;
        const size_t ews = cheetah_test_v2::plan_ws_bytes(p_fast, S);
        AlignedBuf64 ew_buf(ews);
        PU_REQUIRE(cheetah_plan_encode(p_fast, S, d_ptrs.data(), r_ptrs.data(), ew_buf.ptr, ews) == CHEETAH_SUCCESS);
        PU_REQUIRE(enc_par == old_par);
    }

    std::vector<uint8_t> par_ctrl = old_par, par_fast = old_par;
    std::vector<void*> dc(R), df(R);
    for (uint32_t r = 0u; r < R; ++r) {
        dc[r] = par_ctrl.data() + static_cast<size_t>(r) * S;
        df[r] = par_fast.data() + static_cast<size_t>(r) * S;
    }

    std::set<uint32_t> ids;
    if (U == 61u) {
        const uint32_t origin = static_cast<uint32_t>((rng() % (K / 64u)) * 64u);
        uint32_t skip[3];
        skip[0] = static_cast<uint32_t>(rng() % 64u);
        do { skip[1] = static_cast<uint32_t>(rng() % 64u); } while (skip[1] == skip[0]);
        do { skip[2] = static_cast<uint32_t>(rng() % 64u); } while (skip[2] == skip[0] || skip[2] == skip[1]);
        for (uint32_t j = 0u; j < 64u; ++j) {
            if (j != skip[0] && j != skip[1] && j != skip[2]) ids.insert(origin + j);
        }
    } else {
        ids.insert(0u);
        ids.insert(K - 1u);
        while (ids.size() < U) ids.insert(static_cast<uint32_t>(rng() % K));
    }

    std::vector<CheetahParityUpdate> u(U);
    uint32_t j = 0u;
    for (uint32_t id : ids) {
        CheetahParityUpdate& v = u[j];
        std::memset(&v, 0, sizeof(v));
                v.original_index = id;
        v.old_data       = data.data() + static_cast<size_t>(id) * S;
        v.new_data       = repl.data() + static_cast<size_t>(j) * S;
        ++j;
    }

    const size_t uws = cheetah_test_v2::plan_upd_ws_bytes(p_fast, S, U);
    AlignedBuf64 uw_buf(uws);
    PU_REQUIRE(cheetah_plan_update_parity(p_ctrl, S, u.data(), U, dc.data(), uw_buf.ptr, uws) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_plan_update_parity(p_fast, S, u.data(), U, df.data(), uw_buf.ptr, uws) == CHEETAH_SUCCESS);

    for (const auto& v : u) {
        std::memcpy(data.data() + static_cast<size_t>(v.original_index) * S, v.new_data, S);
    }
    std::vector<uint8_t> rebuilt = independent_oracle::encode_full_stripe(data, K, R, S);
    independent_oracle::check_direct_lagrange(data, rebuilt, K, R, S);

    PU_REQUIRE(rebuilt != old_par);
    PU_REQUIRE(par_ctrl == rebuilt);
    PU_REQUIRE(par_fast == rebuilt);

    // Deliberate final-byte bit-flip negative control
    par_fast.back() ^= 1u;
    PU_REQUIRE(par_fast != rebuilt);

    cheetah_plan_destroy(p_fast);
    cheetah_plan_destroy(p_ctrl);
}

}  // namespace


static void run_all_available_isa_parity() {
    uint32_t tested_isas = 0u;
    for (CheetahCpuIsa cand : {CHEETAH_ISA_SCALAR, CHEETAH_ISA_SSSE3, CHEETAH_ISA_AVX2,
                               CHEETAH_ISA_AVX2_GFNI, CHEETAH_ISA_NEON,
                               CHEETAH_ISA_NEON_SHA3, CHEETAH_ISA_SVE2,
                               CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX512}) {
        CheetahOptions o_test = cheetah_options_default();
        o_test.cpu_isa = cand;
        o_test.num_threads = 1u;
        CheetahPlan* p_test = nullptr;
        if (cheetah_test_v2::plan_create_s(8192u, 64u, 1408u, &o_test, &p_test) != CHEETAH_SUCCESS || p_test == nullptr) {
            continue;
        }
        ++tested_isas;
        CheetahOptions o_ref = cheetah_options_default();
        o_ref.cpu_isa = CHEETAH_ISA_SCALAR;
        o_ref.num_threads = 1u;
        CheetahPlan* p_ref = nullptr;
        PU_REQUIRE(cheetah_test_v2::plan_create_s(8192u, 64u, 1408u, &o_ref, &p_ref) == CHEETAH_SUCCESS);

        const size_t ws_b = cheetah_test_v2::plan_upd_ws_bytes(p_test, 1408u, 61u);
        std::vector<uint8_t> bf, br;
        uint8_t *rf_raw = nullptr, *rr_raw = nullptr;
        uint8_t* wf = alloc_canary_ws(ws_b, bf, rf_raw);
        uint8_t* wr = alloc_canary_ws(ws_b, br, rr_raw);

        std::vector<uint8_t> old_b(61u * 1408u, 0x3Cu), new_b(61u * 1408u, 0xA5u);
        std::vector<uint8_t> yt(64u * 1408u, 0x19u), yr(64u * 1408u, 0x19u);
        std::vector<void*> dt(64u), dr(64u);
        for (uint32_t r = 0u; r < 64u; ++r) {
            dt[r] = yt.data() + static_cast<size_t>(r) * 1408u;
            dr[r] = yr.data() + static_cast<size_t>(r) * 1408u;
        }
        std::vector<CheetahParityUpdate> u(61u);
        for (uint32_t i = 0u; i < 61u; ++i) {
            std::memset(&u[i], 0, sizeof(CheetahParityUpdate));
            u[i].original_index = 128u + i;
                        u[i].old_data = old_b.data() + static_cast<size_t>(i) * 1408u;
            u[i].new_data = new_b.data() + static_cast<size_t>(i) * 1408u;
            new_b[static_cast<size_t>(i) * 1408u + (i * 17u) % 1408u] ^= static_cast<uint8_t>(i + 1u);
        }
        PU_REQUIRE(cheetah_plan_update_parity(p_test, 1408u, u.data(), 61u, dt.data(), wf, ws_b) == CHEETAH_SUCCESS);
        PU_REQUIRE(cheetah_plan_update_parity(p_ref, 1408u, u.data(), 61u, dr.data(), wr, ws_b) == CHEETAH_SUCCESS);
        PU_REQUIRE(yt == yr);
        check_canary_ws(rf_raw, ws_b);
        check_canary_ws(rr_raw, ws_b);
        cheetah_plan_destroy(p_test);
        cheetah_plan_destroy(p_ref);
    }
    PU_REQUIRE(tested_isas >= 1u);
    std::printf("[PASS] Multi-ISA parity-update equivalence verified across %u runtime-supported ISAs!\n", tested_isas);
}

static void verify_fresh_encode_oracle(uint32_t K,
                                       uint32_t R,
                                       uint32_t S,
                                       const std::vector<uint32_t>& upd_indices,
                                       bool use_delta,
                                       uint32_t n_threads,
                                       uint64_t seed,
                                       uint32_t min_byte_off = 0u,
                                       CheetahEngine forced_engine = CHEETAH_ENGINE_AUTO) {
    CheetahOptions opts = cheetah_options_default();
    opts.engine = forced_engine;
    opts.cpu_isa = CHEETAH_ISA_AUTO;
    opts.num_threads = n_threads;
    CheetahPlan* plan = nullptr;
    PU_REQUIRE(cheetah_test_v2::plan_create_s(K, R, S, &opts, &plan) == CHEETAH_SUCCESS);
    PU_REQUIRE((S % cheetah_plan_granularity(plan)) == 0u);

    std::mt19937_64 rng(seed);
    std::vector<uint8_t> data_old(static_cast<size_t>(K) * S);
    for (size_t i = 0u; i < data_old.size(); ++i) {
        data_old[i] = static_cast<uint8_t>(rng());
    }
    std::vector<uint8_t> data_new = data_old;

    const uint32_t U = static_cast<uint32_t>(upd_indices.size());
    std::vector<uint8_t> staged_old(static_cast<size_t>(U) * S);
    std::vector<uint8_t> staged_new(static_cast<size_t>(U) * S);
    std::vector<uint8_t> deltas(static_cast<size_t>(U) * S, 0u);
    std::vector<CheetahParityUpdate> upds(U);
    for (uint32_t u = 0u; u < U; ++u) {
        const uint32_t idx = upd_indices[u];
        PU_REQUIRE(idx < K);
        uint8_t* cur_s = data_new.data() + static_cast<size_t>(idx) * S;
        uint8_t* st_old = staged_old.data() + static_cast<size_t>(u) * S;
        uint8_t* st_new = staged_new.data() + static_cast<size_t>(u) * S;
        uint8_t* del_s = deltas.data() + static_cast<size_t>(u) * S;
        std::memcpy(st_old, cur_s, S);
        for (uint32_t b = min_byte_off; b < S; ++b) {
            const uint8_t dval = static_cast<uint8_t>((rng() & 0xFEu) | 1u);
            del_s[b] = dval;
            cur_s[b] = static_cast<uint8_t>(cur_s[b] ^ dval);
        }
        std::memcpy(st_new, cur_s, S);
        std::memset(&upds[u], 0, sizeof(upds[u]));
        upds[u].original_index = idx;
        if (use_delta && ((u & 1u) == 0u)) {
            upds[u].old_data = nullptr;
            upds[u].new_data = del_s;
        } else {
            upds[u].old_data = st_old;
            upds[u].new_data = st_new;
        }
    }

    std::vector<const void*> old_ptrs(K), new_ptrs(K);
    for (uint32_t i = 0u; i < K; ++i) {
        old_ptrs[i] = data_old.data() + static_cast<size_t>(i) * S;
        new_ptrs[i] = data_new.data() + static_cast<size_t>(i) * S;
    }
    std::vector<uint8_t> par_inc(static_cast<size_t>(R) * S);
    std::vector<uint8_t> par_exp(static_cast<size_t>(R) * S);
    std::vector<void*> inc_ptrs(R), exp_ptrs(R);
    for (uint32_t r = 0u; r < R; ++r) {
        inc_ptrs[r] = par_inc.data() + static_cast<size_t>(r) * S;
        exp_ptrs[r] = par_exp.data() + static_cast<size_t>(r) * S;
    }

    const size_t ews = cheetah_test_v2::plan_ws_bytes(plan, S);
    AlignedBuf64 ews_buf(ews);
    PU_REQUIRE(cheetah_plan_encode(plan, S, old_ptrs.data(), inc_ptrs.data(), ews_buf.ptr, ews) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_plan_encode(plan, S, new_ptrs.data(), exp_ptrs.data(), ews_buf.ptr, ews) == CHEETAH_SUCCESS);
    const std::vector<uint8_t> par_old_snap = par_inc;

    const size_t uws = cheetah_test_v2::plan_upd_ws_bytes(plan, S, U);
    std::vector<uint8_t> uws_backing;
    uint8_t* uws_raw = nullptr;
    uint8_t* uws_ptr = alloc_canary_ws(uws, uws_backing, uws_raw);

    PU_REQUIRE(cheetah_plan_update_parity(plan, S, upds.data(), U, inc_ptrs.data(), uws_ptr, uws) == CHEETAH_SUCCESS);
    if (uws > 0u) {
        check_canary_ws(uws_raw, uws);
    }
    if (U > 0u && min_byte_off < S) {
        PU_REQUIRE(par_inc != par_old_snap);
    }
    PU_REQUIRE(par_inc == par_exp);
    cheetah_plan_destroy(plan);
}

static void run_c4_granularity2_boundary_checks() {
    struct C4Case {
        uint32_t k;
        uint32_t r;
        CheetahEngine eng;
    };
    const C4Case cases[] = {
        {245u, 12u, CHEETAH_ENGINE_AUTO},
        {300u, 12u, CHEETAH_ENGINE_AUTO},
        {300u, 12u, CHEETAH_ENGINE_DIRECT},
    };
    for (const auto& tc : cases) {
        CheetahOptions o = cheetah_options_default();
        o.engine = tc.eng;
        o.num_threads = 1u;
        CheetahPlan* plan = nullptr;
        PU_REQUIRE(cheetah_test_v2::plan_create_s(tc.k, tc.r, 64u, &o, &plan) == CHEETAH_SUCCESS);
        PU_REQUIRE(cheetah_plan_granularity(plan) == 2u);

        // Odd shard sizes must fail closed with CHEETAH_INVALID_SIZE and leave parity untouched.
        for (size_t bad_s : {size_t{1u}, size_t{63u}, size_t{65u}, size_t{1409u}}) {
            size_t out_ws = 777u;
            PU_REQUIRE(cheetah_plan_scratch_bytes(plan, bad_s, CHEETAH_OP_UPDATE, 4u, &out_ws) ==
                       CHEETAH_INVALID_SIZE);
            std::vector<uint8_t> d_old(bad_s, 0x11u), d_new(bad_s, 0x22u);
            std::vector<uint8_t> par(static_cast<size_t>(tc.r) * bad_s, 0xA7u);
            const std::vector<uint8_t> par_snap = par;
            std::vector<void*> r_ptrs(tc.r);
            for (uint32_t r = 0u; r < tc.r; ++r) r_ptrs[r] = par.data() + static_cast<size_t>(r) * bad_s;
            CheetahParityUpdate u{};
            u.original_index = 0u;
            u.old_data = d_old.data();
            u.new_data = d_new.data();
            AlignedBuf64 ws(4096u);
            PU_REQUIRE(cheetah_plan_update_parity(plan, bad_s, &u, 1u, r_ptrs.data(), ws.ptr, 4096u) ==
                       CHEETAH_INVALID_SIZE);
            PU_REQUIRE(par == par_snap);
        }
        cheetah_plan_destroy(plan);

        // Valid even shard sizes (including non-64B multiples 2, 62, 66, 1410) with shuffled + duplicate IDs across 1T & 4T!
        const std::vector<uint32_t> idxs = {tc.k - 1u, 7u, 0u, 7u, 129u, 0u, 7u, 42u};
        for (uint32_t s_even : {2u, 62u, 66u, 1410u}) {
            for (uint32_t nt : {1u, 4u}) {
                verify_fresh_encode_oracle(tc.k, tc.r, s_even, idxs, true, nt,
                                           0xC4000000ULL ^ (static_cast<uint64_t>(tc.k) << 16u) ^
                                               (static_cast<uint64_t>(s_even) << 4u) ^ nt,
                                           0u, tc.eng);
            }
        }
    }
}

static void run_c1_minilch_and_c2_generalized_cantor_oracles() {
    // C-1 P0 regression: LowRate MiniLCH spillover across GF(2^16) (65 + 65,409) & GF(2^32) (65 + 4,194,177)!
    verify_fresh_encode_oracle(65u, 65409u, 66u, {0u}, true, 1u, 0xC1001601ULL);
    verify_fresh_encode_oracle(65u, 65409u, 130u, {64u, 1u, 64u, 0u, 31u, 63u, 1u}, true, 4u, 0xC1001602ULL);
    verify_fresh_encode_oracle(65u, 4194177u, 4u, {64u, 0u, 17u, 64u}, true, 8u, 0xC1003201ULL);

    // C-2 / C-9 / C-17: Generalized & MT-parallel Cantor Compact-64 & Rational-32 fresh-encode checks!
    // 1. Shuffled + duplicate-index Compact-64 (4096+64 & 8192+64, U=61 & U=64, S in {66, 1410, 4162}, 1T/2T/4T/8T)
    {
        std::vector<uint32_t> idxs;
        for (uint32_t j = 0u; j < 10u; ++j) idxs.push_back(128u + j * 3u);
        for (uint32_t j = 0u; j < 10u; ++j) idxs.push_back(1024u + j * 5u);
        verify_fresh_encode_oracle(4096u, 64u, 1410u, idxs, true, 8u, 0xC2006401ULL);

        // Chained duplicate + unsorted U=61 within one 64-coset and scattered U=64 across cosets
        std::vector<uint32_t> c61;
        for (uint32_t j = 0u; j < 55u; ++j) c61.push_back(256u + ((j * 19u + 7u) % 61u));
        // Append explicit triple-chained duplicates and reversed tail
        c61.push_back(256u + 3u);
        c61.push_back(256u + 17u);
        c61.push_back(256u + 3u);
        c61.push_back(256u + 0u);
        c61.push_back(256u + 17u);
        c61.push_back(256u + 3u);
        PU_REQUIRE(c61.size() == 61u);
        for (uint32_t s_tail : {66u, 1410u, 4162u}) {
            for (uint32_t nt : {1u, 2u, 4u, 8u}) {
                verify_fresh_encode_oracle(8192u, 64u, s_tail, c61, true, nt,
                                           0xC2610000ULL ^ (static_cast<uint64_t>(s_tail) << 4u) ^ nt);
            }
        }
    }
    // 2. Generalized Rational-32 across R in {256, 512, 1024, 2048}, shuffled + duplicate IDs, partial tails, 1T..8T
    {
        std::vector<uint32_t> idxs17;
        for (uint32_t j = 0u; j < 17u; ++j) idxs17.push_back(j * 193u);
        verify_fresh_encode_oracle(4096u, 256u, 4102u, idxs17, true, 8u, 0xC2025601ULL);

        std::vector<uint32_t> idxs45;
        for (uint32_t j = 0u; j < 45u; ++j) idxs45.push_back((44u - j) * 173u);
        idxs45[5] = idxs45[0];
        idxs45[23] = idxs45[0];
        idxs45[37] = idxs45[11];
        verify_fresh_encode_oracle(8192u, 512u, 8194u, idxs45, true, 8u, 0xC2051201ULL);

        std::vector<uint32_t> idxs32;
        for (uint32_t j = 0u; j < 26u; ++j) idxs32.push_back(((25u - j) * 311u + 19u) % 8192u);
        idxs32.push_back(idxs32[0]);
        idxs32.push_back(idxs32[4]);
        idxs32.push_back(idxs32[0]);
        idxs32.push_back(8191u);
        idxs32.push_back(0u);
        idxs32.push_back(8191u);
        PU_REQUIRE(idxs32.size() == 32u);
        for (uint32_t s_r1024 : {1090u, 4162u, 12354u}) {
            for (uint32_t nt : {1u, 2u, 4u, 8u}) {
                verify_fresh_encode_oracle(8192u, 1024u, s_r1024, idxs32, true, nt,
                                           0xC2102400ULL ^ (static_cast<uint64_t>(s_r1024) << 4u) ^ nt);
            }
        }

        std::vector<uint32_t> idxs2k;
        for (uint32_t j = 0u; j < 17u; ++j) idxs2k.push_back(j * 97u);
        verify_fresh_encode_oracle(2048u, 2048u, 4096u, idxs2k, true, 8u, 0xC2204801ULL);
    }

    // 3. W4-P0-01 regression: MT partial-1024B packet tail (total_pkts > num_threads) on 512+128, 1024+128 & 8192+1024!
    //    Includes final-packet-only mutations (min_byte_off = S & ~1023u) so dropping the partial tail fails 100%!
    {
        std::vector<uint32_t> u32_512;
        for (uint32_t j = 0u; j < 28u; ++j) u32_512.push_back(((27u - j) * 17u + 3u) % 512u);
        u32_512.push_back(u32_512[0]);
        u32_512.push_back(u32_512[5]);
        u32_512.push_back(511u);
        u32_512.push_back(u32_512[0]);

        for (uint32_t s_tail : {12352u, 12354u, 16448u, 17344u}) {
            const uint32_t tail_pkt_off = s_tail & ~uint32_t{1023u};
            for (uint32_t nt : {1u, 2u, 4u, 8u}) {
                // Full-shard shuffled + duplicate updates
                verify_fresh_encode_oracle(512u, 128u, s_tail, u32_512, true, nt,
                                           0x50010512ULL ^ (static_cast<uint64_t>(s_tail) << 8u) ^ nt);
                // Final-partial-packet-only updates (zeros in [0, tail_pkt_off), non-zero ONLY in [tail_pkt_off, S))
                verify_fresh_encode_oracle(512u, 128u, s_tail, u32_512, true, nt,
                                           0x5001F512ULL ^ (static_cast<uint64_t>(s_tail) << 8u) ^ nt,
                                           tail_pkt_off);
                verify_fresh_encode_oracle(1024u, 128u, s_tail, u32_512, false, nt,
                                           0x5001F1024ULL ^ (static_cast<uint64_t>(s_tail) << 8u) ^ nt,
                                           tail_pkt_off);
            }
        }
        // Also final-partial-packet-only on Rational-32 8192+1024 at S=12354 (12*1024 + 66) across 1T, 4T, 8T
        for (uint32_t nt : {1u, 4u, 8u}) {
            verify_fresh_encode_oracle(8192u, 1024u, 12354u, u32_512, true, nt,
                                       0x50018192ULL ^ nt, 12288u);
        }
    }

    // 4. C-4 granularity == 2 boundary shapes (245+12 & 300+12)
    run_c4_granularity2_boundary_checks();

    std::printf("[PASS] C-1 MiniLCH + C-2/C-9 MT shuffled/duplicate Cantor + W4-P0-01 partial-1024B tails + C-4 granularity=2 exact!\n");
}

int main() {
    run_validation_and_mutation_suite();
    run_all_available_isa_parity();
    run_exhaustive_41664_masks();
    independent_oracle::init();
    // Original kit seeds + 2 fresh holdout seeds per shape (6 full-stripe checks = 201,596,928 parity bytes!)
    for (uint64_t seed : {771841ULL, 20261219ULL, 99182731ULL}) {
        verify_full_stripe_seed(61u, 64u, 1408u, seed);
    }
    for (uint64_t seed : {752935ULL, 20261220ULL, 88471625ULL}) {
        verify_full_stripe_seed(32u, 1024u, 65536u, seed);
    }
    std::printf("[PASS] 6/6 independent full-stripe Cantor + 144 direct Lagrange symbol checks (201,596,928 parity bytes exact)!\n");
    run_c1_minilch_and_c2_generalized_cantor_oracles();

    // 5. Wave-6 Non-GFNI Binary Low-Rank `X = A B` (`rank = 4`, `rank = 8`, even-multiplicity Row-0
    //    cancellation, and adversarial `[60 KiB, 64 KiB)` late-diverging bailout) across ALL ISAs!
    {
        const uint32_t K_lr = 128u;
        const size_t S_lr = 65536u;
        const uint32_t U_lr = 24u;
        const CheetahCpuIsa isas[] = {
            CHEETAH_ISA_SCALAR, CHEETAH_ISA_SSSE3, CHEETAH_ISA_AVX2, CHEETAH_ISA_AVX2_GFNI,
            CHEETAH_ISA_NEON, CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX512,
            CHEETAH_ISA_NEON_SHA3, CHEETAH_ISA_SVE2, CHEETAH_ISA_WASM_SIMD128
        };
        // Modes:
        //   0: rank = 3 (`1..7` over basis[0..2])
        //   1: rank = 4 (`0x01..0x0F` over basis[0..3], exact 4-basis exercise)
        //   2: rank = 8 (`0x01..0xFF` over basis[0..7], exact `kLowRankMaxBasis = 8` boundary)
        //   3: rank = 9 (`0x001..0x1FF` over basis[0..8], `rank > kLowRankMaxBasis` immediate bailout)
        //   4: late-diverging `[65408, 65536)` bailout (`rank = 2` head -> full rank 24 tail)
        for (uint32_t R_lr : {32u, 64u}) {
            for (int mode = 0; mode < 5; ++mode) {
                std::vector<uint8_t> old_shards(static_cast<size_t>(K_lr) * S_lr);
                std::vector<uint8_t> new_shards(static_cast<size_t>(K_lr) * S_lr);
                for (size_t b = 0u; b < old_shards.size(); ++b) {
                    old_shards[b] = static_cast<uint8_t>((b * 113u + 29u + mode * 7u) & 0xFFu);
                }
                new_shards = old_shards;

                // Construct 9 provably F2-independent basis vectors (identity pivot block on bytes 0..8).
                std::vector<uint8_t> basis(9u * S_lr, 0u);
                for (uint32_t k = 0u; k < 9u; ++k) {
                    for (size_t b = 0u; b < S_lr; ++b) {
                        basis[static_cast<size_t>(k) * S_lr + b] =
                            (b < 16u)
                                ? ((b == k) ? uint8_t{0xA5u} : uint8_t{0u})
                                : static_cast<uint8_t>(((b * (37u + 13u * k) + k * 59u + 1u) ^ (b >> 6u)) & 0xFFu);
                    }
                }

                uint32_t upd_indices[24];
                for (uint32_t u = 0u; u < U_lr; ++u) {
                    upd_indices[u] = u * 5u + 1u;
                    uint8_t* dst_new = new_shards.data() + static_cast<size_t>(upd_indices[u]) * S_lr;
                    if (mode <= 3) {
                        uint16_t mask = 0u;
                        uint32_t n_basis = 0u;
                        if (mode == 0) {
                            n_basis = 3u;
                            mask = static_cast<uint16_t>((u < 3u) ? (1u << u) : (((u % 7u) + 1u) & 0x07u));
                        } else if (mode == 1) {
                            n_basis = 4u;
                            mask = static_cast<uint16_t>((u < 4u) ? (1u << u) : (((u * 7u) % 15u) + 1u));
                        } else if (mode == 2) {
                            n_basis = 8u;
                            mask = static_cast<uint16_t>((u < 8u) ? (1u << u) : (((u * 37u) % 255u) + 1u));
                        } else {
                            n_basis = 9u;
                            mask = static_cast<uint16_t>((u < 9u) ? (1u << u) : (((u * 53u) % 511u) + 1u));
                        }
                        for (uint32_t k = 0u; k < n_basis; ++k) {
                            if ((mask >> k) & 1u) {
                                const uint8_t* bk = basis.data() + static_cast<size_t>(k) * S_lr;
                                for (size_t b = 0u; b < S_lr; ++b) dst_new[b] ^= bk[b];
                            }
                        }
                    } else {
                        // Identical rank-2 combinations across [0, 65408 B) (incl. 64B head of final
                        // 4 KiB tile at 60 KiB!), diverging to full rank 24 in [65408, 65536)!
                        const uint8_t m2 = static_cast<uint8_t>((u % 3u) + 1u);
                        for (uint32_t k = 0u; k < 2u; ++k) {
                            if ((m2 >> k) & 1u) {
                                const uint8_t* bk = basis.data() + static_cast<size_t>(k) * S_lr;
                                for (size_t b = 0u; b < 65408u; ++b) dst_new[b] ^= bk[b];
                            }
                        }
                        for (size_t b = 65408u; b < S_lr; ++b) {
                            dst_new[b] ^= static_cast<uint8_t>(1u + ((b * (17u + u * 11u) + u * 31u) % 255u));
                        }
                    }
                }

                CheetahOptions osc = cheetah_options_default();
                osc.cpu_isa = CHEETAH_ISA_SCALAR;
                CheetahPlan* p_sc = nullptr;
                PU_REQUIRE(cheetah_plan_create(K_lr, R_lr, &osc, &p_sc) == CHEETAH_SUCCESS);
                const size_t ews_b = cheetah_test_v2::plan_ws_bytes(p_sc, S_lr);
                void* ews = cheetah_alloc_aligned(std::max<size_t>(64u, ews_b));
                PU_REQUIRE(ews != nullptr);
                std::vector<uint8_t> par_init(static_cast<size_t>(R_lr) * S_lr);
                std::vector<uint8_t> par_gold(static_cast<size_t>(R_lr) * S_lr);
                std::vector<const void*> p_old_ro(K_lr), p_new_ro(K_lr);
                std::vector<void*> p_init_rw(R_lr), p_gold_rw(R_lr);
                for (uint32_t j = 0u; j < K_lr; ++j) {
                    p_old_ro[j] = old_shards.data() + static_cast<size_t>(j) * S_lr;
                    p_new_ro[j] = new_shards.data() + static_cast<size_t>(j) * S_lr;
                }
                for (uint32_t r = 0u; r < R_lr; ++r) {
                    p_init_rw[r] = par_init.data() + static_cast<size_t>(r) * S_lr;
                    p_gold_rw[r] = par_gold.data() + static_cast<size_t>(r) * S_lr;
                }
                PU_REQUIRE(cheetah_plan_encode(p_sc, S_lr, p_old_ro.data(), p_init_rw.data(), ews, ews_b) == CHEETAH_SUCCESS);
                PU_REQUIRE(cheetah_plan_encode(p_sc, S_lr, p_new_ro.data(), p_gold_rw.data(), ews, ews_b) == CHEETAH_SUCCESS);
                cheetah_free_aligned(ews);
                cheetah_plan_destroy(p_sc);

                CheetahParityUpdate upds[24];
                for (uint32_t u = 0u; u < U_lr; ++u) {
                    upds[u].original_index = upd_indices[u];
                    upds[u].old_data = old_shards.data() + static_cast<size_t>(upd_indices[u]) * S_lr;
                    upds[u].new_data = new_shards.data() + static_cast<size_t>(upd_indices[u]) * S_lr;
                }

                for (CheetahCpuIsa isa_t : isas) {
                    CheetahOptions o_t = cheetah_options_default();
                    o_t.cpu_isa = isa_t;
                    CheetahPlan* p_t = nullptr;
                    const CheetahResult crc = cheetah_plan_create(K_lr, R_lr, &o_t, &p_t);
                    if (crc != CHEETAH_SUCCESS) continue;
                    const size_t uws_b = cheetah_test_v2::plan_upd_ws_bytes(p_t, S_lr, U_lr);
                    void* uws = cheetah_alloc_aligned(std::max<size_t>(64u, uws_b));
                    PU_REQUIRE(uws != nullptr);
                    std::vector<uint8_t> par_cur = par_init;
                    std::vector<void*> p_cur_rw(R_lr);
                    for (uint32_t r = 0u; r < R_lr; ++r) {
                        p_cur_rw[r] = par_cur.data() + static_cast<size_t>(r) * S_lr;
                    }
                    PU_REQUIRE(cheetah_plan_update_parity(p_t, S_lr, upds, U_lr, p_cur_rw.data(), uws, uws_b) == CHEETAH_SUCCESS);
                    PU_REQUIRE(par_cur == par_gold);
                    cheetah_free_aligned(uws);
                    cheetah_plan_destroy(p_t);
                }
            }
        }
        std::printf("[PASS] Non-GFNI binary low-rank X=AB & late-diverging [60KiB, 64KiB) parity updates bit-exact across all ISAs!\n");
    }
    return 0;
}
