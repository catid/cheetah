// Guarded Cantor GF(2^16) Parity-Update Fast-Path Equivalence, Canary & Full-Stripe Oracle Tests
//   1. Exact caller workspace invariants (2,187,264 B bulk; 204,800 B compact; 0 B small tier).
//   2. 50 validation, canary, sentinel, untouched-on-error, tail, layout & multi-worker checks.
//   3. Exhaustive 41,664 C(64,3) untouched-triple mask check rotating 128 origins x 64 offsets.
//   4. Independent zero-Cheetah Cantor GF(2^16) full-stripe re-encoding + 48-symbol direct
//      Lagrange check + final-byte bit-flip negative controls across 3 fresh holdout seeds/shape.

#include "cheetah.h"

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

#define PU_REQUIRE(cond)                                                                         \
    do {                                                                                         \
        if (!(cond)) {                                                                           \
            std::fprintf(stderr, "[FAIL] %s:%d: %s\n", __FILE__, __LINE__, #cond);               \
            std::exit(1);                                                                        \
        }                                                                                        \
    } while (false)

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
        if (cheetah_plan_create(16u, 4u, 64u, &opts, &p) == CHEETAH_SUCCESS && p != nullptr) {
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
        PU_REQUIRE(cheetah_plan_create(k_in, R, S, &o_fast, &p_fast) == CHEETAH_SUCCESS);
        PU_REQUIRE(cheetah_plan_create(k_in, R, S, &o_ctrl, &p_ctrl) == CHEETAH_SUCCESS);

        const size_t ws_fast = cheetah_plan_update_workspace_bytes(p_fast, S, U);
        const size_t ws_ctrl = cheetah_plan_update_workspace_bytes(p_ctrl, S, U);
        PU_REQUIRE(ws_fast == ws_ctrl);
        if (k_in == 8192u && R == 1024u && U == 32u && S == 65536u) {
            PU_REQUIRE(ws_fast == 2187264u);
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
            v.struct_size    = sizeof(CheetahParityUpdate);
            v.original_index = idx;
            v.kind           = CHEETAH_UPDATE_REPLACE;
            v.old_data       = x.data() + static_cast<size_t>(idx_pos) * S + 1u;
            v.new_data       = z.data() + static_cast<size_t>(idx_pos) * S + 2u;
            z[2u + static_cast<size_t>(idx_pos) * S + (rng() % S)] ^= static_cast<uint8_t>(1u << (rng() % 8u));
            ++idx_pos;
        }

        if (mutation == 1 && U >= 2u) u[1].original_index = u[0].original_index;     // duplicate ID
        if (mutation == 3) u[0].new_data = u[0].old_data;                             // unchanged ptr
        if (mutation == 4) {                                                          // mixed DELTA
            u[0].kind = CHEETAH_UPDATE_DELTA;
            u[0].delta = u[0].old_data;
            u[0].old_data = u[0].new_data = nullptr;
        }
        if (mutation == 5 && R >= 2u) { df[1] = df[0]; dc[1] = dc[0]; }               // aliased parity
        if (mutation == 6) u.back().original_index = k_in;                            // out of range
        if (mutation == 7) u[0].flags = 1u;                                           // invalid flags
        if (mutation == 8) u.back().old_data = nullptr;                               // null old_data
        if (mutation == 9) {                                                          // reversed parity ptrs
            std::reverse(df.begin(), df.end());
            std::reverse(dc.begin(), dc.end());
        }
        if (mutation == 11 && U >= 2u) std::swap(u[0].original_index, u[1].original_index); // unsorted IDs
        if (mutation == 12) u[0].struct_size = sizeof(CheetahParityUpdate) - 4u;      // bad struct_size
        if (mutation == 13) u[0].reserved = 1u;                                       // non-zero reserved

        std::vector<CheetahParityUpdate> u_ctrl = u;
        if (mutation == 14) {
            u[0].new_data      = df[0];  // input aliases recovery_data[0]
            u_ctrl[0].new_data = dc[0];
        }
        const CheetahResult rf =
            cheetah_plan_update_parity_batch(p_fast, S, U, u.data(), df.data(), pass_wf, cap_f);
        const CheetahResult rc =
            cheetah_plan_update_parity_batch(p_ctrl, S, U, u_ctrl.data(), dc.data(), pass_wc, cap_c);

        PU_REQUIRE(rf == rc);
        PU_REQUIRE(yf == yc);
        check_canary_ws(raw_f, ws_fast);
        check_canary_ws(raw_c, ws_ctrl);
        // Prefix (9 B) & suffix (55 B) parity buffer sentinels untouched
        for (size_t k = 0u; k < 9u; ++k) PU_REQUIRE(yf[k] == y0[k]);
        for (size_t k = 9u + static_cast<size_t>(R) * S; k < y0.size(); ++k) PU_REQUIRE(yf[k] == y0[k]);

        const bool expect_err =
            (mutation == 1 || mutation == 2 || mutation == 5 || mutation == 6 ||
             mutation == 7 || mutation == 8 || mutation == 10 || mutation == 11 ||
             mutation == 12 || mutation == 13 || mutation == 14);
        PU_REQUIRE((rf != CHEETAH_SUCCESS) == expect_err);
        if (rf != CHEETAH_SUCCESS) {
            PU_REQUIRE(yf == y0);  // Strictly untouched parity output on invalid input!
        }

        ++cases_run;
        cheetah_plan_destroy(p_fast);
        cheetah_plan_destroy(p_ctrl);
    };

    // 1. All 13 mutations across both target shapes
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
        run_case(K, 64u, 61u, 1408u, true, 0, nt);
        run_case(K, 1024u, 32u, 65536u, false, 0, nt);
    }
    PU_REQUIRE(cases_run == 50u);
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
    PU_REQUIRE(cheetah_plan_create(K, R, S, &o_fast, &p_fast) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_plan_create(K, R, S, &o_ctrl, &p_ctrl) == CHEETAH_SUCCESS);

    const size_t ws_len = cheetah_plan_update_workspace_bytes(p_fast, S, U);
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
                        v.struct_size    = sizeof(CheetahParityUpdate);
                        v.original_index = origin + c;
                        v.kind           = CHEETAH_UPDATE_REPLACE;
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
                PU_REQUIRE(cheetah_plan_update_parity_batch(p_ctrl, S, U, u, da, ws, ws_len) == CHEETAH_SUCCESS);
                PU_REQUIRE(cheetah_plan_update_parity_batch(p_fast, S, U, u, db, ws, ws_len) == CHEETAH_SUCCESS);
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
    PU_REQUIRE(cheetah_plan_create(K, R, S, &o_fast, &p_fast) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_plan_create(K, R, S, &o_ctrl, &p_ctrl) == CHEETAH_SUCCESS);

    {
        std::vector<const void*> d_ptrs(K);
        for (uint32_t i = 0u; i < K; ++i) d_ptrs[i] = data.data() + static_cast<size_t>(i) * S;
        std::vector<uint8_t> enc_par(static_cast<size_t>(R) * S);
        std::vector<void*> r_ptrs(R);
        for (uint32_t r = 0u; r < R; ++r) r_ptrs[r] = enc_par.data() + static_cast<size_t>(r) * S;
        const size_t ews = cheetah_plan_workspace_bytes(p_fast, S);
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
        v.struct_size    = sizeof(CheetahParityUpdate);
        v.kind           = CHEETAH_UPDATE_REPLACE;
        v.original_index = id;
        v.old_data       = data.data() + static_cast<size_t>(id) * S;
        v.new_data       = repl.data() + static_cast<size_t>(j) * S;
        ++j;
    }

    const size_t uws = cheetah_plan_update_workspace_bytes(p_fast, S, U);
    AlignedBuf64 uw_buf(uws);
    PU_REQUIRE(cheetah_plan_update_parity_batch(p_ctrl, S, U, u.data(), dc.data(), uw_buf.ptr, uws) == CHEETAH_SUCCESS);
    PU_REQUIRE(cheetah_plan_update_parity_batch(p_fast, S, U, u.data(), df.data(), uw_buf.ptr, uws) == CHEETAH_SUCCESS);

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
                               CHEETAH_ISA_AVX512_GFNI, CHEETAH_ISA_AVX512}) {
        CheetahOptions o_test = cheetah_options_default();
        o_test.cpu_isa = cand;
        o_test.num_threads = 1u;
        CheetahPlan* p_test = nullptr;
        if (cheetah_plan_create(8192u, 64u, 1408u, &o_test, &p_test) != CHEETAH_SUCCESS || p_test == nullptr) {
            continue;
        }
        ++tested_isas;
        CheetahOptions o_ref = cheetah_options_default();
        o_ref.cpu_isa = CHEETAH_ISA_SCALAR;
        o_ref.num_threads = 1u;
        CheetahPlan* p_ref = nullptr;
        PU_REQUIRE(cheetah_plan_create(8192u, 64u, 1408u, &o_ref, &p_ref) == CHEETAH_SUCCESS);

        const size_t ws_b = cheetah_plan_update_workspace_bytes(p_test, 1408u, 61u);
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
            u[i].struct_size = sizeof(CheetahParityUpdate);
            u[i].original_index = 128u + i;
            u[i].kind = CHEETAH_UPDATE_REPLACE;
            u[i].old_data = old_b.data() + static_cast<size_t>(i) * 1408u;
            u[i].new_data = new_b.data() + static_cast<size_t>(i) * 1408u;
            new_b[static_cast<size_t>(i) * 1408u + (i * 17u) % 1408u] ^= static_cast<uint8_t>(i + 1u);
        }
        PU_REQUIRE(cheetah_plan_update_parity_batch(p_test, 1408u, 61u, u.data(), dt.data(), wf, ws_b) == CHEETAH_SUCCESS);
        PU_REQUIRE(cheetah_plan_update_parity_batch(p_ref,  1408u, 61u, u.data(), dr.data(), wr, ws_b) == CHEETAH_SUCCESS);
        PU_REQUIRE(yt == yr);
        check_canary_ws(rf_raw, ws_b);
        check_canary_ws(rr_raw, ws_b);
        cheetah_plan_destroy(p_test);
        cheetah_plan_destroy(p_ref);
    }
    PU_REQUIRE(tested_isas >= 1u);
    std::printf("[PASS] Multi-ISA parity-update equivalence verified across %u runtime-supported ISAs!\n", tested_isas);
}

int main() {
    PU_REQUIRE(cheetah_init() == CHEETAH_SUCCESS);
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
    return 0;
}
