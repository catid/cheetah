// Copyright (c) 2026 Christopher A. Taylor.  All rights reserved.
// BSD-3-Clause License — see License.md.
//
// Reproducible #987 Pinned-Core A/B Benchmark & Pool-Wake Harness (POLISH-03).
//   - Measures median goodput (decimal GB/s = K * S / t), p50/p95/p99 latency (us),
//     and workspace high-water mark across encode, decode, decode_all, verify,
//     correct, internal PreparedRepairPlan / SharedDecodePlan (7.5a), and
//     PinnedThreadPool subset/CCD0/2D-hybrid wakeup modes (hot + sleeping pools).
//   - When built with -DCHEETAH_ENABLE_POOL_DIAG=ON, also reports exact wakeup and
//     futex counters; compiles with zero instrumentation overhead when OFF.

#include "cheetah.h"

#include <vector>
// --- CHEETAH_2.0 test migration helpers ---
namespace cheetah_test_v2 {
inline size_t plan_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    return (cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER, 0u, &out) == CHEETAH_SUCCESS)
               ? out : 0u;
}
inline size_t plan_ver_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    return (cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_VERIFY, 0u, &out) == CHEETAH_SUCCESS)
               ? out : 0u;
}
inline size_t plan_cor_ws_bytes(const CheetahPlan* p, size_t s) noexcept {
    size_t out = 0u;
    return (cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_LOCATE | CHEETAH_OP_CORRECT, 0u, &out) == CHEETAH_SUCCESS)
               ? out : 0u;
}
inline size_t plan_upd_ws_bytes(const CheetahPlan* p, size_t s, uint32_t u) noexcept {
    size_t out = 0u;
    return (cheetah_plan_scratch_bytes(p, s, CHEETAH_OP_UPDATE, u, &out) == CHEETAH_SUCCESS)
               ? out : 0u;
}
inline CheetahResult plan_create_s(uint32_t k, uint32_t r, size_t s,
                                   const CheetahOptions* opts, CheetahPlan** out) noexcept {
    CheetahOptions o = opts ? *opts : cheetah_options_default();
    o.hint_shard_bytes = (s <= 0xFFFFFFFFu) ? static_cast<uint32_t>(s) : 0u;
    if (o.engine == CHEETAH_ENGINE_PHILCH16 && (k + r > 65536u)) {
        o.engine = CHEETAH_ENGINE_PHILCH32;
    }
    return cheetah_plan_create(k, r, &o, out);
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
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#if !defined(_WIN32)
#include <unistd.h>
#endif

#include "core/codec_api.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "core/repair_contract.hpp"
#include "core/topology.hpp"
#include "portable/portable_factory.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#include "core/regime0_direct.hpp"
#include "core/regime2b_tower_lch.hpp"
#include "regime2b/regime2b32_kernels_gfni.hpp"
#endif

namespace cheetah_internal {
bool isa_is_available(CheetahCpuIsa isa) noexcept;
}  // namespace cheetah_internal

namespace {

using Clock = std::chrono::steady_clock;

struct Config {
    uint32_t K = 16u;
    uint32_t R = 4u;
    uint32_t erasures = 1u;
    size_t shard_bytes = 65536u;
    uint32_t threads = 1u;
    CheetahEngine engine = CHEETAH_ENGINE_AUTO;
    CheetahCpuIsa isa = CHEETAH_ISA_AUTO;
    std::string op = "encode";
    uint64_t seed = 2601ULL;
    uint32_t repetitions = 31u;
    uint32_t warmup = 5u;
    uint32_t iters_per_rep = 8u;
    uint32_t sleep_us = 0u;
    uint32_t chunks = 2u;
    uint32_t rotations = 1u;
    bool verify = false;
    bool csv = false;
    bool pool_trace = false;
    std::string pattern = "spread";
    std::string spill_mode = "default";
};

bool parse_u64(const char* s, uint64_t& out) {
    if (!s || !std::isdigit(static_cast<unsigned char>(s[0]))) return false;
    errno = 0;
    char* end = nullptr;
    const unsigned long long v = std::strtoull(s, &end, 10);
    if (errno == ERANGE || !end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
    return true;
}

bool parse_u32(const char* s, uint32_t& out) {
    uint64_t v = 0u;
    if (!parse_u64(s, v) || v > static_cast<uint64_t>(std::numeric_limits<uint32_t>::max())) {
        return false;
    }
    out = static_cast<uint32_t>(v);
    return true;
}

bool parse_size(const char* s, size_t& out) {
    uint64_t v = 0u;
    if (!parse_u64(s, v) || v > static_cast<uint64_t>(std::numeric_limits<size_t>::max())) {
        return false;
    }
    out = static_cast<size_t>(v);
    return true;
}

std::string to_lower(const char* s) {
    std::string out(s ? s : "");
    for (char& c : out) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return out;
}

bool parse_isa(const char* raw, CheetahCpuIsa& out) {
    const std::string s = to_lower(raw);
    if (s == "auto") { out = CHEETAH_ISA_AUTO; return true; }
    if (s == "scalar") { out = CHEETAH_ISA_SCALAR; return true; }
    if (s == "ssse3") { out = CHEETAH_ISA_SSSE3; return true; }
    if (s == "avx2") { out = CHEETAH_ISA_AVX2; return true; }
    if (s == "avx2_gfni" || s == "avx2-gfni") { out = CHEETAH_ISA_AVX2_GFNI; return true; }
    if (s == "neon") { out = CHEETAH_ISA_NEON; return true; }
    if (s == "avx512_gfni" || s == "avx512-gfni") { out = CHEETAH_ISA_AVX512_GFNI; return true; }
    if (s == "avx512") { out = CHEETAH_ISA_AVX512; return true; }
    return false;
}

bool parse_engine(const char* raw, CheetahEngine& out) {
    const std::string s = to_lower(raw);
    if (s == "auto") { out = CHEETAH_ENGINE_AUTO; return true; }
    if (s == "direct") { out = CHEETAH_ENGINE_DIRECT; return true; }
    if (s == "gf256_lch" || s == "gf256-lch") { out = CHEETAH_ENGINE_GF256_LCH; return true; }
    if (s == "tower_lch" || s == "tower-lch" || s == "philch16") { out = CHEETAH_ENGINE_PHILCH16; return true; }
    if (s == "philch32") { out = CHEETAH_ENGINE_PHILCH32; return true; }
    return false;
}

void fill_deterministic(uint8_t* dst, size_t n, uint64_t seed) {
    uint64_t x = seed ^ 0x9E3779B97F4A7C15ULL;
    size_t i = 0u;
    for (; i + 8u <= n; i += 8u) {
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        const uint64_t v = x * 2685821657736338717ULL;
        std::memcpy(dst + i, &v, 8u);
    }
    for (; i < n; ++i) {
        x ^= x >> 12u;
        x ^= x << 25u;
        x ^= x >> 27u;
        dst[i] = static_cast<uint8_t>((x * 2685821657736338717ULL) >> 56u);
    }
}

double percentile_sorted(const std::vector<double>& sorted, double p) {
    if (sorted.empty()) return 0.0;
    if (sorted.size() == 1u) return sorted[0];
    const double idx = p * static_cast<double>(sorted.size() - 1u);
    const size_t lo = static_cast<size_t>(std::floor(idx));
    const size_t hi = std::min<size_t>(sorted.size() - 1u, lo + 1u);
    const double frac = idx - static_cast<double>(lo);
    return sorted[lo] * (1.0 - frac) + sorted[hi] * frac;
}

void print_usage() {
    std::printf(
        "Usage: bench_ab [options]\n"
        "  --k <K>               Original shards (default 16)\n"
        "  --r <R>               Recovery shards (default 4)\n"
        "  --erasures <E>        Erased/corrupted shard count (default 1)\n"
        "  --bytes <S>           Shard size in bytes, multiple of 64 (default 65536)\n"
        "  --threads <T>         Worker threads (default 1)\n"
        "  --engine <E>          auto|direct|gf256_lch|tower_lch\n"
        "  --isa <ISA>           auto|scalar|ssse3|avx2|avx2_gfni|avx512|avx512_gfni|neon\n"
        "  --operation <OP>      encode|decode|decode_all|verify|correct|prepared_decode|\n"
        "                        pool_subset|pool_all|pool_ccd0|pool_hybrid\n"
        "  --seed <U64>          Deterministic PRNG seed (default 2601)\n"
        "  --repetitions <N>     Timed sample count (default 31)\n"
        "  --warmup <N>          Warmup iterations (default 5)\n"
        "  --iters-per-rep <N>   Calls per timed sample (default 8)\n"
        "  --sleep-us <US>       Sleep before each rep (e.g. 2500 for sleeping workers)\n"
        "  --chunks <N>          Chunk count for pool_subset/pool_all/pool_hybrid (default 2)\n"
        "  --rotations <N>       Rotating stripe ring slots (default 1=warm; >1=cold DRAM)\n"
        "  --pattern <P>         Erasure mask pattern: spread|shuffled|random (default spread)\n"
        "  --verify              Verify byte-exact output before timing\n"
        "  --csv                 Emit single-line CSV summary\n"
        "  --pool-trace          Print per-rank wake/start/done/join timestamps (requires POOL_DIAG)\n"
        "  --spill-mode <M>      default|aligned|cauchy8x1 (Regime1 C-2b encode|verify GFNI A/B)\n");
}

int run_pool_bench(const Config& cfg) {
    using namespace cheetah_core;
    const HardwareTopology topo = discover_topology();
    const uint32_t nt = std::max<uint32_t>(
        1u, std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(std::max(1, topo.num_logical_cpus))));
    const PinningPolicy pol =
        (cfg.op == "pool_ccd0" || cfg.op == "pool_hybrid")
            ? PinningPolicy::PhysicalSpreadAcrossCcds
            : PinningPolicy::PhysicalPackedByCcd;
    PinnedThreadPool pool(static_cast<int>(nt), pol, &topo, /*pin_caller_thread=*/false);

    std::atomic<uint64_t> sink{0u};
    const size_t n_chunks = std::max<size_t>(1u, static_cast<size_t>(cfg.chunks));

    auto run_once = [&]() {
        if (cfg.op == "pool_subset") {
            pool.dispatch_shard_chunk_parallel(
                n_chunks, [&](const ThreadContext& ctx, size_t b, size_t e) {
                    sink.fetch_add(static_cast<uint64_t>((e - b) + ctx.global_tid + 1u),
                                   std::memory_order_relaxed);
                });
        } else if (cfg.op == "pool_all") {
            pool.dispatch_all([&](const ThreadContext& ctx) {
                const size_t t = ctx.num_threads;
                const size_t id = ctx.global_tid;
                const size_t base = n_chunks / t;
                const size_t rem = n_chunks % t;
                const size_t begin = id * base + (id < rem ? id : rem);
                const size_t end = begin + base + (id < rem ? 1u : 0u);
                if (begin < end) {
                    sink.fetch_add(static_cast<uint64_t>((end - begin) + id + 1u),
                                   std::memory_order_relaxed);
                }
            });
        } else if (cfg.op == "pool_ccd0") {
            pool.dispatch_ccd0_team([&](const ThreadContext& ctx) {
                if (ctx.ccd_barrier) ctx.ccd_barrier->arrive_and_wait();
                sink.fetch_add(static_cast<uint64_t>(ctx.local_tid + 1u),
                               std::memory_order_relaxed);
            });
        } else if (cfg.op == "pool_hybrid") {
            pool.dispatch_2d_ccd_hybrid(
                n_chunks, [&](const ThreadContext& ctx, size_t b, size_t e) {
                    if (ctx.ccd_barrier) ctx.ccd_barrier->arrive_and_wait();
                    sink.fetch_add(static_cast<uint64_t>((e - b) + ctx.local_tid + 1u),
                                   std::memory_order_relaxed);
                });
        }
    };

    for (uint32_t w = 0u; w < cfg.warmup; ++w) {
        run_once();
    }

#if defined(CHEETAH_ENABLE_POOL_DIAG)
    reset_pool_diag();
    set_pool_trace_enabled(cfg.pool_trace);
#endif

    std::vector<double> us_samples;
    us_samples.reserve(cfg.repetitions);
    for (uint32_t rep = 0u; rep < cfg.repetitions; ++rep) {
        if (cfg.sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(cfg.sleep_us));
        }
        const auto t0 = Clock::now();
        for (uint32_t it = 0u; it < cfg.iters_per_rep; ++it) {
            run_once();
        }
        const auto t1 = Clock::now();
        const double total_us =
            std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_samples.push_back(total_us / static_cast<double>(cfg.iters_per_rep));
    }

    std::sort(us_samples.begin(), us_samples.end());
    const double p50 = percentile_sorted(us_samples, 0.50);
    const double p95 = percentile_sorted(us_samples, 0.95);
    const double p99 = percentile_sorted(us_samples, 0.99);

#if defined(CHEETAH_ENABLE_POOL_DIAG)
    const PoolDiagCounters diag = get_pool_diag();
    const PoolDispatchTrace last_trace =
        cfg.pool_trace ? get_last_pool_dispatch_trace() : PoolDispatchTrace{};
    set_pool_trace_enabled(false);
#endif

    if (cfg.csv) {
        std::printf("%s,%u,%u,%u,%.3f,%.3f,%.3f,%llu",
                    cfg.op.c_str(), pool.num_threads(), pool.num_active_ccds(),
                    cfg.chunks, p50, p95, p99,
                    static_cast<unsigned long long>(sink.load()));
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        std::printf(",%llu,%llu,%llu,%llu,%llu",
                    static_cast<unsigned long long>(diag.dispatch_calls),
                    static_cast<unsigned long long>(diag.worker_wakeups),
                    static_cast<unsigned long long>(diag.futex_wakeups),
                    static_cast<unsigned long long>(diag.evictions),
                    static_cast<unsigned long long>(diag.ccd0_team_dispatches));
#endif
        std::printf("\n");
    } else {
        std::printf(
            "bench_ab op=%s threads=%u active_ccds=%u ccd0_team=%u chunks=%u sleep_us=%u "
            "pinning_ok=%d | p50=%.3f us  p95=%.3f us  p99=%.3f us\n",
            cfg.op.c_str(), pool.num_threads(), pool.num_active_ccds(), pool.ccd0_team_size(),
            cfg.chunks, cfg.sleep_us, pool.pinning_ok() ? 1 : 0, p50, p95, p99);
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        std::printf(
            "  pool_diag: dispatches=%llu wakeups=%llu futex=%llu evictions=%llu ccd0_team=%llu\n",
            static_cast<unsigned long long>(diag.dispatch_calls),
            static_cast<unsigned long long>(diag.worker_wakeups),
            static_cast<unsigned long long>(diag.futex_wakeups),
            static_cast<unsigned long long>(diag.evictions),
            static_cast<unsigned long long>(diag.ccd0_team_dispatches));
        if (cfg.pool_trace && last_trace.active_threads > 0u) {
            const uint64_t t0 = last_trace.dispatch_start_ns;
            const uint64_t total_ns =
                (last_trace.join_complete_ns >= t0) ? (last_trace.join_complete_ns - t0) : 0u;
            std::printf("  pool_trace: active_t=%u caller_cpu=%d total_dispatch_ns=%llu\n",
                        last_trace.active_threads, last_trace.caller_cpu,
                        static_cast<unsigned long long>(total_ns));
            for (const auto& rk : last_trace.ranks) {
                const uint64_t wake_off = (rk.wake_send_ns >= t0) ? (rk.wake_send_ns - t0) : 0u;
                const uint64_t start_off = (rk.start_ns >= t0) ? (rk.start_ns - t0) : 0u;
                const uint64_t done_off = (rk.done_ns >= t0) ? (rk.done_ns - t0) : 0u;
                const uint64_t join_off = (rk.join_seen_ns >= t0) ? (rk.join_seen_ns - t0) : 0u;
                std::printf("    rank=%u tid=%u cpu=%d futex=%u wake_ns=%llu start_ns=%llu "
                            "done_ns=%llu join_ns=%llu\n",
                            rk.rank, rk.tid, rk.cpu_id, static_cast<unsigned>(rk.futex_woke),
                            static_cast<unsigned long long>(wake_off),
                            static_cast<unsigned long long>(start_off),
                            static_cast<unsigned long long>(done_off),
                            static_cast<unsigned long long>(join_off));
            }
        }
#endif
    }
    return 0;
}

int run_prepared_decode_bench(const Config& cfg) {
    using namespace cheetah_core;
    if (cfg.pool_trace) {
        std::fprintf(stderr, "ERROR: --pool-trace is not supported with --operation prepared_decode\n");
        return 2;
    }
    const uint32_t K = cfg.K;
    const uint32_t R = cfg.R;
    const size_t S = cfg.shard_bytes;
    if (K == 0u || R == 0u || S == 0u || (S & 63u) != 0u ||
        K > (std::numeric_limits<uint32_t>::max() - R) ||
        cfg.threads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        std::fprintf(
            stderr,
            "ERROR: prepared_decode requires K>0, R>0, K+R<=UINT32_MAX, S>0, S%%64==0, "
            "threads<=INT_MAX (got K=%u R=%u S=%zu T=%u)\n",
            K, R, S, cfg.threads);
        return 2;
    }
    const uint32_t N = K + R;
    const uint32_t E = std::min<uint32_t>(cfg.erasures, std::min<uint32_t>(K, R));
    if (E == 0u) {
        std::fprintf(stderr, "ERROR: prepared_decode requires --erasures >= 1\n");
        return 2;
    }
    size_t total_stripe_bytes = 0u;
    size_t rec_slab_bytes = 0u;
    if (!cheetah_core::checked_mul_sz(static_cast<size_t>(N), S, total_stripe_bytes) ||
        !cheetah_core::checked_mul_sz(static_cast<size_t>(E), S, rec_slab_bytes)) {
        std::fprintf(stderr, "ERROR: prepared_decode slab size overflow (N=%u, E=%u, S=%zu)\n",
                     N, E, S);
        return 2;
    }
    (void)total_stripe_bytes;
    (void)rec_slab_bytes;

    CheetahCpuIsa isa = cfg.isa;
    if (isa == CHEETAH_ISA_AUTO) {
        isa = cheetah_detected_isa();
    } else if (!cheetah_internal::isa_is_available(isa)) {
        std::fprintf(stderr, "ERROR: requested ISA %s is unavailable on this host CPU\n",
                     cheetah_isa_name(isa));
        return 1;
    }

    ScheduleConfig sc{};
    if (cfg.engine == CHEETAH_ENGINE_DIRECT) {
        sc.family = CodecFamily::Regime0_AffineGFNI;
    } else if (cfg.engine == CHEETAH_ENGINE_GF256_LCH) {
        sc.family = CodecFamily::Regime1_LCH_GF256;
    } else if (cfg.engine == CHEETAH_ENGINE_PHILCH16 || cfg.engine == CHEETAH_ENGINE_PHILCH32) {
        sc.family = CodecFamily::Regime2B_TowerLCH;
    } else {
        // Match src/cheetah.cpp::resolve_canonical_auto_engine(K, R) exactly.
        if (N <= 256u) {
            sc.family = (R <= 4u || K <= 4u) ? CodecFamily::Regime0_AffineGFNI
                                             : CodecFamily::Regime1_LCH_GF256;
        } else if (N <= 65536u && R <= 2u) {
            sc.family = CodecFamily::Regime0_AffineGFNI;
        } else {
            sc.family = CodecFamily::Regime2B_TowerLCH;
        }
    }
    if ((sc.family == CodecFamily::Regime1_LCH_GF256 && N > 256u) ||
        (sc.family == CodecFamily::Regime0_AffineGFNI && N > 65536u) ||
        (sc.family == CodecFamily::Regime2B_TowerLCH && N > 16777216u)) {
        std::fprintf(stderr, "ERROR: unsupported geometry K=%u R=%u (N=%u) for selected engine\n",
                     K, R, N);
        return 2;
    }
    sc.N = N;
    sc.K = K;
    sc.M = R;
    sc.symbol_bits = (sc.family == CodecFamily::Regime0_AffineGFNI)
                         ? ((N <= 256u) ? uint8_t{8} : uint8_t{16})
                         : ((sc.family == CodecFamily::Regime1_LCH_GF256)
                                ? uint8_t{8}
                                : ((N <= 65536u) ? uint8_t{16} : uint8_t{32}));
    sc.chunk_bytes = static_cast<uint32_t>(std::min<size_t>(4096u, S));
    sc.num_threads = std::max<uint32_t>(1u, cfg.threads);
    sc.parallel_strategy =
        (sc.num_threads > 1u) ? ParallelStrategy::ShardChunkParallel : ParallelStrategy::SingleThread;
    sc.use_planar_layout = true;
    sc.basis.tower_alpha = kDefaultTowerAlpha;
    if (sc.family == CodecFamily::Regime1_LCH_GF256) {
        uint32_t dim = 1u;
        while ((uint32_t{1} << dim) < N && dim < 8u) ++dim;
        sc.num_stages = static_cast<uint8_t>(dim);
        for (uint32_t st = 0u; st < dim; ++st) sc.stage_radices[st] = StageRadix::Radix8;
        sc.basis.field_bits = 8u;
        sc.basis.frobenius_degree = 1u;
        sc.basis.dim = 8u;
        sc.basis.gl8_conjugation = kGF256AffineIdentity;
        sc.basis.is_standard_cantor = true;
        sc.basis.f4_stage_pair_mask = 0x0Fu;
        for (uint32_t j = 0u; j < 8u; ++j) sc.basis.basis_vectors[j] = kCantor8[j];
    } else if (sc.family == CodecFamily::Regime2B_TowerLCH) {
        if (sc.symbol_bits == 32u) {
            sc = make_regime2b32_config(N, K, sc.num_threads, sc.chunk_bytes);
        } else {
            uint32_t dim = 1u;
            while ((uint32_t{1} << dim) < N && dim < 16u) ++dim;
            sc.num_stages = static_cast<uint8_t>(dim);
            for (uint32_t st = 0u; st < dim; ++st) sc.stage_radices[st] = StageRadix::Radix8;
            sc.basis.field_bits = 16u;
            sc.basis.frobenius_degree = 1u;
            sc.basis.dim = 16u;
            sc.basis.phi8_invariant_dim = 8u;
            sc.basis.gl8_conjugation = kGF256AffineIdentity;
            sc.basis.is_standard_cantor = true;
            for (uint32_t j = 0u; j < 8u; ++j) {
                sc.basis.basis_vectors[j] = kCantor8[j];
                sc.basis.basis_vectors[8u + j] = static_cast<uint32_t>(kCantor8[j]) << 8;
            }
        }
    }

    CheetahCpuIsa actual_isa = isa;
    std::unique_ptr<IErasureCodec> codec;
    try {
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
        const bool is_avx2_gfni = (actual_isa == CHEETAH_ISA_AVX2_GFNI);
# if defined(CHEETAH_HAS_AVX512_GFNI)
        const bool is_avx512_gfni = (actual_isa == CHEETAH_ISA_AVX512_GFNI);
# else
        const bool is_avx512_gfni = false;
# endif
        if (is_avx2_gfni || is_avx512_gfni) {
            const r2b32::R2B32KernelTable* r2b32_kt = &r2b32::r2b32_kernels_avx2_gfni();
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (is_avx512_gfni) {
                r2b32_kt = &r2b32::r2b32_kernels_avx512_gfni();
            }
# endif
            switch (sc.family) {
                case CodecFamily::Regime0_AffineGFNI:
                    if (N <= 256u) {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            codec = make_regime0_direct_gf256_avx512(N, K, sc.chunk_bytes);
                        } else
# endif
                        {
                            codec = std::make_unique<Regime0DirectGF256>(N, K, sc.chunk_bytes);
                        }
                    } else {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            codec = make_regime0_direct_gf65536_avx512(
                                N, K, kDefaultTowerAlpha, sc.use_planar_layout, sc.chunk_bytes);
                        } else
# endif
                        {
                            codec = std::make_unique<Regime0DirectGF65536>(
                                N, K, kDefaultTowerAlpha, sc.use_planar_layout, sc.chunk_bytes);
                        }
                    }
                    break;

                case CodecFamily::Regime1_LCH_GF256:
# if defined(CHEETAH_HAS_AVX512_GFNI)
                    if (is_avx512_gfni) {
                        codec = make_regime1_codec_avx512(sc);
                    } else
# endif
                    {
                        codec = make_regime1_codec(sc);
                    }
                    break;

                case CodecFamily::Regime2B_TowerLCH:
                    if (N > 65536u || sc.symbol_bits == 32u) {
                        codec = std::make_unique<Regime2BTowerLCH32>(
                            sc, r2b32_kt, /*allow_parent_bump=*/true, /*max_capacity=*/16777216u);
                    } else {
# if defined(CHEETAH_HAS_AVX512_GFNI)
                        if (is_avx512_gfni) {
                            codec = make_regime2b_codec_avx512(sc);
                        } else
# endif
                        {
                            codec = make_regime2b_codec(sc);
                        }
                    }
                    break;

                default:
                    break;
            }
        }
#endif
        if (!codec) {
            if (!cheetah_internal::isa_is_available(actual_isa) ||
                !portable::get_portable_kernels_for_isa(actual_isa)) {
                if (cfg.isa != CHEETAH_ISA_AUTO) {
                    std::fprintf(stderr, "ERROR: backend for ISA %s is unavailable on this host\n",
                                 cheetah_isa_name(actual_isa));
                    return 1;
                }
                actual_isa = CHEETAH_ISA_SCALAR;
            }
            codec = portable::make_portable_codec(sc, actual_isa);
        }
    } catch (const std::exception& ex) {
        std::fprintf(stderr, "ERROR: prepared_decode codec init failed for K=%u R=%u isa=%s: %s\n",
                     K, R, cheetah_isa_name(actual_isa), ex.what());
        return 2;
    }
    if (!codec) {
        std::fprintf(stderr, "ERROR: codec unavailable for K=%u R=%u isa=%s\n",
                     K, R, cheetah_isa_name(actual_isa));
        return 1;
    }
    std::unique_ptr<PinnedThreadPool> pool;
    if (cfg.threads > 1u) {
        const HardwareTopology topo = discover_topology();
        const int pool_threads = static_cast<int>(
            std::min<uint32_t>(cfg.threads, static_cast<uint32_t>(std::numeric_limits<int>::max())));
        pool = std::make_unique<PinnedThreadPool>(
            pool_threads, PinningPolicy::PhysicalPackedByCcd, &topo, false);
    }

    CodecWorkspace encode_ws = make_workspace(*codec, S, /*use_hugepage=*/false, /*populate=*/true);

    // On 4 KiB-page hosts (x86-64 Linux, etc.), preserve separate page-aligned per-shard buffers
    // (avoiding K-way 4 KiB L1D/L2 set aliasing from a contiguous 4096B-strided THP slab); on
    // >4 KiB-page kernels (e.g. Linux ARM64 64K / Apple 16K), use contiguous slabs so K=65537
    // does not allocate 65537 separate 64 KiB pages.
    size_t host_page_bytes = 4096u;
#if !defined(_WIN32) && defined(_SC_PAGESIZE)
    if (const long rpsz = ::sysconf(_SC_PAGESIZE); rpsz > 4096L) {
        host_page_bytes = static_cast<size_t>(rpsz);
    }
#endif
    const bool use_contig_slabs = (host_page_bytes > 4096u);
    std::vector<AlignedBuffer> orig_bufs;
    std::vector<AlignedBuffer> par_bufs;
    std::vector<AlignedBuffer> rec_bufs;
    AlignedBuffer orig_slab, par_slab, rec_slab;
    std::vector<const uint8_t*> orig_ptrs(K);
    std::vector<uint8_t*> par_ptrs(R);
    std::vector<uint8_t*> rec_ptrs(E);
    if (use_contig_slabs) {
        size_t orig_slab_bytes = 0u, par_slab_bytes = 0u;
        if (!cheetah_core::checked_mul_sz(static_cast<size_t>(K), S, orig_slab_bytes) ||
            !cheetah_core::checked_mul_sz(static_cast<size_t>(R), S, par_slab_bytes)) {
            std::fprintf(stderr, "ERROR: prepared_decode slab size overflow\n");
            return 2;
        }
        orig_slab = allocate_aligned_buffer(orig_slab_bytes, true, true);
        par_slab = allocate_aligned_buffer(par_slab_bytes, true, true);
        rec_slab = allocate_aligned_buffer(rec_slab_bytes, true, true);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = orig_slab.ptr + static_cast<size_t>(i) * S;
            fill_deterministic(p, S, cfg.seed + i * 31u);
            orig_ptrs[i] = p;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            par_ptrs[r] = par_slab.ptr + static_cast<size_t>(r) * S;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            rec_ptrs[e] = rec_slab.ptr + static_cast<size_t>(e) * S;
        }
    } else {
        orig_bufs.resize(K);
        par_bufs.resize(R);
        rec_bufs.resize(E);
        for (uint32_t i = 0u; i < K; ++i) {
            orig_bufs[i] = allocate_aligned_buffer(S, false, true);
            fill_deterministic(orig_bufs[i].ptr, S, cfg.seed + i * 31u);
            orig_ptrs[i] = orig_bufs[i].ptr;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            par_bufs[r] = allocate_aligned_buffer(S, false, true);
            par_ptrs[r] = par_bufs[r].ptr;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            rec_bufs[e] = allocate_aligned_buffer(S, false, true);
            rec_ptrs[e] = rec_bufs[e].ptr;
        }
    }

    if (codec->encode(orig_ptrs.data(), par_ptrs.data(), S, encode_ws, pool.get()) != CodecStatus::Ok) {
        std::fprintf(stderr, "ERROR: prepared_decode setup encode failed\n");
        return 1;
    }

    std::vector<uint8_t> mask(N, 0u);
    std::vector<uint8_t*> shards(N, nullptr);
    for (uint32_t i = 0u; i < K; ++i) shards[i] = const_cast<uint8_t*>(orig_ptrs[i]);
    for (uint32_t r = 0u; r < R; ++r) shards[K + r] = par_ptrs[r];
    for (uint32_t e = 0u; e < E; ++e) {
        mask[e] = 1u;
        shards[e] = rec_ptrs[e];
    }

    SharedDecodePlan shared_plan;
    const auto tp0 = Clock::now();
    if (codec->prepare_shared_decode_plan(mask.data(), DecodeMode::RecoverDataOnly, shared_plan) !=
            CodecStatus::Ok ||
        !shared_plan) {
        std::fprintf(stderr, "ERROR: prepare_shared_decode_plan failed\n");
        return 1;
    }
    const auto tp1 = Clock::now();
    const double prepare_us = std::chrono::duration<double, std::micro>(tp1 - tp0).count();
    const size_t req_ws = codec->prepared_repair_workspace_bytes(*shared_plan, S);
    // CH-BENCH-FIX: Size repair workspace strictly to req_ws (0 B empty workspace when req_ws == 0).
    CodecWorkspace repair_ws;
    if (req_ws > 0u) {
        repair_ws.storage = allocate_aligned_buffer(req_ws, /*use_hugepage=*/false, /*populate=*/true);
    }

    if (cfg.verify) {
        for (uint32_t e = 0u; e < E; ++e) std::memset(rec_ptrs[e], 0xCC, S);
        if (codec->execute_repair_plan(*shared_plan, shards.data(), S, repair_ws, pool.get()) !=
            CodecStatus::Ok) {
            std::fprintf(stderr, "ERROR: execute_repair_plan failed\n");
            return 1;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            if (std::memcmp(rec_ptrs[e], orig_ptrs[e], S) != 0) {
                std::fprintf(stderr, "ERROR: prepared_decode mismatch on shard %u\n", e);
                return 1;
            }
        }
    }

    for (uint32_t w = 0u; w < cfg.warmup; ++w) {
        (void)codec->execute_repair_plan(*shared_plan, shards.data(), S, repair_ws, pool.get());
    }

    std::vector<double> us_samples;
    us_samples.reserve(cfg.repetitions);
    for (uint32_t rep = 0u; rep < cfg.repetitions; ++rep) {
        if (cfg.sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(cfg.sleep_us));
        }
        const auto t0 = Clock::now();
        for (uint32_t it = 0u; it < cfg.iters_per_rep; ++it) {
            if (codec->execute_repair_plan(*shared_plan, shards.data(), S, repair_ws, pool.get()) !=
                CodecStatus::Ok) {
                std::fprintf(stderr, "ERROR: execute_repair_plan failed during timing\n");
                return 1;
            }
        }
        const auto t1 = Clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_samples.push_back(total_us / static_cast<double>(cfg.iters_per_rep));
    }

    std::sort(us_samples.begin(), us_samples.end());
    const double p10 = percentile_sorted(us_samples, 0.10);
    const double p50 = percentile_sorted(us_samples, 0.50);
    const double p90 = percentile_sorted(us_samples, 0.90);
    const double p95 = percentile_sorted(us_samples, 0.95);
    const double p99 = percentile_sorted(us_samples, 0.99);
    const double goodput_gbs = (static_cast<double>(K) * static_cast<double>(S)) / (p50 * 1e3);

    if (cfg.csv) {
        std::printf("prepared_decode,%s,%u,%u,%u,%zu,%u,%zu,%.4f,%.3f,%.3f,%.3f\n",
                    cheetah_isa_name(actual_isa), K, R, E, S, sc.num_threads, req_ws,
                    goodput_gbs, p50, p95, p99);
    } else {
        std::printf(
            "bench_ab op=prepared_decode codec=%s isa=%s K=%u R=%u E=%u S=%zu T=%u ws=%zu B "
            "prepare_us=%.3f | median=%.4f GB/s  p10=%.3f us  p50=%.3f us  p90=%.3f us  "
            "p95=%.3f us  p99=%.3f us\n",
            codec->name(), cheetah_isa_name(actual_isa), K, R, E, S, sc.num_threads, req_ws,
            prepare_us, goodput_gbs, p10, p50, p90, p95, p99);
    }
    return 0;
}

int run_r1_spill_ab_bench(const Config& cfg) {
    using namespace cheetah_core;
    if (cfg.pool_trace) {
        std::fprintf(stderr, "ERROR: --pool-trace is not supported with --spill-mode '%s'\n",
                     cfg.spill_mode.c_str());
        return 2;
    }
#if !(defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64)))
    (void)cfg;
    std::fprintf(stderr, "ERROR: --spill-mode requires x86-64 GFNI Regime1 backend\n");
    return 1;
#else
    if (cfg.op != "encode" && cfg.op != "verify") {
        std::fprintf(stderr,
                     "ERROR: --spill-mode '%s' only supports --operation encode|verify (got '%s')\n",
                     cfg.spill_mode.c_str(), cfg.op.c_str());
        return 2;
    }
    if (cfg.engine != CHEETAH_ENGINE_AUTO && cfg.engine != CHEETAH_ENGINE_GF256_LCH) {
        std::fprintf(stderr, "ERROR: --spill-mode requires --engine auto|gf256_lch\n");
        return 2;
    }
    const uint32_t K = cfg.K;
    const uint32_t R = cfg.R;
    const size_t S = cfg.shard_bytes;
    if (K == 0u || R == 0u || K > 256u || R > 256u || (K + R) > 256u || S == 0u ||
        (S & 63u) != 0u ||
        cfg.threads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
        std::fprintf(
            stderr,
            "ERROR: --spill-mode requires K>0, R>0, K+R<=256, S>0, S%%64==0, threads<=INT_MAX\n");
        return 2;
    }
    const uint32_t N = K + R;
    size_t total_stripe_bytes = 0u;
    if (!cheetah_core::checked_mul_sz(static_cast<size_t>(N), S, total_stripe_bytes)) {
        std::fprintf(stderr, "ERROR: --spill-mode slab size overflow (N=%u, S=%zu)\n", N, S);
        return 2;
    }

    // Validate Regime1 HighRate spillover eligibility before constructing the codec.
    auto next_pow2_u32 = [](uint32_t v) noexcept -> uint32_t {
        uint32_t p = 1u;
        while (p < v) p <<= 1u;
        return p;
    };
    auto find_aligned_u = [](uint32_t T, uint32_t M) noexcept -> uint32_t {
        if (T < 4u || M >= T) return 0u;
        for (uint32_t u = 2u; u <= (T >> 1); u <<= 1u) {
            const uint32_t h = T - u;
            if (M < h) continue;
            const uint32_t k = M - h;
            if (k == 0u || (k < u && (k & (k - 1u)) == 0u)) return u;
        }
        return 0u;
    };
    if (R > K || R > 128u) {
        std::fprintf(stderr,
                     "ERROR: --spill-mode requires HighRate Regime1 (R <= K, R <= 128), got %u+%u\n",
                     K, R);
        return 2;
    }
    const uint32_t T = next_pow2_u32(R);
    const uint32_t n_par = std::min<uint32_t>(256u, next_pow2_u32(T + K));
    const uint32_t bulk_k = std::min<uint32_t>(K, n_par - T);
    const uint32_t spill = K - bulk_k;
    const uint32_t spill_d = T - R;
    if (spill == 0u || spill_d == 0u) {
        std::fprintf(stderr, "ERROR: shape %u+%u has no HighRate Regime1 spillover (T=%u)\n",
                     K, R, T);
        return 2;
    }
    const uint32_t aligned_u = find_aligned_u(T, R);
    if (cfg.spill_mode == "aligned" && aligned_u < 2u) {
        std::fprintf(stderr,
                     "ERROR: shape %u+%u is ineligible for --spill-mode aligned "
                     "(T=%u, M=%u has no admissible aligned block u)\n",
                     K, R, T, R);
        return 2;
    }
    if (cfg.spill_mode == "cauchy8x1" &&
        (spill_d > 32u || static_cast<uint64_t>(R) * static_cast<uint64_t>(spill_d) > 131072ull)) {
        std::fprintf(stderr,
                     "ERROR: shape %u+%u is ineligible for --spill-mode cauchy8x1 "
                     "(d=%u exceeds Cauchy threshold 32; uses MiniLCH)\n",
                     K, R, spill_d);
        return 2;
    }

    bool use_512 = false;
    bool use_avx2 = false;
    if (cfg.isa == CHEETAH_ISA_AUTO) {
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) use_512 = true;
# endif
        if (!use_512 && cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) use_avx2 = true;
        if (!use_512 && !use_avx2) {
            std::fprintf(stderr, "ERROR: --spill-mode requires AVX2_GFNI or AVX512_GFNI\n");
            return 1;
        }
    } else if (cfg.isa == CHEETAH_ISA_AVX512_GFNI) {
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) use_512 = true;
# endif
        if (!use_512) {
            std::fprintf(stderr, "ERROR: --isa avx512_gfni is unavailable on this host/build\n");
            return 1;
        }
    } else if (cfg.isa == CHEETAH_ISA_AVX2_GFNI) {
        if (!cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
            std::fprintf(stderr, "ERROR: --isa avx2_gfni is unavailable on this host/build\n");
            return 1;
        }
        use_avx2 = true;
    } else {
        std::fprintf(stderr,
                     "ERROR: --spill-mode requires GFNI --isa (auto|avx2_gfni|avx512_gfni), got %s\n",
                     cheetah_isa_name(cfg.isa));
        return 2;
    }
    const bool force_cauchy = (cfg.spill_mode == "cauchy8x1");
    const uint32_t nt = std::max<uint32_t>(1u, cfg.threads);
    const uint32_t cb = static_cast<uint32_t>(std::min<size_t>(4096u, S));
    ScheduleConfig sc = make_default_regime1_config(
        N, K, StageRadix::Radix8,
        (nt <= 1u) ? ParallelStrategy::SingleThread : ParallelStrategy::ShardChunkParallel,
        nt, cb);

    auto build_r1 = [&](bool fc) -> std::unique_ptr<IErasureCodec> {
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (use_512) return make_regime1_codec_avx512_with_spill(sc, fc, 0u);
# endif
        return make_regime1_codec_with_spill(sc, fc, 0u);
    };

    std::unique_ptr<IErasureCodec> codec = build_r1(force_cauchy);
    if (!codec) {
        std::fprintf(stderr, "ERROR: failed to construct Regime1 spillover codec\n");
        return 1;
    }
    std::unique_ptr<PinnedThreadPool> pool;
    if (nt > 1u) {
        const HardwareTopology topo = discover_topology();
        const PinningPolicy pol =
            (total_stripe_bytes <= (size_t{2u} * 1024u * 1024u))
                ? PinningPolicy::PhysicalPackedByCcd
                : PinningPolicy::PhysicalSpreadAcrossCcds;
        const int pool_threads = static_cast<int>(
            std::min<uint32_t>(nt, static_cast<uint32_t>(std::numeric_limits<int>::max())));
        pool = std::make_unique<PinnedThreadPool>(pool_threads, pol, &topo, false);
    }

    const size_t enc_wsb = codec->workspace_bytes(S);
    const size_t ver_wsb = codec->verify_workspace_bytes(S);
    CodecWorkspace ws = make_workspace(*codec, S, false, true);
    if (ver_wsb > ws.capacity_bytes()) {
        ws.storage = allocate_aligned_buffer(ver_wsb, false, true);
    }

    std::vector<AlignedBuffer> orig_bufs(K), par_bufs(R);
    std::vector<const uint8_t*> d_ptrs(K);
    std::vector<uint8_t*> p_ptrs(R);
    std::vector<const void*> v_orig(K), v_par(R);
    for (uint32_t i = 0u; i < K; ++i) {
        orig_bufs[i] = allocate_aligned_buffer(S, false, true);
        fill_deterministic(orig_bufs[i].ptr, S, cfg.seed + i * 17u);
        d_ptrs[i] = orig_bufs[i].ptr;
        v_orig[i] = orig_bufs[i].ptr;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        par_bufs[r] = allocate_aligned_buffer(S, false, true);
        p_ptrs[r] = par_bufs[r].ptr;
        v_par[r] = par_bufs[r].ptr;
    }

    if (codec->encode(d_ptrs.data(), p_ptrs.data(), S, ws, pool.get()) != CodecStatus::Ok) {
        std::fprintf(stderr, "ERROR: r1 spill setup encode failed\n");
        return 1;
    }
    if (cfg.verify) {
        auto ref_scalar = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
        CodecWorkspace ref_ws = make_workspace(*ref_scalar, S, false, true);
        std::vector<AlignedBuffer> ref_par(R);
        std::vector<uint8_t*> ref_ptrs(R);
        for (uint32_t r = 0u; r < R; ++r) {
            ref_par[r] = allocate_aligned_buffer(S, false, true);
            ref_ptrs[r] = ref_par[r].ptr;
        }
        if (ref_scalar->encode(d_ptrs.data(), ref_ptrs.data(), S, ref_ws, nullptr) !=
            CodecStatus::Ok) {
            std::fprintf(stderr, "ERROR: r1 spill scalar reference encode failed\n");
            return 1;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (std::memcmp(par_bufs[r].ptr, ref_par[r].ptr, S) != 0) {
                std::fprintf(stderr, "ERROR: r1 spill mode mismatch vs scalar on parity %u\n", r);
                return 1;
            }
        }
    }

    auto run_once = [&]() -> bool {
        if (cfg.op == "verify") {
            bool match = false;
            return codec->verify_fused(v_orig.data(), v_par.data(), S, ws, match, pool.get()) ==
                       CodecStatus::Ok &&
                   match;
        }
        return codec->encode(d_ptrs.data(), p_ptrs.data(), S, ws, pool.get()) == CodecStatus::Ok;
    };

    for (uint32_t w = 0u; w < cfg.warmup; ++w) {
        if (!run_once()) {
            std::fprintf(stderr, "ERROR: r1 spill warmup failed\n");
            return 1;
        }
    }

    std::vector<double> us_samples;
    us_samples.reserve(cfg.repetitions);
    for (uint32_t rep = 0u; rep < cfg.repetitions; ++rep) {
        if (cfg.sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(cfg.sleep_us));
        }
        const auto t0 = Clock::now();
        for (uint32_t it = 0u; it < cfg.iters_per_rep; ++it) {
            if (!run_once()) {
                std::fprintf(stderr, "ERROR: r1 spill timed op failed\n");
                return 1;
            }
        }
        const auto t1 = Clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_samples.push_back(total_us / static_cast<double>(cfg.iters_per_rep));
    }

    std::sort(us_samples.begin(), us_samples.end());
    const double p10 = percentile_sorted(us_samples, 0.10);
    const double p50 = percentile_sorted(us_samples, 0.50);
    const double p90 = percentile_sorted(us_samples, 0.90);
    const double p95 = percentile_sorted(us_samples, 0.95);
    const double p99 = percentile_sorted(us_samples, 0.99);
    const double goodput_gbs = (static_cast<double>(K) * static_cast<double>(S)) / (p50 * 1e3);
    const size_t op_ws = (cfg.op == "verify") ? ver_wsb : enc_wsb;
    const char* isa_str = use_512 ? "AVX512_GFNI" : (use_avx2 ? "AVX2_GFNI" : "UNKNOWN");
    if (cfg.csv) {
        std::printf("%s,GF256_LCH_%s,%s,%u,%u,0,%zu,%u,%zu,%.4f,%.3f,%.3f,%.3f\n",
                    cfg.op.c_str(), cfg.spill_mode.c_str(), isa_str, K, R, S, nt, op_ws,
                    goodput_gbs, p50, p95, p99);
    } else {
        std::printf(
            "bench_ab op=%s engine=GF256_LCH (spill=%s) isa=%s K=%u R=%u S=%zu T=%u ws=%zu B "
            "| median=%.4f GB/s  p10=%.3f us  p50=%.3f us  p90=%.3f us  p95=%.3f us  p99=%.3f us\n",
            cfg.op.c_str(), cfg.spill_mode.c_str(), isa_str, K, R, S, nt, op_ws,
            goodput_gbs, p10, p50, p90, p95, p99);
    }
    return 0;
#endif
}

}  // namespace

int main(int argc, char** argv) {
    Config cfg{};
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        auto need_val = [&](const char* name) -> const char* {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "ERROR: missing value for %s\n", name);
                std::exit(2);
            }
            return argv[++i];
        };
        uint32_t tmp32 = 0u;
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--k") {
            if (!parse_u32(need_val("--k"), cfg.K)) return 2;
        } else if (arg == "--r") {
            if (!parse_u32(need_val("--r"), cfg.R)) return 2;
        } else if (arg == "--erasures") {
            if (!parse_u32(need_val("--erasures"), cfg.erasures)) return 2;
        } else if (arg == "--bytes") {
            if (!parse_size(need_val("--bytes"), cfg.shard_bytes)) return 2;
        } else if (arg == "--threads") {
            if (!parse_u32(need_val("--threads"), cfg.threads) ||
                cfg.threads > static_cast<uint32_t>(std::numeric_limits<int>::max())) {
                return 2;
            }
        } else if (arg == "--isa") {
            if (!parse_isa(need_val("--isa"), cfg.isa)) {
                std::fprintf(stderr, "ERROR: unknown --isa\n");
                return 2;
            }
        } else if (arg == "--engine") {
            if (!parse_engine(need_val("--engine"), cfg.engine)) {
                std::fprintf(stderr, "ERROR: unknown --engine\n");
                return 2;
            }
        } else if (arg == "--operation" || arg == "--op") {
            cfg.op = to_lower(need_val("--operation"));
        } else if (arg == "--seed") {
            if (!parse_u64(need_val("--seed"), cfg.seed)) return 2;
        } else if (arg == "--repetitions" || arg == "--reps") {
            if (!parse_u32(need_val("--repetitions"), tmp32) || tmp32 == 0u) return 2;
            cfg.repetitions = tmp32;
        } else if (arg == "--warmup") {
            if (!parse_u32(need_val("--warmup"), cfg.warmup)) return 2;
        } else if (arg == "--iters-per-rep") {
            if (!parse_u32(need_val("--iters-per-rep"), tmp32) || tmp32 == 0u) return 2;
            cfg.iters_per_rep = tmp32;
        } else if (arg == "--sleep-us") {
            if (!parse_u32(need_val("--sleep-us"), cfg.sleep_us)) return 2;
        } else if (arg == "--chunks") {
            if (!parse_u32(need_val("--chunks"), tmp32) || tmp32 == 0u) return 2;
            cfg.chunks = tmp32;
        } else if (arg == "--rotations") {
            if (!parse_u32(need_val("--rotations"), tmp32) || tmp32 == 0u) return 2;
            cfg.rotations = tmp32;
        } else if (arg == "--pattern") {
            cfg.pattern = to_lower(need_val("--pattern"));
            if (cfg.pattern != "spread" && cfg.pattern != "shuffled" && cfg.pattern != "random") {
                std::fprintf(stderr, "ERROR: unknown --pattern '%s'\n", cfg.pattern.c_str());
                return 2;
            }
        } else if (arg == "--verify") {
            cfg.verify = true;
        } else if (arg == "--csv") {
            cfg.csv = true;
        } else if (arg == "--pool-trace") {
            cfg.pool_trace = true;
        } else if (arg == "--spill-mode") {
            cfg.spill_mode = to_lower(need_val("--spill-mode"));
            if (cfg.spill_mode != "default" && cfg.spill_mode != "aligned" &&
                cfg.spill_mode != "cauchy8x1") {
                std::fprintf(stderr, "ERROR: unknown --spill-mode '%s'\n", cfg.spill_mode.c_str());
                return 2;
            }
        } else {
            std::fprintf(stderr, "ERROR: unknown argument '%s'\n", arg.c_str());
            return 2;
        }
    }


#if !defined(CHEETAH_ENABLE_POOL_DIAG)
    if (cfg.pool_trace) {
        std::fprintf(stderr,
                     "ERROR: --pool-trace requires a build with -DCHEETAH_ENABLE_POOL_DIAG=ON\n");
        return 2;
    }
#endif

    if (cfg.spill_mode != "default") {
        return run_r1_spill_ab_bench(cfg);
    }
    if (cfg.op == "pool_subset" || cfg.op == "pool_all" ||
        cfg.op == "pool_ccd0" || cfg.op == "pool_hybrid") {
        return run_pool_bench(cfg);
    }
    if (cfg.op == "prepared_decode") {
        return run_prepared_decode_bench(cfg);
    }
    if (cfg.op != "encode" && cfg.op != "decode" && cfg.op != "decode_all" &&
        cfg.op != "verify" && cfg.op != "correct") {
        std::fprintf(stderr, "ERROR: unknown --operation '%s'\n", cfg.op.c_str());
        return 2;
    }

    CheetahOptions opts = cheetah_options_default();
    opts.engine = cfg.engine;
    opts.cpu_isa = cfg.isa;
    opts.num_threads = cfg.threads;

    CheetahPlan* plan = nullptr;
    const auto tpc0 = Clock::now();
    const CheetahResult crc = cheetah_test_v2::plan_create_s(cfg.K, cfg.R, cfg.shard_bytes, &opts, &plan);
    const auto tpc1 = Clock::now();
    const double plan_create_us = std::chrono::duration<double, std::micro>(tpc1 - tpc0).count();
    if (crc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "ERROR: cheetah_plan_create failed: %s\n", cheetah_result_string(crc));
        return 1;
    }

    const uint32_t K = cfg.K;
    const uint32_t R = cfg.R;
    const size_t S = cfg.shard_bytes;
    const size_t rot = static_cast<size_t>(cfg.rotations);
    const bool need_decode_out = (cfg.op == "decode" || cfg.op == "decode_all" || cfg.op == "correct");
    const size_t enc_wsb = cheetah_test_v2::plan_ws_bytes(plan, S);
    const size_t ver_wsb = cheetah_test_v2::plan_ver_ws_bytes(plan, S);
    const size_t cor_wsb = cheetah_test_v2::plan_cor_ws_bytes(plan, S);
    const size_t ws_high_water = std::max({enc_wsb, ver_wsb, cor_wsb, size_t{64u}});

    size_t data_slab_bytes = 0u;
    size_t par_slab_bytes = 0u;
    size_t total_data_bytes = 0u;
    size_t total_par_bytes = 0u;
    if (!cheetah_core::checked_mul_sz(static_cast<size_t>(K), S, data_slab_bytes) ||
        !cheetah_core::checked_mul_sz(static_cast<size_t>(R), S, par_slab_bytes) ||
        !cheetah_core::checked_mul_sz(rot, data_slab_bytes, total_data_bytes) ||
        !cheetah_core::checked_mul_sz(rot, par_slab_bytes, total_par_bytes)) {
        std::fprintf(stderr, "ERROR: slab size overflow (K=%u, R=%u, S=%zu, rot=%zu)\n", K, R, S, rot);
        cheetah_plan_destroy(plan);
        return 1;
    }

    void* ws = cheetah_alloc_aligned(ws_high_water);
    auto* orig_slab = static_cast<uint8_t*>(cheetah_alloc_aligned(total_data_bytes));
    auto* par_slab = static_cast<uint8_t*>(
        R > 0u ? cheetah_alloc_aligned(total_par_bytes) : nullptr);
    auto* out_d_slab = static_cast<uint8_t*>(
        need_decode_out ? cheetah_alloc_aligned(total_data_bytes) : nullptr);
    auto* out_p_slab = static_cast<uint8_t*>(
        (need_decode_out && R > 0u) ? cheetah_alloc_aligned(total_par_bytes) : nullptr);
    if (!ws || !orig_slab || (need_decode_out && !out_d_slab) ||
        (R > 0u && (!par_slab || (need_decode_out && !out_p_slab)))) {
        std::fprintf(stderr, "ERROR: aligned allocation failed\n");
        cheetah_free_aligned(out_p_slab);
        cheetah_free_aligned(out_d_slab);
        cheetah_free_aligned(par_slab);
        cheetah_free_aligned(orig_slab);
        cheetah_free_aligned(ws);
        cheetah_plan_destroy(plan);
        return 1;
    }

    std::vector<std::vector<const void*>> c_orig(rot, std::vector<const void*>(K));
    std::vector<std::vector<const void*>> c_par(rot, std::vector<const void*>(R));
    std::vector<std::vector<void*>> m_par(rot, std::vector<void*>(R));
    std::vector<std::vector<void*>> m_orig;
    std::vector<std::vector<void*>> o_orig;
    std::vector<std::vector<void*>> o_par;
    if (need_decode_out) {
        m_orig.assign(rot, std::vector<void*>(K));
        o_orig.assign(rot, std::vector<void*>(K));
        o_par.assign(rot, std::vector<void*>(R));
    }

    // Fill slot 0 deterministically and stamp each subsequent cold slot with a cheap XOR salt
    // so cold-DRAM setup stays fast even at rot=586 while every slot holds distinct valid data.
    for (uint32_t i = 0u; i < K; ++i) {
        fill_deterministic(orig_slab + static_cast<size_t>(i) * S, S, cfg.seed + i * 17u);
    }
    for (size_t sl = 0u; sl < rot; ++sl) {
        uint8_t* d_base = orig_slab + sl * data_slab_bytes;
        uint8_t* p_base = par_slab ? (par_slab + sl * par_slab_bytes) : nullptr;
        if (sl > 0u) {
            std::memcpy(d_base, orig_slab, data_slab_bytes);
            if (data_slab_bytes > 0u) {
                uint64_t salt = static_cast<uint64_t>(sl) + 0x9E3779B97F4A7C15ULL;
                salt = (salt ^ (salt >> 30u)) * 0xBF58476D1CE4E5B9ULL;
                salt = (salt ^ (salt >> 27u)) * 0x94D049BB133111EBULL;
                salt ^= (salt >> 31u);
                const size_t nbytes = std::min<size_t>(size_t{8u}, data_slab_bytes);
                for (size_t bi = 0u; bi < nbytes; ++bi) {
                    d_base[bi] ^= static_cast<uint8_t>((salt >> (bi * 8u)) & 0xFFu);
                }
            }
        }
        for (uint32_t i = 0u; i < K; ++i) {
            c_orig[sl][i] = d_base + static_cast<size_t>(i) * S;
            if (need_decode_out) {
                m_orig[sl][i] = d_base + static_cast<size_t>(i) * S;
                o_orig[sl][i] = out_d_slab + sl * data_slab_bytes + static_cast<size_t>(i) * S;
            }
        }
        for (uint32_t r = 0u; r < R; ++r) {
            c_par[sl][r] = p_base + static_cast<size_t>(r) * S;
            m_par[sl][r] = p_base + static_cast<size_t>(r) * S;
            if (need_decode_out) {
                o_par[sl][r] = out_p_slab + sl * par_slab_bytes + static_cast<size_t>(r) * S;
            }
        }
        if (cheetah_plan_encode(plan, S, c_orig[sl].data(), m_par[sl].data(), ws, enc_wsb) !=
            CHEETAH_SUCCESS) {
            std::fprintf(stderr, "ERROR: baseline encode failed on slot %zu\n", sl);
            return 1;
        }
    }

    // Prepare deterministic erasure mask (spread | shuffled | random) only when decoding.
    const uint32_t N = K + R;
    const uint32_t cor_e = std::min<uint32_t>(std::max<uint32_t>(1u, cfg.erasures), R / 2u);
    const uint32_t cor_count = std::min<uint32_t>(cor_e, K);
    const uint32_t E = (cfg.op == "correct")
                           ? cor_count
                           : ((cfg.op == "decode" || cfg.op == "decode_all")
                                  ? ((cfg.pattern == "random")
                                         ? std::min<uint32_t>(cfg.erasures, R)
                                         : std::min<uint32_t>(cfg.erasures, std::min<uint32_t>(K, R)))
                                  : 0u);
    std::vector<uint8_t> erased_data;
    std::vector<uint8_t> erased_par;
    std::vector<std::vector<const void*>> dec_orig;
    std::vector<std::vector<const void*>> dec_par;
    if (cfg.op == "decode" || cfg.op == "decode_all") {
        erased_data.assign(K, 0u);
        erased_par.assign(R, 0u);
        auto next_rng = [](uint64_t& st) noexcept -> uint64_t {
            st ^= st >> 12u;
            st ^= st << 25u;
            st ^= st >> 27u;
            return st * 2685821657736338717ULL;
        };
        if (cfg.pattern == "spread") {
            for (uint32_t e = 0u; e < E; ++e) {
                const uint32_t idx =
                    static_cast<uint32_t>((static_cast<uint64_t>(e) * K) / std::max<uint32_t>(1u, E));
                erased_data[idx] = 1u;
            }
        } else if (cfg.pattern == "shuffled") {
            std::vector<uint32_t> perm(K);
            for (uint32_t i = 0u; i < K; ++i) perm[i] = i;
            uint64_t st = cfg.seed ^ 0x517CC1B727220A95ULL;
            for (uint32_t i = 0u; i < E && i < K; ++i) {
                const uint32_t j = i + static_cast<uint32_t>(next_rng(st) % (K - i));
                std::swap(perm[i], perm[j]);
                erased_data[perm[i]] = 1u;
            }
        } else {  // random across [0, K+R)
            std::vector<uint32_t> perm(N);
            for (uint32_t i = 0u; i < N; ++i) perm[i] = i;
            uint64_t st = cfg.seed ^ 0xA0761D6478BD642FULL;
            for (uint32_t i = 0u; i < E && i < N; ++i) {
                const uint32_t j = i + static_cast<uint32_t>(next_rng(st) % (N - i));
                std::swap(perm[i], perm[j]);
                if (perm[i] < K) {
                    erased_data[perm[i]] = 1u;
                } else {
                    erased_par[perm[i] - K] = 1u;
                }
            }
        }
        dec_orig = c_orig;
        dec_par = c_par;
        for (size_t sl = 0u; sl < rot; ++sl) {
            for (uint32_t i = 0u; i < K; ++i) {
                if (erased_data[i]) dec_orig[sl][i] = nullptr;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                if (erased_par[r]) dec_par[sl][r] = nullptr;
            }
        }
    }

    std::vector<uint32_t> err_idx(std::max<uint32_t>(1u, R), 0u);
    CheetahErrorReport rep{};
    rep.max_locations = R;
    rep.error_indices = err_idx.data();

    std::vector<uint32_t> cor_targets;
    if (cfg.op == "correct") {
        cor_targets.reserve(cor_count);
        for (uint32_t e = 0u; e < cor_count; ++e) {
            // Spread strictly distinct indices across [0, K) regardless of K % 7.
            const uint32_t idx = static_cast<uint32_t>(
                (static_cast<uint64_t>(e) * K) / std::max<uint32_t>(1u, cor_count));
            cor_targets.push_back(idx);
        }
    }

    size_t slot_cursor = 0u;
    auto invoke_op = [&]() -> CheetahResult {
        const size_t sl = slot_cursor;
        slot_cursor = (slot_cursor + 1u == rot) ? 0u : (slot_cursor + 1u);
        if (cfg.op == "encode") {
            return cheetah_plan_encode(plan, S, c_orig[sl].data(), m_par[sl].data(), ws, enc_wsb);
        }
        if (cfg.op == "decode") {
            return cheetah_test_v2::plan_decode_data(plan, S, dec_orig[sl].data(), dec_par[sl].data(),
                                                     o_orig[sl].data(), ws, enc_wsb);
        }
        if (cfg.op == "decode_all") {
            return cheetah_test_v2::plan_decode_s(plan, S, dec_orig[sl].data(), dec_par[sl].data(),
                                                  o_orig[sl].data(), o_par[sl].data(),
                                                  CHEETAH_RECOVER_ALL, ws, enc_wsb);
        }
        if (cfg.op == "verify") {
            uint8_t valid = 0u;
            const CheetahResult rc = cheetah_plan_verify(plan, S, c_orig[sl].data(), c_par[sl].data(),
                                                         &valid, ver_wsb > 0u ? ws : nullptr, ver_wsb);
            return (rc == CHEETAH_SUCCESS && valid == 1u) ? CHEETAH_SUCCESS : (rc != CHEETAH_SUCCESS ? rc : CHEETAH_UNCORRECTABLE);
        }
        if (cfg.op == "correct") {
            uint8_t* d_base = orig_slab + sl * data_slab_bytes;
            for (uint32_t idx : cor_targets) {
                d_base[static_cast<size_t>(idx) * S + 13u] ^= 0x5Au;
            }
            std::vector<void*> all_rw(K + R);
            for (uint32_t j = 0u; j < K; ++j) all_rw[j] = m_orig[sl][j];
            for (uint32_t r = 0u; r < R; ++r) all_rw[K + r] = m_par[sl][r];
            return cheetah_plan_correct(plan, S, all_rw.data(), nullptr,
                                        CHEETAH_CORRECT_DATA_ONLY, &rep, ws, cor_wsb);
        }
        return CHEETAH_INVALID_ARGUMENT;
    };

    if (cfg.verify) {
        for (size_t sl = 0u; sl < rot; ++sl) {
            if (cfg.op == "decode" || cfg.op == "decode_all") {
                std::memset(out_d_slab + sl * data_slab_bytes, 0xCC, data_slab_bytes);
                if (cfg.op == "decode_all" && out_p_slab) {
                    std::memset(out_p_slab + sl * par_slab_bytes, 0xCC, par_slab_bytes);
                }
            }
            slot_cursor = sl;
            const CheetahResult vrc = invoke_op();
            if (vrc != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "ERROR: verify run failed on slot %zu: %s\n", sl,
                             cheetah_result_string(vrc));
                return 1;
            }
            if (cfg.op == "decode" || cfg.op == "decode_all") {
                const uint8_t* exp_d = orig_slab + sl * data_slab_bytes;
                const uint8_t* got_d = out_d_slab + sl * data_slab_bytes;
                for (uint32_t i = 0u; i < K; ++i) {
                    if (erased_data[i] &&
                        std::memcmp(exp_d + static_cast<size_t>(i) * S,
                                    got_d + static_cast<size_t>(i) * S, S) != 0) {
                        std::fprintf(stderr, "ERROR: decoded shard %u mismatch on slot %zu\n", i, sl);
                        return 1;
                    }
                }
                if (cfg.op == "decode_all") {
                    const uint8_t* exp_p = par_slab + sl * par_slab_bytes;
                    const uint8_t* got_p = out_p_slab + sl * par_slab_bytes;
                    for (uint32_t r = 0u; r < R; ++r) {
                        if (erased_par[r] &&
                            std::memcmp(exp_p + static_cast<size_t>(r) * S,
                                        got_p + static_cast<size_t>(r) * S, S) != 0) {
                            std::fprintf(stderr, "ERROR: decoded parity %u mismatch on slot %zu\n", r,
                                         sl);
                            return 1;
                        }
                    }
                }
            } else if (cfg.op == "encode" && R > 0u) {
                uint8_t v_ok = 0u;
                if (cheetah_plan_verify(plan, S, c_orig[sl].data(), c_par[sl].data(),
                                        &v_ok, ver_wsb > 0u ? ws : nullptr, ver_wsb) != CHEETAH_SUCCESS || v_ok != 1u) {
                    std::fprintf(stderr, "ERROR: post-encode verify failed on slot %zu\n", sl);
                    return 1;
                }
            } else if (cfg.op == "correct") {
                uint8_t v_ok = 0u;
                if (cheetah_plan_verify(plan, S, c_orig[sl].data(), c_par[sl].data(),
                                        &v_ok, ver_wsb > 0u ? ws : nullptr, ver_wsb) != CHEETAH_SUCCESS || v_ok != 1u) {
                    std::fprintf(stderr, "ERROR: post-correct verify failed on slot %zu\n", sl);
                    return 1;
                }
            }
        }
        slot_cursor = 0u;
    }

    for (uint32_t w = 0u; w < cfg.warmup; ++w) {
        if (invoke_op() != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "ERROR: warmup op failed\n");
            return 1;
        }
    }

#if defined(CHEETAH_ENABLE_POOL_DIAG)
    cheetah_core::reset_pool_diag();
    cheetah_core::set_pool_trace_enabled(cfg.pool_trace);
#endif

    std::vector<double> us_samples;
    us_samples.reserve(cfg.repetitions);
    for (uint32_t rep = 0u; rep < cfg.repetitions; ++rep) {
        if (cfg.sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(cfg.sleep_us));
        }
        const auto t0 = Clock::now();
        for (uint32_t it = 0u; it < cfg.iters_per_rep; ++it) {
            const CheetahResult rc = invoke_op();
            if (rc != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "ERROR: timed op failed: %s\n", cheetah_result_string(rc));
                return 1;
            }
        }
        const auto t1 = Clock::now();
        const double total_us = std::chrono::duration<double, std::micro>(t1 - t0).count();
        us_samples.push_back(total_us / static_cast<double>(cfg.iters_per_rep));
    }

    std::sort(us_samples.begin(), us_samples.end());
    const double p10 = percentile_sorted(us_samples, 0.10);
    const double p50 = percentile_sorted(us_samples, 0.50);
    const double p90 = percentile_sorted(us_samples, 0.90);
    const double p95 = percentile_sorted(us_samples, 0.95);
    const double p99 = percentile_sorted(us_samples, 0.99);
    const double goodput_gbs = (static_cast<double>(K) * static_cast<double>(S)) / (p50 * 1e3);

#if defined(CHEETAH_ENABLE_POOL_DIAG)
    const cheetah_core::PoolDiagCounters diag = cheetah_core::get_pool_diag();
    const cheetah_core::PoolDispatchTrace last_trace =
        cfg.pool_trace ? cheetah_core::get_last_pool_dispatch_trace()
                       : cheetah_core::PoolDispatchTrace{};
    cheetah_core::set_pool_trace_enabled(false);
#endif

    const size_t op_ws = (cfg.op == "verify") ? ver_wsb : (cfg.op == "correct" ? cor_wsb : enc_wsb);
    if (cfg.csv) {
        std::printf("%s,%s,%s,%u,%u,%u,%zu,%u,%zu,%.4f,%.3f,%.3f,%.3f",
                    cfg.op.c_str(),
                    cheetah_engine_name(cheetah_plan_engine(plan)),
                    cheetah_isa_name(cheetah_plan_isa(plan)),
                    K, R, E, S, cheetah_plan_num_threads(plan), op_ws,
                    goodput_gbs, p50, p95, p99);
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        std::printf(",%llu,%llu,%llu,%llu,%llu",
                    static_cast<unsigned long long>(diag.dispatch_calls),
                    static_cast<unsigned long long>(diag.worker_wakeups),
                    static_cast<unsigned long long>(diag.futex_wakeups),
                    static_cast<unsigned long long>(diag.evictions),
                    static_cast<unsigned long long>(diag.ccd0_team_dispatches));
#endif
        std::printf("\n");
    } else {
        std::printf(
            "bench_ab op=%s engine=%s (%s) isa=%s K=%u R=%u E=%u S=%zu T=%u rot=%zu pat=%s "
            "ws=%zu B plan_create_us=%.3f | median=%.4f GB/s  p10=%.3f us  p50=%.3f us  "
            "p90=%.3f us  p95=%.3f us  p99=%.3f us\n",
            cfg.op.c_str(),
            cheetah_engine_name(cheetah_plan_engine(plan)),
            cheetah_plan_engine_detail(plan),
            cheetah_isa_name(cheetah_plan_isa(plan)),
            K, R, E, S, cheetah_plan_num_threads(plan), rot, cfg.pattern.c_str(), op_ws,
            plan_create_us, goodput_gbs, p10, p50, p90, p95, p99);
#if defined(CHEETAH_ENABLE_POOL_DIAG)
        std::printf(
            "  pool_diag: dispatches=%llu wakeups=%llu futex=%llu evictions=%llu ccd0_team=%llu\n",
            static_cast<unsigned long long>(diag.dispatch_calls),
            static_cast<unsigned long long>(diag.worker_wakeups),
            static_cast<unsigned long long>(diag.futex_wakeups),
            static_cast<unsigned long long>(diag.evictions),
            static_cast<unsigned long long>(diag.ccd0_team_dispatches));
        if (cfg.pool_trace && last_trace.active_threads > 0u) {
            const uint64_t t0 = last_trace.dispatch_start_ns;
            const uint64_t total_ns =
                (last_trace.join_complete_ns >= t0) ? (last_trace.join_complete_ns - t0) : 0u;
            std::printf("  pool_trace: active_t=%u caller_cpu=%d total_dispatch_ns=%llu\n",
                        last_trace.active_threads, last_trace.caller_cpu,
                        static_cast<unsigned long long>(total_ns));
            for (const auto& rk : last_trace.ranks) {
                const uint64_t wake_off = (rk.wake_send_ns >= t0) ? (rk.wake_send_ns - t0) : 0u;
                const uint64_t start_off = (rk.start_ns >= t0) ? (rk.start_ns - t0) : 0u;
                const uint64_t done_off = (rk.done_ns >= t0) ? (rk.done_ns - t0) : 0u;
                const uint64_t join_off = (rk.join_seen_ns >= t0) ? (rk.join_seen_ns - t0) : 0u;
                std::printf("    rank=%u tid=%u cpu=%d futex=%u wake_ns=%llu start_ns=%llu "
                            "done_ns=%llu join_ns=%llu\n",
                            rk.rank, rk.tid, rk.cpu_id, static_cast<unsigned>(rk.futex_woke),
                            static_cast<unsigned long long>(wake_off),
                            static_cast<unsigned long long>(start_off),
                            static_cast<unsigned long long>(done_off),
                            static_cast<unsigned long long>(join_off));
            }
        }
#endif
    }

    cheetah_free_aligned(out_p_slab);
    cheetah_free_aligned(out_d_slab);
    cheetah_free_aligned(par_slab);
    cheetah_free_aligned(orig_slab);
    cheetah_free_aligned(ws);
    cheetah_plan_destroy(plan);
    return 0;
}
