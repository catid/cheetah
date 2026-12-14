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

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include "core/codec_api.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "core/repair_contract.hpp"
#include "core/topology.hpp"
#include "portable/portable_factory.hpp"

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
    bool verify = false;
    bool csv = false;
    bool pool_trace = false;
    std::string spill_mode = "default";
};

bool parse_u64(const char* s, uint64_t& out) {
    if (!s || *s == '\0') return false;
    char* end = nullptr;
    unsigned long long v = std::strtoull(s, &end, 10);
    if (!end || *end != '\0') return false;
    out = static_cast<uint64_t>(v);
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
    if (s == "tower_lch" || s == "tower-lch") { out = CHEETAH_ENGINE_TOWER_LCH; return true; }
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
        "  --verify              Verify byte-exact output before timing\n"
        "  --csv                 Emit single-line CSV summary\n"
        "  --pool-trace          Print per-rank wake/start/done/join timestamps (requires POOL_DIAG)\n"
        "  --spill-mode <M>      default|aligned|cauchy8x1 (Regime1 C-2b spillover A/B selector)\n");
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
    const uint32_t K = cfg.K;
    const uint32_t R = cfg.R;
    const uint32_t N = K + R;
    const size_t S = cfg.shard_bytes;
    const uint32_t E = std::min<uint32_t>(cfg.erasures, std::min<uint32_t>(K, R));

    CheetahCpuIsa isa = cfg.isa;
    if (isa == CHEETAH_ISA_AUTO) {
        isa = cheetah_detected_isa();
    } else if (!cheetah_internal::isa_is_available(isa)) {
        std::fprintf(stderr, "ERROR: requested ISA %s is unavailable on this host CPU\n",
                     cheetah_isa_name(isa));
        return 1;
    }
    // Use portable codec directly for internal PreparedRepairPlan / SharedDecodePlan (7.5a) bench
    // when requested ISA is non-GFNI; fall back to scalar/AVX2 portable otherwise, verifying BOTH
    // compile-time kernel presence and runtime host CPU support before executing any SIMD kernel.
    CheetahCpuIsa port_isa = isa;
    if (port_isa == CHEETAH_ISA_AVX512_GFNI || port_isa == CHEETAH_ISA_AVX2_GFNI) {
        port_isa = cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2) ? CHEETAH_ISA_AVX2
                                                                        : CHEETAH_ISA_SCALAR;
    }
    if (!cheetah_internal::isa_is_available(port_isa) ||
        !portable::get_portable_kernels_for_isa(port_isa)) {
        if (cfg.isa != CHEETAH_ISA_AUTO) {
            std::fprintf(stderr, "ERROR: portable backend for ISA %s is unavailable on this host\n",
                         cheetah_isa_name(port_isa));
            return 1;
        }
        port_isa = CHEETAH_ISA_SCALAR;
    }

    ScheduleConfig sc{};
    sc.family = (N <= 256u && (R <= 4u || K <= 4u)) ? CodecFamily::Regime0_AffineGFNI
                : (N <= 256u)                       ? CodecFamily::Regime1_LCH_GF256
                                                    : CodecFamily::Regime2B_TowerLCH;
    sc.N = N;
    sc.K = K;
    sc.M = R;
    sc.symbol_bits = (N <= 256u) ? 8u : (N <= 65536u ? 16u : 32u);
    sc.chunk_bytes = static_cast<uint32_t>(std::min<size_t>(4096u, S));
    sc.num_threads = std::max<uint32_t>(1u, cfg.threads);
    sc.use_planar_layout = true;

    std::unique_ptr<IErasureCodec> codec = portable::make_portable_codec(sc, port_isa);
    std::unique_ptr<PinnedThreadPool> pool;
    if (cfg.threads > 1u) {
        const HardwareTopology topo = discover_topology();
        pool = std::make_unique<PinnedThreadPool>(
            static_cast<int>(cfg.threads), PinningPolicy::PhysicalPackedByCcd, &topo, false);
    }

    const size_t ws_bytes = codec->workspace_bytes(S);
    CodecWorkspace ws = make_workspace(*codec, S, /*use_hugepage=*/false, /*populate=*/true);
    (void)ws_bytes;

    std::vector<AlignedBuffer> orig_bufs(K);
    std::vector<AlignedBuffer> par_bufs(R);
    std::vector<AlignedBuffer> rec_bufs(E);
    std::vector<const uint8_t*> orig_ptrs(K);
    std::vector<uint8_t*> par_ptrs(R);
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
    }

    if (codec->encode(orig_ptrs.data(), par_ptrs.data(), S, ws, pool.get()) != CodecStatus::Ok) {
        std::fprintf(stderr, "ERROR: prepared_decode setup encode failed\n");
        return 1;
    }

    std::vector<uint8_t> mask(N, 0u);
    std::vector<uint8_t*> shards(N, nullptr);
    for (uint32_t i = 0u; i < K; ++i) shards[i] = orig_bufs[i].ptr;
    for (uint32_t r = 0u; r < R; ++r) shards[K + r] = par_bufs[r].ptr;
    for (uint32_t e = 0u; e < E; ++e) {
        mask[e] = 1u;
        shards[e] = rec_bufs[e].ptr;
    }

    SharedDecodePlan shared_plan;
    if (codec->prepare_shared_decode_plan(mask.data(), DecodeMode::RecoverDataOnly, shared_plan) !=
            CodecStatus::Ok ||
        !shared_plan) {
        std::fprintf(stderr, "ERROR: prepare_shared_decode_plan failed\n");
        return 1;
    }
    const size_t req_ws = codec->prepared_repair_workspace_bytes(*shared_plan, S);
    if (req_ws > ws.capacity_bytes()) {
        ws.storage = allocate_aligned_buffer(req_ws, /*use_hugepage=*/false, /*populate=*/true);
    }

    if (cfg.verify) {
        for (uint32_t e = 0u; e < E; ++e) std::memset(rec_bufs[e].ptr, 0xCC, S);
        if (codec->execute_repair_plan(*shared_plan, shards.data(), S, ws, pool.get()) !=
            CodecStatus::Ok) {
            std::fprintf(stderr, "ERROR: execute_repair_plan failed\n");
            return 1;
        }
        for (uint32_t e = 0u; e < E; ++e) {
            if (std::memcmp(rec_bufs[e].ptr, orig_bufs[e].ptr, S) != 0) {
                std::fprintf(stderr, "ERROR: prepared_decode mismatch on shard %u\n", e);
                return 1;
            }
        }
    }

    for (uint32_t w = 0u; w < cfg.warmup; ++w) {
        (void)codec->execute_repair_plan(*shared_plan, shards.data(), S, ws, pool.get());
    }

    std::vector<double> us_samples;
    us_samples.reserve(cfg.repetitions);
    for (uint32_t rep = 0u; rep < cfg.repetitions; ++rep) {
        if (cfg.sleep_us > 0u) {
            std::this_thread::sleep_for(std::chrono::microseconds(cfg.sleep_us));
        }
        const auto t0 = Clock::now();
        for (uint32_t it = 0u; it < cfg.iters_per_rep; ++it) {
            if (codec->execute_repair_plan(*shared_plan, shards.data(), S, ws, pool.get()) !=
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
    const double p50 = percentile_sorted(us_samples, 0.50);
    const double p95 = percentile_sorted(us_samples, 0.95);
    const double p99 = percentile_sorted(us_samples, 0.99);
    const double goodput_gbs = (static_cast<double>(K) * static_cast<double>(S)) / (p50 * 1e3);

    if (cfg.csv) {
        std::printf("prepared_decode,%s,%u,%u,%u,%zu,%u,%zu,%.4f,%.3f,%.3f,%.3f\n",
                    cheetah_isa_name(port_isa), K, R, E, S, cfg.threads, req_ws,
                    goodput_gbs, p50, p95, p99);
    } else {
        std::printf(
            "bench_ab op=prepared_decode codec=%s isa=%s K=%u R=%u E=%u S=%zu T=%u ws=%zu B "
            "| median=%.4f GB/s  p50=%.3f us  p95=%.3f us  p99=%.3f us\n",
            codec->name(), cheetah_isa_name(port_isa), K, R, E, S, cfg.threads, req_ws,
            goodput_gbs, p50, p95, p99);
    }
    return 0;
}

int run_r1_spill_ab_bench(const Config& cfg) {
    using namespace cheetah_core;
#if !(defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64)))
    (void)cfg;
    std::fprintf(stderr, "ERROR: --spill-mode requires x86-64 GFNI Regime1 backend\n");
    return 1;
#else
    const uint32_t K = cfg.K;
    const uint32_t R = cfg.R;
    const uint32_t N = K + R;
    const size_t S = cfg.shard_bytes;
    if (N > 256u || R == 0u || (S & 63u) != 0u) {
        std::fprintf(stderr, "ERROR: --spill-mode requires N<=256, R>0, S%%64==0\n");
        return 1;
    }
    CheetahCpuIsa isa = cfg.isa;
    if (isa == CHEETAH_ISA_AUTO) isa = cheetah_detected_isa();
    const bool use_512 =
# if defined(CHEETAH_HAS_AVX512_GFNI)
        (isa == CHEETAH_ISA_AVX512_GFNI) && cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI);
# else
        false;
# endif
    const bool use_avx2 =
        !use_512 && cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI);
    if (!use_512 && !use_avx2) {
        std::fprintf(stderr, "ERROR: --spill-mode requires AVX2_GFNI or AVX512_GFNI\n");
        return 1;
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
            (static_cast<size_t>(N) * S <= (size_t{2u} * 1024u * 1024u))
                ? PinningPolicy::PhysicalPackedByCcd
                : PinningPolicy::PhysicalSpreadAcrossCcds;
        pool = std::make_unique<PinnedThreadPool>(static_cast<int>(nt), pol, &topo, false);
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
        auto alt = build_r1(!force_cauchy);
        CodecWorkspace alt_ws = make_workspace(*alt, S, false, true);
        std::vector<AlignedBuffer> alt_par(R);
        std::vector<uint8_t*> alt_ptrs(R);
        for (uint32_t r = 0u; r < R; ++r) {
            alt_par[r] = allocate_aligned_buffer(S, false, true);
            alt_ptrs[r] = alt_par[r].ptr;
        }
        if (alt->encode(d_ptrs.data(), alt_ptrs.data(), S, alt_ws, pool.get()) != CodecStatus::Ok) {
            std::fprintf(stderr, "ERROR: r1 spill verify alt encode failed\n");
            return 1;
        }
        for (uint32_t r = 0u; r < R; ++r) {
            if (std::memcmp(par_bufs[r].ptr, alt_par[r].ptr, S) != 0) {
                std::fprintf(stderr, "ERROR: r1 spill mode mismatch on parity %u\n", r);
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
    const double p50 = percentile_sorted(us_samples, 0.50);
    const double p95 = percentile_sorted(us_samples, 0.95);
    const double p99 = percentile_sorted(us_samples, 0.99);
    const double goodput_gbs = (static_cast<double>(K) * static_cast<double>(S)) / (p50 * 1e3);
    const size_t op_ws = (cfg.op == "verify") ? ver_wsb : enc_wsb;
    const char* isa_str = use_512 ? "AVX512_GFNI" : "AVX2_GFNI";
    if (cfg.csv) {
        std::printf("%s,GF256_LCH_%s,%s,%u,%u,0,%zu,%u,%zu,%.4f,%.3f,%.3f,%.3f\n",
                    cfg.op.c_str(), cfg.spill_mode.c_str(), isa_str, K, R, S, nt, op_ws,
                    goodput_gbs, p50, p95, p99);
    } else {
        std::printf(
            "bench_ab op=%s engine=GF256_LCH (spill=%s) isa=%s K=%u R=%u S=%zu T=%u ws=%zu B "
            "| median=%.4f GB/s  p50=%.3f us  p95=%.3f us  p99=%.3f us\n",
            cfg.op.c_str(), cfg.spill_mode.c_str(), isa_str, K, R, S, nt, op_ws,
            goodput_gbs, p50, p95, p99);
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
        uint64_t tmp = 0u;
        if (arg == "-h" || arg == "--help") {
            print_usage();
            return 0;
        } else if (arg == "--k") {
            if (!parse_u64(need_val("--k"), tmp)) return 2;
            cfg.K = static_cast<uint32_t>(tmp);
        } else if (arg == "--r") {
            if (!parse_u64(need_val("--r"), tmp)) return 2;
            cfg.R = static_cast<uint32_t>(tmp);
        } else if (arg == "--erasures") {
            if (!parse_u64(need_val("--erasures"), tmp)) return 2;
            cfg.erasures = static_cast<uint32_t>(tmp);
        } else if (arg == "--bytes") {
            if (!parse_u64(need_val("--bytes"), tmp)) return 2;
            cfg.shard_bytes = static_cast<size_t>(tmp);
        } else if (arg == "--threads") {
            if (!parse_u64(need_val("--threads"), tmp)) return 2;
            cfg.threads = static_cast<uint32_t>(tmp);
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
            if (!parse_u64(need_val("--repetitions"), tmp) || tmp == 0u) return 2;
            cfg.repetitions = static_cast<uint32_t>(tmp);
        } else if (arg == "--warmup") {
            if (!parse_u64(need_val("--warmup"), tmp)) return 2;
            cfg.warmup = static_cast<uint32_t>(tmp);
        } else if (arg == "--iters-per-rep") {
            if (!parse_u64(need_val("--iters-per-rep"), tmp) || tmp == 0u) return 2;
            cfg.iters_per_rep = static_cast<uint32_t>(tmp);
        } else if (arg == "--sleep-us") {
            if (!parse_u64(need_val("--sleep-us"), tmp)) return 2;
            cfg.sleep_us = static_cast<uint32_t>(tmp);
        } else if (arg == "--chunks") {
            if (!parse_u64(need_val("--chunks"), tmp) || tmp == 0u) return 2;
            cfg.chunks = static_cast<uint32_t>(tmp);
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

    if (cheetah_init() != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "ERROR: cheetah_init() failed\n");
        return 1;
    }

    if (cfg.op == "pool_subset" || cfg.op == "pool_all" ||
        cfg.op == "pool_ccd0" || cfg.op == "pool_hybrid") {
        return run_pool_bench(cfg);
    }
    if (cfg.op == "prepared_decode") {
        return run_prepared_decode_bench(cfg);
    }
    if (cfg.spill_mode != "default") {
        return run_r1_spill_ab_bench(cfg);
    }

    CheetahOptions opts = cheetah_options_default();
    opts.engine = cfg.engine;
    opts.cpu_isa = cfg.isa;
    opts.num_threads = cfg.threads;

    CheetahPlan* plan = nullptr;
    const CheetahResult crc = cheetah_plan_create(cfg.K, cfg.R, cfg.shard_bytes, &opts, &plan);
    if (crc != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "ERROR: cheetah_plan_create failed: %s\n", cheetah_result_string(crc));
        return 1;
    }

    const uint32_t K = cfg.K;
    const uint32_t R = cfg.R;
    const size_t S = cfg.shard_bytes;
    const size_t enc_wsb = cheetah_plan_workspace_bytes(plan, S);
    const size_t ver_wsb = cheetah_plan_verify_workspace_bytes(plan, S);
    const size_t cor_wsb = cheetah_plan_correct_workspace_bytes(plan, S);
    const size_t ws_high_water = std::max({enc_wsb, ver_wsb, cor_wsb, size_t{64u}});

    size_t data_slab_bytes = 0u;
    size_t par_slab_bytes = 0u;
    if (!cheetah_core::checked_mul_sz(static_cast<size_t>(K), S, data_slab_bytes) ||
        !cheetah_core::checked_mul_sz(static_cast<size_t>(R), S, par_slab_bytes)) {
        std::fprintf(stderr, "ERROR: slab size overflow (K=%u, R=%u, S=%zu)\n", K, R, S);
        cheetah_plan_destroy(plan);
        return 1;
    }

    void* ws = cheetah_alloc_aligned(ws_high_water);
    auto* orig_slab = static_cast<uint8_t*>(cheetah_alloc_aligned(data_slab_bytes));
    auto* par_slab = static_cast<uint8_t*>(
        R > 0u ? cheetah_alloc_aligned(par_slab_bytes) : nullptr);
    auto* out_d_slab = static_cast<uint8_t*>(cheetah_alloc_aligned(data_slab_bytes));
    auto* out_p_slab = static_cast<uint8_t*>(
        R > 0u ? cheetah_alloc_aligned(par_slab_bytes) : nullptr);
    if (!ws || !orig_slab || !out_d_slab || (R > 0u && (!par_slab || !out_p_slab))) {
        std::fprintf(stderr, "ERROR: aligned allocation failed\n");
        cheetah_free_aligned(out_p_slab);
        cheetah_free_aligned(out_d_slab);
        cheetah_free_aligned(par_slab);
        cheetah_free_aligned(orig_slab);
        cheetah_free_aligned(ws);
        cheetah_plan_destroy(plan);
        return 1;
    }

    std::vector<const void*> c_orig(K), c_par(R);
    std::vector<void*> m_orig(K), m_par(R), o_orig(K), o_par(R);
    for (uint32_t i = 0u; i < K; ++i) {
        fill_deterministic(orig_slab + static_cast<size_t>(i) * S, S, cfg.seed + i * 17u);
        c_orig[i] = orig_slab + static_cast<size_t>(i) * S;
        m_orig[i] = orig_slab + static_cast<size_t>(i) * S;
        o_orig[i] = out_d_slab + static_cast<size_t>(i) * S;
    }
    for (uint32_t r = 0u; r < R; ++r) {
        c_par[r] = par_slab + static_cast<size_t>(r) * S;
        m_par[r] = par_slab + static_cast<size_t>(r) * S;
        o_par[r] = out_p_slab + static_cast<size_t>(r) * S;
    }

    if (cheetah_plan_encode(plan, S, c_orig.data(), m_par.data(), ws, enc_wsb) != CHEETAH_SUCCESS) {
        std::fprintf(stderr, "ERROR: baseline encode failed\n");
        return 1;
    }

    // Prepare deterministic erasure mask
    const uint32_t E = std::min<uint32_t>(cfg.erasures, std::min<uint32_t>(K, R));
    std::vector<const void*> dec_orig = c_orig;
    std::vector<const void*> dec_par = c_par;
    for (uint32_t e = 0u; e < E; ++e) {
        const uint32_t idx = static_cast<uint32_t>((static_cast<uint64_t>(e) * K) / std::max<uint32_t>(1u, E));
        dec_orig[idx] = nullptr;
    }

    std::vector<uint32_t> err_idx(std::max<uint32_t>(1u, R), 0u);
    CheetahErrorReport rep{};
    rep.struct_size = static_cast<uint32_t>(sizeof(CheetahErrorReport));
    rep.max_locations = R;
    rep.error_indices = err_idx.data();

    const uint32_t cor_e = std::min<uint32_t>(std::max<uint32_t>(1u, cfg.erasures), R / 2u);
    std::vector<uint32_t> cor_targets;
    const uint32_t cor_count = std::min<uint32_t>(cor_e, K);
    cor_targets.reserve(cor_count);
    for (uint32_t e = 0u; e < cor_count; ++e) {
        // Spread strictly distinct indices across [0, K) regardless of K % 7.
        const uint32_t idx =
            static_cast<uint32_t>((static_cast<uint64_t>(e) * K) / std::max<uint32_t>(1u, cor_count));
        cor_targets.push_back(idx);
    }

    auto invoke_op = [&]() -> CheetahResult {
        if (cfg.op == "encode") {
            return cheetah_plan_encode(plan, S, c_orig.data(), m_par.data(), ws, enc_wsb);
        }
        if (cfg.op == "decode") {
            return cheetah_plan_decode(plan, S, dec_orig.data(), dec_par.data(),
                                       o_orig.data(), ws, enc_wsb);
        }
        if (cfg.op == "decode_all") {
            return cheetah_plan_decode_ex(plan, S, dec_orig.data(), dec_par.data(),
                                          o_orig.data(), o_par.data(),
                                          CHEETAH_DECODE_ALL, ws, enc_wsb);
        }
        if (cfg.op == "verify") {
            return cheetah_plan_verify(plan, S, c_orig.data(), c_par.data(),
                                       ver_wsb > 0u ? ws : nullptr, ver_wsb);
        }
        if (cfg.op == "correct") {
            for (uint32_t idx : cor_targets) {
                orig_slab[static_cast<size_t>(idx) * S + 13u] ^= 0x5Au;
            }
            return cheetah_plan_correct(plan, S, m_orig.data(), m_par.data(),
                                        o_orig.data(), o_par.data(),
                                        CHEETAH_CORRECT_DATA_ONLY, &rep, ws, cor_wsb);
        }
        return CHEETAH_INVALID_ARGUMENT;
    };

    if (cfg.verify) {
        if (cfg.op == "decode" || cfg.op == "decode_all") {
            std::memset(out_d_slab, 0xCC, data_slab_bytes);
        }
        const CheetahResult vrc = invoke_op();
        if (vrc != CHEETAH_SUCCESS) {
            std::fprintf(stderr, "ERROR: verify run failed: %s\n", cheetah_result_string(vrc));
            return 1;
        }
        if (cfg.op == "decode" || cfg.op == "decode_all") {
            for (uint32_t i = 0u; i < K; ++i) {
                if (dec_orig[i] == nullptr &&
                    std::memcmp(orig_slab + static_cast<size_t>(i) * S,
                                out_d_slab + static_cast<size_t>(i) * S, S) != 0) {
                    std::fprintf(stderr, "ERROR: decoded shard %u mismatch\n", i);
                    return 1;
                }
            }
        } else if (cfg.op == "correct") {
            if (cheetah_plan_verify(plan, S, c_orig.data(), c_par.data(),
                                    ver_wsb > 0u ? ws : nullptr, ver_wsb) != CHEETAH_SUCCESS) {
                std::fprintf(stderr, "ERROR: post-correct verify failed\n");
                return 1;
            }
        }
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
    const double p50 = percentile_sorted(us_samples, 0.50);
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
            "bench_ab op=%s engine=%s (%s) isa=%s K=%u R=%u E=%u S=%zu T=%u ws=%zu B "
            "| median=%.4f GB/s  p50=%.3f us  p95=%.3f us  p99=%.3f us\n",
            cfg.op.c_str(),
            cheetah_engine_name(cheetah_plan_engine(plan)),
            cheetah_plan_engine_detail(plan),
            cheetah_isa_name(cheetah_plan_isa(plan)),
            K, R, E, S, cheetah_plan_num_threads(plan), op_ws,
            goodput_gbs, p50, p95, p99);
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
