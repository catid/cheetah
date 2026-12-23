// Whitebox internal test suite for Cheetah-RS:
//   1. Unconditional capped-parent (131072) PhiLCH32 Mini-LCH spillover across all 1..min(8, cpus)
//      widths (explicitly asserting parent_size == 131072, has_spillover, spillover_mode == MiniLCH,
//      and running full mixed bulk+spillover+parity recovery on every width).
//   2. Isolated Direct-NT 256 B floor check, isolated below-L3 >= 256 B check, 1T L3 detection
//      parity with 2T, positive-control null/unaligned workspace validation, and live Direct-NT
//      vs temporal encode_slice_zero_null bit-exact round-trip.
//   3. Pruning-aware low-rate will_use_l2_staging fidelity (K=131073, R=131074, S=64, 3T).
//   4. Aggregate-L3-aware live 4M cooperative L2 staging selection, positive-control null/unaligned
//      workspace validation, and direct staged encode/verify/decode round-trip on the selected plan.

#include "cheetah.h"
#include "cheetah.hpp"
#include "core/gf256.hpp"
#include "core/gf65536_tower.hpp"
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
#include "core/regime0_direct.hpp"
#include "core/regime1_gf256_lch.hpp"
#include "regime0/regime0_kernels_gfni.hpp"
#endif
#include "core/topology.hpp"
#include "portable/portable_factory.hpp"
#include "portable/portable_kernels.hpp"
#include "regime2b/regime2b_tower_lch32.hpp"

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <thread>
#include <tuple>
#include <vector>

#if defined(__unix__) || defined(__APPLE__)
#include <unistd.h>
#endif

namespace cheetah_internal {
bool isa_is_available(CheetahCpuIsa isa) noexcept;
}  // namespace cheetah_internal

namespace {

std::atomic<int> g_checks{0};

#define CHECK(cond)                                                                         \
    do {                                                                                    \
        if (!(cond)) {                                                                      \
            std::fprintf(stderr, "INTERNAL CHECK FAILED at %s:%d: %s\n",                    \
                         __FILE__, __LINE__, #cond);                                        \
            std::abort();                                                                   \
        }                                                                                   \
        g_checks.fetch_add(1, std::memory_order_relaxed);                                   \
    } while (0)

bool test_under_sanitizer() noexcept {
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer) || __has_feature(memory_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
}

bool test_under_tsan() noexcept {
#if defined(__SANITIZE_THREAD__)
    return true;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
    return true;
# else
    return false;
# endif
#else
    return false;
#endif
}

#if defined(__linux__)
bool parse_u64_decimal(const std::string& tok, uint64_t& out) noexcept {
    if (tok.empty()) return false;
    uint64_t val = 0u;
    for (char ch : tok) {
        if (ch < '0' || ch > '9') return false;
        const uint64_t d = static_cast<uint64_t>(ch - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10ull) return false;
        val = val * 10ull + d;
    }
    out = val;
    return true;
}
#endif

// Effective available RAM in bytes, clamped by Linux cgroup v2/v1 memory limits (headroom).
uint64_t detect_available_ram_bytes() noexcept {
#if defined(__linux__)
    uint64_t avail = 0u;
    {
        std::ifstream meminfo("/proc/meminfo");
        std::string key;
        uint64_t kb = 0u;
        std::string rest;
        while (meminfo >> key >> kb) {
            std::getline(meminfo, rest);
            if (key == "MemAvailable:") {
                avail = kb * 1024ull;
                break;
            }
        }
    }
    if (avail == 0u) {
# if defined(_SC_AVPHYS_PAGES) && defined(_SC_PAGESIZE)
        const long pages = sysconf(_SC_AVPHYS_PAGES);
        const long pg_sz = sysconf(_SC_PAGESIZE);
        if (pages > 0 && pg_sz > 0) {
            avail = static_cast<uint64_t>(pages) * static_cast<uint64_t>(pg_sz);
        }
# endif
    }
    struct CgroupPair { const char* lim_path; const char* cur_path; };
    const CgroupPair cg_pairs[] = {
        {"/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory.current"},
        {"/sys/fs/cgroup/memory/memory.limit_in_bytes", "/sys/fs/cgroup/memory/memory.usage_in_bytes"},
    };
    bool has_cg_cap = false;
    for (const auto& cg : cg_pairs) {
        std::ifstream flim(cg.lim_path);
        std::string tok;
        uint64_t lim = 0u;
        if (flim >> tok && tok != "max" && parse_u64_decimal(tok, lim) &&
            lim > 0ull && lim < (uint64_t{1u} << 60u)) {
            uint64_t headroom = lim;
            std::ifstream fcur(cg.cur_path);
            std::string cur_tok;
            uint64_t cur = 0u;
            if (fcur >> cur_tok && parse_u64_decimal(cur_tok, cur)) {
                headroom = (lim > cur) ? (lim - cur) : 0ull;
            }
            has_cg_cap = true;
            if (avail == 0u || headroom < avail) avail = headroom;
            break;
        }
    }
    if (has_cg_cap || avail > 0u) return avail;
#endif
#if (defined(__unix__) || defined(__APPLE__)) && defined(_SC_PHYS_PAGES) && defined(_SC_PAGESIZE)
    const long pages = sysconf(_SC_PHYS_PAGES);
    const long pg_sz = sysconf(_SC_PAGESIZE);
    if (pages > 0 && pg_sz > 0) {
        return static_cast<uint64_t>(pages) * static_cast<uint64_t>(pg_sz);
    }
#endif
    return 0ull;
}

const cheetah_core::r2b32::R2B32KernelTable* select_best_r2b32_kt() noexcept {
    CheetahOptions opts = cheetah_options_default();
    opts.engine = CHEETAH_ENGINE_AUTO;
    opts.num_threads = 1u;
    CheetahPlan* plan = nullptr;
    CheetahCpuIsa isa = CHEETAH_ISA_SCALAR;
    opts.hint_shard_bytes = 64u;
    CHECK(cheetah_plan_create(8u, 2u, &opts, &plan) == CHEETAH_SUCCESS && plan != nullptr);
    isa = cheetah_plan_isa(plan);
    cheetah_plan_destroy(plan);
#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
# if defined(CHEETAH_HAS_AVX512_GFNI)
    if (isa == CHEETAH_ISA_AVX512_GFNI) return &cheetah_core::r2b32::r2b32_kernels_avx512_gfni();
# endif
    if (isa == CHEETAH_ISA_AVX2_GFNI) return &cheetah_core::r2b32::r2b32_kernels_avx2_gfni();
    if (isa == CHEETAH_ISA_AVX2) return cheetah_core::portable::get_portable_kernels_avx2().r2b32;
    if (isa == CHEETAH_ISA_SSSE3) return cheetah_core::portable::get_portable_kernels_ssse3().r2b32;
#endif
    if (const auto* pkt = cheetah_core::portable::get_portable_kernels_for_isa(isa)) {
        if (pkt->r2b32 != nullptr) return pkt->r2b32;
    }
    return cheetah_core::portable::get_portable_kernels_scalar().r2b32;
}

void test_minilch_spillover_capped_all_widths(const cheetah_core::r2b32::R2B32KernelTable* kt,
                                              const cheetah_core::HardwareTopology& eff_topo,
                                              uint32_t avail_cpus) {
    const uint32_t K = 128000u;
    const uint32_t R = 3000u;
    const size_t S = 192u;
    cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
    cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
    cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
    for (uint32_t i = 0u; i < K; ++i) {
        uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
        const uint32_t v = i * 2654435761u ^ 0xA1B2C3D4u;
        std::memset(p, static_cast<int>(v & 0xFFu), S);
        p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
        p[128] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
        p[S - 1u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
    }
    std::vector<const uint8_t*> op_u8(K);
    std::vector<const void*> op_vp(K);
    std::vector<uint8_t*> rp_ref_u8(R), rp_cur_u8(R);
    for (uint32_t i = 0u; i < K; ++i) {
        op_u8[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        op_vp[i] = op_u8[i];
    }
    for (uint32_t r = 0u; r < R; ++r) {
        rp_ref_u8[r] = ref_rec.data() + static_cast<size_t>(r) * S;
        rp_cur_u8[r] = cur_rec.data() + static_cast<size_t>(r) * S;
    }

    bool have_ref = false;
    const uint32_t ld[6] = {0u, 1u, 4095u, 65535u, 127000u, 127999u};
    const uint32_t lp[3] = {0u, 1500u, 2999u};
    cheetah::AlignedBuffer od(6u * S), op_out(3u * S);
    std::vector<uint8_t*> shards(K + R, nullptr);
    std::vector<uint8_t> erased(K + R, 0u);
    std::vector<const void*> crp(R);

    const uint32_t max_w = std::min<uint32_t>(8u, avail_cpus);
    for (uint32_t eff_nt = 1u; eff_nt <= max_w; ++eff_nt) {
        cheetah_core::ScheduleConfig sc = cheetah_core::make_regime2b32_config(K + R, K, eff_nt, 4096u);
        cheetah_core::Regime2BTowerLCH32 codec(sc, kt, /*allow_parent_bump=*/false, /*max_capacity=*/131072u);
        CHECK(codec.parent_size() == 131072u);
        CHECK(codec.has_spillover());
        CHECK(codec.spillover_mode() == cheetah_core::PhiLCH32SpilloverMode::MiniLCH);

        std::unique_ptr<cheetah_core::PinnedThreadPool> pool;
        if (eff_nt > 1u) {
            const auto cpus = eff_topo.select_cpus(
                static_cast<int>(eff_nt), cheetah_core::PinningPolicy::PhysicalPackedByCcd);
            if (cpus.size() > 1u) {
                pool = std::make_unique<cheetah_core::PinnedThreadPool>(
                    cpus, &eff_topo, /*pin_caller_thread=*/false);
            }
        }
        const size_t wsb = codec.workspace_bytes(S);
        const size_t vwsb = codec.verify_workspace_bytes(S);
        cheetah_core::CodecWorkspace ws;
        ws.ensure(std::max(wsb, vwsb), false, false);

        uint8_t** dst_rp = have_ref ? rp_cur_u8.data() : rp_ref_u8.data();
        CHECK(codec.encode(op_u8.data(), dst_rp, S, ws, pool.get()) == cheetah_core::CodecStatus::Ok);
        if (have_ref) {
            CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);
        } else {
            have_ref = true;
            for (uint32_t r = 0u; r < R; ++r) crp[r] = rp_ref_u8[r];
        }

        bool match = false;
        CHECK(codec.verify_fused(op_vp.data(), crp.data(), S, ws, match, pool.get()) ==
              cheetah_core::CodecStatus::Ok);
        CHECK(match);
        ref_rec.data()[0] ^= 0x01u;
        CHECK(codec.verify_fused(op_vp.data(), crp.data(), S, ws, match, pool.get()) ==
              cheetah_core::CodecStatus::Ok);
        CHECK(!match);
        ref_rec.data()[0] ^= 0x01u;

        // Run full mixed bulk + spillover data (>= 126976) + parity recovery at EVERY width!
        std::memset(od.data(), 0x5A, od.size());
        std::memset(op_out.data(), 0xA5, op_out.size());
        std::fill(erased.begin(), erased.end(), uint8_t{0u});
        for (uint32_t i = 0u; i < K; ++i) shards[i] = orig_slab.data() + static_cast<size_t>(i) * S;
        for (uint32_t r = 0u; r < R; ++r) shards[K + r] = ref_rec.data() + static_cast<size_t>(r) * S;
        for (uint32_t i = 0u; i < 6u; ++i) {
            shards[ld[i]] = od.data() + static_cast<size_t>(i) * S;
            erased[ld[i]] = 1u;
        }
        for (uint32_t i = 0u; i < 3u; ++i) {
            shards[K + lp[i]] = op_out.data() + static_cast<size_t>(i) * S;
            erased[K + lp[i]] = 1u;
        }
        CHECK(codec.decode(shards.data(), erased.data(), S, ws, pool.get(),
                           cheetah_core::DecodeMode::RecoverAllErased) == cheetah_core::CodecStatus::Ok);
        for (uint32_t i = 0u; i < 6u; ++i) {
            CHECK(std::memcmp(op_u8[ld[i]], od.data() + static_cast<size_t>(i) * S, S) == 0);
        }
        for (uint32_t i = 0u; i < 3u; ++i) {
            CHECK(std::memcmp(rp_ref_u8[lp[i]], op_out.data() + static_cast<size_t>(i) * S, S) == 0);
        }
    }
    std::printf("[PASS] Internal PhiLCH32 capped HighRate Mini-LCH spillover (parent=131072, 1T..%uT encode/verify/decode)\n",
                max_w);

    // C-1 LowRate MiniLCH spillover (K=550 < R=1400, parent=2048, T=1024, d=474 > 32, bulk_r=1024,
    // spillover_par=[1024..1399]) across 1T..max_w (incl. odd 3T, 5T, 7T), verified bit-exact vs Scalar!
    {
        const uint32_t K_lr = 550u;
        const uint32_t R_lr = 1400u;
        const uint32_t N_lr = K_lr + R_lr;
        const size_t S_lr = 196u;  // Non-64B multiple of 4 (packet=128 + 68 B compact tail!)
        cheetah::AlignedBuffer lr_orig(static_cast<size_t>(K_lr) * S_lr);
        cheetah::AlignedBuffer lr_ref_par(static_cast<size_t>(R_lr) * S_lr);
        cheetah::AlignedBuffer lr_cur_par(static_cast<size_t>(R_lr) * S_lr);
        for (uint32_t i = 0u; i < K_lr; ++i) {
            uint8_t* p = lr_orig.data() + static_cast<size_t>(i) * S_lr;
            for (size_t b = 0u; b < S_lr; ++b) {
                const uint32_t mix = (i * 2654435761u) ^ (static_cast<uint32_t>(b) * 2246822519u) ^ 0xC10CA7E0u;
                p[b] = static_cast<uint8_t>((mix >> ((b & 3u) * 8u)) & 0xFFu);
            }
        }
        std::vector<const uint8_t*> lr_op_u8(K_lr);
        std::vector<const void*> lr_op_vp(K_lr);
        std::vector<uint8_t*> lr_rp_ref(R_lr), lr_rp_cur(R_lr);
        std::vector<const void*> lr_crp(R_lr);
        for (uint32_t i = 0u; i < K_lr; ++i) {
            lr_op_u8[i] = lr_orig.data() + static_cast<size_t>(i) * S_lr;
            lr_op_vp[i] = lr_op_u8[i];
        }
        for (uint32_t r = 0u; r < R_lr; ++r) {
            lr_rp_ref[r] = lr_ref_par.data() + static_cast<size_t>(r) * S_lr;
            lr_rp_cur[r] = lr_cur_par.data() + static_cast<size_t>(r) * S_lr;
            lr_crp[r] = lr_rp_ref[r];
        }

        // Compute authoritative 1T Scalar reference parity first
        const auto* scalar_kt = cheetah_core::portable::get_portable_kernels_scalar().r2b32;
        cheetah_core::ScheduleConfig sc_lr_ref = cheetah_core::make_regime2b32_config(N_lr, K_lr, 1u, 4096u);
        cheetah_core::Regime2BTowerLCH32 ref_lr_codec(sc_lr_ref, scalar_kt, /*allow_parent_bump=*/false,
                                                      /*max_capacity=*/2048u);
        CHECK(ref_lr_codec.profile() == cheetah_core::PhiLCH32Profile::LowRate);
        CHECK(ref_lr_codec.parent_size() == 2048u && ref_lr_codec.block_size() == 1024u);
        CHECK(ref_lr_codec.has_spillover());
        CHECK(ref_lr_codec.spillover_mode() == cheetah_core::PhiLCH32SpilloverMode::MiniLCH);
        cheetah_core::CodecWorkspace ref_lr_ws;
        ref_lr_ws.ensure(ref_lr_codec.workspace_bytes(S_lr), false, false);
        CHECK(ref_lr_codec.encode(lr_op_u8.data(), lr_rp_ref.data(), S_lr, ref_lr_ws, nullptr) ==
              cheetah_core::CodecStatus::Ok);

        // Mixed erasures spanning data + bulk parities (< 1024) + spillover parities ([1024..1399])!
        const uint32_t lr_ld[6] = {0u, 1u, 63u, 255u, 511u, 549u};
        const uint32_t lr_lp[6] = {0u, 511u, 1023u, 1024u, 1200u, 1399u};
        cheetah::AlignedBuffer lr_od(6u * S_lr), lr_op(6u * S_lr);
        std::vector<uint8_t*> lr_shards(N_lr, nullptr);
        std::vector<uint8_t> lr_erased(N_lr, 0u);

        for (uint32_t eff_nt = 1u; eff_nt <= max_w; ++eff_nt) {
            cheetah_core::ScheduleConfig sc_lr = cheetah_core::make_regime2b32_config(N_lr, K_lr, eff_nt, 4096u);
            cheetah_core::Regime2BTowerLCH32 lr_codec(sc_lr, kt, /*allow_parent_bump=*/false, /*max_capacity=*/2048u);
            CHECK(lr_codec.profile() == cheetah_core::PhiLCH32Profile::LowRate);
            CHECK(lr_codec.has_spillover());
            CHECK(lr_codec.spillover_mode() == cheetah_core::PhiLCH32SpilloverMode::MiniLCH);

            std::unique_ptr<cheetah_core::PinnedThreadPool> pool;
            if (eff_nt > 1u) {
                const auto cpus = eff_topo.select_cpus(
                    static_cast<int>(eff_nt), cheetah_core::PinningPolicy::PhysicalPackedByCcd);
                if (cpus.size() > 1u) {
                    pool = std::make_unique<cheetah_core::PinnedThreadPool>(
                        cpus, &eff_topo, /*pin_caller_thread=*/false);
                }
            }
            cheetah_core::CodecWorkspace lr_ws;
            lr_ws.ensure(std::max(lr_codec.workspace_bytes(S_lr), lr_codec.verify_workspace_bytes(S_lr)),
                         false, false);

            std::memset(lr_cur_par.data(), 0xCC, lr_cur_par.size());
            CHECK(lr_codec.encode(lr_op_u8.data(), lr_rp_cur.data(), S_lr, lr_ws, pool.get()) ==
                  cheetah_core::CodecStatus::Ok);
            CHECK(std::memcmp(lr_cur_par.data(), lr_ref_par.data(), lr_ref_par.size()) == 0);

            bool match = false;
            CHECK(lr_codec.verify_fused(lr_op_vp.data(), lr_crp.data(), S_lr, lr_ws, match, pool.get()) ==
                  cheetah_core::CodecStatus::Ok && match);
            // Corrupt a spillover parity byte (r = 1399 >= bulk_r = 1024) -> verify_fused must detect mismatch!
            lr_ref_par.data()[1399u * S_lr + (S_lr - 1u)] ^= 0x80u;
            CHECK(lr_codec.verify_fused(lr_op_vp.data(), lr_crp.data(), S_lr, lr_ws, match, pool.get()) ==
                  cheetah_core::CodecStatus::Ok && !match);
            lr_ref_par.data()[1399u * S_lr + (S_lr - 1u)] ^= 0x80u;

            std::memset(lr_od.data(), 0x5A, lr_od.size());
            std::memset(lr_op.data(), 0xA5, lr_op.size());
            std::fill(lr_erased.begin(), lr_erased.end(), uint8_t{0u});
            for (uint32_t i = 0u; i < K_lr; ++i) lr_shards[i] = lr_orig.data() + static_cast<size_t>(i) * S_lr;
            for (uint32_t r = 0u; r < R_lr; ++r) lr_shards[K_lr + r] = lr_ref_par.data() + static_cast<size_t>(r) * S_lr;
            for (uint32_t i = 0u; i < 6u; ++i) {
                lr_shards[lr_ld[i]] = lr_od.data() + static_cast<size_t>(i) * S_lr;
                lr_erased[lr_ld[i]] = 1u;
                lr_shards[K_lr + lr_lp[i]] = lr_op.data() + static_cast<size_t>(i) * S_lr;
                lr_erased[K_lr + lr_lp[i]] = 1u;
            }
            CHECK(lr_codec.decode(lr_shards.data(), lr_erased.data(), S_lr, lr_ws, pool.get(),
                                  cheetah_core::DecodeMode::RecoverAllErased) == cheetah_core::CodecStatus::Ok);
            for (uint32_t i = 0u; i < 6u; ++i) {
                CHECK(std::memcmp(lr_op_u8[lr_ld[i]], lr_od.data() + static_cast<size_t>(i) * S_lr, S_lr) == 0);
                CHECK(std::memcmp(lr_rp_ref[lr_lp[i]], lr_op.data() + static_cast<size_t>(i) * S_lr, S_lr) == 0);
            }
        }
        std::printf("[PASS] Internal PhiLCH32 LowRate Mini-LCH spillover (550+1400, parent=2048, 1T..%uT vs Scalar)\n",
                    max_w);
    }
}

void test_direct_nt_and_diagnostics(const cheetah_core::r2b32::R2B32KernelTable* kt,
                                    const cheetah_core::HardwareTopology& eff_topo,
                                    uint32_t avail_cpus) {
    const uint64_t avail_ram = detect_available_ram_bytes();
    const uint32_t K_nt = 131072u;
    const uint32_t R_nt = 1024u;
    const uint32_t N_nt = K_nt + R_nt;

    cheetah_core::Regime2BTowerLCH32 codec_1t(
        cheetah_core::make_regime2b32_config(N_nt, K_nt, 1u, 4096u), kt);
    cheetah_core::Regime2BTowerLCH32 codec_2t(
        cheetah_core::make_regime2b32_config(N_nt, K_nt, 2u, 4096u), kt);

    // 1. Pruning-aware will_use_l2_staging check on LowRate K=131073, R=131074, S=64, 3T
    //    (both block transforms prune below T=262144 -> half-block 16 MiB < 32 MiB floor -> false!).
    if (avail_cpus >= 3u) {
        const uint32_t K_pr = 131073u;
        const uint32_t R_pr = 131074u;
        const auto cpus = eff_topo.select_cpus(3, cheetah_core::PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() == 3u) {
            cheetah_core::PinnedThreadPool pool(cpus, &eff_topo, /*pin_caller_thread=*/false);
            cheetah_core::Regime2BTowerLCH32 pr_codec(
                cheetah_core::make_regime2b32_config(K_pr + R_pr, K_pr, 3u, 4096u), kt);
            cheetah_core::CodecWorkspace pr_ws;
            pr_ws.ensure(pr_codec.workspace_bytes(size_t{64u}), false, false);
            CHECK(!pr_codec.will_use_l2_staging(size_t{64u}, pr_ws, &pool));
        }
    }

    // 2. Direct-NT selector isolation, positive-control workspace checks, and live round-trip
    size_t tested_nt_s = 0u;
    if (kt->has_nt_stores) {
        const uint64_t det_l3 = codec_1t.detected_l3_bytes_per_ccd();
        CHECK(det_l3 >= (uint64_t{1u} * 1024u * 1024u));
        CHECK(det_l3 == codec_2t.detected_l3_bytes_per_ccd());

        // (a) Isolate the 256 B floor: pick N_fl such that N_fl * 192 >= det_l3 (if <= 16M).
        const uint64_t n_fl_need = (det_l3 + 191ull) / 192ull;
        if (n_fl_need <= 16000000ull) {
            const uint32_t R_fl = 1024u;
            const uint32_t K_fl = std::max<uint32_t>(131072u, static_cast<uint32_t>(n_fl_need));
            cheetah_core::Regime2BTowerLCH32 fl_codec(
                cheetah_core::make_regime2b32_config(K_fl + R_fl, K_fl, 1u, 4096u), kt);
            cheetah_core::CodecWorkspace fl_ws;
            fl_ws.ensure(fl_codec.workspace_bytes(size_t{256u}), false, false);
            CHECK(static_cast<uint64_t>(K_fl + R_fl) * 192ull >= det_l3);
            CHECK(!fl_codec.will_use_direct_nt(size_t{192u}, fl_ws, nullptr));
            CHECK(fl_codec.will_use_direct_nt(size_t{256u}, fl_ws, nullptr));
        }

        // (b) Isolate the below-L3 predicate at S >= 256 B (unbounded by 4096 B cap!).
        const uint64_t min_nt_s = (det_l3 - 1ull) / static_cast<uint64_t>(N_nt) + 1ull;
        const size_t S_nt = std::max<size_t>(
            size_t{256u}, static_cast<size_t>((min_nt_s + 63ull) & ~uint64_t{63ull}));
        cheetah_core::CodecWorkspace ws_nt;
        ws_nt.ensure(std::max(codec_1t.workspace_bytes(S_nt),
                              codec_1t.verify_workspace_bytes(S_nt)),
                     false, false);
        if (S_nt > size_t{256u}) {
            CHECK(!codec_1t.will_use_direct_nt(S_nt - size_t{64u}, ws_nt, nullptr));
        } else if (det_l3 > static_cast<uint64_t>(65537u) * 256ull) {
            cheetah_core::Regime2BTowerLCH32 lo_codec(
                cheetah_core::make_regime2b32_config(65537u, 65536u, 1u, 4096u), kt);
            cheetah_core::CodecWorkspace lo_ws;
            lo_ws.ensure(lo_codec.workspace_bytes(size_t{256u}), false, false);
            CHECK(!lo_codec.will_use_direct_nt(size_t{256u}, lo_ws, nullptr));
        }
        // Positive control for Direct-NT, then vary ONLY workspace pointer (null / +1 B unaligned).
        CHECK(codec_1t.will_use_direct_nt(S_nt, ws_nt, nullptr));
        {
            cheetah_core::CodecWorkspace null_ws;
            null_ws.storage.ptr = nullptr;
            null_ws.storage.size = ws_nt.storage.size;
            CHECK(!codec_1t.will_use_direct_nt(S_nt, null_ws, nullptr));
            null_ws.storage.size = 0u;

            std::vector<uint8_t> raw_nt(codec_1t.workspace_bytes(S_nt) + 128u, 0u);
            uintptr_t a = (reinterpret_cast<uintptr_t>(raw_nt.data()) + 63u) & ~uintptr_t{63u};
            cheetah_core::CodecWorkspace unaligned_ws;
            unaligned_ws.storage.ptr = reinterpret_cast<uint8_t*>(a + 1u);
            unaligned_ws.storage.size = codec_1t.workspace_bytes(S_nt);
            CHECK(!codec_1t.will_use_direct_nt(S_nt, unaligned_ws, nullptr));
            unaligned_ws.storage.ptr = nullptr;
            unaligned_ws.storage.size = 0u;
        }

        // (c) Live Direct-NT encode/verify/decode round-trip (cgroup-capped RAM/size safe).
        const bool run_nt_rt = !test_under_tsan() &&
                               S_nt <= size_t{4096u} &&
                               avail_ram >= (1ULL * 1024ULL * 1024ULL * 1024ULL) &&
                               (!test_under_sanitizer() || S_nt <= size_t{512u});
        if (run_nt_rt) {
            cheetah::AlignedBuffer orig_nt(static_cast<size_t>(K_nt) * S_nt);
            cheetah::AlignedBuffer par_nt(static_cast<size_t>(R_nt) * S_nt);
            cheetah::AlignedBuffer par_ref(static_cast<size_t>(R_nt) * S_nt);
            for (uint32_t i = 0u; i < K_nt; ++i) {
                uint8_t* p = orig_nt.data() + static_cast<size_t>(i) * S_nt;
                const uint32_t v = i * 2654435761u ^ 0x13572468u;
                std::memset(p, static_cast<int>(v & 0xFFu), S_nt);
                p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                p[128] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
                p[S_nt - 1u] = static_cast<uint8_t>((v >> 24u) & 0xFFu);
            }
            std::vector<const uint8_t*> op_u8(K_nt);
            std::vector<const void*> op_vp(K_nt);
            std::vector<uint8_t*> rp_nt(R_nt), rp_ref(R_nt);
            std::vector<const void*> crp_nt(R_nt);
            for (uint32_t i = 0u; i < K_nt; ++i) {
                op_u8[i] = orig_nt.data() + static_cast<size_t>(i) * S_nt;
                op_vp[i] = op_u8[i];
            }
            for (uint32_t r = 0u; r < R_nt; ++r) {
                rp_nt[r] = par_nt.data() + static_cast<size_t>(r) * S_nt;
                rp_ref[r] = par_ref.data() + static_cast<size_t>(r) * S_nt;
                crp_nt[r] = rp_nt[r];
            }
            std::memset(par_nt.data(), 0x5A, par_nt.size());
            std::memset(par_ref.data(), 0xA5, par_ref.size());
            CHECK(codec_1t.encode(op_u8.data(), rp_nt.data(), S_nt, ws_nt, nullptr) ==
                  cheetah_core::CodecStatus::Ok);
            CHECK(codec_1t.encode_slice_zero_null(op_vp.data(), 0u, rp_ref.data(),
                                                  S_nt, ws_nt, nullptr) == cheetah_core::CodecStatus::Ok);
            CHECK(std::memcmp(par_nt.data(), par_ref.data(), par_nt.size()) == 0);

            bool nt_match = false;
            CHECK(codec_1t.verify_fused(op_vp.data(), crp_nt.data(), S_nt,
                                        ws_nt, nt_match, nullptr) == cheetah_core::CodecStatus::Ok);
            CHECK(nt_match);

            const uint32_t ld[6] = {0u, 1u, 1023u, 65535u, 100000u, 131071u};
            const uint32_t lp[3] = {0u, 511u, 1023u};
            cheetah::AlignedBuffer od(6u * S_nt), op_out(3u * S_nt);
            std::memset(od.data(), 0x3C, od.size());
            std::memset(op_out.data(), 0xC3, op_out.size());
            std::vector<uint8_t*> shards(N_nt, nullptr);
            std::vector<uint8_t> erased(N_nt, 0u);
            for (uint32_t i = 0u; i < K_nt; ++i) shards[i] = orig_nt.data() + static_cast<size_t>(i) * S_nt;
            for (uint32_t r = 0u; r < R_nt; ++r) shards[K_nt + r] = par_nt.data() + static_cast<size_t>(r) * S_nt;
            for (uint32_t i = 0u; i < 6u; ++i) {
                shards[ld[i]] = od.data() + static_cast<size_t>(i) * S_nt;
                erased[ld[i]] = 1u;
            }
            for (uint32_t i = 0u; i < 3u; ++i) {
                shards[K_nt + lp[i]] = op_out.data() + static_cast<size_t>(i) * S_nt;
                erased[K_nt + lp[i]] = 1u;
            }
            CHECK(codec_1t.decode(shards.data(), erased.data(), S_nt, ws_nt, nullptr,
                                  cheetah_core::DecodeMode::RecoverAllErased) == cheetah_core::CodecStatus::Ok);
            for (uint32_t i = 0u; i < 6u; ++i) {
                CHECK(std::memcmp(op_u8[ld[i]], od.data() + static_cast<size_t>(i) * S_nt, S_nt) == 0);
            }
            for (uint32_t i = 0u; i < 3u; ++i) {
                CHECK(std::memcmp(rp_ref[lp[i]], op_out.data() + static_cast<size_t>(i) * S_nt, S_nt) == 0);
            }
            tested_nt_s = S_nt;
        }
    }

    // 3. Aggregate-L3-aware live 4M cooperative L2 staging selection, positive-control workspace
    //    negative checks, and direct bit-exact round-trip on the selected staged codec/pool/workspace.
    const bool run_4m_probe = !test_under_tsan() && !test_under_sanitizer() &&
                              avail_ram >= (2ULL * 1024ULL * 1024ULL * 1024ULL);
    bool staged_4m = false;
    uint32_t staged_nt = 1u;
    if (run_4m_probe && avail_cpus >= 3u) {
        const uint32_t K = 3145728u;
        const uint32_t R = 1048576u;
        const size_t S = 64u;
        const uint64_t slab_bytes = uint64_t{128u} * 1024u * 1024u;
        const uint32_t pref_nt = (avail_cpus >= 5u) ? std::min<uint32_t>(64u, avail_cpus) : 3u;
        uint32_t candidates[2] = {pref_nt, 3u};
        const uint32_t ncand = (pref_nt == 3u) ? 1u : 2u;
        bool eligible_3t = false;

        // Scan candidate widths cleanly BEFORE asserting (e.g. 1-CCD 32 MiB L3 @ 8T legitimately
        // fuses top 3 stages into 1 radix-8 pass and declines staging, whereas 3T stages cleanly).
        for (uint32_t ci = 0u; ci < ncand; ++ci) {
            const uint32_t try_nt = candidates[ci];
            const auto cpus = eff_topo.select_cpus(
                static_cast<int>(try_nt), cheetah_core::PinningPolicy::PhysicalPackedByCcd);
            if (cpus.size() < 3u || cpus.size() == 4u) continue;
            cheetah_core::PinnedThreadPool pool(cpus, &eff_topo, /*pin_caller_thread=*/false);
            cheetah_core::Regime2BTowerLCH32 codec(
                cheetah_core::make_regime2b32_config(K + R, K, pool.num_threads(), 4096u), kt);
            const uint32_t hw_ccds = std::max<uint32_t>(1u, codec.describe_shard_ec().hw_ccds);
            const uint64_t l3_ccd = codec.detected_l3_bytes_per_ccd();
            const uint64_t stage_l3 = std::clamp<uint64_t>(
                l3_ccd, uint64_t{4u} * 1024u * 1024u, uint64_t{256u} * 1024u * 1024u);
            const uint64_t plan_eff_ccds = static_cast<uint64_t>(
                std::max<uint32_t>(1u, std::min<uint32_t>(hw_ccds, pool.num_threads())));
            const uint64_t ws_gate = std::max<uint64_t>(
                uint64_t{32u} * 1024u * 1024u, (plan_eff_ccds * stage_l3) >> 1u);
            const uint64_t team_ccds = static_cast<uint64_t>(std::max<uint32_t>(1u, pool.num_active_ccds()));
            const uint64_t team_l3 =
                (l3_ccd > std::numeric_limits<uint64_t>::max() / team_ccds)
                    ? std::numeric_limits<uint64_t>::max()
                    : (team_ccds * l3_ccd);
            const uint64_t team_gate = std::max<uint64_t>(
                uint64_t{32u} * 1024u * 1024u, team_l3 >> 1u);
            if (pool.num_threads() == 3u && slab_bytes >= ws_gate && slab_bytes >= team_gate) {
                eligible_3t = true;
            }
            const size_t wsb = codec.workspace_bytes(S);
            const size_t vwsb = codec.verify_workspace_bytes(S);
            cheetah_core::CodecWorkspace ws_4m;
            ws_4m.ensure(std::max(wsb, vwsb) + size_t{64u}, false, false);
            if (!codec.will_use_l2_staging(S, ws_4m, &pool)) continue;

            staged_4m = true;
            staged_nt = pool.num_threads();

            // Positive-control negative workspace checks for will_use_l2_staging:
            // vary ONLY workspace base pointer (null / +1 B unaligned) on this staging-positive plan!
            {
                cheetah_core::CodecWorkspace null_ws;
                null_ws.storage.ptr = nullptr;
                null_ws.storage.size = wsb;
                CHECK(!codec.will_use_l2_staging(S, null_ws, &pool));
                null_ws.storage.size = 0u;

                cheetah_core::CodecWorkspace unaligned_ws;
                unaligned_ws.storage.ptr = ws_4m.storage.ptr + 1u;
                unaligned_ws.storage.size = wsb;
                CHECK(!codec.will_use_l2_staging(S, unaligned_ws, &pool));
                unaligned_ws.storage.ptr = nullptr;
                unaligned_ws.storage.size = 0u;
            }

            // Direct bit-exact staged encode/verify/decode round-trip on this exact (codec, pool, ws_4m)!
            cheetah::AlignedBuffer orig_slab(static_cast<size_t>(K) * S);
            cheetah::AlignedBuffer ref_rec(static_cast<size_t>(R) * S);
            cheetah::AlignedBuffer cur_rec(static_cast<size_t>(R) * S);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = orig_slab.data() + static_cast<size_t>(i) * S;
                const uint32_t v = i * 2654435761u ^ 0x5A3C9611u;
                std::memset(p, static_cast<int>(v & 0xFFu), S);
                p[0] = static_cast<uint8_t>((v >> 8u) & 0xFFu);
                p[S - 1u] = static_cast<uint8_t>((v >> 16u) & 0xFFu);
            }
            std::vector<const uint8_t*> op_u8(K);
            std::vector<const void*> op_vp(K);
            std::vector<uint8_t*> rp_ref_u8(R), rp_cur_u8(R);
            std::vector<const void*> crp_cur(R);
            for (uint32_t i = 0u; i < K; ++i) {
                op_u8[i] = orig_slab.data() + static_cast<size_t>(i) * S;
                op_vp[i] = op_u8[i];
            }
            for (uint32_t r = 0u; r < R; ++r) {
                rp_ref_u8[r] = ref_rec.data() + static_cast<size_t>(r) * S;
                rp_cur_u8[r] = cur_rec.data() + static_cast<size_t>(r) * S;
                crp_cur[r] = rp_cur_u8[r];
            }

            // 1T non-staged reference (freed before staged decode to keep peak RAM low).
            {
                cheetah_core::Regime2BTowerLCH32 ref_codec(
                    cheetah_core::make_regime2b32_config(K + R, K, 1u, 4096u), kt);
                cheetah_core::CodecWorkspace ref_ws;
                ref_ws.ensure(ref_codec.workspace_bytes(S), false, false);
                CHECK(!ref_codec.will_use_l2_staging(S, ref_ws, nullptr));
                CHECK(ref_codec.encode(op_u8.data(), rp_ref_u8.data(), S, ref_ws, nullptr) ==
                      cheetah_core::CodecStatus::Ok);
            }

            // Staged encode & bit-exact parity match against 1T reference
            std::memset(cur_rec.data(), 0xA5, cur_rec.size());
            CHECK(codec.encode(op_u8.data(), rp_cur_u8.data(), S, ws_4m, &pool) ==
                  cheetah_core::CodecStatus::Ok);
            CHECK(std::memcmp(ref_rec.data(), cur_rec.data(), ref_rec.size()) == 0);

            // Staged verify (clean + 1-bit corruption)
            bool match = false;
            CHECK(codec.verify_fused(op_vp.data(), crp_cur.data(), S, ws_4m, match, &pool) ==
                  cheetah_core::CodecStatus::Ok);
            CHECK(match);
            cur_rec.data()[0] ^= 0x01u;
            CHECK(codec.verify_fused(op_vp.data(), crp_cur.data(), S, ws_4m, match, &pool) ==
                  cheetah_core::CodecStatus::Ok);
            CHECK(!match);
            cur_rec.data()[0] ^= 0x01u;

            // Staged mixed data+parity decode directly on (codec, pool, ws_4m)
            const uint32_t ld[6] = {0u, 1u, 65535u, 1048575u, 2097152u, K - 1u};
            const uint32_t lp[3] = {0u, 524288u, R - 1u};
            cheetah::AlignedBuffer od(6u * S), op_out(3u * S);
            std::memset(od.data(), 0x5A, od.size());
            std::memset(op_out.data(), 0xC3, op_out.size());
            std::vector<uint8_t*> shards(K + R, nullptr);
            std::vector<uint8_t> erased(K + R, 0u);
            for (uint32_t i = 0u; i < K; ++i) shards[i] = orig_slab.data() + static_cast<size_t>(i) * S;
            for (uint32_t r = 0u; r < R; ++r) shards[K + r] = cur_rec.data() + static_cast<size_t>(r) * S;
            for (uint32_t i = 0u; i < 6u; ++i) {
                shards[ld[i]] = od.data() + static_cast<size_t>(i) * S;
                erased[ld[i]] = 1u;
            }
            for (uint32_t i = 0u; i < 3u; ++i) {
                shards[K + lp[i]] = op_out.data() + static_cast<size_t>(i) * S;
                erased[K + lp[i]] = 1u;
            }
            CHECK(codec.decode(shards.data(), erased.data(), S, ws_4m, &pool,
                               cheetah_core::DecodeMode::RecoverAllErased) == cheetah_core::CodecStatus::Ok);
            for (uint32_t i = 0u; i < 6u; ++i) {
                CHECK(std::memcmp(op_u8[ld[i]], od.data() + static_cast<size_t>(i) * S, S) == 0);
            }
            for (uint32_t i = 0u; i < 3u; ++i) {
                CHECK(std::memcmp(rp_ref_u8[lp[i]], op_out.data() + static_cast<size_t>(i) * S, S) == 0);
            }
            break;
        }
        if (eligible_3t) CHECK(staged_4m);
    }

    std::printf("[PASS] Internal PhiLCH32 diagnostics & Direct-NT (S=%zu, 4M-staging=%s[nt=%u])\n",
                tested_nt_s,
                !run_4m_probe ? "skipped" : (staged_4m ? "staged+rt" : "fallback"),
                staged_nt);
}

void test_track3_quotient32_and_prepared(const cheetah_core::r2b32::R2B32KernelTable* kt,
                                         const cheetah_core::HardwareTopology& eff_topo,
                                         uint32_t avail_cpus) {
    using namespace cheetah_core;
    const uint32_t max_t = std::min<uint32_t>(8u, std::max<uint32_t>(1u, avail_cpus));
    std::unique_ptr<PinnedThreadPool> pool;
    if (max_t > 1u) {
        auto cpus = eff_topo.select_cpus(static_cast<int>(max_t), PinningPolicy::PhysicalPackedByCcd);
        if (cpus.size() > 1u) {
            pool = std::make_unique<PinnedThreadPool>(cpus, &eff_topo, false);
        }
    }

    // 1. (65537, 1000) displaced v != 0 Alg-5 (q = 8) + ALGO-08 e=4 + ALGO-01 prepared e=8 on S = 192 (64B tail!)
    {
        const uint32_t K = 65537u, M = 1000u, N = K + M;
        const size_t S = 192u;
        Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, max_t, 4096u), kt);
        CodecWorkspace ws = make_workspace(codec, S, false, false);
        cheetah::AlignedBuffer slab(static_cast<size_t>(N) * S);
        std::vector<const uint8_t*> dp(K);
        std::vector<uint8_t*> pp(M), all(N);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = slab.data() + static_cast<size_t>(i) * S;
            for (size_t b = 0u; b < S; ++b) {
                p[b] = static_cast<uint8_t>((i * 29u + b * 17u + 3u) & 0xFFu);
            }
            dp[i] = p;
            all[i] = p;
        }
        for (uint32_t r = 0u; r < M; ++r) {
            pp[r] = slab.data() + static_cast<size_t>(K + r) * S;
            all[K + r] = pp[r];
        }
        CHECK(codec.encode(dp.data(), pp.data(), S, ws, pool.get()) == CodecStatus::Ok);

        // (1a) One-shot ALGO-08 e = 4 (mixed pidx < 65,536 + slot 65536 >= 65536-T) on S = 192 (64B tail!)
        const std::vector<uint32_t> bulk_er = {10u, 1024u + 5u, 2048u + 7u, 3072u + 9u,
                                               4096u + 11u, 5120u + 13u, 6144u + 15u, 65536u};
        auto run_and_verify_erasure = [&](const std::vector<uint32_t>& data_er,
                                          const std::vector<uint32_t>& par_er,
                                          DecodeMode mode) {
            std::vector<uint8_t> m(N, 0u);
            std::vector<uint32_t> slots;
            std::vector<cheetah::AlignedBuffer> saved_refs;
            for (uint32_t idx : data_er) { m[idx] = 1u; slots.push_back(idx); }
            for (uint32_t p : par_er) { m[K + p] = 1u; slots.push_back(K + p); }
            for (uint32_t idx : slots) {
                cheetah::AlignedBuffer ref(S);
                std::memcpy(ref.data(), all[idx], S);
                saved_refs.push_back(std::move(ref));
                std::memset(all[idx], 0xCC, S);
            }
            CHECK(codec.decode(all.data(), m.data(), S, ws, pool.get(), mode) == CodecStatus::Ok);
            for (size_t k = 0u; k < slots.size(); ++k) {
                if (mode == DecodeMode::RecoverDataOnly && slots[k] >= K) {
                    std::memcpy(all[slots[k]], saved_refs[k].data(), S);
                } else {
                    CHECK(std::memcmp(all[slots[k]], saved_refs[k].data(), S) == 0);
                }
            }
        };

        // Advertised one-shot ALGO-08 e = 4 (S = 192)
        run_and_verify_erasure({10u, 2048u + 7u, 4096u + 11u, 65536u}, {}, DecodeMode::RecoverDataOnly);
        // (1b) Displaced v = 8, q = 8 (RecoverDataOnly) & covering widening v = 0, q = 16 (RecoverAllErased)
        const std::vector<uint32_t> par_0_7 = {0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u};
        run_and_verify_erasure(bulk_er, par_0_7, DecodeMode::RecoverDataOnly);
        run_and_verify_erasure(bulk_er, par_0_7, DecodeMode::RecoverAllErased);
        // (1c) Step-6 deferred cropped outside-parity pass (7 bulk + {0, 512, 515} -> v=0, q=8, out_par_q=4)
        const std::vector<uint32_t> bulk_er7(bulk_er.begin(), bulk_er.begin() + 7);
        run_and_verify_erasure(bulk_er7, {0u, 512u, 515u}, DecodeMode::RecoverAllErased);
        // (1d) Inline full-h_0 scattered outside-parity pass (7 bulk + {0, 16, 999} -> out_par_q=1024 >= T/2)
        run_and_verify_erasure(bulk_er7, {0u, 16u, 999u}, DecodeMode::RecoverAllErased);

        // (1e) ALGO-01 Prepared SubfieldBarycentric e = 8 (DataOnly)
        std::vector<uint8_t> mask(N, 0u);
        std::vector<cheetah::AlignedBuffer> refs;
        for (uint32_t idx : bulk_er) {
            mask[idx] = 1u;
            cheetah::AlignedBuffer ref(S);
            std::memcpy(ref.data(), all[idx], S);
            refs.push_back(std::move(ref));
        }
        PreparedRepairPlan plan{};
        CHECK(codec.prepare_repair_plan(mask.data(), DecodeMode::RecoverDataOnly, plan) == CodecStatus::Ok);
        CHECK(plan.desc.strategy == RepairStrategy::SubfieldBarycentric);
        const size_t pws_sz = codec.prepared_repair_workspace_bytes(plan, S);
        CHECK(pws_sz <= codec.workspace_bytes(S));
        CodecWorkspace pws;
        if (pws_sz > 0u) pws.ensure(pws_sz, false, false);
        for (uint32_t idx : bulk_er) std::memset(all[idx], 0x5A, S);
        CHECK(codec.execute_repair_plan(plan, all.data(), S, pws, pool.get()) == CodecStatus::Ok);
        for (size_t k = 0u; k < bulk_er.size(); ++k) {
            CHECK(std::memcmp(all[bulk_er[k]], refs[k].data(), S) == 0);
        }
    }

    // 2. Synchronized Concurrent 4T SharedDecodePlan (7.5a) on DualVandermonde (64B tail S = 320)
    {
        const uint32_t K = 200u, M = 16u, N = K + M;
        const size_t S = 320u;
        Regime2BTowerLCH32 codec(make_regime2b32_config(N, K, 1u, 4096u), kt);
        std::vector<uint8_t> mask(N, 0u);
        mask[0u] = mask[51u] = mask[199u] = mask[K + 2u] = mask[K + 15u] = 1u;
        SharedDecodePlan shared;
        CHECK(codec.prepare_shared_decode_plan(mask.data(), DecodeMode::RecoverAllErased, shared) ==
              CodecStatus::Ok);
        CHECK(shared != nullptr && shared->valid());
        CHECK(codec.prepared_repair_workspace_bytes(*shared, S) == 0u);

        constexpr int kWorkers = 4;
        struct WorkerBuf {
            cheetah::AlignedBuffer orig;
            cheetah::AlignedBuffer work;
            std::vector<uint8_t*> all;
            explicit WorkerBuf(size_t bytes, uint32_t n_sh) : orig(bytes), work(bytes), all(n_sh) {}
        };
        std::vector<std::unique_ptr<WorkerBuf>> bufs;
        bufs.reserve(kWorkers);
        CodecWorkspace ews = make_workspace(codec, S, false, false);
        for (int t = 0; t < kWorkers; ++t) {
            auto wb = std::make_unique<WorkerBuf>(static_cast<size_t>(N) * S, N);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pp(M);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = wb->orig.data() + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((i * 41u + b * 7u + static_cast<uint32_t>(t) * 19u) & 0xFFu);
                }
                dp[i] = p;
            }
            for (uint32_t r = 0u; r < M; ++r) pp[r] = wb->orig.data() + static_cast<size_t>(K + r) * S;
            CHECK(codec.encode(dp.data(), pp.data(), S, ews, nullptr) == CodecStatus::Ok);
            std::memcpy(wb->work.data(), wb->orig.data(), static_cast<size_t>(N) * S);
            for (uint32_t i = 0u; i < N; ++i) {
                wb->all[i] = wb->work.data() + static_cast<size_t>(i) * S;
                if (mask[i] != 0u) std::memset(wb->all[i], 0xA5, S);
            }
            bufs.push_back(std::move(wb));
        }

        std::atomic<int> ready{0};
        std::atomic<bool> go{false};
        std::vector<std::thread> threads;
        threads.reserve(kWorkers);
        for (int t = 0; t < kWorkers; ++t) {
            threads.emplace_back([&, t]() {
                WorkerBuf& wb = *bufs[static_cast<size_t>(t)];
                CodecWorkspace pws;
                if (ready.fetch_add(1, std::memory_order_acq_rel) + 1 == kWorkers) {
                    go.store(true, std::memory_order_release);
                } else {
                    while (!go.load(std::memory_order_acquire)) {
                        std::this_thread::yield();
                    }
                }
                CHECK(codec.execute_repair_plan(*shared, wb.all.data(), S, pws, nullptr) == CodecStatus::Ok);
                CHECK(std::memcmp(wb.work.data(), wb.orig.data(), static_cast<size_t>(N) * S) == 0);
            });
        }
        for (auto& th : threads) th.join();
    }

    std::printf("[PASS] Track 3 PhiLCH32 quotient32, 64B-tail ALGO-08 & SharedDecodePlan\n");
}

void test_cycle1_regime1_mt_bary8_and_direct_nt(const cheetah_core::HardwareTopology& eff_topo,
                                                uint32_t avail_cpus) {
    using namespace cheetah_core;

    // 1. Topology PhysicalPackedByCcd prefers full CCDs first on asymmetric masked topologies.
    {
        HardwareTopology asym{};
        asym.num_logical_cpus = 15;
        asym.num_physical_cores = 15;
        asym.num_ccds = 2;
        CcdDomain ccd0{};
        ccd0.ccd_id = 0;
        ccd0.physical_core_indices = {0, 1, 2, 3, 4, 5, 6};
        ccd0.primary_cpus = {1, 2, 3, 4, 5, 6, 7};
        ccd0.all_cpus = ccd0.primary_cpus;
        CcdDomain ccd1{};
        ccd1.ccd_id = 1;
        ccd1.physical_core_indices = {7, 8, 9, 10, 11, 12, 13, 14};
        ccd1.primary_cpus = {8, 9, 10, 11, 12, 13, 14, 15};
        ccd1.all_cpus = ccd1.primary_cpus;
        asym.ccds = {ccd0, ccd1};
        const std::vector<int> sel8 = asym.select_cpus(8, PinningPolicy::PhysicalPackedByCcd);
        CHECK(sel8.size() == 8u);
        for (int cpu : sel8) CHECK(cpu >= 8 && cpu <= 15);
    }

    // 2. Regime 1 & PhiLCH16 C-10 odd-width (3T, 5T, 7T) per-case team parity & tail-tile recovery vs Scalar!
    {
        for (uint32_t req_t : {3u, 5u, 7u}) {
            const uint32_t eff_t = std::max<uint32_t>(1u, std::min<uint32_t>(req_t, avail_cpus));
            for (size_t tail_s : {size_t{62u}, size_t{1228u}, size_t{4158u}}) {
                CheetahOptions o_sc = cheetah_options_default();
                o_sc.engine = CHEETAH_ENGINE_PHILCH16;
                o_sc.cpu_isa = CHEETAH_ISA_SCALAR;
                o_sc.num_threads = 1u;
                cheetah::Plan p_sc(256u, 64u, o_sc);
                cheetah::Scratch sc_sc = p_sc.make_scratch(tail_s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);

                CheetahOptions o_mt = cheetah_options_default();
                o_mt.engine = CHEETAH_ENGINE_PHILCH16;
                o_mt.cpu_isa = CHEETAH_ISA_AUTO;
                o_mt.num_threads = eff_t;
                cheetah::Plan p_mt(256u, 64u, o_mt);
                CHECK(p_mt.num_threads() == eff_t);
                cheetah::Scratch sc_mt = p_mt.make_scratch(tail_s, CHEETAH_OP_ENCODE | CHEETAH_OP_RECOVER);

                cheetah::AlignedBuffer ref_b(320u * tail_s), wrk_b(320u * tail_s);
                std::vector<const void*> dp16(256u);
                std::vector<void*> pp_sc(64u), pp_mt(64u), sh16(320u);
                for (uint32_t i = 0u; i < 256u; ++i) {
                    uint8_t* p = ref_b.data() + static_cast<size_t>(i) * tail_s;
                    for (size_t b = 0u; b < tail_s; ++b) {
                        p[b] = static_cast<uint8_t>((i * 41u + b * 17u + req_t) & 0xFFu);
                    }
                    dp16[i] = p;
                }
                for (uint32_t r = 0u; r < 64u; ++r) {
                    pp_sc[r] = ref_b.data() + static_cast<size_t>(256u + r) * tail_s;
                    pp_mt[r] = wrk_b.data() + static_cast<size_t>(256u + r) * tail_s;
                    std::memset(pp_mt[r], 0xEE, tail_s);
                }
                CHECK(p_sc.encode(tail_s, dp16.data(), pp_sc.data(), sc_sc) == CHEETAH_SUCCESS);
                CHECK(p_mt.encode(tail_s, dp16.data(), pp_mt.data(), sc_mt) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(wrk_b.data() + 256u * tail_s, ref_b.data() + 256u * tail_s, 64u * tail_s) == 0);

                std::memcpy(wrk_b.data(), ref_b.data(), 320u * tail_s);
                std::vector<uint8_t> er16(320u, 0u);
                for (uint32_t i = 0u; i < 320u; ++i) sh16[i] = wrk_b.data() + static_cast<size_t>(i) * tail_s;
                for (uint32_t e = 0u; e < 12u; ++e) {
                    const uint32_t idx = (e * 23u + req_t) % 320u;
                    er16[idx] = 1u;
                    std::memset(sh16[idx], 0x5A, tail_s);
                }
                CHECK(p_mt.recover(tail_s, sh16.data(), er16.data(), sc_mt, CHEETAH_RECOVER_ALL) == CHEETAH_SUCCESS);
                CHECK(std::memcmp(wrk_b.data(), ref_b.data(), 320u * tail_s) == 0);
            }
        }
    }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    {
        const std::tuple<uint32_t, uint32_t, size_t, uint32_t> mt_cases[] = {
            {48u, 16u, 4096u, 3u},
            {48u, 16u, 4159u, 3u},
            {128u, 32u, 1408u, 5u},
            {128u, 32u, 1471u, 5u},
            {192u, 64u, 4096u, 7u},
            {192u, 64u, 4221u, 7u},
            {64u, 16u, 1408u, 7u},
        };
        for (const auto& [K, R, S, leg_t] : mt_cases) {
            const uint32_t eff_t = std::max<uint32_t>(1u, std::min<uint32_t>(leg_t, avail_cpus));
            PinnedThreadPool case_pool(static_cast<int>(eff_t), PinningPolicy::PhysicalPackedByCcd,
                                       &eff_topo, false);
            const uint32_t N = K + R;
            ScheduleConfig sc_ref =
                make_default_regime1_config(N, K, StageRadix::Radix8,
                                            ParallelStrategy::SingleThread, 1u, 4096u);
            auto ref_c = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
            CHECK(ref_c != nullptr);

            const ParallelStrategy mt_strat =
                (eff_t > 1u) ? ParallelStrategy::ShardChunkParallel : ParallelStrategy::SingleThread;
            ScheduleConfig sc_mt =
                make_default_regime1_config(N, K, StageRadix::Radix8, mt_strat, eff_t, 4096u);

            std::vector<std::unique_ptr<IErasureCodec>> codecs;
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
                codecs.push_back(make_regime1_codec(sc_mt));
            }
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
                codecs.push_back(make_regime1_codec_avx512(sc_mt));
            }
# endif
            if (codecs.empty()) continue;

            cheetah::AlignedBuffer ref_buf(static_cast<size_t>(N) * S);
            cheetah::AlignedBuffer work_buf(static_cast<size_t>(N) * S);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pp(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref_buf.data() + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((i * 29u + b * 13u + 7u) & 0xFFu);
                }
                dp[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) pp[r] = ref_buf.data() + static_cast<size_t>(K + r) * S;
            CodecWorkspace rws = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pp.data(), S, rws, nullptr) == CodecStatus::Ok);

            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t e = 0u; e < R; ++e) mask[(e * 3u) % N] = 1u;

            PinnedThreadPool* const use_pool = (eff_t > 1u) ? &case_pool : nullptr;
            for (auto& c : codecs) {
                const size_t req_ws = c->workspace_bytes(S);
                CodecWorkspace ws;
                ws.ensure(req_ws, false, false);
                std::vector<uint8_t*> wp(R);
                for (uint32_t r = 0u; r < R; ++r) {
                    wp[r] = work_buf.data() + static_cast<size_t>(K + r) * S;
                    std::memset(wp[r], 0xCC, S);
                }
                CHECK(c->encode(dp.data(), wp.data(), S, ws, use_pool) == CodecStatus::Ok);
                for (uint32_t r = 0u; r < R; ++r) {
                    CHECK(std::memcmp(wp[r], pp[r], S) == 0);
                }
                std::memcpy(work_buf.data(), ref_buf.data(), static_cast<size_t>(N) * S);
                std::vector<uint8_t*> sh(N);
                for (uint32_t i = 0u; i < N; ++i) {
                    sh[i] = work_buf.data() + static_cast<size_t>(i) * S;
                    if (mask[i]) std::memset(sh[i], 0xA5, S);
                }
                CHECK(c->decode(sh.data(), mask.data(), S, ws, use_pool,
                                DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                CHECK(std::memcmp(work_buf.data(), ref_buf.data(), static_cast<size_t>(N) * S) == 0);
            }
        }
    }

    // 3. Regime 1 hoisted bary_accum_8 one-shot & PreparedRepairPlan (`16+16`, ed in {8, 9, 10, 12}).
    {
        const uint32_t K = 16u, R = 16u, N = 32u;
        const size_t sizes[] = {64u, 1408u, 4096u};
        const uint32_t eds[] = {8u, 9u, 10u, 12u};
        ScheduleConfig sc =
            make_default_regime1_config(N, K, StageRadix::Radix8,
                                        ParallelStrategy::SingleThread, 1u, 4096u);
        std::vector<std::unique_ptr<IErasureCodec>> codecs;
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
            codecs.push_back(make_regime1_codec(sc));
        }
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
            codecs.push_back(make_regime1_codec_avx512(sc));
        }
# endif
        for (size_t S : sizes) {
            cheetah::AlignedBuffer ref_buf(static_cast<size_t>(N) * S);
            cheetah::AlignedBuffer work_buf(static_cast<size_t>(N) * S);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pp(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref_buf.data() + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((i * 53u + b * 11u + 3u) & 0xFFu);
                }
                dp[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) pp[r] = ref_buf.data() + static_cast<size_t>(K + r) * S;
            auto ref_c = portable::make_portable_codec(sc, CHEETAH_ISA_SCALAR);
            CHECK(ref_c != nullptr);
            CodecWorkspace rws = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pp.data(), S, rws, nullptr) == CodecStatus::Ok);

            for (auto& c : codecs) {
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                for (uint32_t ed : eds) {
                    std::vector<uint8_t> mask(N, 0u);
                    for (uint32_t i = 0u; i < ed; ++i) mask[(i * 3u + 1u) % K] = 1u;
                    const uint32_t ep = R - ed;
                    for (uint32_t r = 0u; r < ep; ++r) mask[K + ((r * 2u + 1u) % R)] = 1u;
                    for (DecodeMode mode : {DecodeMode::RecoverDataOnly, DecodeMode::RecoverAllErased}) {
                        std::memcpy(work_buf.data(), ref_buf.data(), static_cast<size_t>(N) * S);
                        std::vector<uint8_t*> sh(N);
                        for (uint32_t i = 0u; i < N; ++i) {
                            sh[i] = work_buf.data() + static_cast<size_t>(i) * S;
                            if (mask[i]) std::memset(sh[i], 0x5E, S);
                        }
                        CHECK(c->decode(sh.data(), mask.data(), S, ws, nullptr, mode) ==
                              CodecStatus::Ok);
                        for (uint32_t i = 0u; i < N; ++i) {
                            if (i < K || mode == DecodeMode::RecoverAllErased) {
                                CHECK(std::memcmp(sh[i], ref_buf.data() + static_cast<size_t>(i) * S,
                                                  S) == 0);
                            }
                        }

                        PreparedRepairPlan plan{};
                        CHECK(c->prepare_repair_plan(mask.data(), mode, plan) == CodecStatus::Ok);
                        CHECK(plan.desc.strategy == RepairStrategy::ScaledCauchy);
                        const size_t pws_sz = c->prepared_repair_workspace_bytes(plan, S);
                        CodecWorkspace pws;
                        if (pws_sz > 0u) pws.ensure(pws_sz, false, false);
                        std::memcpy(work_buf.data(), ref_buf.data(), static_cast<size_t>(N) * S);
                        for (uint32_t i = 0u; i < N; ++i) {
                            if (mask[i]) std::memset(sh[i], 0x7B, S);
                        }
                        CHECK(c->execute_repair_plan(plan, sh.data(), S, pws, nullptr) ==
                              CodecStatus::Ok);
                        for (uint32_t i = 0u; i < N; ++i) {
                            if (i < K || mode == DecodeMode::RecoverAllErased) {
                                CHECK(std::memcmp(sh[i], ref_buf.data() + static_cast<size_t>(i) * S,
                                                  S) == 0);
                            }
                        }
                    }
                }
            }
        }
    }

    // 4. Regime 0 DirectGF256 single-pass NT + aliased packed NT (64 KiB pitch so S=65600
    //    hits matmul_ptrs_l2_aliased + <512B tail, and R=73 hits g>=kHoistGroups8 + rem_col
    //    + single/multi-jb across AVX2+GFNI and AVX-512+GFNI).
    {
        const uint32_t pool_t = std::min<uint32_t>(avail_cpus, 8u);
        PinnedThreadPool pool(static_cast<int>(pool_t), PinningPolicy::PhysicalPackedByCcd,
                              &eff_topo, false);
        const std::tuple<uint32_t, uint32_t, size_t> direct_cases[] = {
            {10u, 4u, 65536u},
            {16u, 4u, 65536u},
            {16u, 4u, 65600u},
            {16u, 4u, 262208u},
            {16u, 12u, 65536u},  // aliased_packed_{512,avx2} with nt_store=true & rem_dst=4
            {16u, 12u, 65600u},  // aliased_packed_{512,avx2} (pitch=128KiB) nt_store=true & <512B tail
            {16u, 73u, 65536u},  // aliased_packed_{512,avx2} g>=kHoistGroups8 + rem_col (rem_dst=1) + NT
            {25u, 73u, 65536u},  // aliased_packed_{512,avx2} g>=kHoistGroups8 + rem_col + multi-jb (K>24)
            {16u, 73u, 65600u},  // aliased_packed_{512,avx2} g>=kHoistGroups8 + rem_col + <512B tail + NT
        };
        for (const auto& [K, R, S] : direct_cases) {
            const uint32_t N = K + R;
            const size_t pitch = (S + size_t{65535u}) & ~size_t{65535u};
            ScheduleConfig sc_ref{};
            sc_ref.family = CodecFamily::Regime0_AffineGFNI;
            sc_ref.N = N;
            sc_ref.K = K;
            sc_ref.M = R;
            sc_ref.symbol_bits = 8u;
            sc_ref.chunk_bytes = 4096u;
            sc_ref.num_threads = 1u;
            sc_ref.parallel_strategy = ParallelStrategy::SingleThread;
            auto ref_c = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
            CHECK(ref_c != nullptr);

            std::vector<std::unique_ptr<IErasureCodec>> codecs;
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
                codecs.push_back(std::make_unique<Regime0DirectGF256>(N, K, 4096u));
            }
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
                codecs.push_back(make_regime0_direct_gf256_avx512(N, K, 4096u));
            }
# endif
            if (codecs.empty()) continue;

            cheetah::AlignedBuffer ref_buf(static_cast<size_t>(N) * pitch);
            cheetah::AlignedBuffer work_buf(static_cast<size_t>(N) * pitch);
            std::memset(ref_buf.data(), 0xDD, static_cast<size_t>(N) * pitch);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pp(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref_buf.data() + static_cast<size_t>(i) * pitch;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((i * 37u + b * 17u + 19u) & 0xFFu);
                }
                dp[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                pp[r] = ref_buf.data() + static_cast<size_t>(K + r) * pitch;
            }
            CodecWorkspace rws = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pp.data(), S, rws, nullptr) == CodecStatus::Ok);

            std::vector<uint8_t> mask(N, 0u);
            for (uint32_t e = 0u; e < std::min<uint32_t>(4u, R); ++e) mask[e * 3u] = 1u;
            if (R >= 73u) {
                mask[K] = 1u;
                mask[K + R - 1u] = 1u;
            }

            for (auto& c : codecs) {
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                for (PinnedThreadPool* tp : {static_cast<PinnedThreadPool*>(nullptr), &pool}) {
                    std::memset(work_buf.data(), 0xDD, static_cast<size_t>(N) * pitch);
                    std::vector<uint8_t*> wp(R);
                    for (uint32_t r = 0u; r < R; ++r) {
                        wp[r] = work_buf.data() + static_cast<size_t>(K + r) * pitch;
                        std::memset(wp[r], 0xEE, S);
                    }
                    CHECK(c->encode(dp.data(), wp.data(), S, ws, tp) == CodecStatus::Ok);
                    for (uint32_t r = 0u; r < R; ++r) {
                        CHECK(std::memcmp(wp[r], pp[r], S) == 0);
                        for (size_t pad = S; pad < pitch; ++pad) CHECK(wp[r][pad] == 0xDDu);
                    }
                    std::memcpy(work_buf.data(), ref_buf.data(), static_cast<size_t>(N) * pitch);
                    std::vector<uint8_t*> sh(N);
                    for (uint32_t i = 0u; i < N; ++i) {
                        sh[i] = work_buf.data() + static_cast<size_t>(i) * pitch;
                        if (mask[i]) std::memset(sh[i], 0x6B, S);
                    }
                    CHECK(c->decode(sh.data(), mask.data(), S, ws, tp,
                                    DecodeMode::RecoverAllErased) == CodecStatus::Ok);
                    for (uint32_t i = 0u; i < N; ++i) {
                        CHECK(std::memcmp(sh[i], ref_buf.data() + static_cast<size_t>(i) * pitch,
                                          S) == 0);
                        for (size_t pad = S; pad < pitch; ++pad) CHECK(sh[i][pad] == 0xDDu);
                    }
                }
            }
        }
    }
#else
    (void)eff_topo;
    (void)avail_cpus;
#endif

    std::printf("[PASS] Cycle-1 Regime1 MT clamp/bary_accum_8 & Regime0 direct/packed NT\n");
}

void test_cycle2_t16_dual_acc_stack_slab_and_ccd_caps(const cheetah_core::HardwareTopology& eff_topo,
                                                      uint32_t avail_cpus) {
    using namespace cheetah_core;

    // 1. Regime 1 AUTO thread cap keeps <= 2 MiB L3-warm stripes on a single CCD.
    {
        uint32_t max_ccd_cores =
            static_cast<uint32_t>(std::max<int>(1, eff_topo.num_physical_cores));
        if (!eff_topo.ccds.empty()) {
            size_t best = 1u;
            for (const auto& ccd : eff_topo.ccds) {
                best = std::max(best, ccd.physical_core_indices.size());
            }
            max_ccd_cores = static_cast<uint32_t>(best);
        }
        const std::tuple<uint32_t, uint32_t, size_t> auto_cases[] = {
            {48u, 16u, 4096u},
            {64u, 16u, 1408u},
            {96u, 32u, 4096u},
            {128u, 32u, 1408u},
            {192u, 64u, 4096u},
            {64u, 64u, 4096u},
            {200u, 50u, 1408u},
        };
        for (const auto& [K, R, S] : auto_cases) {
            CheetahOptions opts = cheetah_options_default();
            opts.engine = CHEETAH_ENGINE_GF256_LCH;
            opts.num_threads = 0u;
            CheetahPlan* plan = nullptr;
            opts.hint_shard_bytes = static_cast<uint32_t>(S);
            CHECK(cheetah_plan_create(K, R, &opts, &plan) == CHEETAH_SUCCESS);
            CHECK(plan != nullptr);
            CHECK(cheetah_plan_num_threads(plan) <= max_ccd_cores);
            cheetah_plan_destroy(plan);
        }
    }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    // 2. Algebraic Stage-3 Dual-Acc T=16 encoder + verify_fused across AVX2+GFNI & AVX-512+GFNI
    //    vs Scalar golden reference: full/partial blocks, M < 16, cold NT (S>=64K), odd tail S=65600,
    //    null-data encode_slice_zero_null, and single-bit mismatch detection in low/high parity halves.
    {
        const uint32_t pool_t = std::min<uint32_t>(avail_cpus, 8u);
        PinnedThreadPool pool(static_cast<int>(pool_t), PinningPolicy::PhysicalPackedByCcd,
                              &eff_topo, false);
        const std::tuple<uint32_t, uint32_t, size_t> t16_cases[] = {
            {64u, 16u, 64u},
            {64u, 16u, 192u},
            {64u, 16u, 1408u},
            {64u, 16u, 4096u},
            {64u, 16u, 65536u},
            {64u, 16u, 65600u},
            {64u, 12u, 4096u},   // M < 16 (partial hi parity group)
            {19u, 15u, 4096u},   // K % 16 == 3 (partial last block <= 8)
            {27u, 11u, 4096u},   // K % 16 == 11 (partial last block in 9..15)
            {16u, 9u, 65536u},   // single block + M == 9 + cold NT
        };
        for (const auto& [K, R, S] : t16_cases) {
            const uint32_t N = K + R;
            ScheduleConfig sc_ref = make_default_regime1_config(
                N, K, StageRadix::Radix8, ParallelStrategy::SingleThread, 1u, 4096u);
            auto ref_c = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
            CHECK(ref_c != nullptr);

            ScheduleConfig sc_mt = make_default_regime1_config(
                N, K, StageRadix::Radix8, ParallelStrategy::ShardChunkParallel, pool_t, 4096u);
            std::vector<std::unique_ptr<IErasureCodec>> codecs;
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
                codecs.push_back(make_regime1_codec(sc_mt));
            }
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
                codecs.push_back(make_regime1_codec_avx512(sc_mt));
            }
# endif
            if (codecs.empty()) continue;

            cheetah::AlignedBuffer ref_buf(static_cast<size_t>(N) * S);
            cheetah::AlignedBuffer work_buf(static_cast<size_t>(N) * S);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pp(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref_buf.data() + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((i * 41u + b * 19u + 5u) & 0xFFu);
                }
                dp[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                pp[r] = ref_buf.data() + static_cast<size_t>(K + r) * S;
            }
            CodecWorkspace rws = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pp.data(), S, rws, nullptr) == CodecStatus::Ok);

            // Reference with sparse null data shards (tests AllValid=false in dual_acc & r8_inv).
            std::vector<const void*> dp_null(K);
            for (uint32_t i = 0u; i < K; ++i) {
                dp_null[i] = ((i % 5u) == 0u) ? nullptr : static_cast<const void*>(dp[i]);
            }
            cheetah::AlignedBuffer null_ref_p(static_cast<size_t>(R) * S);
            cheetah::AlignedBuffer null_work_p(static_cast<size_t>(R) * S);
            std::vector<uint8_t*> null_ref_ptrs(R);
            std::vector<uint8_t*> null_work_ptrs(R);
            for (uint32_t r = 0u; r < R; ++r) {
                null_ref_ptrs[r] = null_ref_p.data() + static_cast<size_t>(r) * S;
                null_work_ptrs[r] = null_work_p.data() + static_cast<size_t>(r) * S;
            }
            CHECK(ref_c->encode_slice_zero_null(dp_null.data(), 0u, null_ref_ptrs.data(), S, rws,
                                                nullptr) == CodecStatus::Ok);

            for (auto& c : codecs) {
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                for (PinnedThreadPool* tp : {static_cast<PinnedThreadPool*>(nullptr), &pool}) {
                    std::vector<uint8_t*> wp(R);
                    std::vector<const void*> d_v(K);
                    std::vector<const void*> p_v(R);
                    for (uint32_t i = 0u; i < K; ++i) d_v[i] = dp[i];
                    for (uint32_t r = 0u; r < R; ++r) {
                        wp[r] = work_buf.data() + static_cast<size_t>(K + r) * S;
                        std::memset(wp[r], 0xB7, S);
                        p_v[r] = wp[r];
                    }
                    CHECK(c->encode(dp.data(), wp.data(), S, ws, tp) == CodecStatus::Ok);
                    for (uint32_t r = 0u; r < R; ++r) {
                        CHECK(std::memcmp(wp[r], pp[r], S) == 0);
                    }
                    bool match = false;
                    CHECK(c->verify_fused(d_v.data(), p_v.data(), S, ws, match, tp) ==
                          CodecStatus::Ok);
                    CHECK(match);

                    // Corrupt low parity half (r=0) and high parity half (r=R-1 >= 8).
                    for (uint32_t bad_r : {uint32_t{0u}, R - 1u}) {
                        wp[bad_r][S - 1u] ^= 0x04u;
                        match = true;
                        CHECK(c->verify_fused(d_v.data(), p_v.data(), S, ws, match, tp) ==
                              CodecStatus::Ok);
                        CHECK(!match);
                        wp[bad_r][S - 1u] ^= 0x04u;
                    }

                    // Null-data encode_slice_zero_null parity.
                    std::memset(null_work_p.data(), 0xEE, static_cast<size_t>(R) * S);
                    CHECK(c->encode_slice_zero_null(dp_null.data(), 0u, null_work_ptrs.data(), S,
                                                    ws, tp) == CodecStatus::Ok);
                    CHECK(std::memcmp(null_work_p.data(), null_ref_p.data(),
                                      static_cast<size_t>(R) * S) == 0);
                }
            }
        }
    }

    // 3. Even sub-tiling on odd 7T & clamped-WS L1D stack-slab across 200+50 spillover + 64+64 MidRate.
    {
        const uint32_t odd_t = std::min<uint32_t>(avail_cpus, 7u);
        PinnedThreadPool odd_pool(static_cast<int>(odd_t), PinningPolicy::PhysicalPackedByCcd,
                                  &eff_topo, false);
        const std::tuple<uint32_t, uint32_t, size_t> cases[] = {
            {200u, 50u, 1408u},
            {200u, 50u, 4096u},
            {200u, 50u, 65536u},
            {64u, 64u, 4096u},
        };
        for (const auto& [K, R, S] : cases) {
            const uint32_t N = K + R;
            ScheduleConfig sc_ref = make_default_regime1_config(
                N, K, StageRadix::Radix8, ParallelStrategy::SingleThread, 1u, 4096u);
            auto ref_c = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
            CHECK(ref_c != nullptr);

            ScheduleConfig sc_mt = make_default_regime1_config(
                N, K, StageRadix::Radix8, ParallelStrategy::ShardChunkParallel, odd_t, 4096u);

            std::vector<std::unique_ptr<IErasureCodec>> codecs;
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
                codecs.push_back(make_regime1_codec(sc_mt));
            }
# if defined(CHEETAH_HAS_AVX512_GFNI)
            if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
                codecs.push_back(make_regime1_codec_avx512(sc_mt));
            }
# endif
            if (codecs.empty()) continue;

            cheetah::AlignedBuffer ref_buf(static_cast<size_t>(N) * S);
            cheetah::AlignedBuffer work_buf(static_cast<size_t>(N) * S);
            std::vector<const uint8_t*> dp(K);
            std::vector<uint8_t*> pp(R);
            for (uint32_t i = 0u; i < K; ++i) {
                uint8_t* p = ref_buf.data() + static_cast<size_t>(i) * S;
                for (size_t b = 0u; b < S; ++b) {
                    p[b] = static_cast<uint8_t>((i * 17u + b * 23u + 11u) & 0xFFu);
                }
                dp[i] = p;
            }
            for (uint32_t r = 0u; r < R; ++r) {
                pp[r] = ref_buf.data() + static_cast<size_t>(K + r) * S;
            }
            CodecWorkspace rws = make_workspace(*ref_c, S, false, false);
            CHECK(ref_c->encode(dp.data(), pp.data(), S, rws, nullptr) == CodecStatus::Ok);

            for (auto& c : codecs) {
                CodecWorkspace ws = make_workspace(*c, S, false, false);
                std::vector<uint8_t*> wp(R);
                std::vector<const void*> d_v(K);
                std::vector<const void*> p_v(R);
                for (uint32_t i = 0u; i < K; ++i) d_v[i] = dp[i];
                for (uint32_t r = 0u; r < R; ++r) {
                    wp[r] = work_buf.data() + static_cast<size_t>(K + r) * S;
                    std::memset(wp[r], 0x93, S);
                    p_v[r] = wp[r];
                }
                CHECK(c->encode(dp.data(), wp.data(), S, ws, &odd_pool) == CodecStatus::Ok);
                for (uint32_t r = 0u; r < R; ++r) {
                    CHECK(std::memcmp(wp[r], pp[r], S) == 0);
                }
                bool match = false;
                CHECK(c->verify_fused(d_v.data(), p_v.data(), S, ws, match, &odd_pool) ==
                      CodecStatus::Ok);
                CHECK(match);
            }
        }
    }

    // 4. Regime0DirectGF256::encode_slice_zero_null CCD-capped parity on 10+4 @ 64K (1T vs MT).
    {
        const uint32_t K = 10u, R = 4u, N = 14u;
        const size_t S = 65536u;
        const uint32_t pool_t = std::min<uint32_t>(avail_cpus, 8u);
        PinnedThreadPool pool(static_cast<int>(pool_t), PinningPolicy::PhysicalPackedByCcd,
                              &eff_topo, false);
        cheetah::AlignedBuffer data_buf(static_cast<size_t>(K) * S);
        std::vector<const void*> d_null(K);
        for (uint32_t i = 0u; i < K; ++i) {
            uint8_t* p = data_buf.data() + static_cast<size_t>(i) * S;
            for (size_t b = 0u; b < S; ++b) {
                p[b] = static_cast<uint8_t>((i * 31u + b * 7u + 13u) & 0xFFu);
            }
            d_null[i] = (i == 2u || i == 7u) ? nullptr : static_cast<const void*>(p);
        }
        ScheduleConfig sc_ref{};
        sc_ref.family = CodecFamily::Regime0_AffineGFNI;
        sc_ref.N = N;
        sc_ref.K = K;
        sc_ref.M = R;
        sc_ref.symbol_bits = 8u;
        sc_ref.chunk_bytes = 4096u;
        auto ref_c = portable::make_portable_codec(sc_ref, CHEETAH_ISA_SCALAR);
        CHECK(ref_c != nullptr);
        CodecWorkspace rws = make_workspace(*ref_c, S, false, false);
        cheetah::AlignedBuffer ref_p(static_cast<size_t>(R) * S);
        cheetah::AlignedBuffer out_p(static_cast<size_t>(R) * S);
        std::vector<uint8_t*> ref_pp(R), out_pp(R);
        for (uint32_t r = 0u; r < R; ++r) {
            ref_pp[r] = ref_p.data() + static_cast<size_t>(r) * S;
            out_pp[r] = out_p.data() + static_cast<size_t>(r) * S;
        }
        CHECK(ref_c->encode_slice_zero_null(d_null.data(), 0u, ref_pp.data(), S, rws, nullptr) ==
              CodecStatus::Ok);

        std::vector<std::unique_ptr<IErasureCodec>> codecs;
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI)) {
            codecs.push_back(std::make_unique<Regime0DirectGF256>(N, K, 4096u));
        }
# if defined(CHEETAH_HAS_AVX512_GFNI)
        if (cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI)) {
            codecs.push_back(make_regime0_direct_gf256_avx512(N, K, 4096u));
        }
# endif
        for (auto& c : codecs) {
            CodecWorkspace ws = make_workspace(*c, S, false, false);
            std::memset(out_p.data(), 0x55, static_cast<size_t>(R) * S);
            CHECK(c->encode_slice_zero_null(d_null.data(), 0u, out_pp.data(), S, ws, &pool) ==
                  CodecStatus::Ok);
            CHECK(std::memcmp(out_p.data(), ref_p.data(), static_cast<size_t>(R) * S) == 0);
        }
    }
#else
    (void)avail_cpus;
#endif

    std::printf("[PASS] Cycle-2 T=16 dual-acc, clamped stack-slab/7T sub-tiling & CCD caps\n");
}

}  // namespace


static uint16_t track_d_read_sym16(const uint8_t* base, size_t total_len, size_t sym_idx,
                                   bool planar_altmap) noexcept {
    if (!planar_altmap) {
        return static_cast<uint16_t>(base[2u * sym_idx]) |
               (static_cast<uint16_t>(base[2u * sym_idx + 1u]) << 8u);
    }
    const size_t blk_sym = (sym_idx >> 5u) << 5u;
    const size_t blk_off = blk_sym * 2u;
    const size_t rem_bytes = total_len - blk_off;
    const size_t h = (rem_bytes >= 64u) ? 32u : (rem_bytes >> 1u);
    const size_t lane = sym_idx - blk_sym;
    return static_cast<uint16_t>(base[blk_off + lane]) |
           (static_cast<uint16_t>(base[blk_off + h + lane]) << 8u);
}

static void track_d_write_sym16(uint8_t* base, size_t total_len, size_t sym_idx,
                                uint16_t val, bool planar_altmap, bool xor_acc) noexcept {
    const uint8_t lo = static_cast<uint8_t>(val & 0xFFu);
    const uint8_t hi = static_cast<uint8_t>(val >> 8u);
    if (!planar_altmap) {
        if (xor_acc) {
            base[2u * sym_idx] ^= lo;
            base[2u * sym_idx + 1u] ^= hi;
        } else {
            base[2u * sym_idx] = lo;
            base[2u * sym_idx + 1u] = hi;
        }
        return;
    }
    const size_t blk_sym = (sym_idx >> 5u) << 5u;
    const size_t blk_off = blk_sym * 2u;
    const size_t rem_bytes = total_len - blk_off;
    const size_t h = (rem_bytes >= 64u) ? 32u : (rem_bytes >> 1u);
    const size_t lane = sym_idx - blk_sym;
    if (xor_acc) {
        base[blk_off + lane] ^= lo;
        base[blk_off + h + lane] ^= hi;
    } else {
        base[blk_off + lane] = lo;
        base[blk_off + h + lane] = hi;
    }
}

static void track_d_scalar_oracle_gf16_matmul(uint8_t* const* dsts,
                                              uint32_t num_dst,
                                              size_t dst_offset,
                                              const uint8_t* const* srcs,
                                              uint32_t num_src,
                                              size_t src_offset,
                                              const uint16_t* row_major_mat,
                                              uint8_t alpha,
                                              size_t len,
                                              bool src_planar,
                                              bool dst_planar,
                                              bool xor_acc) noexcept {
    CHECK((len & 1u) == 0u);
    const size_t num_syms = len >> 1u;
    for (uint32_t r = 0u; r < num_dst; ++r) {
        uint8_t* dp = dsts[r] + dst_offset;
        const uint16_t* mrow = row_major_mat + static_cast<size_t>(r) * num_src;
        for (size_t s = 0u; s < num_syms; ++s) {
            uint16_t acc = 0u;
            for (uint32_t j = 0u; j < num_src; ++j) {
                const uint16_t x = track_d_read_sym16(srcs[j] + src_offset, len, s, src_planar);
                acc ^= cheetah_core::tower_mul(mrow[j], x, alpha);
            }
            track_d_write_sym16(dp, len, s, acc, dst_planar, xor_acc);
        }
    }
}

void test_track_d_deferred_alpha_splithalf_and_vtbl3ac_oracle() {
    using namespace cheetah_core;

    uint64_t rng = 0xD020CAFE12345678ULL;
    auto next_u64 = [&]() noexcept -> uint64_t {
        rng ^= rng << 13u;
        rng ^= rng >> 7u;
        rng ^= rng << 17u;
        return rng;
    };

    const uint8_t test_alphas[] = {
        kDefaultTowerAlpha,
        kValidTowerAlphas[0],
        kValidTowerAlphas[37],
        kValidTowerAlphas[127],
    };
    for (uint8_t a : test_alphas) {
        CHECK(gf65536_is_valid_alpha(a));
    }

    std::vector<size_t> tail_and_edge_lens;
    for (size_t eb = 2u; eb <= 62u; eb += 2u) tail_and_edge_lens.push_back(eb);
    for (size_t eb : {size_t{64}, size_t{66}, size_t{94}, size_t{126}, size_t{128}, size_t{130},
                      size_t{190}, size_t{192}, size_t{194}, size_t{254}, size_t{256}, size_t{258},
                      size_t{514}, size_t{1090}}) {
        tail_and_edge_lens.push_back(eb);
    }

#if defined(CHEETAH_HAS_X86_SIMD) && (defined(__x86_64__) || defined(_M_X64))
    const bool has_avx2_gfni = cheetah_internal::isa_is_available(CHEETAH_ISA_AVX2_GFNI);
# if defined(CHEETAH_HAS_AVX512_GFNI)
    const bool has_avx512_gfni = cheetah_internal::isa_is_available(CHEETAH_ISA_AVX512_GFNI);
# else
    const bool has_avx512_gfni = false;
# endif
    if (has_avx2_gfni || has_avx512_gfni) {
        struct DimCase { uint32_t R; uint32_t K; };
        const DimCase dims[] = {
            {1u, 1u}, {2u, 3u}, {3u, 7u}, {4u, 16u}, {4u, 33u},
            {5u, 17u}, {6u, 17u}, {7u, 9u}, {8u, 17u}, {9u, 33u}, {13u, 19u}, {16u, 17u},
        };
        for (uint8_t alpha : test_alphas) {
            for (const auto& dc : dims) {
                for (int planar_i = 0; planar_i < 2; ++planar_i) {
                    const bool planar = (planar_i != 0);
                    for (int r0_i = 0; r0_i < 2; ++r0_i) {
                        for (int c0_i = 0; c0_i < 2; ++c0_i) {
                            const bool r0_ones = (r0_i != 0);
                            const bool c0_ones = (c0_i != 0);
                            std::vector<uint16_t> mat(static_cast<size_t>(dc.R) * dc.K);
                            for (uint32_t r = 0u; r < dc.R; ++r) {
                                for (uint32_t j = 0u; j < dc.K; ++j) {
                                    uint16_t w = static_cast<uint16_t>(next_u64());
                                    if (r0_ones && r == 0u) w = 1u;
                                    if (c0_ones && j == 0u) w = 1u;
                                    mat[static_cast<size_t>(r) * dc.K + j] = w;
                                }
                            }
                            for (size_t idx_l = 0u; idx_l < tail_and_edge_lens.size(); ++idx_l) {
                                const size_t len = tail_and_edge_lens[idx_l];
                                if (dc.R > 6u && len < 64u && (len % 14u) != 2u && len != 62u) continue;
                                if (alpha != kDefaultTowerAlpha && len < 64u && len != 2u && len != 30u && len != 62u) continue;

                                const size_t off = ((idx_l & 1u) != 0u) ? 2u : 0u;
                                const bool nt_req = ((idx_l & 3u) == 0u);
                                const size_t pitch = ((off + len + 127u) & ~size_t{63u});
                                cheetah::AlignedBuffer src_arena(static_cast<size_t>(dc.K) * pitch);
                                cheetah::AlignedBuffer ref_arena(static_cast<size_t>(dc.R) * pitch);
                                cheetah::AlignedBuffer got_arena(static_cast<size_t>(dc.R) * pitch);
                                for (size_t b = 0u; b < src_arena.size(); ++b) {
                                    src_arena.data()[b] = static_cast<uint8_t>(next_u64());
                                }
                                std::memset(ref_arena.data(), 0xA5, ref_arena.size());
                                std::vector<const uint8_t*> sptrs(dc.K);
                                std::vector<uint8_t*> rptrs(dc.R), gptrs(dc.R);
                                for (uint32_t j = 0u; j < dc.K; ++j) sptrs[j] = src_arena.data() + static_cast<size_t>(j) * pitch;
                                for (uint32_t r = 0u; r < dc.R; ++r) {
                                    rptrs[r] = ref_arena.data() + static_cast<size_t>(r) * pitch;
                                    gptrs[r] = got_arena.data() + static_cast<size_t>(r) * pitch;
                                }

                                track_d_scalar_oracle_gf16_matmul(
                                    rptrs.data(), dc.R, off, sptrs.data(), dc.K, off,
                                    mat.data(), alpha, len, planar, planar, /*xor_acc=*/false);

                                if (has_avx2_gfni) {
                                    std::memset(got_arena.data(), 0xA5, got_arena.size());
                                    r0_gfni::gf65536_matmul_dispatch_range(
                                        gptrs.data(), dc.R, sptrs.data(), dc.K, mat.data(), alpha,
                                        off, len, planar, 0u, r0_ones, c0_ones, nt_req);
                                    CHECK(std::memcmp(got_arena.data(), ref_arena.data(), ref_arena.size()) == 0);
                                }
# if defined(CHEETAH_HAS_AVX512_GFNI)
                                if (has_avx512_gfni) {
                                    std::memset(got_arena.data(), 0xA5, got_arena.size());
                                    r0_avx512_gfni::gf65536_matmul_dispatch_range(
                                        gptrs.data(), dc.R, sptrs.data(), dc.K, mat.data(), alpha,
                                        off, len, planar, 0u, r0_ones, c0_ones, nt_req);
                                    if (std::memcmp(got_arena.data(), ref_arena.data(), ref_arena.size()) != 0) {
                                        for (size_t bi = 0u; bi < ref_arena.size(); ++bi) {
                                            if (got_arena.data()[bi] != ref_arena.data()[bi]) {
                                                std::fprintf(stderr,
                                                    "AVX512_GFNI MISMATCH: alpha=0x%02x R=%u K=%u len=%zu off=%zu planar=%d r0=%d c0=%d nt=%d row=%zu byte=%zu got=0x%02x ref=0x%02x\n",
                                                    alpha, dc.R, dc.K, len, off, int(planar), int(r0_ones), int(c0_ones), int(nt_req),
                                                    bi / pitch, bi % pitch, got_arena.data()[bi], ref_arena.data()[bi]);
                                                break;
                                            }
                                        }
                                        CHECK(false);
                                    }
                                }
# endif
                            }
                        }
                    }
                }
            }
        }

        // 1B. 64 KiB-strided L2-aliased source pointers (exercising gf65536_matmul_aliased_packed_512 / _avx2)
        {
            const uint32_t R = 11u, K = 18u;
            const size_t pitch = 65536u;
            const size_t len = 1090u;
            cheetah::AlignedBuffer src_aliased(static_cast<size_t>(K) * pitch);
            for (size_t b = 0u; b < src_aliased.size(); ++b) src_aliased.data()[b] = static_cast<uint8_t>(next_u64());
            std::vector<const uint8_t*> sptrs(K);
            for (uint32_t j = 0u; j < K; ++j) sptrs[j] = src_aliased.data() + static_cast<size_t>(j) * pitch;

            for (uint8_t alpha : {kDefaultTowerAlpha, kValidTowerAlphas[37]}) {
                for (bool planar : {true, false}) {
                    std::vector<uint16_t> mat(static_cast<size_t>(R) * K);
                    for (size_t i = 0u; i < mat.size(); ++i) mat[i] = static_cast<uint16_t>(next_u64());
                    for (uint32_t j = 0u; j < K; ++j) mat[j] = 1u;
                    for (uint32_t r = 0u; r < R; ++r) mat[static_cast<size_t>(r) * K] = 1u;

                    cheetah::AlignedBuffer ref_dst(static_cast<size_t>(R) * 2048u);
                    cheetah::AlignedBuffer got_dst(static_cast<size_t>(R) * 2048u);
                    std::vector<uint8_t*> rptrs(R), gptrs(R);
                    for (uint32_t r = 0u; r < R; ++r) {
                        rptrs[r] = ref_dst.data() + static_cast<size_t>(r) * 2048u;
                        gptrs[r] = got_dst.data() + static_cast<size_t>(r) * 2048u;
                    }
                    std::memset(ref_dst.data(), 0x5C, ref_dst.size());
                    track_d_scalar_oracle_gf16_matmul(rptrs.data(), R, 0u, sptrs.data(), K, 0u,
                                                      mat.data(), alpha, len, planar, planar, false);
                    if (has_avx2_gfni) {
                        std::memset(got_dst.data(), 0x5C, got_dst.size());
                        r0_gfni::gf65536_matmul_dispatch_range(gptrs.data(), R, sptrs.data(), K,
                                                               mat.data(), alpha, 0u, len, planar, 0u, true, true, false);
                        CHECK(std::memcmp(got_dst.data(), ref_dst.data(), ref_dst.size()) == 0);
                    }
# if defined(CHEETAH_HAS_AVX512_GFNI)
                    if (has_avx512_gfni) {
                        std::memset(got_dst.data(), 0x5C, got_dst.size());
                        r0_avx512_gfni::gf65536_matmul_dispatch_range(gptrs.data(), R, sptrs.data(), K,
                                                                      mat.data(), alpha, 0u, len, planar, 0u, true, true, false);
                        CHECK(std::memcmp(got_dst.data(), ref_dst.data(), ref_dst.size()) == 0);
                    }
# endif
                }
            }
        }
    }
#endif

    // 2. Portable / ARM64 VTBL-3Ac Kernel-Table Scalar Oracle
    {
        const CheetahCpuIsa port_isas[] = {
            CHEETAH_ISA_SCALAR, CHEETAH_ISA_SSSE3, CHEETAH_ISA_AVX2, CHEETAH_ISA_AVX512,
            CHEETAH_ISA_NEON, CHEETAH_ISA_NEON_SHA3, CHEETAH_ISA_SVE2,
        };
        for (CheetahCpuIsa isa : port_isas) {
            if (!cheetah_internal::isa_is_available(isa)) continue;
            const auto* pkt = portable::get_portable_kernels_for_isa(isa);
            if (!pkt || !pkt->gf16_matmul) continue;
            const bool is_arm_neon = (isa == CHEETAH_ISA_NEON || isa == CHEETAH_ISA_NEON_SHA3 || isa == CHEETAH_ISA_SVE2);

            for (uint8_t alpha : {kDefaultTowerAlpha, kValidTowerAlphas[0], kValidTowerAlphas[99]}) {
                for (uint32_t R : {1u, 2u, 3u, 5u, 8u}) {
                    for (uint32_t K : {1u, 7u, 9u, 17u, 33u}) {
                        std::vector<uint16_t> mat(static_cast<size_t>(R) * K);
                        std::vector<TowerTwiddle> tw(static_cast<size_t>(R) * K);
                        for (size_t i = 0u; i < mat.size(); ++i) {
                            mat[i] = static_cast<uint16_t>(next_u64());
                            tw[i] = make_tower_twiddle(mat[i], alpha);
                        }
                        for (size_t len : tail_and_edge_lens) {
                            if (!is_arm_neon && (len & 63u) != 0u) continue;
                            if (is_arm_neon && len < 64u && K > 9u && len != 2u && len != 30u && len != 62u) continue;
                            for (int mode = 0; mode < 8; ++mode) {
                                const bool sp = (mode & 1) != 0;
                                const bool dp = (mode & 2) != 0;
                                const bool xa = (mode & 4) != 0;
                                if (len < 64u && K > 9u && mode != 0 && mode != 7) continue;

                                const size_t pitch = ((len + 127u) & ~size_t{63u});
                                cheetah::AlignedBuffer sbuf(static_cast<size_t>(K) * pitch);
                                cheetah::AlignedBuffer rbuf(static_cast<size_t>(R) * pitch);
                                cheetah::AlignedBuffer gbuf(static_cast<size_t>(R) * pitch);
                                for (size_t b = 0u; b < sbuf.size(); ++b) sbuf.data()[b] = static_cast<uint8_t>(next_u64());
                                for (size_t b = 0u; b < rbuf.size(); ++b) {
                                    const uint8_t v = static_cast<uint8_t>(next_u64());
                                    rbuf.data()[b] = v;
                                    gbuf.data()[b] = v;
                                }
                                std::vector<const uint8_t*> sptrs(K);
                                std::vector<uint8_t*> rptrs(R), gptrs(R);
                                for (uint32_t j = 0u; j < K; ++j) sptrs[j] = sbuf.data() + static_cast<size_t>(j) * pitch;
                                for (uint32_t r = 0u; r < R; ++r) {
                                    rptrs[r] = rbuf.data() + static_cast<size_t>(r) * pitch;
                                    gptrs[r] = gbuf.data() + static_cast<size_t>(r) * pitch;
                                }
                                track_d_scalar_oracle_gf16_matmul(rptrs.data(), R, 8u, sptrs.data(), K, 8u,
                                                                  mat.data(), alpha, len, sp, dp, xa);
                                pkt->gf16_matmul(gptrs.data(), R, 8u, sptrs.data(), K, 8u,
                                                 tw.data(), len, sp, dp, xa);
                                CHECK(std::memcmp(gbuf.data(), rbuf.data(), rbuf.size()) == 0);
                            }
                        }
                    }
                }
            }
        }
    }

    // 3. PhiLCH16 (SplitHalfTw512 Radix-2 / Radix-4 / Radix-8, full & partial-erasure masks)
    {
        struct LchCase { uint32_t K; uint32_t R; };
        const LchCase lch_cases[] = {
            {260u, 12u},
            {64u,  200u},
            {300u, 64u},
        };
        const size_t lch_sizes[] = {2u, 6u, 30u, 62u, 64u, 66u, 94u, 126u, 128u, 130u, 192u, 194u, 514u};
        for (const auto& lc : lch_cases) {
            CheetahOptions o_ref = cheetah_options_default();
            o_ref.engine = CHEETAH_ENGINE_PHILCH16;
            o_ref.cpu_isa = CHEETAH_ISA_SCALAR;
            CheetahPlan* p_ref = nullptr;
            CHECK(cheetah_plan_create(lc.K, lc.R, &o_ref, &p_ref) == CHEETAH_SUCCESS && p_ref != nullptr);

            CheetahOptions o_auto = cheetah_options_default();
            o_auto.engine = CHEETAH_ENGINE_PHILCH16;
            o_auto.cpu_isa = CHEETAH_ISA_AUTO;
            CheetahPlan* p_auto = nullptr;
            CHECK(cheetah_plan_create(lc.K, lc.R, &o_auto, &p_auto) == CHEETAH_SUCCESS && p_auto != nullptr);

            for (size_t S : lch_sizes) {
                size_t ws_ref_b = 0u, ws_auto_b = 0u;
                CHECK(cheetah_plan_scratch_bytes(p_ref, S, CHEETAH_OP_ENCODE | CHEETAH_OP_VERIFY | CHEETAH_OP_RECOVER, 0u, &ws_ref_b) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_scratch_bytes(p_auto, S, CHEETAH_OP_ENCODE | CHEETAH_OP_VERIFY | CHEETAH_OP_RECOVER, 0u, &ws_auto_b) == CHEETAH_SUCCESS);
                cheetah::AlignedBuffer ws_ref(std::max<size_t>(64u, ws_ref_b));
                cheetah::AlignedBuffer ws_auto(std::max<size_t>(64u, ws_auto_b));

                const size_t pitch = ((S + 63u) & ~size_t{63u});
                cheetah::AlignedBuffer data_buf(static_cast<size_t>(lc.K) * pitch);
                cheetah::AlignedBuffer par_ref(static_cast<size_t>(lc.R) * pitch);
                cheetah::AlignedBuffer par_auto(static_cast<size_t>(lc.R) * pitch);
                for (size_t b = 0u; b < data_buf.size(); ++b) data_buf.data()[b] = static_cast<uint8_t>(next_u64());

                std::vector<const void*> d_in(lc.K), p_in(lc.R);
                std::vector<void*> pr_out(lc.R), pa_out(lc.R);
                for (uint32_t i = 0u; i < lc.K; ++i) d_in[i] = data_buf.data() + static_cast<size_t>(i) * pitch;
                for (uint32_t r = 0u; r < lc.R; ++r) {
                    pr_out[r] = par_ref.data() + static_cast<size_t>(r) * pitch;
                    pa_out[r] = par_auto.data() + static_cast<size_t>(r) * pitch;
                    p_in[r] = pa_out[r];
                }
                CHECK(cheetah_plan_encode(p_ref, S, d_in.data(), pr_out.data(), ws_ref.data(), ws_ref_b) == CHEETAH_SUCCESS);
                CHECK(cheetah_plan_encode(p_auto, S, d_in.data(), pa_out.data(), ws_auto.data(), ws_auto_b) == CHEETAH_SUCCESS);
                for (uint32_t r = 0u; r < lc.R; ++r) {
                    CHECK(std::memcmp(pr_out[r], pa_out[r], S) == 0);
                }
                uint8_t valid = 0u;
                CHECK(cheetah_plan_verify(p_auto, S, d_in.data(), p_in.data(), &valid, ws_auto.data(), ws_auto_b) == CHEETAH_SUCCESS && valid == 1u);

                const uint32_t N = lc.K + lc.R;
                cheetah::AlignedBuffer rec_buf(static_cast<size_t>(lc.R) * pitch);
                std::vector<void*> shards(N, nullptr);
                std::vector<uint8_t> erased(N, 0u);
                for (uint32_t i = 0u; i < lc.K; ++i) shards[i] = data_buf.data() + static_cast<size_t>(i) * pitch;
                for (uint32_t r = 0u; r < lc.R; ++r) shards[lc.K + r] = pa_out[r];

                const uint32_t e_cnt = std::min<uint32_t>(lc.R, 11u);
                std::vector<uint32_t> e_idx;
                for (uint32_t u = 0u; u < e_cnt; ++u) {
                    const uint32_t idx = (u * 29u + 3u) % N;
                    if (erased[idx] == 0u) {
                        erased[idx] = 1u;
                        shards[idx] = rec_buf.data() + static_cast<size_t>(e_idx.size()) * pitch;
                        std::memset(shards[idx], 0xEE, pitch);
                        e_idx.push_back(idx);
                    }
                }
                CHECK(cheetah_plan_recover(p_auto, S, shards.data(), erased.data(), CHEETAH_RECOVER_ALL,
                                           ws_auto.data(), ws_auto_b) == CHEETAH_SUCCESS);
                for (size_t k = 0u; k < e_idx.size(); ++k) {
                    const uint32_t idx = e_idx[k];
                    const uint8_t* orig = (idx < lc.K) ? (data_buf.data() + static_cast<size_t>(idx) * pitch)
                                                       : static_cast<const uint8_t*>(pr_out[idx - lc.K]);
                    CHECK(std::memcmp(shards[idx], orig, S) == 0);
                }
            }
            cheetah_plan_destroy(p_auto);
            cheetah_plan_destroy(p_ref);
        }
    }

    std::printf("[PASS] Track D Deferred-alpha, SplitHalfTw512 & VTBL-3Ac scalar-oracle parity\n");
}

int main() {
    const cheetah_core::r2b32::R2B32KernelTable* kt = select_best_r2b32_kt();
    const cheetah_core::HardwareTopology eff_topo =
        cheetah_core::filter_topology_by_affinity(cheetah_core::discover_topology());
    const uint32_t avail_cpus =
        std::max<uint32_t>(1u, static_cast<uint32_t>(eff_topo.num_logical_cpus));

    test_minilch_spillover_capped_all_widths(kt, eff_topo, avail_cpus);
    test_direct_nt_and_diagnostics(kt, eff_topo, avail_cpus);
    test_track3_quotient32_and_prepared(kt, eff_topo, avail_cpus);
    test_cycle1_regime1_mt_bary8_and_direct_nt(eff_topo, avail_cpus);
    test_cycle2_t16_dual_acc_stack_slab_and_ccd_caps(eff_topo, avail_cpus);
    test_track_d_deferred_alpha_splithalf_and_vtbl3ac_oracle();

    std::printf("ALL CHEETAH INTERNAL TESTS PASSED (%d checks)!\n", g_checks.load());
    return 0;
}
