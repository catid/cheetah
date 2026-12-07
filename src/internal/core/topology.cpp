#include "core/topology.hpp"

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iterator>
#include <map>
#include <new>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>

#if defined(__linux__)
# include <dirent.h>
# include <sched.h>
# include <sys/mman.h>
# include <unistd.h>
#elif defined(_WIN32)
# include <malloc.h>
#endif

namespace cheetah_core {

namespace {

#if defined(__linux__)

bool read_sysfs_string(const std::string& path, std::string& out) {
    std::ifstream f(path);
    if (!f.is_open()) {
        return false;
    }
    std::getline(f, out);
    while (!out.empty() && (out.back() == '\n' || out.back() == '\r' || out.back() == ' ')) {
        out.pop_back();
    }
    return !out.empty();
}

bool parse_signed_int_prefix(const char* p, int& out) noexcept {
    if (!p) return false;
    while (*p == ' ' || *p == '\t' || *p == '\r' || *p == '\n') ++p;
    bool neg = false;
    if (*p == '-') { neg = true; ++p; }
    else if (*p == '+') { ++p; }
    if (*p < '0' || *p > '9') return false;
    uint64_t acc = 0u;
    const uint64_t lim = neg
        ? (static_cast<uint64_t>(std::numeric_limits<int>::max()) + UINT64_C(1))
        : static_cast<uint64_t>(std::numeric_limits<int>::max());
    while (*p >= '0' && *p <= '9') {
        const uint64_t d = static_cast<uint64_t>(*p - '0');
        if (acc > (lim - d) / UINT64_C(10)) return false;
        acc = acc * UINT64_C(10) + d;
        ++p;
    }
    if (neg) {
        out = (acc == lim) ? std::numeric_limits<int>::min() : -static_cast<int>(acc);
    } else {
        out = static_cast<int>(acc);
    }
    return true;
}

bool read_sysfs_int(const std::string& path, int& out) {
    std::string s;
    if (!read_sysfs_string(path, s)) {
        return false;
    }
    return parse_signed_int_prefix(s.c_str(), out);
}

size_t parse_cache_size_bytes(const std::string& s) {
    if (s.empty()) {
        return 0;
    }
    size_t idx = 0;
    while (idx < s.size() && (s[idx] == ' ' || s[idx] == '\t')) ++idx;
    if (idx >= s.size() || s[idx] < '0' || s[idx] > '9') {
        return 0;
    }
    uint64_t val = 0u;
    while (idx < s.size() && s[idx] >= '0' && s[idx] <= '9') {
        const uint64_t d = static_cast<uint64_t>(s[idx] - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / UINT64_C(10)) {
            return 0;
        }
        val = val * UINT64_C(10) + d;
        ++idx;
    }
    uint64_t mult = 1u;
    if (idx < s.size()) {
        const char u = static_cast<char>(std::toupper(static_cast<unsigned char>(s[idx])));
        if (u == 'K') {
            mult = UINT64_C(1024);
        } else if (u == 'M') {
            mult = UINT64_C(1024) * UINT64_C(1024);
        } else if (u == 'G') {
            mult = UINT64_C(1024) * UINT64_C(1024) * UINT64_C(1024);
        }
    }
    if (val > static_cast<uint64_t>(std::numeric_limits<size_t>::max()) / mult) {
        return 0;
    }
    return static_cast<size_t>(val * mult);
}

struct ScopedDir {
    DIR* dir = nullptr;
    explicit ScopedDir(DIR* d) noexcept : dir(d) {}
    ~ScopedDir() noexcept {
        if (dir) {
            closedir(dir);
        }
    }
    ScopedDir(const ScopedDir&) = delete;
    ScopedDir& operator=(const ScopedDir&) = delete;
};

struct ScopedCpuSet {
    cpu_set_t* set = nullptr;
    explicit ScopedCpuSet(cpu_set_t* s) noexcept : set(s) {}
    ~ScopedCpuSet() noexcept {
        if (set) {
            CPU_FREE(set);
        }
    }
    ScopedCpuSet(const ScopedCpuSet&) = delete;
    ScopedCpuSet& operator=(const ScopedCpuSet&) = delete;
};

std::vector<int> list_online_cpus() {
    std::vector<int> cpus;
    ScopedDir dir(opendir("/sys/devices/system/cpu"));
    if (!dir.dir) {
        return cpus;
    }
    while (dirent* ent = readdir(dir.dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "cpu", 3) != 0 || !std::isdigit(static_cast<unsigned char>(name[3]))) {
            continue;
        }
        bool all_digits = true;
        for (const char* p = name + 3; *p != '\0'; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        int cpu = 0;
        if (!parse_signed_int_prefix(name + 3, cpu) || cpu < 0) {
            continue;
        }
        int online = 1;
        if (read_sysfs_int("/sys/devices/system/cpu/" + std::string(name) + "/online", online)) {
            if (online == 0) {
                continue;
            }
        }
        cpus.push_back(cpu);
    }
    std::sort(cpus.begin(), cpus.end());
    return cpus;
}

std::vector<int> query_allowed_cpus(int max_cpu_hint) {
    std::vector<int> allowed;
    const size_t ncpus = static_cast<size_t>(std::max<int>(CPU_SETSIZE, max_cpu_hint + 1));
    ScopedCpuSet set(CPU_ALLOC(ncpus));
    if (!set.set) {
        return allowed;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set.set);
    if (sched_getaffinity(0, set_sz, set.set) == 0) {
        for (size_t c = 0; c < ncpus; ++c) {
            if (CPU_ISSET_S(c, set_sz, set.set)) {
                allowed.push_back(static_cast<int>(c));
            }
        }
    }
    return allowed;
}

std::vector<int> intersect_with_affinity(const std::vector<int>& online) {
    if (online.empty()) {
        return online;
    }
    const std::vector<int> allowed = query_allowed_cpus(online.back());
    if (allowed.empty()) {
        return online;
    }
    std::vector<int> out;
    out.reserve(std::min(online.size(), allowed.size()));
    std::set_intersection(online.begin(), online.end(),
                          allowed.begin(), allowed.end(),
                          std::back_inserter(out));
    return out.empty() ? online : out;
}

std::map<int, int> discover_cpu_to_numa(int& num_numa_nodes_out) {
    std::map<int, int> cpu_numa;
    int count = 0;
    ScopedDir dir(opendir("/sys/devices/system/node"));
    if (!dir.dir) {
        num_numa_nodes_out = 1;
        return cpu_numa;
    }
    while (dirent* ent = readdir(dir.dir)) {
        const char* name = ent->d_name;
        if (std::strncmp(name, "node", 4) != 0 || !std::isdigit(static_cast<unsigned char>(name[4]))) {
            continue;
        }
        bool all_digits = true;
        for (const char* p = name + 4; *p != '\0'; ++p) {
            if (!std::isdigit(static_cast<unsigned char>(*p))) {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            continue;
        }
        int node_id = 0;
        if (!parse_signed_int_prefix(name + 4, node_id) || node_id < 0) {
            continue;
        }
        std::string cpulist;
        if (read_sysfs_string("/sys/devices/system/node/" + std::string(name) + "/cpulist", cpulist)) {
            ++count;
            for (int c : parse_cpu_list(cpulist.c_str())) {
                cpu_numa[c] = node_id;
            }
        }
    }
    num_numa_nodes_out = (count > 0) ? count : 1;
    return cpu_numa;
}

#endif  // defined(__linux__)

HardwareTopology make_fallback_topology() {
    HardwareTopology topo{};
    const unsigned hc = std::max(1u, std::thread::hardware_concurrency());
    topo.num_logical_cpus = static_cast<int>(hc);
    topo.num_physical_cores = static_cast<int>(hc);
    topo.num_ccds = 1;
    topo.num_numa_nodes = 1;
    topo.smt_enabled = false;
    topo.caches.cache_line_bytes = 64;
    CcdDomain ccd{};
    ccd.ccd_id = 0;
    for (int c = 0; c < topo.num_logical_cpus; ++c) {
        PhysicalCoreInfo core{};
        core.physical_core_id = c;
        core.ccd_id = 0;
        core.numa_node = 0;
        core.primary_cpu = c;
        core.smt_sibling_cpu = -1;
        topo.cores.push_back(core);
        ccd.physical_core_indices.push_back(c);
        ccd.primary_cpus.push_back(c);
        ccd.all_cpus.push_back(c);
    }
    topo.ccds.push_back(std::move(ccd));
    return topo;
}

// Portable frequency-exact ~1.5 ms spin-hold deadline helper for worker_loop.
// Uses steady_clock (Linux vDSO CLOCK_MONOTONIC / macOS mach_absolute_time / Win32 QPC —
// zero kernel syscalls) so idle spinning stays strictly below Linux EEVDF's 3 ms base slice
// on every CPU regardless of TSC frequency, while keeping back-to-back dispatches hot.
inline uint64_t read_spin_clock_ns() noexcept {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now().time_since_epoch())
            .count());
}
inline uint64_t spin_hold_window_ns() noexcept {
    return 1500000ULL;  // Exact 1.5 ms in nanoseconds
}

}  // namespace

std::vector<int> parse_cpu_list(const char* text) {
    std::vector<int> out;
    if (!text) {
        return out;
    }
    auto parse_nonneg_int = [](const char*& cur, int& val_out) noexcept -> bool {
        if (*cur < '0' || *cur > '9') {
            return false;
        }
        uint64_t acc = 0u;
        while (*cur >= '0' && *cur <= '9') {
            const uint64_t d = static_cast<uint64_t>(*cur - '0');
            if (acc > (static_cast<uint64_t>(std::numeric_limits<int>::max()) - d) / UINT64_C(10)) {
                return false;
            }
            acc = acc * UINT64_C(10) + d;
            ++cur;
        }
        val_out = static_cast<int>(acc);
        return true;
    };
    const char* p = text;
    while (*p != '\0') {
        while (*p != '\0' && (std::isspace(static_cast<unsigned char>(*p)) || *p == ',')) {
            ++p;
        }
        if (*p == '\0') {
            break;
        }
        int lo = 0;
        if (!parse_nonneg_int(p, lo)) {
            break;
        }
        if (*p == '-') {
            ++p;
            int hi = 0;
            if (!parse_nonneg_int(p, hi) || hi < lo || (hi - lo) > 65536) {
                break;
            }
            for (int64_t c = static_cast<int64_t>(lo); c <= static_cast<int64_t>(hi); ++c) {
                out.push_back(static_cast<int>(c));
            }
        } else {
            out.push_back(lo);
        }
    }
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

HardwareTopology discover_topology() {
#if !defined(__linux__)
    return make_fallback_topology();
#else
    HardwareTopology topo{};
    std::vector<int> cpus = intersect_with_affinity(list_online_cpus());
    if (cpus.empty()) {
        return make_fallback_topology();
    }

    topo.num_logical_cpus = static_cast<int>(cpus.size());
    const auto cpu_numa = discover_cpu_to_numa(topo.num_numa_nodes);

    std::map<int, std::string> cpu_l3_key;
    std::map<std::string, size_t> l3_key_size;
    std::map<std::string, std::vector<int>> l3_groups;

    for (int c : cpus) {
        const std::string cache_root = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/cache";
        ScopedDir cdir(opendir(cache_root.c_str()));
        if (!cdir.dir) {
            continue;
        }
        while (dirent* ent = readdir(cdir.dir)) {
            if (std::strncmp(ent->d_name, "index", 5) != 0) {
                continue;
            }
            const std::string idx_dir = cache_root + "/" + ent->d_name;
            int level = 0;
            std::string type;
            std::string size_str;
            if (!read_sysfs_int(idx_dir + "/level", level) ||
                !read_sysfs_string(idx_dir + "/type", type) ||
                !read_sysfs_string(idx_dir + "/size", size_str)) {
                continue;
            }
            const size_t bytes = parse_cache_size_bytes(size_str);
            int line_sz = 0;
            if (read_sysfs_int(idx_dir + "/coherency_line_size", line_sz) && line_sz > 0) {
                topo.caches.cache_line_bytes = static_cast<size_t>(line_sz);
            }
            if (level == 1 && type == "Data" && topo.caches.l1d_bytes == 0) {
                topo.caches.l1d_bytes = bytes;
            } else if (level == 1 && type == "Instruction" && topo.caches.l1i_bytes == 0) {
                topo.caches.l1i_bytes = bytes;
            } else if (level == 2 && topo.caches.l2_bytes == 0) {
                topo.caches.l2_bytes = bytes;
            } else if (level == 3) {
                if (topo.caches.l3_bytes_per_ccd == 0) {
                    topo.caches.l3_bytes_per_ccd = bytes;
                }
                std::string scl;
                if (read_sysfs_string(idx_dir + "/shared_cpu_list", scl)) {
                    cpu_l3_key[c] = scl;
                    l3_key_size[scl] = bytes;
                    l3_groups[scl].push_back(c);
                }
            }
        }
    }

    std::vector<std::pair<int, std::string>> sorted_l3;
    for (auto& [key, members] : l3_groups) {
        std::sort(members.begin(), members.end());
        sorted_l3.emplace_back(members.front(), key);
    }
    std::sort(sorted_l3.begin(), sorted_l3.end());

    std::map<std::string, int> l3_key_to_ccd;
    if (sorted_l3.empty()) {
        topo.num_ccds = 1;
        CcdDomain ccd{};
        ccd.ccd_id = 0;
        ccd.l3_bytes = topo.caches.l3_bytes_per_ccd;
        topo.ccds.push_back(std::move(ccd));
    } else {
        topo.num_ccds = static_cast<int>(sorted_l3.size());
        topo.ccds.resize(static_cast<size_t>(topo.num_ccds));
        for (int i = 0; i < topo.num_ccds; ++i) {
            const std::string& key = sorted_l3[static_cast<size_t>(i)].second;
            l3_key_to_ccd[key] = i;
            topo.ccds[static_cast<size_t>(i)].ccd_id = i;
            topo.ccds[static_cast<size_t>(i)].l3_bytes = l3_key_size[key];
        }
    }

    using CoreKey = std::tuple<int, int, std::vector<int>>;
    std::map<CoreKey, std::vector<int>> core_groups;
    for (int c : cpus) {
        const std::string tdir = "/sys/devices/system/cpu/cpu" + std::to_string(c) + "/topology";
        int pkg = 0;
        int cid = c;
        read_sysfs_int(tdir + "/physical_package_id", pkg);
        read_sysfs_int(tdir + "/core_id", cid);
        std::string sib_str;
        std::vector<int> sibs;
        if (read_sysfs_string(tdir + "/thread_siblings_list", sib_str)) {
            sibs = parse_cpu_list(sib_str.c_str());
        } else {
            sibs.push_back(c);
        }
        core_groups[CoreKey{pkg, cid, sibs}].push_back(c);
    }

    std::vector<PhysicalCoreInfo> cores;
    cores.reserve(core_groups.size());
    for (auto& [key, members] : core_groups) {
        std::sort(members.begin(), members.end());
        PhysicalCoreInfo info{};
        info.physical_core_id = std::get<1>(key);
        info.primary_cpu = members[0];
        info.smt_sibling_cpu = (members.size() >= 2) ? members[1] : -1;
        if (members.size() >= 2) {
            info.smt_sibling_cpus.assign(members.begin() + 1, members.end());
            topo.smt_enabled = true;
        }
        auto it_numa = cpu_numa.find(info.primary_cpu);
        info.numa_node = (it_numa != cpu_numa.end()) ? it_numa->second : 0;
        auto it_l3 = cpu_l3_key.find(info.primary_cpu);
        if (it_l3 != cpu_l3_key.end()) {
            info.ccd_id = l3_key_to_ccd[it_l3->second];
        } else {
            info.ccd_id = 0;
        }
        cores.push_back(info);
    }

    std::sort(cores.begin(), cores.end(), [](const PhysicalCoreInfo& a, const PhysicalCoreInfo& b) {
        if (a.ccd_id != b.ccd_id) return a.ccd_id < b.ccd_id;
        return a.primary_cpu < b.primary_cpu;
    });

    topo.cores = std::move(cores);
    topo.num_physical_cores = static_cast<int>(topo.cores.size());

    for (size_t i = 0; i < topo.cores.size(); ++i) {
        const auto& core = topo.cores[i];
        auto& ccd = topo.ccds[static_cast<size_t>(core.ccd_id)];
        ccd.numa_node = core.numa_node;
        ccd.physical_core_indices.push_back(static_cast<int>(i));
        ccd.primary_cpus.push_back(core.primary_cpu);
        for (int sib : core.smt_sibling_cpus) {
            ccd.smt_cpus.push_back(sib);
        }
    }
    for (auto& ccd : topo.ccds) {
        ccd.all_cpus = ccd.primary_cpus;
        ccd.all_cpus.insert(ccd.all_cpus.end(), ccd.smt_cpus.begin(), ccd.smt_cpus.end());
    }
    return topo;
#endif
}

HardwareTopology filter_topology_by_affinity(const HardwareTopology& base) {
#if !defined(__linux__)
    return base;
#else
    int max_cpu = 0;
    for (const auto& core : base.cores) {
        max_cpu = std::max(max_cpu, core.primary_cpu);
        for (int sib : core.smt_sibling_cpus) {
            max_cpu = std::max(max_cpu, sib);
        }
    }
    const std::vector<int> allowed = query_allowed_cpus(max_cpu);
    if (allowed.empty()) {
        return base;
    }
    auto is_allowed = [&](int cpu) -> bool {
        return std::binary_search(allowed.begin(), allowed.end(), cpu);
    };

    HardwareTopology out{};
    out.caches = base.caches;
    out.num_numa_nodes = base.num_numa_nodes;

    std::map<int, int> old_to_new_ccd;
    int total_logical = 0;
    for (const auto& core : base.cores) {
        std::vector<int> members;
        if (is_allowed(core.primary_cpu)) members.push_back(core.primary_cpu);
        for (int sib : core.smt_sibling_cpus) {
            if (is_allowed(sib)) members.push_back(sib);
        }
        if (members.empty()) continue;

        auto [it, inserted] = old_to_new_ccd.emplace(core.ccd_id, static_cast<int>(out.ccds.size()));
        if (inserted) {
            CcdDomain ccd{};
            ccd.ccd_id = it->second;
            ccd.numa_node = core.numa_node;
            if (core.ccd_id >= 0 && static_cast<size_t>(core.ccd_id) < base.ccds.size()) {
                ccd.l3_bytes = base.ccds[static_cast<size_t>(core.ccd_id)].l3_bytes;
            } else {
                ccd.l3_bytes = base.caches.l3_bytes_per_ccd;
            }
            out.ccds.push_back(std::move(ccd));
        }

        PhysicalCoreInfo info{};
        info.physical_core_id = core.physical_core_id;
        info.ccd_id = it->second;
        info.numa_node = core.numa_node;
        info.primary_cpu = members[0];
        info.smt_sibling_cpu = (members.size() >= 2) ? members[1] : -1;
        if (members.size() >= 2) {
            info.smt_sibling_cpus.assign(members.begin() + 1, members.end());
            out.smt_enabled = true;
        }
        const int new_core_idx = static_cast<int>(out.cores.size());
        out.cores.push_back(info);

        auto& ccd = out.ccds[static_cast<size_t>(info.ccd_id)];
        ccd.physical_core_indices.push_back(new_core_idx);
        ccd.primary_cpus.push_back(info.primary_cpu);
        for (int sib : info.smt_sibling_cpus) {
            ccd.smt_cpus.push_back(sib);
        }
        total_logical += static_cast<int>(members.size());
    }

    if (out.cores.empty()) {
        // Fallback if current affinity contains CPUs absent from cached base topology.
        return discover_topology();
    }

    for (auto& ccd : out.ccds) {
        ccd.all_cpus = ccd.primary_cpus;
        ccd.all_cpus.insert(ccd.all_cpus.end(), ccd.smt_cpus.begin(), ccd.smt_cpus.end());
    }
    out.num_logical_cpus = total_logical;
    out.num_physical_cores = static_cast<int>(out.cores.size());
    out.num_ccds = static_cast<int>(out.ccds.size());
    return out;
#endif
}

int HardwareTopology::cpu_to_ccd(int cpu_id) const noexcept {
    for (const auto& core : cores) {
        if (core.primary_cpu == cpu_id || core.smt_sibling_cpu == cpu_id) {
            return core.ccd_id;
        }
        for (int sib : core.smt_sibling_cpus) {
            if (sib == cpu_id) {
                return core.ccd_id;
            }
        }
    }
    return 0;
}

std::vector<int> HardwareTopology::select_cpus(int num_threads, PinningPolicy policy) const {
    const int target = std::clamp(num_threads, 1, std::max(1, num_logical_cpus));
    std::vector<int> out;
    out.reserve(static_cast<size_t>(target));

    if (ccds.empty()) {
        for (int c = 0; c < target; ++c) {
            out.push_back(c);
        }
        return out;
    }

    auto push_if_room = [&](int cpu) {
        if (cpu >= 0 && static_cast<int>(out.size()) < target) {
            out.push_back(cpu);
        }
    };

    switch (policy) {
        case PinningPolicy::PhysicalPackedByCcd: {
            for (const auto& ccd : ccds) {
                for (int c : ccd.primary_cpus) push_if_room(c);
            }
            for (const auto& ccd : ccds) {
                for (int c : ccd.smt_cpus) push_if_room(c);
            }
            break;
        }
        case PinningPolicy::PhysicalSpreadAcrossCcds: {
            size_t max_prim = 0;
            size_t max_smt = 0;
            for (const auto& ccd : ccds) {
                max_prim = std::max(max_prim, ccd.primary_cpus.size());
                max_smt = std::max(max_smt, ccd.smt_cpus.size());
            }
            for (size_t k = 0; k < max_prim && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.primary_cpus.size()) push_if_room(ccd.primary_cpus[k]);
                }
            }
            for (size_t k = 0; k < max_smt && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.smt_cpus.size()) push_if_room(ccd.smt_cpus[k]);
                }
            }
            break;
        }
        case PinningPolicy::SmtPackedByCcd: {
            for (const auto& ccd : ccds) {
                for (int core_idx : ccd.physical_core_indices) {
                    const auto& core = cores[static_cast<size_t>(core_idx)];
                    push_if_room(core.primary_cpu);
                    for (int sib : core.smt_sibling_cpus) {
                        push_if_room(sib);
                    }
                }
            }
            break;
        }
        case PinningPolicy::SmtSpreadAcrossCcds: {
            size_t max_cores = 0;
            for (const auto& ccd : ccds) {
                max_cores = std::max(max_cores, ccd.physical_core_indices.size());
            }
            for (size_t k = 0; k < max_cores && static_cast<int>(out.size()) < target; ++k) {
                for (const auto& ccd : ccds) {
                    if (k < ccd.physical_core_indices.size()) {
                        const auto& core = cores[static_cast<size_t>(ccd.physical_core_indices[k])];
                        push_if_room(core.primary_cpu);
                        for (int sib : core.smt_sibling_cpus) {
                            push_if_room(sib);
                        }
                    }
                }
            }
            break;
        }
    }
    return out;
}

bool pin_current_thread_to_cpu(int cpu_id) noexcept {
#if defined(__linux__)
    if (cpu_id < 0) {
        return false;
    }
    if (cpu_id < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(cpu_id, &set);
        return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
    }
    const size_t ncpus = static_cast<size_t>(cpu_id) + 1u;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) {
        return false;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set);
    CPU_SET_S(static_cast<size_t>(cpu_id), set_sz, set);
    const int rc = pthread_setaffinity_np(pthread_self(), set_sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpu_id;
    return false;
#endif
}

bool pin_current_thread_to_cpus(const std::vector<int>& cpu_ids) noexcept {
#if defined(__linux__)
    int max_cpu = -1;
    for (int c : cpu_ids) {
        if (c > max_cpu) {
            max_cpu = c;
        }
    }
    if (max_cpu < 0) {
        return false;
    }
    if (max_cpu < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int c : cpu_ids) {
            if (c >= 0) {
                CPU_SET(c, &set);
            }
        }
        return pthread_setaffinity_np(pthread_self(), sizeof(set), &set) == 0;
    }
    const size_t ncpus = static_cast<size_t>(max_cpu) + 1u;
    cpu_set_t* set = CPU_ALLOC(ncpus);
    if (!set) {
        return false;
    }
    const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
    CPU_ZERO_S(set_sz, set);
    for (int c : cpu_ids) {
        if (c >= 0) {
            CPU_SET_S(static_cast<size_t>(c), set_sz, set);
        }
    }
    const int rc = pthread_setaffinity_np(pthread_self(), set_sz, set);
    CPU_FREE(set);
    return rc == 0;
#else
    (void)cpu_ids;
    return false;
#endif
}

int current_cpu_id() noexcept {
#if defined(__linux__)
    return sched_getcpu();
#else
    return -1;
#endif
}

// ============================================================================
// AlignedBuffer Implementation
// ============================================================================

AlignedBuffer::~AlignedBuffer() {
    reset();
}

AlignedBuffer::AlignedBuffer(AlignedBuffer&& other) noexcept
    : ptr(other.ptr),
      size(other.size),
      capacity(other.capacity),
      raw_mapping(other.raw_mapping),
      raw_mapping_bytes(other.raw_mapping_bytes),
      mmap_backed(other.mmap_backed),
      hugepage_advised(other.hugepage_advised) {
    other.ptr = nullptr;
    other.size = 0;
    other.capacity = 0;
    other.raw_mapping = nullptr;
    other.raw_mapping_bytes = 0;
    other.mmap_backed = false;
    other.hugepage_advised = false;
}

AlignedBuffer& AlignedBuffer::operator=(AlignedBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        ptr = other.ptr;
        size = other.size;
        capacity = other.capacity;
        raw_mapping = other.raw_mapping;
        raw_mapping_bytes = other.raw_mapping_bytes;
        mmap_backed = other.mmap_backed;
        hugepage_advised = other.hugepage_advised;
        other.ptr = nullptr;
        other.size = 0;
        other.capacity = 0;
        other.raw_mapping = nullptr;
        other.raw_mapping_bytes = 0;
        other.mmap_backed = false;
        other.hugepage_advised = false;
    }
    return *this;
}

void AlignedBuffer::reset() noexcept {
    if (raw_mapping != nullptr && raw_mapping_bytes > 0) {
#if defined(__linux__)
        if (mmap_backed) {
            munmap(raw_mapping, raw_mapping_bytes);
        } else {
            std::free(raw_mapping);
        }
#elif defined(_WIN32)
        _aligned_free(raw_mapping);
#else
        std::free(raw_mapping);
#endif
    }
    ptr = nullptr;
    size = 0;
    capacity = 0;
    raw_mapping = nullptr;
    raw_mapping_bytes = 0;
    mmap_backed = false;
    hugepage_advised = false;
}

AlignedBuffer allocate_aligned_buffer(size_t size_bytes, bool use_hugepage, bool populate) {
    AlignedBuffer buf{};
    if (size_bytes == 0) {
        return buf;
    }

    constexpr size_t kPageSize = 4096;
#if defined(__linux__)
    constexpr size_t kHugePageSize = 2ULL * 1024ULL * 1024ULL;
    if (size_bytes > (static_cast<size_t>(-1) - 2u * kHugePageSize)) {
        throw std::bad_alloc();
    }
    const size_t rounded = (size_bytes + kPageSize - 1u) & ~(kPageSize - 1u);

    if (use_hugepage && rounded >= kHugePageSize) {
        const size_t hp_rounded = (size_bytes + kHugePageSize - 1u) & ~(kHugePageSize - 1u);
        const size_t raw_len = hp_rounded + kHugePageSize;
        void* raw = mmap(nullptr, raw_len, PROT_READ | PROT_WRITE,
                         MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (raw == MAP_FAILED) {
            throw std::bad_alloc();
        }
        const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(raw);
        const uintptr_t aligned_addr = (raw_addr + kHugePageSize - 1u) & ~(kHugePageSize - 1u);
        auto* aligned_ptr = reinterpret_cast<uint8_t*>(aligned_addr);

        bool advised = false;
# if defined(MADV_HUGEPAGE)
        advised = (madvise(aligned_ptr, hp_rounded, MADV_HUGEPAGE) == 0);
# endif
        if (populate) {
            for (size_t off = 0; off < hp_rounded; off += kPageSize) {
                volatile uint8_t* p = aligned_ptr + off;
                *p = 0;
            }
        }
        buf.ptr = aligned_ptr;
        buf.size = size_bytes;
        buf.capacity = hp_rounded;
        buf.raw_mapping = raw;
        buf.raw_mapping_bytes = raw_len;
        buf.mmap_backed = true;
        buf.hugepage_advised = advised;
        return buf;
    }

    int flags = MAP_PRIVATE | MAP_ANONYMOUS;
# if defined(MAP_POPULATE)
    if (populate) {
        flags |= MAP_POPULATE;
    }
# endif
    void* raw = mmap(nullptr, rounded, PROT_READ | PROT_WRITE, flags, -1, 0);
    if (raw == MAP_FAILED) {
        throw std::bad_alloc();
    }
    bool advised = false;
# if defined(MADV_HUGEPAGE)
    if (use_hugepage) {
        advised = (madvise(raw, rounded, MADV_HUGEPAGE) == 0);
    }
# endif
# if !defined(MAP_POPULATE)
    if (populate) {
        std::memset(raw, 0, rounded);
    }
# endif

    buf.ptr = static_cast<uint8_t*>(raw);
    buf.size = size_bytes;
    buf.capacity = rounded;
    buf.raw_mapping = raw;
    buf.raw_mapping_bytes = rounded;
    buf.mmap_backed = true;
    buf.hugepage_advised = advised;
    return buf;
#else
    (void)use_hugepage;
    if (size_bytes > (static_cast<size_t>(-1) - kPageSize)) {
        throw std::bad_alloc();
    }
    const size_t rounded = (size_bytes + kPageSize - 1u) & ~(kPageSize - 1u);
    void* raw = nullptr;
# if defined(_WIN32)
    raw = _aligned_malloc(rounded, kPageSize);
    if (!raw) {
        throw std::bad_alloc();
    }
# else
    if (posix_memalign(&raw, kPageSize, rounded) != 0 || !raw) {
        throw std::bad_alloc();
    }
# endif
    if (populate) {
        std::memset(raw, 0, rounded);
    }
    buf.ptr = static_cast<uint8_t*>(raw);
    buf.size = size_bytes;
    buf.capacity = rounded;
    buf.raw_mapping = raw;
    buf.raw_mapping_bytes = rounded;
    buf.mmap_backed = false;
    buf.hugepage_advised = false;
    return buf;
#endif
}

// ============================================================================
// SpinBarrier Implementation
// ============================================================================

const char* SpinBarrierAborted::what() const noexcept {
    return "SpinBarrier aborted";
}

bool SpinBarrier::try_arrive_and_wait() noexcept {
    if (expected_ <= 1u) {
        return (generation_.load(std::memory_order_acquire) & kAbortedBit) == 0u;
    }
    const uint32_t gen = generation_.load(std::memory_order_acquire);
    if ((gen & kAbortedBit) != 0u) {
        return false;
    }
#if defined(__SANITIZE_THREAD__)
    constexpr uint32_t kSpinThreshold = 0u;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
    constexpr uint32_t kSpinThreshold = 0u;
# else
    constexpr uint32_t kSpinThreshold = 16384u;
# endif
#else
    constexpr uint32_t kSpinThreshold = 16384u;
#endif
    if (arrived_.fetch_add(1u, std::memory_order_acq_rel) + 1u == expected_) {
        arrived_.store(0u, std::memory_order_relaxed);
        uint32_t exp = gen;
        const uint32_t next_gen = (gen + 1u) & ~kAbortedBit;
        const bool completed =
            generation_.compare_exchange_strong(exp, next_gen, std::memory_order_seq_cst);
        if (waiters_.load(std::memory_order_seq_cst) != 0u) {
            generation_.notify_all();
        }
        return completed;
    } else {
        // Pure cpu_relax() on uncontended runs (~30us), then race-free
        // Dekker futex block to prevent EEVDF / oversubscription stalls.
        // Return true iff this phase completed (lower 31-bit generation advanced
        // past `gen`), even if abort() was invoked immediately afterward for the next phase.
        uint32_t observed = gen;
        if constexpr (kSpinThreshold > 0u) {
            uint32_t spins = 0u;
            while (spins < kSpinThreshold) {
                observed = generation_.load(std::memory_order_acquire);
                if (observed != gen) {
                    return (observed & ~kAbortedBit) != gen;
                }
                ++spins;
                cpu_relax();
            }
        }
        observed = generation_.load(std::memory_order_acquire);
        if (observed != gen) {
            return (observed & ~kAbortedBit) != gen;
        }
        waiters_.fetch_add(1u, std::memory_order_seq_cst);
        while ((observed = generation_.load(std::memory_order_seq_cst)) == gen) {
            generation_.wait(gen, std::memory_order_acquire);
        }
        waiters_.fetch_sub(1u, std::memory_order_relaxed);
        return (observed & ~kAbortedBit) != gen;
    }
}

void SpinBarrier::arrive_and_wait() {
    if (!try_arrive_and_wait()) {
        throw SpinBarrierAborted{};
    }
}

void SpinBarrier::abort() noexcept {
    generation_.fetch_or(kAbortedBit, std::memory_order_seq_cst);
    if (waiters_.load(std::memory_order_seq_cst) != 0u) {
        generation_.notify_all();
    }
}

void SpinBarrier::reset() noexcept {
    arrived_.store(0u, std::memory_order_relaxed);
    const uint32_t cur = generation_.load(std::memory_order_relaxed);
    generation_.store((cur + 1u) & ~kAbortedBit, std::memory_order_release);
}

// ============================================================================
// PinnedThreadPool Implementation
// ============================================================================

PinnedThreadPool::PinnedThreadPool(int num_threads,
                                   PinningPolicy policy,
                                   const HardwareTopology* topo,
                                   bool pin_caller_thread) {
    HardwareTopology discovered;
    const HardwareTopology& t = topo ? *topo : (discovered = discover_topology());
    const auto cpus = t.select_cpus(num_threads, policy);
    init_pool(cpus, t, pin_caller_thread);
}

PinnedThreadPool::PinnedThreadPool(const std::vector<int>& explicit_cpus,
                                   const HardwareTopology* topo,
                                   bool pin_caller_thread) {
    HardwareTopology discovered;
    const HardwareTopology& t = topo ? *topo : (discovered = discover_topology());
    if (explicit_cpus.empty()) {
        init_pool(t.select_cpus(1, PinningPolicy::PhysicalPackedByCcd), t, pin_caller_thread);
    } else {
        init_pool(explicit_cpus, t, pin_caller_thread);
    }
}

void PinnedThreadPool::init_pool(const std::vector<int>& cpus,
                                 const HardwareTopology& topo,
                                 bool pin_caller_thread) {
    assigned_cpus_ = cpus;
    num_threads_ = static_cast<uint32_t>(assigned_cpus_.size());
    if (num_threads_ == 0) {
        assigned_cpus_.push_back(0);
        num_threads_ = 1;
    }

    // When the caller thread is not pinned (library mode), avoid pinning a
    // worker onto the caller's current CPU (e.g. num_threads == allowed CPUs
    // under cgroups/taskset) by swapping the caller's CPU into slot 0.
    int initial_caller_cpu = -1;
    if (!pin_caller_thread && num_threads_ > 1u) {
        initial_caller_cpu = current_cpu_id();
        if (initial_caller_cpu >= 0) {
            for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                if (assigned_cpus_[tid] == initial_caller_cpu) {
                    std::swap(assigned_cpus_[0], assigned_cpus_[tid]);
                    break;
                }
            }
        }
    }

    std::map<int, std::vector<uint32_t>> hw_ccd_to_tids;
    for (uint32_t tid = 0; tid < num_threads_; ++tid) {
        const int hw_ccd = topo.cpu_to_ccd(assigned_cpus_[tid]);
        hw_ccd_to_tids[hw_ccd].push_back(tid);
    }

    num_active_ccds_ = static_cast<uint32_t>(hw_ccd_to_tids.size());
    ccd_barriers_.reserve(num_active_ccds_);
    ccd_thread_prefix_.resize(num_active_ccds_, 0);
    global_barrier_ = std::make_unique<SpinBarrier>(num_threads_);
    contexts_.resize(num_threads_);
    worker_slots_ = std::make_unique<WorkerSlot[]>(num_threads_);

    uint32_t ccd_idx = 0;
    uint32_t prefix = 0;
    for (const auto& [hw_ccd, tids] : hw_ccd_to_tids) {
        const uint32_t team_sz = static_cast<uint32_t>(tids.size());
        ccd_barriers_.push_back(std::make_unique<SpinBarrier>(team_sz));
        ccd_thread_prefix_[ccd_idx] = prefix;
        prefix += team_sz;

        for (uint32_t local_id = 0; local_id < team_sz; ++local_id) {
            const uint32_t tid = tids[local_id];
            auto& ctx = contexts_[tid];
            ctx.global_tid = tid;
            ctx.num_threads = num_threads_;
            ctx.ccd_index = ccd_idx;
            ctx.num_active_ccds = num_active_ccds_;
            ctx.hardware_ccd_id = hw_ccd;
            ctx.local_tid = local_id;
            ctx.ccd_team_size = team_sz;
            ctx.cpu_id = assigned_cpus_[tid];
            ctx.ccd_barrier = ccd_barriers_[ccd_idx].get();
            ctx.global_barrier = global_barrier_.get();
        }
        ++ccd_idx;
    }

    // Build CCD-local subset order: slot 0 first, then all remaining pool members sharing
    // slot 0's hardware CCD (even after caller-CPU swap!), then remaining CCDs contiguously.
    ccd_local_order_.clear();
    ccd_local_order_.reserve(num_threads_);
    ccd_local_order_.push_back(0u);
    const int slot0_ccd = contexts_[0].hardware_ccd_id;
    auto it0 = hw_ccd_to_tids.find(slot0_ccd);
    if (it0 != hw_ccd_to_tids.end()) {
        for (uint32_t tid : it0->second) {
            if (tid != 0u) ccd_local_order_.push_back(tid);
        }
    }
    for (const auto& [hw_ccd, tids] : hw_ccd_to_tids) {
        if (hw_ccd == slot0_ccd) continue;
        for (uint32_t tid : tids) {
            if (tid != 0u) ccd_local_order_.push_back(tid);
        }
    }

    // Exception-safe startup guard created BEFORE narrowing caller affinity or allocating
    // workers_, so any subsequent exception restores caller affinity and cleans up launched
    // worker threads without triggering std::terminate or leaving caller affinity narrowed.
    std::atomic<uint32_t> ready{0};
    struct StartupRollback {
        PinnedThreadPool* self;
        std::atomic<uint32_t>& ready_ref;
        bool committed = false;
        ~StartupRollback() noexcept {
            if (!committed) {
                const uint32_t launched = static_cast<uint32_t>(self->workers_.size());
                if (launched > 0u) {
                    while (ready_ref.load(std::memory_order_acquire) < launched) {
                        cpu_relax();
                    }
                    self->stop_.store(true, std::memory_order_release);
                    for (uint32_t w = 1u; w <= launched; ++w) {
                        auto& slot = self->worker_slots_[w];
                        slot.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
                        slot.wake_epoch.notify_one();
                    }
                    for (auto& t : self->workers_) {
                        if (t.joinable()) {
                            t.join();
                        }
                    }
                    self->workers_.clear();
                }
                self->restore_caller_affinity();
            }
        }
    } guard{this, ready};

#if defined(__linux__)
    if (pin_caller_thread) {
        owner_pthread_ = pthread_self();
        size_t ncpus = static_cast<size_t>(CPU_SETSIZE);
        constexpr size_t kMaxCpus = 65536u;
        while (ncpus <= kMaxCpus) {
            cpu_set_t* set = CPU_ALLOC(ncpus);
            if (!set) {
                break;
            }
            const size_t set_sz = CPU_ALLOC_SIZE(ncpus);
            CPU_ZERO_S(set_sz, set);
            const int rc = pthread_getaffinity_np(owner_pthread_, set_sz, set);
            if (rc == 0) {
                saved_caller_cpuset_ = set;
                saved_caller_cpuset_bytes_ = set_sz;
                caller_affinity_saved_ = true;
                break;
            }
            CPU_FREE(set);
            if (rc != EINVAL) {
                break;
            }
            ncpus *= 2u;
        }
        // Only narrow caller affinity if we successfully saved the original mask to restore.
        if (caller_affinity_saved_) {
            (void)pin_current_thread_to_cpu(assigned_cpus_[0]);
        }
    }
#else
    (void)pin_caller_thread;
#endif

    if (num_threads_ > 1u) {
        workers_.reserve(num_threads_ - 1u);

        // In library mode (!pin_caller_thread), give each worker a strictly DISJOINT
        // CCD-local affinity mask: its assigned CPU plus any unassigned SMT sibling on the
        // same physical core (or, if no sibling is free, at most one unclaimed spare CPU in
        // the same hardware CCD, never claiming the caller's initial CPU). Because masks are
        // pairwise disjoint across all workers:
        //  - Workers NEVER collide with each other on the same CPU (preventing CCD-wide
        //    worker-vs-worker EEVDF preemption cliffs),
        //  - Every worker retains 100% same-CCD L3 cache locality, and
        //  - When Linux EEVDF migrates an unpinned caller onto any worker's home core,
        //    the worker immediately migrates to its exclusive free sibling/spare CPU!
        std::vector<std::vector<int>> worker_ccd_masks;
        if (!pin_caller_thread) {
            worker_ccd_masks.resize(num_threads_);
            std::vector<int> claimed_cpus;
            claimed_cpus.reserve(static_cast<size_t>(topo.num_logical_cpus) + 1u);
            auto is_claimed = [&](int c) {
                return std::find(claimed_cpus.begin(), claimed_cpus.end(), c) != claimed_cpus.end();
            };
            for (int c : assigned_cpus_) {
                if (c >= 0 && !is_claimed(c)) claimed_cpus.push_back(c);
            }
            // Reserve the unpinned caller's current CPU so no worker claims it as a spare.
            if (initial_caller_cpu >= 0 && !is_claimed(initial_caller_cpu)) {
                claimed_cpus.push_back(initial_caller_cpu);
            }

            // Pass 1: pair each worker with unassigned SMT sibling(s) on its own physical core.
            for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                const int home_cpu = assigned_cpus_[tid];
                if (home_cpu < 0) continue;
                worker_ccd_masks[tid].push_back(home_cpu);
                for (const auto& core : topo.cores) {
                    bool match = (core.primary_cpu == home_cpu);
                    if (!match) {
                        for (int sib : core.smt_sibling_cpus) {
                            if (sib == home_cpu) {
                                match = true;
                                break;
                            }
                        }
                    }
                    if (!match) continue;
                    auto claim_sibling = [&](int cand) {
                        if (cand < 0 || cand == home_cpu || is_claimed(cand)) return;
                        claimed_cpus.push_back(cand);
                        worker_ccd_masks[tid].push_back(cand);
                    };
                    claim_sibling(core.primary_cpu);
                    for (int sib : core.smt_sibling_cpus) {
                        claim_sibling(sib);
                    }
                    break;
                }
            }

            // Pass 2: if a worker still has only 1 CPU (non-SMT host or sibling assigned),
            // pair it with at most one unclaimed spare CPU from the exact same hardware CCD.
            for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
                if (worker_ccd_masks[tid].size() > 1u) continue;
                const int hw_ccd = contexts_[tid].hardware_ccd_id;
                for (const auto& ccd : topo.ccds) {
                    if (ccd.ccd_id != hw_ccd) continue;
                    for (int cand : ccd.all_cpus) {
                        if (cand >= 0 && !is_claimed(cand)) {
                            claimed_cpus.push_back(cand);
                            worker_ccd_masks[tid].push_back(cand);
                            break;
                        }
                    }
                    break;
                }
            }
        }

        for (uint32_t tid = 1; tid < num_threads_; ++tid) {
            std::vector<int> ccd_mask;
            if (!pin_caller_thread && tid < worker_ccd_masks.size()) {
                ccd_mask = std::move(worker_ccd_masks[tid]);
            }
            workers_.emplace_back([this, tid, &ready, pin_caller_thread, initial_caller_cpu,
                                   ccd_mask = std::move(ccd_mask)]() {
                if (pin_caller_thread || ccd_mask.size() <= 1u) {
                    (void)pin_current_thread_to_cpu(assigned_cpus_[tid]);
                } else {
                    if (assigned_cpus_[tid] != initial_caller_cpu) {
                        (void)pin_current_thread_to_cpu(assigned_cpus_[tid]);
                    }
                    (void)pin_current_thread_to_cpus(ccd_mask);
                }
                worker_slots_[tid].last_cpu.store(current_cpu_id(), std::memory_order_relaxed);
                ready.fetch_add(1u, std::memory_order_release);
                worker_loop(tid, !pin_caller_thread, ccd_mask);
            });
        }
        while (ready.load(std::memory_order_acquire) < num_threads_ - 1u) {
            cpu_relax();
        }
    }
    guard.committed = true;
}

void PinnedThreadPool::restore_caller_affinity() noexcept {
#if defined(__linux__)
    if (saved_caller_cpuset_ != nullptr) {
        if (caller_affinity_saved_ && pthread_equal(pthread_self(), owner_pthread_)) {
            (void)pthread_setaffinity_np(owner_pthread_, saved_caller_cpuset_bytes_,
                                         saved_caller_cpuset_);
        }
        CPU_FREE(saved_caller_cpuset_);
        saved_caller_cpuset_ = nullptr;
        saved_caller_cpuset_bytes_ = 0;
        caller_affinity_saved_ = false;
    }
#endif
}

void PinnedThreadPool::abort_barriers() noexcept {
    if (global_barrier_) {
        global_barrier_->abort();
    }
    for (auto& bar : ccd_barriers_) {
        if (bar) {
            bar->abort();
        }
    }
}

void PinnedThreadPool::reset_barriers() noexcept {
    if (global_barrier_) {
        global_barrier_->reset();
    }
    for (auto& bar : ccd_barriers_) {
        if (bar) {
            bar->reset();
        }
    }
}

PinnedThreadPool::~PinnedThreadPool() {
    if (!workers_.empty()) {
        stop_.store(true, std::memory_order_release);
        for (uint32_t tid = 1u; tid < num_threads_; ++tid) {
            auto& slot = worker_slots_[tid];
            slot.wake_epoch.fetch_add(1u, std::memory_order_seq_cst);
            slot.wake_epoch.notify_one();
        }
        for (auto& t : workers_) {
            if (t.joinable()) {
                t.join();
            }
        }
    }
    restore_caller_affinity();
}

void PinnedThreadPool::worker_loop(uint32_t tid,
                                   bool allow_evict,
                                   const std::vector<int>& ccd_mask) {
    const uint64_t spin_window = spin_hold_window_ns();
    constexpr int kSpinCheckChunk = 128;
    const ThreadContext& ctx = contexts_[tid];
    WorkerSlot& slot = worker_slots_[tid];
    uint32_t seen_epoch = 0;
    bool skip_next_spin = false;

    for (;;) {
        bool woke = (slot.wake_epoch.load(std::memory_order_acquire) != seen_epoch);
        if (!woke && !skip_next_spin) {
            const uint64_t t_start = read_spin_clock_ns();
            for (;;) {
                for (int s = 0; s < kSpinCheckChunk; ++s) {
                    if (slot.wake_epoch.load(std::memory_order_acquire) != seen_epoch) {
                        woke = true;
                        break;
                    }
                    cpu_relax();
                }
                if (woke) {
                    break;
                }
                if ((read_spin_clock_ns() - t_start) >= spin_window) {
                    break;
                }
            }
        }
        skip_next_spin = false;
        if (!woke) {
            slot.sleeping.store(1u, std::memory_order_seq_cst);
            while (slot.wake_epoch.load(std::memory_order_seq_cst) == seen_epoch) {
                slot.wake_epoch.wait(seen_epoch, std::memory_order_seq_cst);
            }
            slot.sleeping.store(0u, std::memory_order_relaxed);
        }
        seen_epoch = slot.wake_epoch.load(std::memory_order_acquire);
        if (stop_.load(std::memory_order_acquire)) {
            return;
        }
        slot.last_cpu.store(current_cpu_id(), std::memory_order_relaxed);
        try {
            current_fn_(current_data_, slot.task_rank, slot.task_count, ctx);
        } catch (const SpinBarrierAborted&) {
            slot.worker_aborted = true;
            abort_barriers();
        } catch (...) {
            slot.worker_exception = std::current_exception();
            abort_barriers();
        }
        slot.done_epoch.store(seen_epoch, std::memory_order_seq_cst);
        if (slot.caller_waiting.load(std::memory_order_seq_cst) != 0u) {
            slot.done_epoch.notify_one();
            const int avoid_cpu = slot.evict_cpu.load(std::memory_order_relaxed);
            if (avoid_cpu >= 0 && current_cpu_id() == avoid_cpu) {
                bool migrated = false;
                if (allow_evict && ccd_mask.size() > 1u) {
                    // Pin directly to an alternate CPU in ccd_mask without re-enabling
                    // avoid_cpu so the scheduler cannot drift this worker back onto the
                    // caller's CPU; if the caller later moves to alt_cpu, this same loop
                    // selects another CPU from ccd_mask.
                    for (int alt_cpu : ccd_mask) {
                        if (alt_cpu >= 0 && alt_cpu != avoid_cpu) {
                            if (pin_current_thread_to_cpu(alt_cpu)) {
                                slot.last_cpu.store(alt_cpu, std::memory_order_relaxed);
                                migrated = true;
                                break;
                            }
                        }
                    }
                }
                if (!migrated) {
                    skip_next_spin = true;
                }
            }
        }
    }
}

void PinnedThreadPool::dispatch_subset_erased(uint32_t active_t,
                                              ErasedSubsetTaskFn fn,
                                              void* user_data) {
    const uint32_t nt = std::max<uint32_t>(1u, std::min<uint32_t>(active_t, num_threads_));
    current_fn_ = fn;
    current_data_ = user_data;

    for (uint32_t k = 1u; k < nt; ++k) {
        const uint32_t tid = ccd_local_order_[k];
        WorkerSlot& slot = worker_slots_[tid];
        slot.task_rank = k;
        slot.task_count = nt;
        const uint32_t target = slot.target_epoch + 1u;
        slot.target_epoch = target;
        slot.wake_epoch.store(target, std::memory_order_seq_cst);
        if (slot.sleeping.load(std::memory_order_seq_cst) != 0u) {
            slot.wake_epoch.notify_one();
        }
    }

    std::exception_ptr ep;
    bool barrier_aborted = false;
    try {
        fn(user_data, 0u, nt, contexts_[0]);
    } catch (const SpinBarrierAborted&) {
        barrier_aborted = true;
        abort_barriers();
    } catch (...) {
        ep = std::current_exception();
        abort_barriers();
    }

#if defined(__SANITIZE_THREAD__)
    constexpr uint32_t kDoneSpinThreshold = 64u;
    constexpr uint32_t kSameCpuSpinThreshold = 0u;
#elif defined(__has_feature)
# if __has_feature(thread_sanitizer)
    constexpr uint32_t kDoneSpinThreshold = 64u;
    constexpr uint32_t kSameCpuSpinThreshold = 0u;
# else
    constexpr uint32_t kDoneSpinThreshold = 16384u;
    constexpr uint32_t kSameCpuSpinThreshold = 256u;
# endif
#else
    constexpr uint32_t kDoneSpinThreshold = 16384u;
    constexpr uint32_t kSameCpuSpinThreshold = 256u;
#endif
    int cached_caller_cpu = -2;
    for (uint32_t k = 1u; k < nt; ++k) {
        const uint32_t tid = ccd_local_order_[k];
        WorkerSlot& slot = worker_slots_[tid];
        const uint32_t target = slot.target_epoch;
        uint32_t cur = slot.done_epoch.load(std::memory_order_acquire);
        if (cur != target) {
            if (cached_caller_cpu == -2) {
                cached_caller_cpu = current_cpu_id();
            }
            const bool same_cpu =
                (cached_caller_cpu >= 0 &&
                 slot.last_cpu.load(std::memory_order_relaxed) == cached_caller_cpu);
            const uint32_t spin_limit = same_cpu ? kSameCpuSpinThreshold : kDoneSpinThreshold;
            uint32_t spins = 0u;
            while (cur != target && spins < spin_limit) {
                ++spins;
                cpu_relax();
                cur = slot.done_epoch.load(std::memory_order_acquire);
            }
            if (cur != target) {
                slot.evict_cpu.store(current_cpu_id(), std::memory_order_relaxed);
                slot.caller_waiting.store(1u, std::memory_order_seq_cst);
                for (;;) {
                    cur = slot.done_epoch.load(std::memory_order_seq_cst);
                    if (cur == target) {
                        break;
                    }
                    slot.done_epoch.wait(cur, std::memory_order_acquire);
                }
                slot.caller_waiting.store(0u, std::memory_order_relaxed);
            }
        }
        if (slot.worker_exception) {
            if (!ep) {
                ep = slot.worker_exception;
            }
            slot.worker_exception = nullptr;
        }
        if (slot.worker_aborted) {
            barrier_aborted = true;
            slot.worker_aborted = false;
        }
    }
    if (ep) {
        reset_barriers();
        std::rethrow_exception(ep);
    }
    if (barrier_aborted) {
        reset_barriers();
        throw SpinBarrierAborted{};
    }
}

}  // namespace cheetah_core
