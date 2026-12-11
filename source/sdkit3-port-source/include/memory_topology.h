#pragma once
#include <algorithm>
#include <charconv>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>

namespace ed::memory {
using Bytes = std::uint64_t;
constexpr Bytes MiB = 1024 * 1024;
struct Capacity {
    Bytes available = 0;
    Bytes total = 0;
    bool known = false;
};

enum class Kind { system, unified, dedicated, unknown };
enum class Fit { fits, exceeds, unknown };
inline const char* name(Kind value) {
    switch (value) {
        case Kind::system: return "system";
        case Kind::unified: return "unified";
        case Kind::dedicated: return "dedicated";
        default: return "unknown";
    }
}
inline const char* name(Fit value) {
    switch (value) {
        case Fit::fits: return "fits";
        case Fit::exceeds: return "does_not_fit";
        default: return "unknown";
    }
}
inline std::optional<Bytes> parse_bytes(std::string_view text) {
    if (text.empty() || text.size() > 20) return {};
    Bytes out;
    auto parsed = std::from_chars(text.data(), text.data() + text.size(), out);
    if (parsed.ec != std::errc{} || parsed.ptr != text.data() + text.size()) return {};
    return out;
}
inline Capacity parse_linux_meminfo(std::istream& in) {
    std::optional<Bytes> total, available;
    std::string line;
    while (std::getline(in, line)) {
        std::istringstream fields(line);
        std::string key, number, units;
        if (!(fields >> key >> number >> units) || units != "kB") continue;
        auto value = parse_bytes(number);
        if (!value || *value > std::numeric_limits<Bytes>::max() / 1024) continue;
        if (key == "MemTotal:") total = *value * 1024;
        if (key == "MemAvailable:") available = *value * 1024;
    }
    return total && *total && available ? Capacity{std::min(*total, *available), *total, true}
                                         : Capacity{};
}
inline void apply_limit(Capacity& host, Bytes limit, Bytes used) {
    if (!host.known) return;
    host.total = std::min(host.total, limit);
    host.available = std::min(host.available, limit > used ? limit - used : 0);
}
inline std::optional<Bytes> read_counter(const std::filesystem::path& file) {
    std::ifstream in(file);
    std::string field;
    if (in >> field) return parse_bytes(field);  // cgroup v2 "max" means unlimited.
    return {};
}
inline Capacity host_capacity() {
#if defined(__linux__)
    std::ifstream memory("/proc/meminfo");
    auto host = parse_linux_meminfo(memory);  // Never add SwapFree to a RAM budget.
    std::ifstream groups("/proc/self/cgroup");
    std::string line;
    while (std::getline(groups, line)) {
        const auto first = line.find(':');
        const auto second = first == std::string::npos ? first : line.find(':', first + 1);
        if (second == std::string::npos) continue;
        const auto controllers = "," + line.substr(first + 1, second - first - 1) + ",";
        const bool v2 = line.compare(0, second + 1, "0::") == 0;
        if (!v2 && controllers.find(",memory,") == std::string::npos) continue;
        const auto group = std::filesystem::path(line.substr(second + 1));
        if (!group.is_absolute()) continue;
        bool safe = true;
        for (const auto& piece : group) {
            if (piece == "." || piece == "..") safe = false;
        }
        if (!safe) continue;
        const std::filesystem::path root = v2 ? "/sys/fs/cgroup" : "/sys/fs/cgroup/memory";
        for (auto path = group;; path = path.parent_path()) {
            const auto dir = root / path.relative_path();
            auto limit = read_counter(dir / (v2 ? "memory.max" : "memory.limit_in_bytes"));
            auto used = read_counter(dir / (v2 ? "memory.current" : "memory.usage_in_bytes"));
            if (limit && used) apply_limit(host, *limit, *used);
            if (path == path.root_path() || path.empty()) break;
        }
    }
    return host;
#else
    return {};  // Do not treat an unverified CPU total as available memory.
#endif
}
inline Bytes with_headroom(Capacity budget) {
    const Bytes reserve = std::max<Bytes>(256 * MiB, budget.total / 20);
    const Bytes available = std::min(budget.available, budget.total);
    return available > reserve ? available - reserve : 0;
}
inline std::optional<Bytes> device_budget(Kind kind, Capacity host, Capacity device) {
    if (kind == Kind::system)
        return host.known ? std::optional<Bytes>(with_headroom(host)) : std::nullopt;
    if (kind == Kind::unified) {
        if (!host.known || !device.known) return {};
        return std::min(with_headroom(host), std::min(device.available, device.total));
    }
    if (kind == Kind::dedicated && device.known) return with_headroom(device);
    return {};
}
// cpu_bytes and device_bytes are additional resident allocations plus scratch;
// the caller must apportion buffers that are truly shared only once.
inline Fit assess(Kind kind, Capacity host, Capacity device, Bytes cpu_bytes, Bytes device_bytes) {
    if (kind == Kind::unknown) return Fit::unknown;
    if (host.known) {
        if (cpu_bytes > with_headroom(host)) return Fit::exceeds;
        if ((kind == Kind::system || kind == Kind::unified) &&
                device_bytes > with_headroom(host) - cpu_bytes) return Fit::exceeds;
    }
    auto cap = device_budget(kind, host, device);
    if (cap && device_bytes > *cap) return Fit::exceeds;
    if (!host.known || !cap) return Fit::unknown;
    return Fit::fits;
}
}  // namespace ed::memory
