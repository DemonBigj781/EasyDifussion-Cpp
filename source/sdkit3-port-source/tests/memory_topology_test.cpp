#include "memory_topology.h"
#include <cstdlib>
#include <iostream>
#include <sstream>
using namespace ed::memory;

static void check(bool value, const char* failure) {
    if (!value) { std::cerr << failure << '\n'; std::exit(1); }
}

int main() {
    constexpr Bytes GiB = 1024 * MiB;
    std::istringstream mem("MemTotal: 33554432 kB\nMemAvailable: 16777216 kB\nSwapFree: 9999999 kB\n");
    auto host = parse_linux_meminfo(mem);
    check(host.known && host.total == 32 * GiB && host.available == 16 * GiB, "host snapshot ignores swap");
    const Capacity gpu{16 * GiB, 32 * GiB, true};
    check(assess(Kind::unified, host, gpu, 8 * GiB, 8 * GiB) == Fit::exceeds, "UMA double counted");
    check(assess(Kind::dedicated, host, gpu, 8 * GiB, 8 * GiB) == Fit::fits, "VRAM not independent");
    check(assess(Kind::unified, host, gpu, 3 * GiB, 8 * GiB) == Fit::fits, "valid UMA request rejected");
    check(assess(Kind::unified, host, {2 * GiB, 4 * GiB, true}, GiB, 3 * GiB) == Fit::exceeds,
          "driver limit ignored");
    check(assess(Kind::system, host, {}, 8 * GiB, 8 * GiB) == Fit::exceeds, "CPU pool not combined");
    check(assess(Kind::unified, host, {}, 0, GiB) == Fit::unknown, "missing driver data assumed safe");
    check(assess(Kind::dedicated, {}, gpu, GiB, GiB) == Fit::unknown, "unknown RAM assumed safe");
    check(assess(Kind::unknown, host, gpu, 0, 1) == Fit::unknown, "unknown topology treated as unified");
    check(assess(Kind::unified, host, gpu, 1, std::numeric_limits<Bytes>::max()) == Fit::exceeds, "sum overflow");
    apply_limit(host, 8 * GiB, 6 * GiB);
    check(host.total == 8 * GiB && host.available == 2 * GiB, "cgroup limit ignored");
    check(assess(Kind::unified, host, gpu, GiB, GiB) == Fit::exceeds, "reserved headroom ignored");
    apply_limit(host, 1, 2);
    check(host.available == 0, "negative capacity wrapped");
    check(parse_bytes("0") == 0 && !parse_bytes("-1") && !parse_bytes("12.5") &&
          !parse_bytes("18446744073709551616"), "invalid byte parsing");
    auto real = host_capacity();
    if (real.known) std::cout << "Host bytes: " << real.available << " available, "
                             << real.total << " total; excluding swap\n";
    std::cout << "PASS: unified and dedicated pools, missing data, device cap, cgroup and overflow\n";
}
