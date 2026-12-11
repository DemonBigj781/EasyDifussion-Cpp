#include "resource_registry.h"
#include <cassert>
#include <thread>
int main() {
    int a, b;
    ed_resource_created(&a, 4096, false, "CUDA0", "device");
    ed_resource_usage(&a, 1);
    ed_resource_record r{};
    assert(ed_resource_snapshot(&r, 1) == 1 && r.bytes == 4096 && r.usage == 1);
    auto id = r.allocation_id;
    std::thread worker([&] { ed_resource_created(&b, 1024, true, "CPU", "host"); ed_resource_released(&b); });
    worker.join();
    ed_resource_released(&a);
    assert(ed_resource_snapshot(nullptr, 0) == 0);
    ed_resource_created(&a, 2048, true, "CPU", "host");
    assert(ed_resource_snapshot(&r, 1) == 1 && r.allocation_id != id);
    ed_resource_released(&a);
}
