#include "resource_registry.h"
#include <cstdio>
#include <mutex>
#include <unordered_map>
namespace {
struct registry {
    std::mutex mutex;
    uint64_t next_id = 1;
    std::unordered_map<const void *, ed_resource_record> live;
};
registry & resources() {
    static auto * instance = new registry();
    return *instance;
}
}
void ed_resource_created(const void * key, size_t bytes, bool host, const char * device, const char * type) {
    if (!key || !bytes) return;
    ed_resource_record record{};
    record.bytes = bytes;
    record.host = host;
    std::snprintf(record.device, sizeof(record.device), "%s", device ? device : "unknown");
    std::snprintf(record.buffer_type, sizeof(record.buffer_type), "%s", type ? type : "unknown");
    auto & r = resources();
    std::lock_guard<std::mutex> lock(r.mutex);
    record.allocation_id = r.next_id++;
    r.live.emplace(key, record);
}
void ed_resource_released(const void * key) {
    auto & r = resources();
    std::lock_guard<std::mutex> lock(r.mutex);
    r.live.erase(key);
}
void ed_resource_usage(const void * key, int usage) {
    auto & r = resources();
    std::lock_guard<std::mutex> lock(r.mutex);
    auto it = r.live.find(key);
    if (it != r.live.end()) it->second.usage = usage;
}
size_t ed_resource_snapshot(ed_resource_record * records, size_t capacity) {
    auto & r = resources();
    std::lock_guard<std::mutex> lock(r.mutex);
    size_t i = 0;
    if (records) for (const auto & entry : r.live) {
        if (i == capacity) break;
        records[i++] = entry.second;
    }
    return r.live.size();
}
