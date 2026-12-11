#pragma once
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
struct ed_resource_record {
    uint64_t allocation_id;
    size_t bytes;
    int usage;
    bool host;
    char device[128];
    char buffer_type[128];
};
void ed_resource_created(const void * key, size_t bytes, bool host, const char * device, const char * type);
void ed_resource_released(const void * key);
void ed_resource_usage(const void * key, int usage);
size_t ed_resource_snapshot(struct ed_resource_record * records, size_t capacity);
#ifdef __cplusplus
}
#endif
