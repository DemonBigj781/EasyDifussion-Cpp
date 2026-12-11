# Shared memory detection and preflight

The native `/v1/sdapi/v1/backend-devices` response preserves the original provider
memory fields. It also reports `memory_kind`, a common `host-ram` pool ID for CPUs
and integrated GPUs, and an advisory device budget where known. Discrete GPUs have
separate VRAM. Enabling CUDA managed-memory spill does not make a discrete GPU
an integrated GPU.

For a single selected device, query
`/v1/sdapi/v1/memory-fit?selector=CUDA0&cpu_bytes=2147483648&device_bytes=8589934592`.
Use estimated **additional resident** model and scratch allocations in bytes,
not compressed checkpoint size. Count each physically shared buffer once. For
UMA, host plus device requests must fit one RAM budget, and the device must
respect its own reported limit. Linux uses current MemAvailable (no swap) and
caps by visible cgroup memory limit minus usage, with 5% or 256 MiB headroom,
whichever is larger. Unknown measurements return unknown rather than zero
or a passing verdict. Estimates do not reserve memory or guarantee a load;
this does not enable automatic rejection of existing generation requests.

Tests are available through `SDKIT_BUILD_TESTS=ON` (CTest `memory-topology`).
