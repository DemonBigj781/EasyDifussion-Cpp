# Integrated GPU Benchmarking and Capability Catalog
Status: planned native EasyDiffusion C++ feature; implementation deferred. The catalog is a supporting component of the integrated benchmarking tool, not an independent project.

Goal: periodically refresh a normalized GPU reference catalog for future device recommendations and reproducible user-side benchmarks.

Candidate upstreams (coverage, licensing, redistribution and schema must be verified before ingestion):
- https://github.com/onepunk/open-gpu-db/
- https://github.com/RightNow-AI/RightNow-GPU-Database
- https://pci-ids.ucw.cz/
- https://gpuinfo.org/

## Proposed contract
Identify devices by vendor/device/subsystem IDs where available, architecture and aliases; support integrated, embedded and non-PCI devices. Do not assume PCI IDs uniquely identify memory variants.
Record memory capacity/type/bandwidth, precision and matrix acceleration, supported APIs and driver constraints. Unknown values remain null. Track source, revision, retrieval date and evidence for each capability. Distinguish advertised specifications, runtime probes and benchmark observations. Attention compatibility depends on backend implementation and driver, not hardware alone.

## Future updater
Use a standalone scripts/refresh_gpu_enums.py to normalize approved sources into data/gpu-catalog/gpu-enums.json. Validate schema, reject malformed or empty updates, write atomically, preserve last-known-good snapshot, and record source revisions. Proposed refresh interval: seven days, with Developer/Admin-only manual refresh similar to Civitai enums. No network calls at startup until explicitly integrated.

## Future benchmark design
Keep measurements separate from reference specifications. Record device identity, backend/build, driver, model hash, quantization, resolution, batch, steps, attention, warm/cold timings, peak memory and errors. Benchmark sampling, text encoding and VAE independently. User-side results stay local unless explicit sharing is implemented and opted into.

## Integration gates
1. Verify upstream licenses and coverage; select stable source revisions.
2. Implement and test normalization, validation and offline fallback.
3. Compare catalog against runtime probes on representative NVIDIA, AMD, Intel and embedded devices.
4. Add read-only Device Manager integration and privileged refresh.
5. Add opt-in benchmarks and recommendations; never override detected capabilities or user routing solely from catalog data.

Retrieval utility implemented using Open GPU DB; downloaded data remains local and untracked. Upstream source-level redistribution terms still require review before bundling. No inference, authentication, UI or startup behavior is changed by this planning document.
