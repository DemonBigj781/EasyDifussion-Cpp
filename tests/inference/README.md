# Image inference smoke tests

Run from any working directory:

```sh
tests/inference/images/run.sh
tests/inference/images/sdxl/run.sh
```

The suite runs SD 1.5 at 512x512, SDXL at 1024x1024, and Anima at 512x512, serially. It uses a fixed seed, the same benign prompt, and four steps by default. A passing case must detect the expected family, produce a nonconstant RGB PNG at the requested size, and on CUDA show both diffusion and VAE compute on CUDA0. It does not test render quality, sustained load, or the live HTTP server.

Each run writes checked PNGs, a TSV result, and per-case logs under `images/results/<run>/`. A missing checkpoint or component is BLOCKED, not PASS. The suite continues after a failed/blocked case and exits nonzero if any case does not pass.

`ED_MIDDLEWARE_BUILD` must point to a built Xavier CUDA middleware directory containing the upstream CMake cache and libraries. The default is the existing Xavier test build. Set `ED_SD15_MODEL` or `ED_SDXL_MODEL` to override either fixture. Anima uses three explicit local paths: `ED_ANIMA_MODEL` (diffusion weights), `ED_ANIMA_LLM` (matching Qwen3-0.6B-Base), and `ED_ANIMA_VAE` (matching Qwen Image VAE).

Optional: `ED_TEST_BACKEND=cpu`, `ED_TEST_STEPS`, `ED_TEST_TIMEOUT` in seconds, `ED_TEST_THREADS`, and `ED_CUDA_HOME`. It never downloads weights, modifies existing models, starts the UI or server, or pushes changes.
