# Backend dependency retrieval

The five native source dependencies are Git submodules. Each commit in the parent repository pins the exact dependency commits as Git links; nested Git modules are pinned by their respective parent. The consolidation folder on Xavier remains a plain directory.

New clone:

```sh
git clone --recurse-submodules https://github.com/DemonBigj781/EasyDifussion-Cpp.git
```

Existing clone, after updating the parent commit:

```sh
git submodule sync --recursive
git submodule update --init --recursive
git submodule status --recursive
```

Do not use `git submodule update --remote` for a normal build: that would select sources not pinned by the parent commit. The separately pinned GGML is the common runtime for the staged CPU worker. Bundled GGML trees brought in recursively by an upstream project are not additional selected runtimes.

| Source | First pin means |
|---|---|
| stable-diffusion.cpp and standalone GGML | Exact pair that built and ran the Xavier Middleman CPU worker |
| SDKit | Upstream base of the recovered local SDKit3 variant; it does not replace our unpublished port |
| llama.cpp | Reference from the upstream compatibility audit; not yet a qualified provider |
| KoboldCpp | Source pin for the isolated legacy GGUF reader; not a second common runtime |

The **Backend submodule candidates** workflow runs daily and on demand. It checks the official upstream development branches (SDKit explicitly tracks `v3`, not its older default branch) and pushes a separate, single-dependency gitlink candidate under `upstream-candidates/` for each new revision. If the candidate already exists, it does nothing. It does not merge candidates or execute upstream code. For a read-only preview, run `bash scripts/refresh-backend-submodule-candidates.sh`.

Qualify candidates before changing Main: recursive checkout, the relevant adapter tests, and Xavier CPU/CUDA as appropriate. A source-only candidate is not proof of hardware compatibility. The existing top-level build and provider selection are unchanged by adding the source checkouts.
