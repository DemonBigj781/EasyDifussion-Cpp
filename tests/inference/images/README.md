# Native image smoke checks

Recovered layout for SD 1.5, SDXL and Anima. Use your local native CLI and
weights. These scripts do not install an app, start a server, or download data.

```sh
SD_CLI=/path/to/sd-cli SD15_MODEL=/path/to/sd15.safetensors ./tests/inference/images/run.sh sd15
SD_CLI=/path/to/sd-cli SDXL_MODEL=/path/to/sdxl.safetensors ./tests/inference/images/run.sh sdxl
SD_CLI=/path/to/sd-cli ANIMA_MODEL=/path/to/anima.safetensors ANIMA_ENCODER=/path/to/qwen.safetensors ANIMA_VAE=/path/to/vae.safetensors ./tests/inference/images/run.sh anima
```

The image check needs Pillow. Width, height, steps, seed and prompt can be set
using `IMAGE_WIDTH`, `IMAGE_HEIGHT`, `IMAGE_STEPS`, `IMAGE_SEED` and
`IMAGE_PROMPT`. Logs, PNG and JSON are saved together under `results/` by
default. Check the actual denoising and VAE placement in `inference.log`
before calling it a CUDA pass. Open the PNG before calling it a visual pass.
