# DreamShaper SD 1.5 / AnimateDiff v2 clean-frame control

This is a recovery recipe from the December 9 Xavier results, not a copy of
the lost machine-local preset. Reuse the same DreamShaper checkpoint and
matching CLIP and VAE across the full and split comparisons. For the split
run use the F16 GGUF UNet; do not treat Q4 as the clean reference. Start
with the same seed, sampler, schedule, prompt, frame size and motion module
across comparisons. Keep source image and strength fixed if using img2video.
Do not supply an ending image; the native AnimateDiff route does not apply it.

| Control | Prior result |
| --- | --- |
| Full DreamShaper, same model family | Clean frames, including the 4-step comparison |
| Split F16 GGUF with matching CLIP and VAE | Pixel-identical to the full checkpoint under matched inputs |
| Split Q4 | Blocky frames before GIF encoding, including with alternate VAE and 20 steps |
| F16 source-image 16-frame clip | Clean frames; subject displacement under 2 pixels |

The original model paths and seed are not available in this recovery. Write
the selected equivalents alongside the next output. These historical
results do not verify the recovered build. Review both the actual clip
and the contact sheet; image integrity and visible subject motion are
separate results. The v2 middle-block order correction is not a motion
or quantization fix on its own.
