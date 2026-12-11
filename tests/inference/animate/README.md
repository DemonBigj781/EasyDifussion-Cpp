# AnimateDiff inference checks

Peer to `../images`: one runner, case wrapper, shared validation, and timestamped
`results/` with a TSV summary and per-case logs. The current native AnimateDiff
output is a GIF. This runner reviews an existing output; it does not launch
inference, download a model, or touch the active server.

```sh
tests/inference/animate/run.sh /path/to/clip.gif 512 512 16 8
tests/inference/animate/animatediff/run.sh /path/to/clip.gif 512 512 16 8
python3 -m unittest discover -s tests/inference/animate/common -p 'test_*.py'
```

Supply width, height, requested frame count, and FPS from the render request,
not dimensions or frame counts inferred from the output. The checker decodes
every frame, verifies the composited canvas, count and duration, checks for
near-uniform frames and near-static playback, and writes `integrity.json`
with quantitative evidence. It saves up to 12 evenly spaced actual frames
in `contact-sheet.png`. GIF encoders can coalesce identical frames while
preserving duration; a count mismatch is flagged, not silently accepted as
a good generation. Compare to the original frame metadata where available.

**Visual pass is separate.** View the contact sheet and play the actual GIF
before recording a pass. Check that the intended motion occurs, subject and
background remain coherent, and there are no blank frames, severe flicker,
smearing, corruption, or unexpected freezes. Record REVIEWED PASS or REVIEWED
FAIL with the reviewer, clip identity, and offending frame/time if any.
Without that check, visual status is **UNREVIEWED**, even with automated PASS.
Generated synthetic fixtures only test the checker; they are not model results.
