#!/usr/bin/env python3
"""Check an AnimateDiff GIF and make a contact sheet; never auto-approve visuals."""
import argparse
import json
from pathlib import Path
import sys

from PIL import Image, ImageChops, ImageDraw, ImageStat


def check(path, output, width, height, source_frames, fps):
    output = Path(output)
    report = {"input": str(path), "expected_canvas": [width, height],
              "expected_source_frames": source_frames, "expected_fps": fps,
              "automated_status": "FAIL", "visual_status": "UNREVIEWED",
              "issues": []}
    issues = report["issues"]
    thumbs = []
    uniform = []
    duration_ms = 0
    previous = None
    distinct_transitions = 0
    decoded = 0
    try:
        with Image.open(path) as gif:
            if gif.format != "GIF":
                raise ValueError(f"expected GIF, found {gif.format}")
            report["decoded_canvas"] = list(gif.size)
            count = gif.n_frames
            report["encoded_frames"] = count
            if gif.size != (width, height):
                raise ValueError(f"expected canvas {(width, height)}, got {gif.size}")
            # The case is a short smoke test, not a general-purpose GIF analyzer.
            if count > min(256, source_frames):
                raise ValueError(f"encoded frame count {count} exceeds expected source count {source_frames}")
            if count < source_frames:
                issues.append(f"frame count mismatch ({count}/{source_frames}): GIF may merge identical frames; inspect source-frame metadata")
            sample = set(round(i * (count - 1) / max(1, min(12, count) - 1))
                         for i in range(min(12, count)))
            for index in range(count):
                gif.seek(index)
                gif.load()
                # Use the composited GIF frame and count transparent pixels on a neutral matte.
                frame = gif.convert("RGBA")
                matte = Image.new("RGBA", frame.size, (128, 128, 128, 255))
                matte.alpha_composite(frame)
                frame = matte.convert("RGB")
                decoded += 1
                delay = gif.info.get("duration", 0)
                if delay <= 0:
                    issues.append(f"frame {index + 1} has no positive playback duration")
                if max(ImageStat.Stat(frame).stddev) < 2.0:
                    uniform.append(index + 1)
                if previous is not None:
                    mean = sum(ImageStat.Stat(ImageChops.difference(previous, frame)).mean) / 3
                    if mean >= 0.25:
                        distinct_transitions += 1
                previous = frame
                if index in sample:
                    thumb = frame.copy()
                    thumb.thumbnail((160, 160))
                    thumbs.append((index + 1, duration_ms, thumb))
                duration_ms += delay
            # GIF timing is integer centiseconds, so allow one centisecond per frame.
            expected_ms = 1000 * source_frames / fps
            if abs(duration_ms - expected_ms) > 10 * source_frames:
                issues.append(f"duration mismatch ({duration_ms} ms, expected about {expected_ms:.1f} ms)")
            if uniform:
                issues.append(f"blank/near-uniform frames: {uniform}")
            if distinct_transitions == 0:
                issues.append("clip is frozen or nearly static by the smoke-test threshold")
    except (OSError, ValueError, EOFError, Image.DecompressionBombError) as error:
        issues.append(str(error))
    report.update(decoded_frames=decoded, playback_ms=duration_ms,
                  near_uniform_frames=uniform, distinct_transitions=distinct_transitions)
    if thumbs:
        columns = min(4, len(thumbs))
        rows = (len(thumbs) + columns - 1) // columns
        sheet = Image.new("RGB", (columns * 176, rows * 192), (28, 28, 28))
        draw = ImageDraw.Draw(sheet)
        for i, (number, offset, frame) in enumerate(thumbs):
            x, y = (i % columns) * 176, (i // columns) * 192
            sheet.paste(frame, (x + (176 - frame.width) // 2, y + 5))
            draw.text((x + 8, y + 170), f"Frame {number} / {offset} ms", fill="white")
        sheet.save(output / "contact-sheet.png")
        report["contact_sheet"] = "contact-sheet.png"
    if not issues:
        report["automated_status"] = "PASS"
    (output / "integrity.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("gif", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--width", required=True, type=int)
    parser.add_argument("--height", required=True, type=int)
    parser.add_argument("--frames", required=True, type=int)
    parser.add_argument("--fps", required=True, type=float)
    args = parser.parse_args()
    if not (1 <= args.width <= 2048 and 1 <= args.height <= 2048 and
            2 <= args.frames <= 256 and 0 < args.fps <= 100):
        parser.error("expected canvas dimensions 1–2048, 2–256 source frames, and positive FPS up to 100")
    report = check(args.gif, args.output, args.width, args.height, args.frames, args.fps)
    print(f"{report['automated_status']}: {report['issues'] or 'automated checks passed'}")
    print("Visual review: UNREVIEWED (open the contact sheet and play the GIF)")
    return 0 if report["automated_status"] == "PASS" else 1


if __name__ == "__main__":
    sys.exit(main())
