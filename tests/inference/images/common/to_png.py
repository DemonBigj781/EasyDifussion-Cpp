#!/usr/bin/env python3
"""Convert the CUDA probe's HWC RGB8 NumPy array to PNG without dependencies."""
import ast
import binascii
import struct
import sys
import zlib
from pathlib import Path


def png_chunk(kind, data):
    return struct.pack(">I", len(data)) + kind + data + struct.pack(
        ">I", binascii.crc32(kind + data) & 0xFFFFFFFF
    )


def main(source, destination, size):
    with source.open("rb") as f:
        if f.read(8) != b"\x93NUMPY\x01\x00":
            raise ValueError("expected NumPy v1")
        header_len, = struct.unpack("<H", f.read(2))
        if header_len > 1024:
            raise ValueError("oversized NumPy header")
        header = ast.literal_eval(f.read(header_len).decode("ascii"))
        if header != {"descr": "|u1", "fortran_order": False, "shape": (size, size, 3)}:
            raise ValueError(f"unexpected array metadata: {header}")
        pixels = f.read(size * size * 3 + 1)
    if len(pixels) != size * size * 3 or min(pixels) == max(pixels):
        raise ValueError("invalid or constant RGB payload")
    stride = size * 3
    scanlines = b"".join(b"\x00" + pixels[i:i + stride] for i in range(0, len(pixels), stride))
    image = b"\x89PNG\r\n\x1a\n" + png_chunk(
        b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    ) + png_chunk(b"IDAT", zlib.compress(scanlines)) + png_chunk(b"IEND", b"")
    tmp = destination.with_suffix(".png.tmp")
    tmp.write_bytes(image)
    tmp.replace(destination)


if __name__ == "__main__":
    size = int(sys.argv[3])
    if not 64 <= size <= 2048:
        raise ValueError("invalid image size")
    main(Path(sys.argv[1]), Path(sys.argv[2]), size)
