#!/usr/bin/env python3
"""Exercise real native strict Canny on generated pixels, without models or a production server."""
import argparse
import base64
import http.client
import json
import socket
import struct
import subprocess
import tempfile
import time
import zlib
from pathlib import Path


def source(size=64):
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    rows = [b"\0" + bytes([200 if x > y else 20 for x in range(size) for _ in range(3)]) for y in range(size)]
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">2I5B", size, size, 8, 2, 0, 0, 0)) + chunk(
        b"IDAT", zlib.compress(b"".join(rows))) + chunk(b"IEND", b"")


def request(port, payload):
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=12)
    try:
        client.request("POST", "/v1/controlnet/detect", json.dumps(payload), {"Content-Type": "application/json"})
        response = client.getresponse()
        return response.status, json.loads(response.read())
    finally:
        client.close()


def run(binary):
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    image = base64.b64encode(source()).decode()
    with tempfile.TemporaryDirectory(prefix="ed-strict-canny-") as tmp, (Path(tmp)/"test.log").open("w+") as log:
        task = subprocess.Popen([str(Path(binary).resolve()), "--port", str(port), "--driver", "cpu"],
            cwd=tmp, stdout=log, stderr=subprocess.STDOUT)
        try:
            payload = {"ed_controlnet_strict":True, "controlnet_input_images":[image],
                "controlnet_module":"canny", "ed_canny_high":0.19, "ed_canny_low":0.08}
            for _ in range(80):
                if task.poll() is not None:
                    log.seek(0)
                    raise RuntimeError(log.read())
                try:
                    code, result = request(port, payload)
                    break
                except OSError:
                    time.sleep(0.1)
            else:
                raise RuntimeError("Isolated native listener not reachable")
            assert code == 200 and result["ed_preprocessor"] == "canny", (code, result)
            assert result["images"][0] != image
            inverted = request(port, {**payload, "ed_canny_invert":True})
            assert inverted[0] == 200 and inverted[1]["images"][0] != result["images"][0]
            assert request(port, {**payload, "controlnet_module":"unsupported"})[0] == 400
            assert request(port, {**payload, "ed_canny_low":0.8})[0] == 400
            assert request(port, {**payload, "controlnet_input_images":["Y2Fubm90LWRlY29kZQ=="]})[0] == 500
            legacy = request(port, {**payload, "ed_controlnet_strict":False, "controlnet_module":"legacy-test"})
            assert legacy[0] == 200 and "ed_preprocessor" not in legacy[1]
        finally:
            task.terminate()
            try:
                task.wait(timeout=6)
            except subprocess.TimeoutExpired:
                task.kill()
                task.wait()
    print("6 native Canny checks passed (strict success, invert, module validation, threshold validation, malformed image, legacy behavior)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("binary")
    run(parser.parse_args().binary)
