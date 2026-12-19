"""Provision the pinned Vietnamese Piper model. No user text or credentials are needed."""

import hashlib
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

import certifi
import httpx

DIRECTORY = Path(__file__).resolve().parents[1] / ".voice-models"
MODEL = DIRECTORY / "vi_VN-vais1000-medium.onnx"
CONFIG = MODEL.with_suffix(".onnx.json")
BASE = (
    "https://huggingface.co/rhasspy/piper-voices/resolve/"
    "fec14c5593f04daee96577858146fbe02efa85b3/vi/vi_VN/vais1000/medium/"
)
FILES = {
    CONFIG: (6197, "19240ab1eb13e5eb9c7dd00f9d1de5db08ff88d591c5008cbd24f1a25f51e13a"),
    MODEL: (63221984, "0567643f67b8329a46b3f0b549befc58e1e7e21ef558677768068d23a41d8471"),
}


def valid(path):
    size, expected = FILES[path]
    if not path.is_file() or path.stat().st_size != size:
        return False
    digest = hashlib.sha256()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest() == expected


def install():
    DIRECTORY.mkdir(exist_ok=True)
    with httpx.Client(verify=certifi.where(), follow_redirects=True, timeout=60) as client:
        for path, (size, expected) in FILES.items():
            if valid(path):
                continue
            digest = hashlib.sha256()
            tmp = NamedTemporaryFile(dir=DIRECTORY, delete=False)
            try:
                with tmp, client.stream("GET", BASE + path.name) as response:
                    response.raise_for_status()
                    for block in response.iter_bytes(1024 * 128):
                        if tmp.tell() + len(block) > size:
                            raise ValueError("Oversized voice model")
                        digest.update(block)
                        tmp.write(block)
                    if tmp.tell() != size or digest.hexdigest() != expected:
                        raise ValueError("Invalid voice model checksum")
                os.replace(tmp.name, path)
            finally:
                Path(tmp.name).unlink(missing_ok=True)


if __name__ == "__main__":
    try:
        install()
    except Exception as exc:
        raise SystemExit("Piper model setup failed: " + type(exc).__name__) from None
    print("Vietnamese Piper model verified")
