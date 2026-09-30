"""Download the prebuilt FAISS index during the Docker build and verify it.

    python deploy/fetch_index.py <base URL of the GitHub Release> <dest dir>

Why check a hash: the image will trust this file completely (it's loaded with
faiss.read_index). Pinning the SHA-256 here means a corrupted download, or a
release asset someone replaced, fails the build instead of shipping silently.
When you rebuild the index, upload it to a new release and update these hashes.
"""
import hashlib
import sys
import urllib.request
from pathlib import Path

EXPECTED = {
    "bioasq.faiss": "580ebf5d004adf960f4ec0e47ae59457017e6f6d79df897aee158c62d23eadf8",
    "ids.npy": "e60152a39903225b26d723c78e19f6f3ab86890bc596d8a51fee188550956bb9",
}


def main(base_url: str, dest: str):
    out = Path(dest)
    out.mkdir(parents=True, exist_ok=True)
    for name, want in EXPECTED.items():
        path = out / name
        urllib.request.urlretrieve(f"{base_url.rstrip('/')}/{name}", path)
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != want:
            sys.exit(f"{name}: sha256 {got} != expected {want}")
        print(f"{name}: {path.stat().st_size / 1e6:.1f} MB, sha256 ok")


if __name__ == "__main__":
    main(*sys.argv[1:3])
