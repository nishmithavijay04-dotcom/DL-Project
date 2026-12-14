"""Download + verify + extract UrbanSound8K (~6 GB) from Zenodo.

  python scripts/download_urbansound8k.py

If the download is blocked on your network, download UrbanSound8K.tar.gz manually from
https://zenodo.org/record/1203745 and extract it so that you get
  data/raw/UrbanSound8K/audio/fold1 ... fold10   and   data/raw/UrbanSound8K/metadata/UrbanSound8K.csv
"""
import hashlib
import sys
import tarfile
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

URL = "https://zenodo.org/record/1203745/files/UrbanSound8K.tar.gz?download=1"
MD5 = "9aa69802bbf37fb986f71ec1483a196e"


def md5(path, chunk=1 << 20):
    h = hashlib.md5()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def main():
    raw = ROOT / "data" / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    if (raw / "UrbanSound8K" / "metadata" / "UrbanSound8K.csv").exists():
        print("UrbanSound8K already present - nothing to do.")
        return
    tar_path = raw / "UrbanSound8K.tar.gz"
    if not tar_path.exists():
        print("Downloading (~6 GB) ...")
        def hook(b, bs, total):
            if total > 0:
                print(f"\r  {min(b * bs, total) / 1e9:.2f} / {total / 1e9:.2f} GB", end="", flush=True)
        urllib.request.urlretrieve(URL, tar_path, hook)
        print()
    print("Verifying checksum ...")
    if md5(tar_path) != MD5:
        sys.exit("Checksum mismatch - delete the .tar.gz and download again.")
    print("Extracting ...")
    with tarfile.open(tar_path) as t:
        t.extractall(raw)
    print("Done. You may delete", tar_path, "to save 6 GB.")


if __name__ == "__main__":
    main()
