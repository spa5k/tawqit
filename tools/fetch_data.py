"""Download the outside files the engine needs into data/, and check each against its hash.

    uv run python tools/fetch_data.py

None of these are ours to redistribute, so they are fetched, not committed. See README.md for
their licences.
"""

import hashlib
import sys
import urllib.request
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MODEL = "https://huggingface.co/Abdou/quran-asr-tiny/resolve/a291b33fd5a31cc4f212363ee1ba2d56d9710b49"
LARGER = "https://huggingface.co/Abdou/quran-asr-small/resolve/89fa27a5f643fe6c565725f7869a7312337d9e3c"
TAJWEED = "https://raw.githubusercontent.com/cpfair/quran-tajweed/master"

# path under data/, where from, sha256
FILES = [
    ("vendor/quran-asr-tiny/model.int8.onnx", f"{MODEL}/model.int8.onnx",
     "58de6db034bb4f6516b3bc1c68e7a0ac4e77abffe603a550ee87b39dcd0c7ac6"),
    ("vendor/quran-asr-tiny/tokens.txt", f"{MODEL}/tokens.txt",
     "75b53814499cee84a07c7b7a318524d30bcaf84273c0f8b28a04176023e8c74f"),
    ("vendor/quran-asr-tiny/LICENSE", f"{MODEL}/LICENSE", None),
    # The larger model of the same family, for `tawqit --model data/vendor/quran-asr-small`.
    ("vendor/quran-asr-small/model.int8.onnx", f"{LARGER}/model.int8.onnx",
     "88f9df290d57b8890275d79187b77515aeeb12626a42bc76cbd0f8bfcaff00f0"),
    ("vendor/quran-asr-small/tokens.txt", f"{LARGER}/tokens.txt",
     "75b53814499cee84a07c7b7a318524d30bcaf84273c0f8b28a04176023e8c74f"),
    ("vendor/quran-asr-small/LICENSE", f"{LARGER}/LICENSE", None),
    # Its checkpoint and training code, for training it further (experiments/exp10_finetune).
    ("vendor/quran-asr-small/model.pt", f"{LARGER}/model.pt",
     "8d6b3fbd7d610cd0c53ec3a3dc8f3e38a65ea873e8f5bced714814d9932fbe00"),
    *((f"vendor/quran-asr-small/code/quran_asr/{name}.py", f"{LARGER}/code/quran_asr/{name}.py", None)
      for name in ("__init__", "audio", "config", "data", "features", "iqraeval", "model", "quran", "spelling", "text")),
    ("text/hafs_uthmani.json", "https://cdn.jsdelivr.net/gh/fawazahmed0/quran-api@1/editions/ara-quranuthmanihaf.json",
     "1102ef9e0bab89a28c90b513b5281687948dddc905dcef2e1af9206bb151b91f"),
    ("vendor/quran-tajweed/tajweed.json", f"{TAJWEED}/output/tajweed.hafs.uthmani-pause-sajdah.json",
     "151d616ad37a4cc21a80f20d5e1104c5b408375107ddd4d71247dea4c05ebf67"),
    ("vendor/quran-tajweed/quran-uthmani.txt", "https://github.com/cpfair/quran-tajweed/files/7281388/quran-uthmani.txt",
     "abe6447a5d29bb126383ba9120628060cf96dc9ef5b402a506fc251f6ed0b9a2"),
]  # fmt: skip


def main() -> None:
    failed = False
    for relative, url, expected in FILES:
        path = DATA / relative
        if not path.exists():
            path.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(url, headers={"User-Agent": "research-client"})
            with urllib.request.urlopen(request, timeout=120) as response:
                path.write_bytes(response.read())
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if expected and actual != expected:
            failed = True
            print(f"MISMATCH {relative}: got {actual}, expected {expected}")
        else:
            print(f"ok       {relative}")
    if failed:
        sys.exit("Some files differ from the versions the results were measured with.")


if __name__ == "__main__":
    main()
