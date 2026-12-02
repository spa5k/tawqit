"""Align every test ayah with the Montreal Forced Aligner and its Quran model, on Modal.

This gives a second, independent opinion on word boundaries from a different kind of model
(a phone-level HMM with 10 ms frames, Quran-Lab/mfa-quran-hafs, Apache-2.0). It is a
reference to compare against, not truth.

    modal run experiments/exp03_reference/mfa_modal.py

Reads data/exp03/labs.json (written by exp03.py labs) and writes data/exp03/mfa.json.
"""

import json
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import modal

app = modal.App("quran-mfa-reference")
image = (
    modal.Image.micromamba(python_version="3.11")
    .apt_install("ffmpeg")
    .micromamba_install("montreal-forced-aligner=3.4.1", channels=["conda-forge"])
    .env({"MFA_ROOT_DIR": "/tmp/mfa"})
)
if modal.is_local():  # this file is also imported inside the container, where these do not exist
    DATA = Path(__file__).resolve().parents[2] / "data"
    image = image.add_local_dir(DATA / "vendor" / "mfa-quran-hafs", "/model").add_local_dir(
        DATA / "audio" / "everyayah", "/audio"
    )


@app.function(image=image, cpu=16, memory=32768, timeout=3600)
def align(labs: dict[str, dict[str, str]]) -> dict:
    corpus = Path("/tmp/corpus")
    jobs = []
    for reciter, files in labs.items():
        (corpus / reciter).mkdir(parents=True, exist_ok=True)
        for name, text in files.items():
            (corpus / reciter / f"{name}.lab").write_text(text, encoding="utf-8")
            jobs.append((f"/audio/{reciter}/{name}.mp3", str(corpus / reciter / f"{name}.wav")))

    def convert(job: tuple[str, str]) -> None:
        subprocess.run(
            ["ffmpeg", "-v", "error", "-nostdin", "-i", job[0], "-ac", "1", "-ar", "16000", job[1]], check=True
        )

    with ThreadPoolExecutor(16) as pool:
        list(pool.map(convert, jobs))

    version = subprocess.run(["mfa", "version"], capture_output=True, text=True).stdout.strip()
    done = subprocess.run(
        ["mfa", "align", str(corpus), "/model/quran_hafs.dict", "/model/quran_hafs_acoustic.zip", "/tmp/out",
         "--beam", "40", "--retry_beam", "160", "--num_jobs", "16", "--clean", "--output_format", "json"],
        capture_output=True, text=True,
    )  # fmt: skip
    out: dict = {"version": version, "returncode": done.returncode, "log": (done.stdout + done.stderr)[-6000:], "files": {}}
    for path in Path("/tmp/out").rglob("*.json"):
        tiers = json.loads(path.read_text(encoding="utf-8"))["tiers"]
        out["files"][f"{path.parent.name}/{path.stem}"] = {
            "words": tiers["words"]["entries"],
            "phones": tiers["phones"]["entries"],
        }
    return out


@app.local_entrypoint()
def main() -> None:
    labs = json.loads((DATA / "exp03" / "labs.json").read_text(encoding="utf-8"))
    result = align.remote(labs)
    print("mfa", result["version"], "exit", result["returncode"], "files aligned", len(result["files"]))
    print(result["log"][-2500:])
    (DATA / "exp03" / "mfa.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
