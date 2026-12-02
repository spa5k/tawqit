"""Run the Montreal Forced Aligner with the Quran-Lab Hafs model on Modal.

    modal run tools/mfa_modal.py --corpus data/refine/corpus --out data/refine/mfa.json

`corpus` holds one folder per recording, each with NAME.wav (16 kHz mono) and NAME.lab (the
words, in the spelling of the model's dictionary) per clip; tools/refine.py writes it. The
model comes from data/vendor/mfa-quran-hafs (Quran-Lab/mfa-quran-hafs, Apache-2.0).
"""

import json
import subprocess
from pathlib import Path

import modal

app = modal.App("tawqit-mfa")
image = (
    modal.Image.micromamba(python_version="3.11")
    .micromamba_install("montreal-forced-aligner=3.4.1", channels=["conda-forge"])
    .env({"MFA_ROOT_DIR": "/tmp/mfa"})
)
volume = modal.Volume.from_name("tawqit-mfa", create_if_missing=True)


@app.function(image=image, cpu=16, memory=32768, timeout=5400, volumes={"/work": volume})
def align(run: str) -> dict:
    done = subprocess.run(
        ["mfa", "align", f"/work/{run}/corpus", "/work/model/quran_hafs.dict", "/work/model/quran_hafs_acoustic.zip",
         "/tmp/out", "--beam", "40", "--retry_beam", "160", "--num_jobs", "16", "--clean", "--output_format", "json"],
        capture_output=True, text=True,
    )  # fmt: skip
    out: dict = {"returncode": done.returncode, "log": (done.stdout + done.stderr)[-4000:], "files": {}}
    for path in Path("/tmp/out").rglob("*.json"):
        tiers = json.loads(path.read_text(encoding="utf-8"))["tiers"]
        out["files"][f"{path.parent.name}/{path.stem}"] = {
            "words": tiers["words"]["entries"],
            "phones": tiers["phones"]["entries"],
        }
    return out


@app.local_entrypoint()
def main(corpus: str, out: str, run: str = "run") -> None:
    model = Path(__file__).resolve().parents[1] / "data" / "vendor" / "mfa-quran-hafs"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(model / "quran_hafs.dict", "/model/quran_hafs.dict")
        batch.put_file(model / "quran_hafs_acoustic.zip", "/model/quran_hafs_acoustic.zip")
        batch.put_directory(corpus, f"/{run}/corpus")
    result = align.remote(run)
    print("exit", result["returncode"], "clips aligned", len(result["files"]))
    print(result["log"][-1200:])
    Path(out).write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
