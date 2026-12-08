"""Time a reciter's whole Quran at Modal: every surah, each with no hint of which surah it is.

    modal run tools/reciter_modal.py --name hani_ar-rifai \
        --source "https://download.quranicaudio.com/quran/rifai/{surah:03d}.mp3"
    uv run python tools/reciter_export.py data/reciters/hani_ar-rifai

`source` is where the recording of each surah is, with `{surah}` for its number. Each is
fetched there, given to the engine, cut into breath groups, timed by the phone-level
aligner and merged, as `tawqit` and `tools/refine.py` do for one recording here. What comes
back is one file per surah in data/reciters/NAME/, in the form `tawqit` writes, with
`audio` set to where the recording came from.

Needs data/vendor/tawqit-small (or whichever folder `--model` names), data/vendor/mfa-quran-hafs,
data/vendor/quran-tajweed and data/text. `--surahs 1,36,112` does only those, and
`--only-merge` folds the aligner's answers in again without listening or aligning again.
"""

import json
import shutil
import subprocess
import urllib.request
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent
REPO = "/repo"  # where the engine's files are put on the machines there
SITE = "/usr/local/lib/python3.12/site-packages"

app = modal.App("recitations")
volume = modal.Volume.from_name("recitations", create_if_missing=True)
engine = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("ffmpeg")
    .pip_install("numpy==2.5.5", "onnxruntime==1.32.0", "edlib==1.3.9.post1")
)
if modal.is_local():
    root = HERE.parent
    engine = (
        engine.add_local_dir(root / "src" / "tawqit", f"{SITE}/tawqit", ignore=["__pycache__"])
        .add_local_file(HERE / "refine.py", f"{REPO}/tools/refine.py")
        .add_local_dir(root / "data" / "text", f"{REPO}/data/text")
        .add_local_dir(root / "data" / "vendor" / "quran-tajweed", f"{REPO}/data/vendor/quran-tajweed")
    )
aligner = (
    modal.Image.micromamba(python_version="3.11")
    .micromamba_install("montreal-forced-aligner=3.4.1", channels=["conda-forge"])
    .env({"MFA_ROOT_DIR": "/tmp/mfa"})
)


def _run(*cmd: str) -> str:
    done = subprocess.run(cmd, capture_output=True, text=True, cwd=REPO, check=False)
    if done.returncode != 0:
        raise RuntimeError(f"{' '.join(cmd)}\n{(done.stdout + done.stderr)[-3000:]}")
    return done.stdout


@app.function(image=engine, cpu=4, memory=12288, timeout=3600, max_containers=40, volumes={"/work": volume})
def listen(name: str, surah: int, source: str, model: str) -> tuple[str, bool]:
    """The engine's own timing of one surah, and its breath groups for the aligner; and
    whether the aligner has them to do, which it has not if it timed the same words before."""
    audio = Path(f"/work/audio/{name}/{surah:03d}.mp3")
    if not audio.exists():
        audio.parent.mkdir(parents=True, exist_ok=True)
        request = urllib.request.Request(source.format(surah=surah), headers={"User-Agent": "research-client"})
        with urllib.request.urlopen(request, timeout=600) as response:
            audio.write_bytes(response.read())
    said = _run(
        "python", "-m", "tawqit.cli", "--out", f"{REPO}/data/demo", "--model", f"/work/model/{model}", "--threads", "4",
        "--text", f"{REPO}/data/text/hafs_uthmani.json", "--tajweed", f"{REPO}/data/vendor/quran-tajweed", str(audio),
    )  # fmt: skip
    _run("python", f"{REPO}/tools/refine.py", "prepare")
    recording = f"{name}_{surah:03d}"
    out = Path(f"/work/out/{name}")
    words = json.loads(Path(f"{REPO}/data/demo/{recording}.json").read_text(encoding="utf-8"))["words"]
    old, timed = out / "raw" / f"{surah:03d}.json", out / "mfa" / f"{surah:03d}.json"
    same = timed.exists() and old.exists() and json.loads(old.read_text(encoding="utf-8"))["words"] == words
    for folder in ("raw", "index", "corpus"):
        (out / folder).mkdir(parents=True, exist_ok=True)
    shutil.copy(f"{REPO}/data/demo/{recording}.json", out / "raw" / f"{surah:03d}.json")
    shutil.copy(f"{REPO}/data/refine/index.json", out / "index" / f"{surah:03d}.json")
    shutil.rmtree(out / "corpus" / f"{surah:03d}", ignore_errors=True)
    if Path(f"{REPO}/data/refine/corpus/{recording}").exists():
        shutil.copytree(f"{REPO}/data/refine/corpus/{recording}", out / "corpus" / f"{surah:03d}" / recording)
    volume.commit()
    return said.strip().splitlines()[-1], not same


@app.function(image=aligner, cpu=8, memory=16384, timeout=5400, max_containers=40, volumes={"/work": volume})
def phones(name: str, surah: int) -> int:
    """The phone-level aligner on one surah's breath groups; how many it timed."""
    volume.reload()
    corpus, files = Path(f"/work/out/{name}/corpus/{surah:03d}"), {}
    if corpus.exists():
        done = subprocess.run(
            ["mfa", "align", str(corpus), "/work/mfa/quran_hafs.dict", "/work/mfa/quran_hafs_acoustic.zip", "/tmp/out",
             "--beam", "40", "--retry_beam", "160", "--num_jobs", "8", "--clean", "--output_format", "json"],
            capture_output=True, text=True, check=False,
        )  # fmt: skip
        if done.returncode != 0:
            raise RuntimeError((done.stdout + done.stderr)[-3000:])
        for path in Path("/tmp/out").rglob("*.json"):
            tiers = json.loads(path.read_text(encoding="utf-8"))["tiers"]
            files[f"{path.parent.name}/{path.stem}"] = {"words": tiers["words"]["entries"], "phones": tiers["phones"]["entries"]}
    out = Path(f"/work/out/{name}/mfa")
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{surah:03d}.json").write_text(json.dumps({"files": files}, ensure_ascii=False), encoding="utf-8")
    volume.commit()
    return len(files)


@app.function(image=engine, cpu=2, memory=8192, timeout=3600, max_containers=40, volumes={"/work": volume})
def merge(name: str, surah: int) -> str:
    """The aligner's answer folded into the engine's; the finished result, as text."""
    volume.reload()
    out, recording = Path(f"/work/out/{name}"), f"{name}_{surah:03d}"
    for folder in ("demo", "refine"):
        Path(f"{REPO}/data/{folder}").mkdir(parents=True, exist_ok=True)
    shutil.copy(out / "raw" / f"{surah:03d}.json", f"{REPO}/data/demo/{recording}.json")
    shutil.copy(out / "index" / f"{surah:03d}.json", f"{REPO}/data/refine/index.json")
    shutil.copy(out / "mfa" / f"{surah:03d}.json", f"{REPO}/data/refine/mfa.json")
    _run("python", f"{REPO}/tools/refine.py", "merge")
    return Path(f"{REPO}/data/demo/{recording}.json").read_text(encoding="utf-8")


@app.local_entrypoint()
def main(name: str, source: str, model: str = "tawqit-small", surahs: str = "", only_merge: bool = False) -> None:
    data = HERE.parent / "data"
    with volume.batch_upload(force=True) as batch:
        batch.put_directory(data / "vendor" / model, f"/model/{model}")
        for file in ("quran_hafs.dict", "quran_hafs_acoustic.zip"):
            batch.put_file(data / "vendor" / "mfa-quran-hafs" / file, f"/mfa/{file}")
    numbers = [int(s) for s in surahs.split(",")] if surahs else list(range(1, 115))
    if not only_merge:
        heard = list(listen.starmap([(name, n, source, model) for n in numbers]))
        for line, _ in heard:
            print(line, flush=True)
        fresh = [n for n, (_, new) in zip(numbers, heard) if new]
        timed = list(phones.starmap([(name, n) for n in fresh]))
        print(f"the aligner timed {sum(timed)} breath groups in {len(fresh)} surahs; the rest it had timed before", flush=True)
    out = data / "reciters" / name
    out.mkdir(parents=True, exist_ok=True)
    for n, text in zip(numbers, list(merge.starmap([(name, n) for n in numbers]))):
        record = json.loads(text)
        record["audio"] = source.format(surah=n)  # the copy made there to play from is not brought back
        record.pop("play", None)
        (out / f"{n:03d}.json").write_text(json.dumps(record, ensure_ascii=False), encoding="utf-8")
    print(f"{len(numbers)} surahs: {out}")
