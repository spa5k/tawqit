"""Run train.py on a graphics card at Modal (https://modal.com).

    python train.py pack --data data/exp10 --to data/exp10/packed/studio
    python train.py pack --data data/exp10/tlog --to data/exp10/packed/tlog
    modal run experiments/exp10_finetune/train_modal.py::upload
    modal run --detach experiments/exp10_finetune/train_modal.py::start --name full --steps 10000
    modal volume get ctc-train runs/full/train.log -
    modal run experiments/exp10_finetune/train_modal.py::models --run full --steps 5000,10000 --shares 1,0.5
    modal volume get ctc-train models/full-10000 data/exp10/models/

`upload` puts on the volume `ctc-train` the packed folders under data/exp10/packed (or
those named with --folders), the rooms if data/exp10/rooms.npz is there, the published
checkpoint and its code. `start`
trains from them and leaves, in runs/NAME on the volume, a log and the model as it was at
each check. A run that is stopped goes on from its last check when started again under the
same name. `models` writes, for each of the steps and each share of the way from the
published weights to the trained ones, the model as the engine reads it, in models/ on the
volume: RUN-STEP, or RUN-STEP-blendNN where the share is not all of the way.
"""

import shutil
import subprocess
from pathlib import Path

import modal

HERE = Path(__file__).resolve().parent

app = modal.App("ctc-train")
image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.15.0", "numpy", "scipy", "soxr", "soundfile", "pyyaml", "onnx", "onnxruntime")
    .add_local_file(HERE / "train.py", "/root/train.py")
)
volume = modal.Volume.from_name("ctc-train", create_if_missing=True)


@app.function(image=image, gpu="L4", cpu=16, memory=24576, timeout=4 * 3600, volumes={"/work": volume})
def train(name: str, folders: list[str], arguments: list[str], rooms: bool) -> int:
    out = Path("/work/runs") / name
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree("/work/data", "/tmp/data", dirs_exist_ok=True)  # read from the machine's own disk, not across the network
    cmd = ["python", "-u", "/root/train.py", "train", "--code", "/work/code", "--init", "/work/model.pt",
           "--out", str(out), "--data", *[f"/tmp/data/{f}" for f in folders], *arguments]  # fmt: skip
    if rooms:
        cmd += ["--rooms", "/work/rooms.npz"]
    with (out / "train.log").open("a") as log:
        log.write(" ".join(cmd) + "\n")
        run = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in run.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
            if "held back" in line:
                volume.commit()  # each check's model is on the volume as soon as it is written
    volume.commit()
    return run.wait()


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/work": volume})
def export(run: str, step: int, share: float) -> str:
    label, checkpoint = f"{run}-{step}", f"/work/runs/{run}/step_{step:05d}.pt"
    if share < 1:
        label, mixed = f"{label}-blend{round(share * 100):02d}", "/tmp/mixed.pt"
        subprocess.run(["python", "/root/train.py", "blend", "--init", "/work/model.pt", "--checkpoint", checkpoint,
                        "--share", str(share), "--out", mixed], check=True)  # fmt: skip
        checkpoint = mixed
    subprocess.run(["python", "/root/train.py", "export", "--code", "/work/code", "--checkpoint", checkpoint,
                    "--to", f"/work/models/{label}"], check=True)  # fmt: skip
    volume.commit()
    return label


@app.local_entrypoint()
def models(run: str, steps: str, shares: str = "1") -> None:
    jobs = [(run, int(step), float(share)) for step in steps.split(",") for share in shares.split(",")]
    print(*export.starmap(jobs))


@app.local_entrypoint()
def upload(folders: str = "") -> None:
    root = HERE.parents[1] / "data"
    small, packed = root / "vendor" / "quran-asr-small", root / "exp10" / "packed"
    with volume.batch_upload(force=True) as batch:
        batch.put_file(small / "model.pt", "/model.pt")
        batch.put_directory(small / "code", "/code")
        for name in folders.split(",") if folders else sorted(f.name for f in packed.iterdir() if f.is_dir()):
            batch.put_directory(packed / name, f"/data/{name}")
        if (root / "exp10" / "rooms.npz").exists():
            batch.put_file(root / "exp10" / "rooms.npz", "/rooms.npz")


@app.local_entrypoint()
def start(
    name: str, folders: str = "studio,tlog", mix: str = "", steps: int = 10000, batch_seconds: float = 160.0,
    workers: int = 24, check_every: int = 1250, rooms: bool = True,
) -> None:  # fmt: skip
    """`folders` are names under data/exp10/packed, and `mix` the share of the sound drawn from each."""
    arguments = ["--steps", str(steps), "--batch-seconds", str(batch_seconds), "--workers", str(workers),
                 "--check-every", str(check_every)]  # fmt: skip
    if mix:
        arguments += ["--mix", *mix.split(",")]
    print("exit", train.remote(name, folders.split(","), arguments, rooms))
