"""Run the Montreal Forced Aligner with the Quran-Lab Hafs model on this machine.

    uv run python tools/mfa_local.py                         # every recording in the corpus
    uv run python tools/mfa_local.py NAME [NAME ...]         # only these; the rest keep their answers

The same job as tools/mfa_modal.py, for when the audio should not leave the machine. It needs
the aligner itself, which is not a Python package: install it once with micromamba,

    micromamba create -p data/tools/mfa-env -c conda-forge montreal-forced-aligner=3.4.1

or pass `--mfa` to say where an `mfa` program is.
"""

import argparse
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def align(corpus: Path, model: Path, mfa: Path, jobs: int) -> dict:
    """Align every clip under `corpus`; the answer in the form tools/refine.py reads."""
    with tempfile.TemporaryDirectory() as out:
        # The aligner looks for its helper programs next to itself.
        env = {**os.environ, "MFA_ROOT_DIR": str(DATA / "tools" / "mfa-root"), "PATH": f"{mfa.parent}{os.pathsep}{os.environ['PATH']}"}
        done = subprocess.run(
            [str(mfa), "align", str(corpus), str(model / "quran_hafs.dict"), str(model / "quran_hafs_acoustic.zip"), out,
             "--beam", "40", "--retry_beam", "160", "--num_jobs", str(jobs), "--clean", "--output_format", "json"],
            capture_output=True, text=True, env=env,
        )  # fmt: skip
        result: dict = {"returncode": done.returncode, "log": (done.stdout + done.stderr)[-4000:], "files": {}}
        for path in Path(out).rglob("*.json"):
            tiers = json.loads(path.read_text(encoding="utf-8"))["tiers"]
            result["files"][f"{path.parent.name}/{path.stem}"] = {
                "words": tiers["words"]["entries"],
                "phones": tiers["phones"]["entries"],
            }
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Align the breath groups in a corpus on this machine.")
    parser.add_argument("names", nargs="*", help="recordings to align; all of them if none is given")
    parser.add_argument("--corpus", type=Path, default=DATA / "refine" / "corpus")
    parser.add_argument("--out", type=Path, default=DATA / "refine" / "mfa.json")
    parser.add_argument("--model", type=Path, default=DATA / "vendor" / "mfa-quran-hafs")
    parser.add_argument("--mfa", type=Path, default=DATA / "tools" / "mfa-env" / "bin" / "mfa")
    parser.add_argument("--jobs", type=int, default=max((os.cpu_count() or 2) - 2, 1))
    args = parser.parse_args()
    missing = [n for n in args.names if not (args.corpus / n).is_dir()]
    if missing:
        parser.error(f"not in the corpus: {', '.join(missing)}. Run tools/refine.py prepare first.")
    if not args.mfa.exists():
        parser.error(f"no aligner at {args.mfa}; see the top of this file")

    if args.names:
        # Only these: a corpus of their folders alone, and their answers put in among the others'.
        with tempfile.TemporaryDirectory() as part:
            for name in args.names:
                shutil.copytree(args.corpus / name, Path(part) / name)
            result = align(Path(part), args.model, args.mfa, args.jobs)
        kept = json.loads(args.out.read_text(encoding="utf-8")) if args.out.exists() else {"files": {}}
        stale = [key for key in kept["files"] if key.split("/")[0] in args.names]
        for key in stale:
            del kept["files"][key]
        kept["files"].update(result["files"])
        kept["returncode"], kept["log"] = result["returncode"], result["log"]
        merged = kept
    else:
        merged = result = align(args.corpus, args.model, args.mfa, args.jobs)
    print("exit", result["returncode"], "clips aligned", len(result["files"]))
    print(result["log"][-1200:])
    if result["returncode"] != 0:
        raise SystemExit("the aligner failed; nothing was written")
    partial = args.out.with_name(f".{args.out.name}.partial")
    partial.write_text(json.dumps(merged, ensure_ascii=False), encoding="utf-8")
    partial.replace(args.out)


if __name__ == "__main__":
    main()
