"""Write a folder of results out as the data of the demo built as a site of its own.

    uv run python tools/demo_static.py RESULTS_FOLDER SITE_FOLDER

Each result in RESULTS_FOLDER must have `audio` set to where the recording is published, as
tools/release_dataset.py's do; the site plays it from there. Written into SITE_FOLDER/data:

    recordings.json         the list the page shows, with each recording's address
    recordings/NAME.json    each result, less what is only of use on the machine that made it

Build the page first (a build empties its folder), then write the data beside it:

    VITE_TAWQIT_STATIC=1 demo/node_modules/.bin/vite build demo --base ./ --outDir SITE_FOLDER
"""

import json
import sys
from pathlib import Path

# Not published: where the marks were on the machine that made them, the engine's times before
# the aligner's (the dataset has the final ones), and someone else's timings of the recording.
DROP = ("marks", "reference", "play")
DROP_WORD = ("coarse", "coarse_letters")


def main(results: Path, site: Path) -> None:
    out = site / "data" / "recordings"
    out.mkdir(parents=True, exist_ok=True)
    listed = []
    for path in sorted(results.glob("*.json")):
        r = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(r, dict) or "words" not in r:
            continue
        if not str(r.get("audio", "")).startswith("https://"):
            sys.exit(f"{path.name}: its audio is not a published address")
        for key in DROP:
            r.pop(key, None)
        for w in r["words"]:
            for key in DROP_WORD:
                w.pop(key, None)
        (out / f"{r['name']}.json").write_text(json.dumps(r, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        words = [w for w in r["words"] if w["word"] > 0]
        listed.append({
            "name": r["name"], "title": r.get("title"), "seconds": r["seconds"], "made": r.get("made"), "words": len(words),
            "first": f"{words[0]['surah']}:{words[0]['ayah']}" if words else "",
            "last": f"{words[-1]['surah']}:{words[-1]['ayah']}" if words else "", "audio": r["audio"],
        })  # fmt: skip
    (site / "data" / "recordings.json").write_text(json.dumps(listed, ensure_ascii=False), encoding="utf-8")
    print(f"{len(listed)} recordings into {site / 'data'}")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
