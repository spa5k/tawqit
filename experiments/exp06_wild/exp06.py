"""Experiment 6: recordings from the wild, with no hints.

More surahs from QuranicAudio, and recitations found on YouTube: studio uploads, children,
stage and prayer recordings, a phone in a mosque, rain mixed over the voice, a learner being
taught, another riwayah, and an English reading as something that should find no Quran.

There is no timing truth for any of these. What can be checked is what was found: for each
recording the title says what should be in it, and the report sets that beside what the
engine found.

    uv run python -I experiments/exp06_wild/exp06.py fetch     # needs yt-dlp on the path
    uv run python -I experiments/exp06_wild/exp06.py run
    uv run python -I experiments/exp06_wild/exp06.py report
"""

import json
import os
import subprocess
import sys
import urllib.request
from collections import Counter
from pathlib import Path

from tawqit.acoustic import Acoustic
from tawqit.cli import name_of, write
from tawqit.letters import Tajweed
from tawqit.locate import Locator
from tawqit.text import Corpus

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
# Another acoustic model with the same alphabet can be tried by naming its folder in TAWQIT_MODEL.
MODEL = Path(os.environ.get("TAWQIT_MODEL") or DATA / "vendor" / "quran-asr-tiny")
DEMO = DATA / "demo"

# QuranicAudio path, what it is. The surah is the file's number.
QURANICAUDIO = [
    ("idrees_abkar/050", "Idrees Abkar, surah 50"),
    ("bandar_baleela/complete/075", "Bandar Baleela, surah 75"),
    ("raad_mohammad_al_kurdi/mp3/055", "Raad al-Kurdi, surah 55 (a refrain 31 times)"),
    ("wadee_hammadi_al-yamani/012", "Wadee al-Yamani, surah 12"),
    ("khayat/036", "Abdullah Khayat, surah 36"),
    ("minshawi_mujawwad/087", "al-Minshawi mujawwad, surah 87"),
    ("husary_muallim_kids_repeat/078", "al-Husary teaching, children repeat each ayah, surah 78"),
    ("mahmood_khaleel_al-husaree_doori/067", "al-Husary in the riwayah of ad-Doori, surah 67"),
]

# file stem, YouTube id, what the uploader says it is, the surahs that should be found
# (empty: none; None: the title does not say).
YOUTUBE: list[tuple[str, str, str, list[int] | None]] = [
    ("short-fatiha-alafasy", "ZYaZ6Odbx_Y", "Studio: al-Fatiha, Alafasy", [1]),
    ("short-ayatul-kursi-omar-hisham", "Dai9lZ4Sne0", "Studio with effects: Ayat al-Kursi, Omar Hisham", [2]),
    ("short-duha-ridjaal-ahmed", "TYGRYtDNyrc", "Studio: surah 93, Ridjaal Ahmed", [93]),
    ("ala-abdul-rahman-mossad", "asCTZgXBklQ", "Studio: surah 87, Abdul Rahman Mossad", [87]),
    ("four-quls", "BRp2IalJzNQ", "Studio: surahs 109, 112, 113, 114 in one video", [109, 112, 113, 114]),
    ("heart-touching-unnamed", "dzLTlrwvuKs", "Produced clip, passage not named", None),
    ("tin-panipatti", "BJuCAnmWD3w", "South Asian style: surah 95", [95]),
    ("child-recitation", "4a3YggZwNe0", "A child reciting, passage not named", None),
    ("short-little-qari-before-imams", "UCpTHr6oXlw", "A child reciting before an audience", None),
    ("boy-stage-tilawat", "9VXg4fE08ww", "A boy on stage, mujawwad: \"every soul shall taste death\"", None),
    ("competition-stage", "2JEfdIi01OQ", "A competition: several reciters, a few lines each", None),
    ("boy-leads-prayer-hijr", "wpOzyhEETRw", "A boy leading prayer: surah 15, ayahs 1 to 50", [15]),
    ("taraweeh-sample", "T5oxFe22xOs", "Taraweeh, recorded in the mosque", None),
    ("short-taraweeh-phone-17s", "1_gjIZL45PU", "17 seconds of taraweeh on a phone", None),
    ("rahman-with-rain-thunder", "ecscMtZa7rQ", "Surah 55 with rain and thunder mixed over it", [55]),
    ("revert-learning-fatiha", "XuRREmT8Pow", "A learner being taught al-Fatiha, mostly talk", [1]),
    ("short-ikhlas-warsh", "dkzr0tywJxE", "Riwayah of Warsh: surah 112", [112]),
    ("qiyamah-warsh", "-EIwLNi9V-U", "Riwayah of Warsh: surah 75", [75]),
    ("non-muslim-reads-english", "DP1xovuaPvQ", "Someone reading a translation in English", []),
]


def fetch() -> None:
    for path, _ in QURANICAUDIO:
        file = DATA / "audio" / "quranicaudio" / f"{path}.mp3"
        if not file.exists():
            file.parent.mkdir(parents=True, exist_ok=True)
            request = urllib.request.Request(
                f"https://download.quranicaudio.com/quran/{path}.mp3", headers={"User-Agent": "research-client"}
            )
            with urllib.request.urlopen(request, timeout=300) as response:
                file.write_bytes(response.read())
    folder = DATA / "audio" / "youtube"
    folder.mkdir(parents=True, exist_ok=True)
    for stem, video, _, _ in YOUTUBE:
        if not list(folder.glob(f"{stem}.*")):
            subprocess.run(
                ["yt-dlp", "-q", "--no-warnings", "--no-playlist", "-f", "bestaudio[ext=m4a]/bestaudio",
                 "-o", str(folder / f"{stem}.%(ext)s"), f"https://www.youtube.com/watch?v={video}"],
                check=False,
            )  # fmt: skip


def _recordings() -> list[tuple[Path, str, list[int] | None]]:
    out: list[tuple[Path, str, list[int] | None]] = []
    for path, what in QURANICAUDIO:
        out.append((DATA / "audio" / "quranicaudio" / f"{path}.mp3", what, [int(path[-3:])]))
    for stem, _, what, expected in YOUTUBE:
        found = sorted((DATA / "audio" / "youtube").glob(f"{stem}.*"))
        if found:
            out.append((found[0], f"YouTube: {what}", expected))
    return out


def run() -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    locator = Locator(corpus)
    acoustic = Acoustic(MODEL / "model.int8.onnx", MODEL / "tokens.txt", threads=4)
    tajweed = Tajweed(DATA / "vendor" / "quran-tajweed")
    for file, what, _ in _recordings():
        print(write(file, DEMO, acoustic, corpus, locator, tajweed, title=what), flush=True)


def report(detail: bool = False) -> None:
    corpus = Corpus(DATA / "text" / "hafs_uthmani.json")
    in_surah = Counter(w.surah for w in corpus.words)
    print(f"{'recording':<58} {'length':>7} {'words':>6} {'unsure':>7}  found (share of each surah's words)")
    for file, what, expected in _recordings():
        path = DEMO / f"{name_of(file)}.json"
        if not path.exists():
            continue
        r = json.loads(path.read_text(encoding="utf-8"))
        words = [w for w in r["words"] if w["word"]]
        heard = Counter(s for s, _, _ in {(w["surah"], w["ayah"], w["word"]) for w in words})
        found = ", ".join(f"{s} ({n / in_surah[s]:.0%})" for s, n in sorted(heard.items())) or "nothing"
        unsure = sum(w["confidence"] < 0.5 for w in words) / len(words) if words else 0.0
        if expected is None:
            verdict = ""
        elif set(heard) == set(expected) or (not expected and not heard):
            verdict = "as titled"
        else:
            verdict = f"TITLE SAYS {expected or 'no Quran'}"
        length = f"{int(r['seconds'] // 60)}:{int(r['seconds'] % 60):02d}"
        print(f"{what[:58]:<58} {length:>7} {len(words):>6} {unsure:>7.0%}  {found}  {verdict}")
        if detail:
            # Runs of ayahs in the order recited: surah:first-last @ minute:second.
            runs: list[list] = []
            for w in words:
                if runs and runs[-1][0] == w["surah"] and 0 <= w["ayah"] - runs[-1][2] <= 1 and not w["repeat"]:
                    runs[-1][2] = w["ayah"]
                else:
                    runs.append([w["surah"], w["ayah"], w["ayah"], w["start"]])
            print("      " + "  ".join(f"{s}:{a}-{b}@{int(t // 60)}:{int(t % 60):02d}" for s, a, b, t in runs[:14]) + (" ..." if len(runs) > 14 else ""))


if __name__ == "__main__":
    {"fetch": fetch, "run": run, "report": report, "detail": lambda: report(detail=True)}[sys.argv[1]]()
