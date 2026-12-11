---
license: cc0-1.0
language: ar
pretty_name: Tawqit Quran Timings
task_categories: [automatic-speech-recognition]
tags: [quran, recitation, word-timing, forced-alignment, tajweed, arabic]
size_categories: [1M<n<10M]
configs:
  - config_name: words
    data_files: "words/*.jsonl"
  - config_name: ayahs
    data_files: "ayahs/*.jsonl"
  - config_name: surahs
    data_files: "surahs/*.jsonl"
  - config_name: reciters
    data_files: "reciters.jsonl"
---

# Tawqit Quran Timings

[🎧 Demo](https://huggingface.co/spaces/kkamranxyz/tawqit) · [📚 Dataset](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings) · [🔤 tawqit-letters](https://huggingface.co/kkamranxyz/tawqit-letters) · [🎯 tawqit-edges](https://huggingface.co/kkamranxyz/tawqit-edges) · [💻 Code](https://github.com/spa5k/tawqit)

![Tawqit: 10 recitations, 305 hours, 799,520 word readings](images/overview.png)

Word- and letter-level timings for ten complete recitations of the Quran: 305 hours,
799,520 word readings, each with its letters and their tajweed rules, made by
[tawqit](https://github.com/spa5k/tawqit) with no hand labelling and no hint of what was
recited.

Each recording is a whole surah as [QuranicAudio](https://quranicaudio.com) publishes it. The
recordings are not included; every surah's row gives its address, and times are milliseconds
from the start of that file as decoded.

![The ten reciters](images/reciters.png)

<details><summary>The same as a table</summary>

| Reciter | Style | Hours | Words found, of 77,430 | Unsure | Words read again | Letters timed by the aligner |
|---|---|---|---|---|---|---|
| Hani ar-Rifai | murattal | 25.3 | 77,430 | 199 | 1,724 | 98.7% |
| Abdur-Rahman as-Sudais | murattal | 21.0 | 77,429 | 68 | 1,809 | 98.2% |
| Sa'ud ash-Shuraym | murattal | 18.1 | 77,427 | 43 | 1,697 | 99.3% |
| Abu Bakr ash-Shatri | murattal | 25.8 | 77,429 | 36 | 4,972 | 99.6% |
| Mahmoud Khalil al-Husary | murattal | 42.6 | 77,411 | 270 | 1,511 | 99.4% |
| Muhammad Siddiq al-Minshawi | murattal | 28.8 | 77,430 | 48 | 2,195 | 99.5% |
| Abdul Basit Abdus-Samad | murattal | 31.0 | 77,430 | 73 | 2,142 | 99.6% |
| Abdul Basit Abdus-Samad | mujawwad | 58.6 | 77,321 | 834 | 3,634 | 97.1% |
| Yasser ad-Dussary | murattal | 25.9 | 77,429 | 59 | 4,388 | 98.2% |
| Khalifah al-Tunaiji | murattal | 27.5 | 77,430 | 50 | 1,282 | 99.4% |

</details>

## What is in it

| File | One row for |
|---|---|
| `reciters.jsonl` | a reciter: name, style, riwayah, hours, words found, how many it is unsure of, words read again |
| `surahs/RECITER.jsonl` | a surah: its recording's address, its length, the words not found |
| `ayahs/RECITER.jsonl` | an ayah: when its last reading starts and ends |
| `words/RECITER.jsonl` | a word as it was read, repeats included: its times, confidence, and its letters with their times and tajweed rule |

```python
from datasets import load_dataset
words = load_dataset("kkamranxyz/tawqit-quran-timings", "words", split="train")
```

A word row:

```json
{"reciter": "hani-ar-rifai", "surah": 1, "ayah": 2, "word": 1, "text": "ٱلۡحَمۡدُ", "start_ms": 5080, "end_ms": 6100, "confidence": 0.984, "repeat": false, "last_reading": true, "refined": true, "letters": [{"text": "ٱ", "start_ms": 5080, "end_ms": 5160, "rule": null}, ...]}
```

- `repeat` is true for a word read again: a reciter who goes back to an earlier word in the
  ayah. Every reading is kept; `last_reading` marks the one the ayah's times are taken from.
- `refined` is true where a phone-level aligner timed the word's letters; elsewhere they are
  the letter model's, in 40 ms steps.
- A letter of no length is one that is written and not sounded on its own (the alif of al-,
  a lam that merges into the next letter), or one shared with the next word.
- `confidence` is the letter model's; under 0.5 counts as unsure above.

## How it was made

![The demo: Hani ar-Rifai reciting al-Kahf](images/demo.png)

1. [tawqit-letters](https://huggingface.co/kkamranxyz/tawqit-letters), a Conformer-CTC letter
   model, hears the recording and the engine finds where in the Quran it is and aligns every
   word, repeats included, with pauses taken from the silences.
2. A phone-level aligner, [MFA](https://montreal-forced-aligner.readthedocs.io) with
   [Quran-Lab/mfa-quran-hafs](https://huggingface.co/Quran-Lab/mfa-quran-hafs), times each
   breath group's letters more finely.
3. [tawqit-edges](https://huggingface.co/kkamranxyz/tawqit-edges) moves the joins between words
   read straight on to where the sound shows them (a hiss, a closing of the mouth).

## How good it is

- On 238 passages by 8 reciters the letter model was not trained on, with no hint of where
  they are: 10,955 of 10,959 words found; ayah edges and pauses within 20 ms for 87 to 95% on
  clean audio.
- Where a word follows another with no pause and the sound shows its start: 95% or more within
  20 ms.
- On Hani ar-Rifai's whole Quran, set against the sound itself: ayah ends 15 ms from where the
  voice stops at the median; quran.com's own timings of the same recitation are 523 ms.

## Know before you use it

- Seven of the ten reciters are among the 16 whose EveryAyah recordings the letter model was
  trained on (other recordings than these). Hani ar-Rifai and Khalifah al-Tunaiji are not.
- Abdul Basit's mujawwad is the hardest, with its long held sounds: it has the most words the
  model is unsure of, and the most whose letters the aligner could not time.
- The few words not found are mostly a surah's first word, run together with the basmala.
- Riwayah Hafs only. Times are machine-made: check them before you rely on one.

## Licence

The timings are CC0: use them for anything. The recordings belong to their reciters and
publishers and are not part of this dataset.
