<div align="center">

<img src="docs/images/overview.png" alt="Tawqit: every word and letter of the Quran, timed from the recitation itself" width="100%">

# Tawqit · تَوْقِيت

**Every word and every letter of a Quran recitation, timed from the audio alone.**

[![Demo](https://img.shields.io/badge/🤗_Demo-Space-1f7a5c)](https://huggingface.co/spaces/kkamranxyz/tawqit)
[![Dataset](https://img.shields.io/badge/🤗_Dataset-tawqit--quran--timings-f2a600)](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings)
[![tawqit-letters](https://img.shields.io/badge/🤗_Model-tawqit--letters-257de0)](https://huggingface.co/kkamranxyz/tawqit-letters)
[![tawqit-edges](https://img.shields.io/badge/🤗_Model-tawqit--edges-257de0)](https://huggingface.co/kkamranxyz/tawqit-edges)
[![Code licence](https://img.shields.io/badge/code-Apache--2.0-555)](LICENSE)
[![Data licence](https://img.shields.io/badge/timings-CC0-555)](https://creativecommons.org/publicdomain/zero/1.0/)

[**Listen to the demo**](https://huggingface.co/spaces/kkamranxyz/tawqit) · [Dataset](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings) · [Models](#models) · [How it works](#how-it-works) · [Research notes](docs/research.md)

</div>

---

Give tawqit any recording of the Quran, with no hint of what is recited. It finds where in the
Quran the reciter is, then times **every word and every letter**. It follows a reciter who
pauses, goes back and reads again, skips what is not Quran (a translation between ayahs, say),
and marks the tajweed rules as they were actually recited.

Everything is open: the engine, two trained models, a dataset of ten complete recitations,
and a site to listen along.

## What's released

| | | |
|---|---|---|
| 🎧 **[Demo](https://huggingface.co/spaces/kkamranxyz/tawqit)** | Ten reciters, all 114 surahs, every word and letter lit as it is heard | Space |
| 📚 **[tawqit-quran-timings](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings)** | 305 hours, 799,520 word readings, each with its letters, times and tajweed rule | CC0 |
| 🔤 **[tawqit-letters](https://huggingface.co/kkamranxyz/tawqit-letters)** | Conformer-CTC letter model, 36 MB, runs on a CPU | MIT |
| 🎯 **[tawqit-edges](https://huggingface.co/kkamranxyz/tawqit-edges)** | Marks where words start and end, every 10 ms, for the joins between words | Apache-2.0 |

<p align="center"><img src="docs/images/demo.png" alt="The demo: Hani ar-Rifai reciting al-Kahf, with tajweed colours, the letter lane and the shared sounds" width="100%"></p>

## The dataset

<p align="center"><img src="docs/images/reciters.png" alt="Ten reciters: hours, words found, unsure words, words read again, letters timed by the aligner" width="100%"></p>

```python
from datasets import load_dataset

words = load_dataset("kkamranxyz/tawqit-quran-timings", "words", split="train")
```

Times are milliseconds from the start of each surah's recording as
[QuranicAudio](https://quranicaudio.com) publishes it; the recordings themselves are not
included. See the [dataset card](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings)
for the fields.

## Models

<p align="center"><img src="docs/images/letters.png" alt="tawqit-letters against quran-asr-small" width="100%"></p>

**tawqit-letters** is [Abdou/quran-asr-small](https://huggingface.co/Abdou/quran-asr-small)
trained further so that it holds up on audio cut anywhere, phone recordings and real rooms. On
238 passages by 8 reciters neither model was trained on, it finds 10,955 of 10,959 words and
is unsure of 11× fewer words it got right.

<p align="center"><img src="docs/images/edges.png" alt="Word joins placed within 20 ms: engine 64%, with the aligner 83%, with tawqit-edges 95%" width="100%"></p>

**tawqit-edges** is [Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
trained further to mark where words start and end. Where two words are read straight on and
the second begins with a hiss, it places the join within 20 ms 95% of the time, against 64%
for the engine alone.

## Quick start

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg`.

```sh
git clone https://github.com/spa5k/tawqit && cd tawqit
uv sync
uv run python tools/fetch_data.py                                   # Quran text and tajweed rules
hf download kkamranxyz/tawqit-letters --local-dir data/vendor/tawqit-small
uv run tawqit recitation.mp3                                       # writes data/demo/<name>.json
```

Know where the recording is from? Say so, and nothing is looked for anywhere else:

```sh
uv run tawqit --surah 2 --ayahs 255 clip.wav
```

See the result in the demo, which reloads as results change:

```sh
pnpm --dir demo install && pnpm --dir demo dev
```

Optional steps sharpen the timing further: a phone-level aligner for every letter, and
tawqit-edges for the joins between words. Both are in the
[research notes](docs/research.md#finer-timing-optional).

## How it works

1. **Listen.** tawqit-letters writes the letters it hears, one guess every 40 ms, a breath at a time.
2. **Locate.** The letters are searched for in the whole Quran, about 325,000 letters, so no
   surah or ayah needs to be given.
3. **Align.** Each stretch is fitted to the text around its place, free to stop anywhere and
   to go back to an earlier word.
4. **Time.** Word edges are taken from the silences, the letter model's marks, a
   [phone-level aligner](https://huggingface.co/Quran-Lab/mfa-quran-hafs) and tawqit-edges.
5. **Read.** Each word's tajweed rules are worked out as it was recited: where the reciter
   stopped, began again or read on past an ayah's end.

Every figure above is reproduced by a script in [`experiments/`](experiments). What was
measured, how, and what is still not known is all in the [research notes](docs/research.md).

## Licence

Code: [Apache-2.0](LICENSE). Published timings: [CC0](https://creativecommons.org/publicdomain/zero/1.0/),
free for any use. What tawqit builds on keeps its own terms; see
[credits](docs/research.md#credits-and-licences-of-what-this-builds-on). Riwayah Hafs only.
