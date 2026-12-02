# tawqit

Word-by-word Quran recitation timings from any audio, with no surah or ayah given.

Give it a recording and it finds which part of the Quran is being recited, then says when each
word starts and ends. It follows a reciter who stops, goes back and reads again, and it skips
stretches that are not Quran (a translation read between ayahs, for example).

**Status: research.** Hafs only. Nothing here has been checked against human-labelled word
boundaries yet; see [what is not known](#what-is-not-known).

## Setup

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and `ffmpeg` on the path.

```sh
uv sync
uv run python tools/fetch_data.py     # model, Quran text and tajweed rules into data/
uv run tawqit path/to/recitation.mp3  # writes data/demo/<name>.json
```

To look at the result:

```sh
pnpm --dir demo install
pnpm --dir demo dev
```

The page plays the audio with the word and letter being recited highlighted, tajweed rules
coloured, repeats marked, and it reloads its data whenever `tawqit` rewrites a file.

## How it works

1. **Listen.** A 19 MB letter-recognition model (quran-asr-tiny) scores the audio in overlapping
   8-second windows.
2. **Locate.** The recognised letters are searched for in the whole Quran, about 325,000 letters,
   by edit distance. The recording is cut at silences and each piece placed; neighbours settle
   pieces that match several places or none.
3. **Align.** Each piece is fitted to the text around its place, free to start and stop at any
   word and to jump back to an earlier word.
4. **Time.** Word edges next to a pause are moved to the edges of the silence. Other word starts
   are taken from the model's letter marks, corrected for how late it marks each kind of sound.

## Measured so far

On 238 passages from 8 reciters the model was not trained on, each given with no hints:

- 99.84% of words found, none placed in the wrong passage.
- Ayah starts and ends, and word edges at a mid-ayah pause, within 20 ms of where the sound
  starts or stops for 86–94% of edges on clean audio (81–89% with 10 dB background noise).
  Truth here is read from the signal, on the 55 passages quiet enough to allow it.
- Words spoken with no pause before them: about 21 ms median error, checked only on words that
  begin with a hissing sound.
- Clips of 10 seconds or more are placed correctly 97–98% of the time and wrongly 0.3%; clips of
  3 to 5 seconds are often ambiguous, and the ambiguity is reported.
- 76–93 times faster than real time on four CPU threads.

Six full recordings from QuranicAudio (two studio, two live taraweeh, two with an English
translation read between ayahs) come out with every ayah in order; one word is missed in one of
them.

Each number comes from a script under `experiments/`.

## What is not known

- **Accuracy against human labels.** There are none yet. A second aligner of a different kind
  disagrees with this one by more than 300 ms on 7–9% of unpaused word starts, mostly where a
  nasal sound merges two words, and nothing here can say which is right.
- **Letter timing.** It is shown in the demo but has not been measured.
- **Tajweed.** The colours are the rules the text calls for, not a measurement of what the
  reciter did.
- **Other riwayat, real noise, music, heavy echo.** Only Hafs was tested; noise and echo were
  synthetic, and with heavy echo word ends run 150–250 ms late.

## Layout

- `src/tawqit/` — the engine: `acoustic`, `locate`, `align`, `timing`, `track`, `letters`, `cli`.
- `experiments/` — one folder per experiment, each a script that reproduces its numbers.
- `demo/` — the page (Vite, Solid 2).
- `tools/fetch_data.py` — downloads what `data/` needs.
- `data/` — not in the repository.

## Credits and licences of what this builds on

| What | From | Licence |
|---|---|---|
| Acoustic model | [Abdou/quran-asr-tiny](https://huggingface.co/Abdou/quran-asr-tiny) | MIT |
| Quran text | [fawazahmed0/quran-api](https://github.com/fawazahmed0/quran-api), `ara-quranuthmanihaf` | Unlicense |
| Tajweed rules | [cpfair/quran-tajweed](https://github.com/cpfair/quran-tajweed) | CC BY 4.0 |
| Text the tajweed rules index | [Tanzil](https://tanzil.net) Uthmani text | CC BY 3.0, no changes allowed |
| Mushaf typeface in the demo | KFGQPC HAFS Uthmanic Script 2.2, King Fahd Glorious Quran Printing Complex | free to use and copy unmodified, not for sale; see `demo/public/fonts/` |
| Reference aligner in experiment 3 | [Quran-Lab/mfa-quran-hafs](https://huggingface.co/Quran-Lab/mfa-quran-hafs) with the Montreal Forced Aligner | Apache-2.0 |
| Test audio | [EveryAyah](https://everyayah.com), [QuranicAudio](https://quranicaudio.com) | not redistributed here |

This repository has no licence of its own yet.
