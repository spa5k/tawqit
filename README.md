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

### Finer timing (optional)

The engine alone times letters roughly. A phone-level aligner, run on [Modal](https://modal.com),
times every sound inside each run of joined words, which sharpens word and letter starts and
gives the length of every held vowel and nasal:

```sh
uv run python tools/refine.py prepare
modal run tools/mfa_modal.py --corpus data/refine/corpus --out data/refine/mfa.json
uv run python tools/refine.py merge
```

It needs `data/vendor/mfa-quran-hafs/` (the dictionary and acoustic model from
[Quran-Lab/mfa-quran-hafs](https://huggingface.co/Quran-Lab/mfa-quran-hafs)) and
`data/text/quran-transcript/uthmani.xml` (the Tanzil text that dictionary is keyed on).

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

- 99.85% of words found, none placed in the wrong passage.
- Ayah starts and ends, and word edges at a mid-ayah pause, within 20 ms of where the sound
  starts or stops for 86–94% of edges on clean audio (81–89% with 10 dB background noise).
  Truth here is read from the signal, on the 55 passages quiet enough to allow it.
- Words spoken with no pause before them: about 20 ms median error with the engine alone and
  8 ms with the finer timing (50% and 80% within 20 ms), checked only on words that begin with
  a hissing sound.
- Letters inside a word, checked the same way: 16 ms median alone, 7 ms with the finer timing.
- Clips of 10 seconds or more are placed correctly 97–98% of the time and wrongly 0.3%; clips of
  3 to 5 seconds are often ambiguous, and the ambiguity is reported.
- 76–93 times faster than real time on four CPU threads.

Six full recordings from QuranicAudio (two studio, two live taraweeh, two with an English
translation read between ayahs) come out with every ayah in order; one word is missed in one of
them.

On 6,828 phone clips by about 1,290 learners who are not Arabic speakers (a public
crowdsourced set, mostly one ayah of al-Fatiha or of a short surah per clip):

- Of the clips a person judged to be the prompted ayah, the letter search alone puts 93–96% on
  that ayah (ties counted), whether the reading was judged correct or not.
- The engine reports words only when a clip has 25 letters or more: 90% of those with 40 or
  more, 9 of the 13 with 25 to 39, and none of the shorter ones, which are most of the set.
  It never placed one elsewhere.
- Of 1,640 clips that should hold no Quran (an isti'adha, the adhan, the tashahhud, clips judged
  unrelated), it reported words in 57, and the nine looked at do hold the ayahs it reported.

Each number comes from a script under `experiments/`.

## What is not known

- **Accuracy against human labels.** There are none yet. A second aligner of a different kind
  disagrees with this one by more than 300 ms on 7–9% of unpaused word starts, mostly where a
  nasal sound merges two words, and nothing here can say which is right.
- **Letter timing.** Measured only where a hissing letter follows a voiced one. Where two
  like sounds meet (a vowel into a nasal, say) nothing here can check it.
- **Tajweed.** The colours are the rules the text calls for. Held lengths are measured, but
  the "count" they are expressed in is estimated from the reciter's own natural madds.
- **Other riwayat, real noise, music, heavy echo.** Only Hafs was tested; noise and echo were
  synthetic, and with heavy echo word ends run 150–250 ms late.

## Playing audio against the timings

Timings are in the time of the decoded audio. Some MP3 files have no seek table, and a
browser then guesses a position from the nominal bitrate when asked to seek. In one of the
test recordings that guess runs ahead by 0.47%: 0.8 s three minutes in, 5.6 s at twenty
minutes, which looks like the highlight lagging by a word or two. `tawqit` therefore writes a
lossless FLAC copy next to its results (`data/demo/audio/`), which seeks exactly, and the demo
plays that. Anyone using the timings with the original files needs to check this first.

## Layout

- `src/tawqit/` — the engine: `acoustic`, `locate`, `align`, `timing`, `track`, `letters`, `cli`.
- `experiments/` — one folder per experiment, each a script that reproduces its numbers.
- `demo/` — the page (Vite, Solid 2).
- `tools/fetch_data.py` — downloads what `data/` needs.
- `tools/refine.py`, `tools/mfa_modal.py` — the optional finer timing.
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
| Learner clips in experiment 7 | [RetaSy/quranic_audio_dataset](https://huggingface.co/datasets/RetaSy/quranic_audio_dataset) (Salameh et al., [arXiv 2405.02675](https://arxiv.org/abs/2405.02675)) | none stated; not redistributed here |

This repository has no licence of its own yet.
