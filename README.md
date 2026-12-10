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

`tawqit` uses the acoustic model tawqit-small where `data/vendor/tawqit-small` holds it, and
quran-asr-tiny where it does not. tawqit-small is trained here and is not published, so a
fresh copy has only quran-asr-tiny, which `fetch_data.py` downloads; see
[which acoustic model](#what-is-not-known). Each result names the model that made it.

If you know where a recording is from, say so and nothing is looked for anywhere else:

```sh
uv run tawqit --surah 1 clip.wav
uv run tawqit --surah 2 --ayahs 255 clip.wav   # or a range: --ayahs 1-5
```

A clip of a few words often fits several places in the Quran ("ٱلْحَمْدُ لِلَّهِ رَبِّ ٱلْعَٰلَمِينَ"
is in six surahs). With no hint such a clip is given no words; the places it fits equally well
are listed in the result as `could_be`.

To look at the result:

```sh
pnpm --dir demo install
pnpm --dir demo dev
```

The page plays the audio with the word and letter being recited highlighted, tajweed rules
coloured, repeats and pauses marked, and it reloads its data whenever `tawqit` rewrites a file.
It has the recordings on the left, the text in the middle, and the player at the foot. Above
the controls the line being recited is drawn to scale, right to left like the text: each word
as wide as it lasted, its letters under it, and the sound beneath. Beside the text are four
lists to go through a recording by: the sounds two words share, where the reciter stopped,
how long each tajweed rule was held for, and the places worth checking by ear.

### Sounds that two words share

Recited without a pause between them, two words often meet in one sound: a noon or a tanween
merged into the next word's first letter or hidden before it, a meem meeting a meem or a ba, a
long vowel drawn out because a hamza follows. Word and letter times have to cut such a sound
somewhere, so each result also lists them as `joins`:

```json
{"words": [47, 48], "rule": "idghaam_ghunnah", "from": [1], "into": [0],
 "start": 43.32, "end": 43.68, "sound": "nasal", "fine": true}
```

`words` are the two words, `from` and `into` the letters of each that take part, `start` and
`end` when the shared sound was heard. `fine` says the phone-level aligner heard it; without
that the time is a rough one taken from the letter times. On the page the two words are tied
under the space between them, and the letters of both light up together.

In the 39 recordings here there are 1,732 joins, about one for every seven words, and 1,475 of
them were heard by the aligner. 37 are between an ayah's last word and the next ayah's first,
where the reciter read on.

A noon merged into the next word's first letter with a nasal sound, and a meem into a meem,
is a doubled letter: its first half ends one word and its second begins the next. So the
boundary between the two words is put in the middle of that sound. The aligner by itself
gives nearly all of it to the second word, which left a word like "min" a few hundredths of
a second long.

### Reading as it was recited

The tajweed rules marked on the text assume each ayah is read straight through and stopped at
its end. Reciters also stop inside an ayah and read on past the end of one, and then other
rules hold. Each word's `rules` are therefore the ones that held as it was recited (the
text's own are kept in `written` where they differ):

- stopped on, a word runs into nothing: no merging or hiding of its noon or tanween, a long
  vowel or soft letter before its last letter may be drawn out to 2, 4 or 6 counts, a last
  letter of qalqalah bounces;
- begun on, a word's first letter takes nothing in, and its alif of joining is sounded;
- read on past an ayah's end, the last word joins the next one's first, and the rules of
  stopping on it do not hold.

Each result also lists `stops`, every silence of 0.3 s or more with the stopping sign the
mushaf writes there (must stop, better to stop, may stop, better to go on, saktah, or none)
and whether the reciter then went on or went back; and `passed`, the ayah ends, "must stop"
signs and saktahs read through. In the recordings here there are 804 stops inside an ayah:
233 at a sign, 571 where there is none, and after 88 of those the reciter went back before
going on. 131 ayah ends were read past.

`judged` says how each held sound was kept: the reciter's usual length for each rule, and
the sounds held for under half of that or over twice it. A count is whatever the reciter
makes it, so sounds are measured against the reciter's own, not against a clock.

How far to trust this (`experiments/exp09_reading`): the rules of stopping, taken off every
ayah's last word and worked out again from its letters, come back as the annotation marks
them for 6,230 of 6,236. The rule joining two words, worked out from spelling alone, is the
one the annotation marks for 99.69% of the 13,041 pairs either of them joins inside an ayah;
most of the rest are letters merged for being alike ("qad tabayyana"), which are not looked
for across an ayah's end. The judging is the weak part: studio reciters get 9% of their held
sounds called short or long, which is mostly the measurement, so only a much higher share
says anything about a reciter. A long vowel before a hamza in its own word is not judged at
all, its measured lengths not being believable, nor one before a stop.

### Finer timing (optional)

The engine alone times letters roughly. A phone-level aligner, run on [Modal](https://modal.com),
times every sound inside each run of joined words, which sharpens word and letter starts and
gives the length of every held vowel and nasal:

```sh
uv run python tools/refine.py prepare
modal run tools/mfa_modal.py --corpus data/refine/corpus --out data/refine/mfa.json
uv run python tools/refine.py merge
```

The aligner also runs on your own machine, so that the audio goes nowhere. Install it once
with [micromamba](https://mamba.readthedocs.io) and use `tools/mfa_local.py` for the middle
step; it gave the same phones and the same boundaries as the run on Modal for the recording it
was checked on, and took 29 seconds for 20 minutes of audio on a laptop.

```sh
micromamba create -p data/tools/mfa-env -c conda-forge montreal-forced-aligner=3.4.1
uv run python tools/refine.py prepare NAME        # only this recording; all of them if none is named
uv run python tools/mfa_local.py NAME
uv run python tools/refine.py merge
```

It needs `data/vendor/mfa-quran-hafs/` (the dictionary and acoustic model from
[Quran-Lab/mfa-quran-hafs](https://huggingface.co/Quran-Lab/mfa-quran-hafs)) and
`data/text/quran-transcript/uthmani.xml` (the Tanzil text that dictionary is keyed on).

### Joins from a second model (optional)

Where a word begins with a hiss straight after a voiced sound, a second and much larger
model finds its start more exactly than the engine or the phone-level aligner do (95% within
20 ms on the test reciters, against 64% and 83%), and so where one begins with a ta, a kaf,
a qaf or a fa straight after a vowel (95 to 100%). It is Cohere Transcribe 2 nano trained
further here on recitation (`experiments/exp12_transcribe`; the trained model is not
published yet). It runs apart from the engine, with torch and a graphics card, and writes
for each recording how strongly a word starts at each 10 ms of it:

```sh
python tools/marks.py MODEL_FOLDER data/marks FILE [FILE ...]
uv run tawqit --marks data/marks FILE [FILE ...]
```

`tawqit` then moves those joins to the marks, `tools/refine.py merge` moves them again
after the finer timing, and `tools/refine.py marks` does it for results already made. No
other join is touched: at the rest the model only gives the engine's own times back (see
[what is not known](#what-is-not-known)).

## How it works

1. **Listen.** A letter-recognition model scores the audio a breath at a time: tawqit-small
   (36 MB), or quran-asr-tiny (19 MB). The published models were trained on single ayahs,
   and given sound that stops mid-phrase they drop or
   hold back the letters at the cut, so the recording is cut in the middle of its rests into
   breaths of up to 8 seconds, each scored by itself. A breath longer than that is scored in
   overlapping windows. Short breaths are scored in such windows as well, and where the
   windows heard under half the letters a breath gave alone, the windows are believed: that
   is how a translation read between ayahs, which the model writes as letters too, is kept
   out.
2. **Locate.** The recognised letters are searched for in the whole Quran, about 325,000 letters,
   by edit distance. The recording is cut at silences and each piece placed; neighbours settle
   pieces that match several places or none. A clip too short to have neighbours is placed
   only if nearly every letter matches one place and no other.
3. **Align.** Each piece is fitted to the text around its place, free to start and stop at any
   word and to jump back to an earlier word.
4. **Time.** Word edges next to a pause are moved to the edges of the silence. Other word starts
   are taken from the model's letter marks, corrected for how late it marks each kind of sound
   (a qaf by 80 ms more: it is marked as it is let go, and begins as the mouth closes).
   The end of a word before a long pause is often marked late, in the pause or as the next
   word begins; such letters are recognised by being marked where nothing sounds, and are
   not held against the word. A silence is not always a pause: a doubled stop is held
   closed for a quarter of a second and more ("rabbi", "hatta"). A silence with letters of
   one word marked on both sides of it is taken for that, and parts no words; in the test
   passages that is one silence in nine of those beside a word boundary.
   Where a recording's pauses hold the room's sound or its echo, not far under the voice,
   nothing in it reads as silent. There a stretch is a pause if the loudness itself sinks to
   the background's and stays there (`signal.rests`), except where the text has the two
   words meet in a held nasal sound, which on such a recording is no louder than the room.

## Measured so far

These figures are with tawqit-small. The two published models are set beside it under
[which acoustic model](#what-is-not-known).

On 238 passages from 8 reciters no model here was trained on, each given with no hints:

- 99.96% of words found (10,955 of 10,959), none placed in the wrong passage.
- Ayah starts and ends, and word edges at a mid-ayah pause, within 20 ms of where the sound
  starts or stops for 87–95% of edges on clean audio (81–88% with 10 dB background noise).
  Truth here is read from the signal, on the 55 passages quiet enough to allow it.
- Whether a pause is found at all can be asked of every recording: the passages are single
  ayahs' files set end to end, so the reciter stopped at each join of two ayahs. On the four
  recordings with 23 dB or more from loud to quiet a pause is found at all 414 joins. On
  the four with under 20 dB, at 370 of 444. Until the loudness was asked as well (step 4
  above) it was 285, and 29 of 98 on the worst of them: half the test reciters had been
  losing pauses, and no figure here showed it, the edges being scored on quiet recordings
  only. With the pauses, 14 more places are reported in those passages where a reciter
  went back and read again. In one surah looked at closely (Ya-Sin, of the recordings
  below) there are five: each had been a single word three or four seconds long.
- Words spoken with no pause before them: 15 ms median error with the engine alone and
  8 ms with the finer timing (64% and 83% within 20 ms), checked only on words that begin
  with a hissing sound. With those starts moved to a second model's marks, 5 ms (95%); that
  model was taught where a hiss begins, so this says nothing of other words.
- Letters inside a word, checked the same way: 15 ms median alone, 7 ms with the finer
  timing (62% and 87% within 20 ms).
- Clips of 10 seconds or more are placed correctly 98.6% of the time and wrongly 0.3%; clips
  of 3 to 5 seconds are often ambiguous, and the ambiguity is reported.
- About 100 times faster than real time on four CPU threads (twelve recordings of 3 to 39
  minutes on a laptop).

Twelve recordings from QuranicAudio (studio, live taraweeh, an English translation read
between ayahs, a teacher with children repeating after him, another riwayah) come out with
every ayah they hold and every word of it found; eleven are whole surahs.

A whole Quran: the 114 surahs of Hani ar-Rifai from QuranicAudio, 25.7 hours, each surah given
with no hint of which it is (`tools/reciter_modal.py`, then `tools/reciter_export.py`):

- Every one of the 77,430 words found, in all 6,236 ayahs, and none placed in another surah.
- Unsure of 143 words (0.18%). The reciter went back and read again in 351 places.
- The phone-level aligner timed all but 455 words; those keep the engine's own times.
- Nothing says how exact these times are: his recordings are not quiet enough to read a
  truth from. He is one of the eight test reciters above, and no model here trained on him.
- The run found two faults, since mended. The last word of al-Fatiha, held for eight
  seconds, was lost where the recording was cut inside it. And the end of 16:98,
  "fasta'idh billahi mina sh-shaytani r-rajim", was taken for the isti'adha it nearly is.
  Still wrong: the basmala that opens surah 86 is not reported, three words are left
  20 ms long, and one starts before the word ahead of it has ended.

Against quran.com's own word timings for the same reciter (`tools/reference_qurancom.py`).
quran.com plays other files of his recitation than QuranicAudio's, so those 114 were timed
as well, and again every word was found. These are the timings as they stand since the
engine learned to find the pauses of such recordings (made on one machine, engine, aligner
and merge, in 28 minutes: `tools/reciter_local.sh`):

- All 77,430 words, in all 6,236 ayahs. Unsure of 199 (0.26%). He went back and read again
  in 574 places; before the pauses were found, 346 were seen. The phone-level aligner timed
  all but 152 words. Six words are left under 30 ms long, and two start before the word
  ahead of them has ended.
- The two are far apart: a word's start by 0.7 s at the median, within 100 ms for 11% of
  77,509 words and over 300 ms apart for 69%. In a short surah they are close (ad-Duha:
  0.17 s at the median). In a long one the gap wanders, in al-Baqarah from a second one way
  to 0.6 s the other.
- The recordings can settle one thing: where sound stops before a silence. Read off the
  loudness of each recording, the end of an ayah's last word is 15 ms from there at the
  median as the engine has it (5% over 300 ms) and 523 ms as quran.com has it (61% over
  300 ms). In the first quarter of a recording quran.com's are 157 ms off at the median;
  after that they come about 0.7 s before the sound stops. An ayah's first word starts
  within 20 ms of where the sound comes back for 76%.
- Those two figures were 105 ms (12% over 300 ms) and 56% while the engine missed pauses
  on these recordings and the aligner had to find them. The check and the engine's new
  test for a pause both read the loudness, so the gain is in part the engine agreeing
  with its own kind of evidence. A pause is now found at 6,006 of the 6,124 joins of two
  ayahs; it was 5,705.
- This check is rougher than the one on the test passages: none of these recordings is
  quiet enough for that (18 dB from loud to quiet at the median, where 30 was asked).
  Decoded two ways, each file comes out the same length to 26 ms.
- And one thing inside running speech: where a hiss begins. 2,766 words of these recordings
  begin with one straight after a voiced sound, and for 64% of them the hiss is clear enough
  to time. Their starts are within 20 ms of it for 98.5% (`exp12.py results`), being on the
  second model's marks. On an earlier run, with 2,939 such words, it was 62% as the engine
  alone had them and 92.5% with the phone-level aligner. The marks also hold the starts at
  a closing of the mouth, which these recordings are too full of echo to check: 5,872
  starts of the two kinds were moved to a mark in all.
- Why quran.com's times drift from these files is not known here. They may have been made
  on another copy of the audio.
- quran.com begins each word where the one before ended, silence included, and has no
  segment for 1,551 of the words (2%); al-Fatiha's first ayah is one segment. Its timings
  are fetched to be compared and are not kept in this repository.

Against another open timing set, [voltarostudio/quran-word-timings-mp3quran](https://huggingface.co/datasets/voltarostudio/quran-word-timings-mp3quran)
(139 recitations on mp3quran.net's files, made with quran-asr-tiny and forced alignment;
its times are whole steps of 40 ms). The same reciter's 114 files from mp3quran, the very
ones that set timed, went through the engine alone, with no phone-level aligner
(`experiments/exp12_transcribe/versus.py`):

- Every word found again, none in another surah. The two sets put a word's start 23 ms
  apart at the median, within 100 ms for 97%.
- Where a hiss begins (1,676 words both sides lead to the same hiss): this engine's start is
  within 20 ms for 62%, and for 97% on the second model's marks; theirs for 13%, 64 ms late
  at the median. That set takes the letter's mark as it comes, and this engine takes off
  the mark's usual delay.
- Ayah starts and ends, against where the sound comes back and where it stops. As that
  comparison was first run, the two were level at starts (36% within 20 ms here, 35% there)
  and both far out at ends, 340 ms late at the median here and 415 ms there: the engine
  found a pause at 1,270 of the 6,124 joins of two ayahs, and elsewhere an ayah's last word
  ran on to the next ayah. The cause was in how silence was looked for (see *Time* above,
  and the count of pauses among the test passages), not in this reciter: his pauses hold
  the room's sound 17 dB under his voice, and to the engine nothing in them was silent.
- With the loudness asked as well: a pause at 4,622 of those joins. Ayah ends within 20 ms
  for 51%, 20 ms late at the median, 12% over 300 ms (theirs: 0.4%, 410 ms, 86%). Ayah
  starts within 20 ms for 73% (theirs 35%). This check reads the loudness, as the new test
  does, so it is the engine agreeing with its own kind of evidence; the other set's figures
  are the same either way.
- The pauses also bring out second readings. The engine now reports 574 places where he
  went back and read again, against 347; of the 247 new ones, 91% come after a pause (0.4 s
  at the median), most are the word he stopped on or the one before it, and the two
  readings are about as long as each other. Before, such a pair was one word two to four
  seconds long. Every one of the 77,430 words is still found; the words the engine is
  unsure of went from 169 to 227.

The page shows both for these recordings. A switch puts quran.com's timings beside the
engine's: in the text the word quran.com has sounding is underlined as the engine's is
boxed, the line at the foot gives quran.com's words a row of their own under the engine's,
and a list goes through the words whose starts are furthest apart. An entry at the head of the
list shows all of them together: a stretch of sound as each side times it, both against
where the sound stops, the gap through the longest recordings, and every surah's own gap.

On 6,828 phone clips by about 1,290 learners who are not Arabic speakers (a public
crowdsourced set, mostly one ayah of al-Fatiha or of a short surah per clip):

- Of the 808 clips a person judged to be the prompted ayah, with no hint the engine reports the
  prompted words for 58% and for another 32% offers the prompt among places that fit equally
  well. It placed none anywhere else.
- Told the surah, it reports the prompted words for 85% (87% of readings judged correct, 83% of
  those judged wrong) and offers the prompt as a choice for another 11%; most of those are
  "ٱلرَّحْمَٰنِ ٱلرَّحِيمِ", which is in two ayahs of al-Fatiha.
- Of 1,640 clips that should hold no Quran (an isti'adha, the adhan, the tashahhud, clips judged
  unrelated), it reported words in 96. In 78 the prompt was an isti'adha and the words reported
  are al-Fatiha's: going by the letters the model heard, people reciting al-Fatiha in answer
  to another prompt. Nobody has listened to them to make sure.

Each number comes from a script under `experiments/`.

## What is not known

- **Accuracy against human labels.** There are none yet. A second aligner of a different kind
  disagrees with this one by more than 300 ms on 7–9% of unpaused word starts, mostly where a
  nasal sound merges two words, and nothing here can say which is right.
- **Pauses on a recording with a loud background.** Under 20 dB from loud to quiet, one
  pause in six between two ayahs is still not found (74 of 444 in the test passages; a few
  of those files may simply be cut too close to leave one). Inside an ayah nothing says
  how many are missed, or taken for pauses when they are not: the phone-level aligner is no
  judge, since it misses pauses the text itself marks a stop at. What can be said is that
  a looser test finds some 30 more of the 74, and that what it adds besides includes soft
  sounds: a held nasal, the faint start of a seen.
  Loudness cannot part those from a room's sound, and neither can how periodic the sound
  is, the room being full of the voice's own echo. A model that hears the difference
  would have to be taught it; the second model here was taught the engine's pauses and
  finds no more than the engine did.
- **Letter timing.** Measured only where a hissing letter follows a voiced one. Where two
  like sounds meet (a vowel into a nasal, say) nothing here can check it.
- **Tajweed.** The colours are the rules the text calls for. Held lengths are measured, but
  the "count" they are expressed in is estimated from the reciter's own natural madds.
- **Where a shared sound divides.** A noon merged into the next word is one sound in two
  words. The phone-level aligner gives nearly all of it to the second word; the engine's own
  boundary falls late in it, at 88% of the way through at the median. The boundary is put in
  its middle for the reason given above, not because anything measured says so.
- **Which acoustic model.** Three models of one family and one alphabet run here.
  quran-asr-tiny (19 MB) and quran-asr-small (36 MB) are published by their author (MIT).
  tawqit-small is quran-asr-small trained further here, on recitation cut anywhere (the
  next point says how), with its own table of letter delays; `tawqit` uses it where it is
  present, and `--model FOLDER` names another.

  | | quran-asr-tiny | quran-asr-small | tawqit-small |
  |---|---|---|---|
  | Studio passages: words found, of 10,959 | 10,947 | 10,936 | 10,955 |
  | Studio passages: right words it is unsure of | 1.2% | 2.2% | 0.2% |
  | The same with background noise: ayah ends within 20 ms | 80% | 75% | 81% |
  | The same with added echo: words found | 10,850 | 10,905 | 10,955 |
  | Word starts with no pause, within 20 ms | 48% | 50% | 64% |
  | An ayah's last letter marked after its sound ended | 9% | 72% | 1% |
  | Clips of 10 seconds or more placed correctly | 98.0% | | 98.7% |
  | Learners judged to read the prompt: prompt reported, no hint | 52% | 60% | 58% |
  | The same, told the surah | 79% | 85% | 85% |
  | Clips that are not Quran given words, of 1,640 | 60 | 97 | 96 |
  | Two phone recordings by an ordinary reciter: unsure words | 27% | 11% | 10% |
  | One Makkah taraweeh surah: unsure words | 1% | 7% | 0% |
  | The 39 recordings here: words found | 11,806 | 11,824 | 11,955 |
  | The 39 recordings here: unsure words | 6.1% | 4.6% | 2.7% |

  - Ayah starts and ends, and word edges at a pause, are the same with all three on clean
    audio.
  - quran-asr-small loses in echo with no clear rests, where a recording is scored in
    overlapping windows and it drops letters at their cuts. Training on cut recitation is
    what mends that.
  - The clips that are not Quran but are given words by the two larger models are, going
    by the letters heard, nearly all people reciting al-Fatiha or al-Ikhlas in answer to
    another prompt. Nobody has listened to them to make sure.
  - A taraweeh clip from a phone that gives nothing with quran-asr-tiny gives 74 words
    with quran-asr-small and 122 with tawqit-small, about half of them unsure, and nobody
    has checked them.
  - The studio figures for all three are from one run on x86 machines; on an Apple
    one they differ by a word or two.
  - tawqit-small is the same network as quran-asr-small and about twice the work of
    quran-asr-tiny. Redoing the 39 recordings, 4.3 hours of audio, on four threads of a
    laptop busy with other things, it ran 60 times faster than real time and
    quran-asr-tiny 75 times.

  `TAWQIT_MODEL=<folder>` runs experiments 1 to 7 with that model; left alone they use
  quran-asr-tiny, whose results the others are kept apart from.
- **Whether to train the acoustic model further.** Both faults that step 1 and step 4 work
  around come from the models having been trained on single ayahs. `experiments/exp10_finetune`
  trains quran-asr-small on from its published checkpoint (its author publishes the
  training code too), on recitation cut anywhere and timed word by word by the engine
  itself:
  - 16.8 hours of passages by 16 of the model's own training reciters; none of the eight
    test reciters is among them.
  - 24 hours of single ayahs read into phones by ordinary people, from Tarteel's TLOG:
    11,043 of 35,290 clips. A clip's name is all that says which ayah it holds, and the
    names are unchecked, so a clip is kept only where the engine, given no hint, finds that
    ayah, read straight through. In a sample of 120 clips, 28% held some other ayah.
  - Three clips in ten are heard through one of 325 measured room responses (OpenSLR 28),
    drawn by how long the room rings.

  10,000 steps, 25 minutes on a rented graphics card (`train_modal.py`). Against the
  published model, both measured on the same x86 machines:
  - On clips cut through speech, of passages held back from training, the published model
    gets 7.7% of letters wrong and the trained one 0.5%; on phone clips held back, 9.6% and
    2.1%. The published model marks an ayah's last letter after the sound has stopped in
    72% of ayahs, typically 0.4 s late; the trained one in 1%.
  - The 238 studio passages: 10,955 words found against 10,936, and unsure of 0.19% of the
    right words against 2.21%. With background noise 0.33% against 2.32%, and ayah ends
    within 20 ms for 81% against 76%. With added echo 10,955 words against 10,904, and
    unsure of 1.22% against 4.21%. Edges at pauses and at the ends of ayahs on clean audio
    are the same: the engine was already working around the late letters.
  - Words read on with no pause: the trained model's own mark is 49 ms after the sound
    begins, against 35 ms, and it moves later the longer the training runs (see `losses`
    in `train.py` for the likely cause). But it is later by much the same amount each time.
    With a table of delays measured for it as the published models' tables were
    (`exp03.py compare` writes one beside the model, where the engine looks for it), such
    a start is within 20 ms of the truth for 64% of words against 49%, nine in ten within
    41 ms against 57 ms, on the four reciters the table was not made from. (As above, only
    words that begin with a hiss can be checked this way.)
  - 37 other recordings, with the engine as it then was: 10,306 words against 10,239,
    unsure of 1% against 4%. One phone
    clip of taraweeh in heavy echo: 75 words, half of them doubtful, against 74, two in
    five doubtful. Nobody has checked either by ear.
  - Learners: the prompted words are reported for 58.4% of clips with no hint against
    60.0% (13 clips of 808), and 84.8% told the surah against 84.9%. Of 1,640 clips that
    are not Quran, 96 are given words by both.

  What each part of the training did, from runs without it:
  - Studio passages alone (2,500 steps): the same cure for the studio faults, but learners
    at 57.2% and 83.7%, and the taraweeh clip lost altogether.
  - Without the rooms: the same on studio audio, 1.37% unsure with added echo, and learners
    at 58.0% and 84.0%.
  - A model half-way between the published weights and the trained ones: learners at 59.8%
    and 85.8%, but the late last letters come back (60% of ayahs) and 107 clips that are
    not Quran are given words.
  - Seven parts in ten of the sound drawn from the phone clips, not half: no different
    (learners at 58.7% and 84.8%; 100 clips that are not Quran given words).

  This model, with its table, is tawqit-small. To make it: `exp10.py` for the data,
  `train_modal.py` to train and to write `models/full-10000`, `exp03.py compare` for the
  table, and the three files into `data/vendor/tawqit-small`. It is not published yet. Its
  audio includes EveryAyah recitations, as the published model's does; that site states
  no licence for its recordings. Still open: the 13
  learners' clips, and whether the lateness of the model's own marks can be trained out
  and not only measured.
- **Another aligner: Cohere Transcribe 2.** A general speech recogniser (2 billion
  parameters, and 450 million; Apache 2.0; December 2026) that also times the words of a
  text it is given, in 10 ms steps. `experiments/exp11_cohere` gives it the 55 quiet
  passages and their text. Both sizes come out alike:
  - Edges within 20 ms of the truth: ayah starts 13% (the engine: 87%), ayah ends 60%
    (94%), word starts after a pause 21% (93%), word starts with no pause 11% (47%). It
    places every start about 30 ms early; moved by that much, starts with no pause are
    within 20 ms for 56%, but one in five is still over 100 ms out, where none of the
    engine's is. A quarter of ayah ends run more than 0.3 s into the silence.
  - As a reader it is good: 1.1 to 1.2% of letters wrong on these reciters, written in
    today's spelling without harakat. It read a 17-second phone clip of taraweeh nearly
    right, in which the engine finds nothing, though it wrote two rare words as common
    ones. So it may serve to find the place where the engine's own model hears nothing;
    that has not been built.
- **That model, trained on recitation.** `experiments/exp12_transcribe` trains Cohere
  Transcribe 2 nano further: its reading, the output that places each word roughly (80 ms
  steps) and the output that marks word starts and ends (10 ms steps), all three together.
  The library trains only the reading, so the cost for the other two is ours. The labels
  are experiment 10's 39 hours of passages, timed again by the engine with tawqit-small;
  an edge the signal itself gives (at a pause, or where a word begins with a hiss after a
  voiced sound) counts in full, any other for a quarter. 4,000 steps take 35 to 55 minutes
  on one RTX 5070 Ti. On experiment 11's 55 passages, by reciters it was not trained on,
  edges within 20 ms of the truth:

  | | as published | trained | the engine |
  |---|---|---|---|
  | ayah start (236) | 16% | 88% | 87% |
  | ayah end (236) | 56% | 94% | 94% |
  | word start after a pause (119) | 21% | 93% | 92% |
  | word end before a pause (119) | 69% | 93% | 96% |
  | word start with no pause (88) | 6% | 99% | 60% |

  The last row is the reason to do this, and it needs care in reading: the only truth
  inside running speech is for words that begin with a hiss, and such starts were among
  the exact labels in training (on other reciters). So it shows the model learned those
  starts; how it does on words beginning with other sounds is not measured, by this or by
  anything else here. Four things found on the way:
  - Trained on the passages as experiment 10 first timed them, with the published letter
    model, it reached 50% on that last row, below the engine: it learns its labels, errors
    and all.
  - Trained only on the edges the signal gives, it stops marking the others, and loses at
    pauses too: one ayah start in ten is then over 0.3 s out.
  - The library lets an edge move at most 0.48 s from where the rough output put the word.
    A word whose last sound is held for two seconds before a pause was ended early (8% of
    word ends before a pause were over 0.3 s out). `exp12.py measure` places edges its own
    way, an end being free anywhere in the gap up to the next word; none is then over
    0.3 s out. The table uses it.
  - A mark has to be taken where it is strongest, as a logit. Taken as a probability it is
    near certain over several frames, the nearest of which is not its peak: starts came out
    11 ms early, and 86% of the last row within 20 ms where the table now has 99%. That
    choice was made on these passages.

  In the engine it does one thing (`tawqit/edges.py`, `tools/marks.py`). Finding the place,
  following repeats, leaving out what is not Quran and reading pauses off the silence stay
  the letter model's work; the trained model hears the recording with no text and marks
  where words start, and a join the engine found is moved to the strongest mark within
  0.15 s of it (anything from 0.06 to 0.25 s does the same). Only the joins the signal can
  judge are moved: at first, a word beginning with a hiss after a voiced sound. On all 238 test
  passages, 481 such joins (`exp12.py joins`): within 20 ms for 64% as the engine has
  them, 83% with the phone-level aligner, 95% on the marks, whether the aligner ran first
  or not. At the 9,213 other joins the marks sit where the engine's times do: 10 ms away
  at the median, over 50 ms for 1 in 200. The aligner is further from both: 20 ms at the
  median and over 50 ms for 1 in 6 at the 7,903 of those joins where no sound merges the
  two words. So there the model has learned the engine's labels and adds nothing, and it
  will learn more only from more starts that the signal gives.

  Looking for those found a fault in the engine itself. A word that begins with a stop,
  read on after a vowel, begins as the mouth closes for it: the level falls by 18 dB or more
  and comes back. Where that shows (for about one such word in five), a ta, a kaf or a fa is
  put there by all three: the engine within 20 ms for 71 to 85%, the marks for 87 to 93%,
  the aligner for 76 to 94%. A qaf was put by all three where it is let go, 95 ms later at
  the median, and by none within 20 ms. The delays of the letter marks were measured against
  the aligner, and the aligner starts a qaf there. The engine now starts one 80 ms sooner,
  the median over 785 such words in the training passages, and the merge keeps the engine's
  start for it: on the test reciters 70% of them are then within 20 ms of the closing and
  all within 50 (`exp12.py joins`; 27 words, so the 70 is rough). Hani ar-Rifai's Quran has
  1,375 such words; his results were not made again with the engine's change, and the
  marks, below, move them instead.

  Those closings then went to the model as exact labels beside the hisses (`exp12.py label
  --closings`: 4,900 more exact starts in the 39 hours, and a qaf whose closing is not
  found given no label at all), and a run trained on them marks them on the test reciters:
  within 20 ms for 95% of fa, 98% of ta, 96% of kaf and all 29 of qaf, with hisses as before
  (95%). Alone on the 55 passages of the table it is three or four words lower on four of
  the five rows (86, 93, 90, 93, and 95% on the last), so it serves for marks and the earlier
  run stands in the table. `tawqit/edges.py` now moves joins of both kinds. That the model had already
  bettered the engine at ta, kaf and fa before it was taught them says it does not only
  repeat its labels; that it had the qaf wrong, as they did, says how far that goes.

  Pauses it does repeat. Eight of the sixteen reciters it learns from have under 21 dB from
  loud to quiet (the best known among them), and the engine that labelled them was missing
  their pauses. Asked alone where the reciter stopped (`exp12.py rests`: at the joins of two
  ayahs in the test passages, where there always is a pause), that run's marks show one at
  220 of the 444 on the four test reciters with such recordings, where the engine now finds
  370. A further run left those eight out and had the quiet recordings heard in measured
  rooms and over noise, with the labels of the clean sound (`--min-range`, `--rooms`): 274.
  Better, and still behind the engine, to whose pauses it would add 11 at those joins and
  about 100 inside ayahs that nothing vouches for. So the pauses stay the engine's, and the
  earlier run still makes the marks.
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

- `src/tawqit/` — the engine: `acoustic`, `locate`, `align`, `timing`, `track`, `edges`, `letters`, `joins`, `reading`, `cli`.
- `experiments/` — one folder per experiment, each a script that reproduces its numbers.
  `exp10_finetune/train.py` needs torch and runs apart from the engine, and
  `train_modal.py` runs it on a rented graphics card and `train_pc.sh` on a Linux machine
  with a card of its own; `exp11_cohere` and `exp12_transcribe` need torch and transformers.
- `demo/` — the page (Vite, Solid 2).
- `tools/fetch_data.py` — downloads what `data/` needs.
- `tools/refine.py`, `tools/mfa_modal.py`, `tools/mfa_local.py` — the optional finer timing.
- `tools/marks.py` — the second model's marks for a recording; needs torch and transformers.
- `tools/reciter_modal.py`, `tools/reciter_local.sh`, `tools/reciter_export.py` — a reciter's
  whole Quran, timed on rented machines or on one's own, and written out as one file of
  ayah and word times.
- `tools/reference_qurancom.py` — quran.com's timings for a reciter, set beside the engine's.
- `data/` — not in the repository.

## Credits and licences of what this builds on

| What | From | Licence |
|---|---|---|
| Acoustic models | [Abdou/quran-asr-tiny](https://huggingface.co/Abdou/quran-asr-tiny) and its larger sibling [quran-asr-small](https://huggingface.co/Abdou/quran-asr-small), from which tawqit-small is trained | MIT |
| Quran text | [fawazahmed0/quran-api](https://github.com/fawazahmed0/quran-api), `ara-quranuthmanihaf` | Unlicense |
| Tajweed rules | [cpfair/quran-tajweed](https://github.com/cpfair/quran-tajweed) | CC BY 4.0 |
| Text the tajweed rules index | [Tanzil](https://tanzil.net) Uthmani text | CC BY 3.0, no changes allowed |
| Mushaf typeface in the demo | KFGQPC HAFS Uthmanic Script 2.2, King Fahd Glorious Quran Printing Complex | free to use and copy unmodified, not for sale; see `demo/public/fonts/` |
| Training code and checkpoint in experiment 10 | [Abdou/quran-asr-small](https://huggingface.co/Abdou/quran-asr-small), `code/` and `model.pt` | MIT |
| Phone recitations trained on in experiment 10 | [tarteel-ai/tlog](https://huggingface.co/datasets/tarteel-ai/tlog); its terms must be accepted there | CC BY 4.0; not redistributed here |
| Room responses in experiment 10 | [OpenSLR 28](https://www.openslr.org/28/), Room Impulse Response and Noise Database (Ko et al., 2017) | Apache-2.0 |
| Aligner compared in experiment 11, and trained further in experiment 12 | [CohereLabs/cohere-transcribe-2.0](https://huggingface.co/CohereLabs/cohere-transcribe-2.0) and `-nano` | Apache-2.0 |
| Reference aligner in experiment 3 | [Quran-Lab/mfa-quran-hafs](https://huggingface.co/Quran-Lab/mfa-quran-hafs) with the Montreal Forced Aligner | Apache-2.0 |
| Test audio | [EveryAyah](https://everyayah.com), [QuranicAudio](https://quranicaudio.com) | not redistributed here |
| Timings compared against | [quran.com](https://quran.com)'s API, `chapter_recitations` with segments | not redistributed here |
| Timings compared against | [voltarostudio/quran-word-timings-mp3quran](https://huggingface.co/datasets/voltarostudio/quran-word-timings-mp3quran), on recordings from [mp3quran.net](https://www.mp3quran.net) | CC BY 4.0; not redistributed here |
| Learner clips in experiment 7 | [RetaSy/quranic_audio_dataset](https://huggingface.co/datasets/RetaSy/quranic_audio_dataset) (Salameh et al., [arXiv 2405.02675](https://arxiv.org/abs/2405.02675)) | none stated; not redistributed here |

## Licence

The code here is under the Apache License 2.0 ([LICENSE](LICENSE)). The timings this project
makes and publishes are given to the public domain under
[CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/): use them for anything, with
no need to ask or to credit. What the project builds on keeps its own terms, as in the
table above; none of that audio, text or model data is in this repository.
