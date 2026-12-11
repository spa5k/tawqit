---
license: apache-2.0
language: ar
library_name: transformers
pipeline_tag: automatic-speech-recognition
base_model: CohereLabs/cohere-transcribe-2.0-nano
tags: [quran, recitation, word-timing, forced-alignment, arabic]
---

# tawqit-edges

[🎧 Demo](https://huggingface.co/spaces/kkamranxyz/tawqit) · [📚 Dataset](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings) · [🔤 tawqit-letters](https://huggingface.co/kkamranxyz/tawqit-letters) · [🎯 tawqit-edges](https://huggingface.co/kkamranxyz/tawqit-edges) · [💻 Code](https://github.com/spa5k/tawqit)

![Word joins placed within 20 ms](images/edges.png)

The second model of [tawqit](https://github.com/spa5k/tawqit): it says, for every 10 ms of a
recording of the Quran, how strongly a word starts there and how strongly one ends, without
being told which words they are.

The engine finds the words and the pauses. Where two words are read straight on, with no pause,
the engine's join is often 20 to 50 ms out. Where that can be checked (a hiss, a closing of the
mouth), this model's marks put 95% or more within 20 ms; at other joins it is not measured. It is
[Cohere Transcribe 2.0 nano](https://huggingface.co/CohereLabs/cohere-transcribe-2.0-nano)
(450M parameters) trained further on recitation, all three of its outputs together: the reading,
the rough placing of each word, and the word-start and word-end marks.

## Use

```sh
python tools/marks.py MODEL_FOLDER MARKS_FOLDER recording.mp3     # needs torch and transformers
uv run tawqit --marks MARKS_FOLDER recording.mp3
```

`tools/marks.py` writes, for each recording, the two logits per 10 ms. Read a mark at its peak,
as a logit: as probabilities they saturate over several frames. About 500 to 900 times faster
than real time on one RTX 5070 Ti.

## How good it is

Measured where the sound itself shows the moment a word starts, on reciters it was not trained on:

| Word starts, straight after the word before, within 20 ms | engine alone | phone-level aligner | tawqit-edges |
|---|---|---|---|
| with a hiss (س ش ص) after a voiced sound | 64% | 83% | 95% |
| with ف ت ك ق after a vowel, where the mouth closes | 71 to 85% | 72 to 94% | 95 to 100% |

On Hani ar-Rifai's whole Quran (25 hours), 98.5% of the hiss starts are within 20 ms.

Where it is not better: it learned the engine's pauses, and does not find more of them than the
engine does. At other joins it gives back the engine's own times.

## What it was trained on

39 hours: the EveryAyah recitations (16 reciters; that site states no licence for its
recordings) and [tarteel-ai/tlog](https://huggingface.co/datasets/tarteel-ai/tlog) phone
recitations (CC BY 4.0), labelled by the tawqit engine, with the starts the signal itself shows
(a hiss, a closing of the mouth) as exact labels. Riwayah Hafs only.
