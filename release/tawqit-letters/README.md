---
license: mit
language: ar
library_name: onnx
pipeline_tag: automatic-speech-recognition
base_model: Abdou/quran-asr-small
tags: [quran, recitation, ctc, forced-alignment, arabic]
---

# tawqit-letters

[🎧 Demo](https://huggingface.co/spaces/kkamranxyz/tawqit) · [📚 Dataset](https://huggingface.co/datasets/kkamranxyz/tawqit-quran-timings) · [🔤 tawqit-letters](https://huggingface.co/kkamranxyz/tawqit-letters) · [🎯 tawqit-edges](https://huggingface.co/kkamranxyz/tawqit-edges) · [💻 Code](https://github.com/spa5k/tawqit)

![tawqit-letters against quran-asr-small](images/letters.png)

The letter model of [tawqit](https://github.com/spa5k/tawqit), an open engine that takes any
recording of the Quran, with no hint of what is recited, and times every word and letter in it.

It is a Conformer-CTC model that hears 16 kHz audio and writes the Arabic letters it hears,
one guess every 40 ms (30 letters and a blank). It is
[Abdou/quran-asr-small](https://huggingface.co/Abdou/quran-asr-small) trained further, so that it
holds up on audio cut anywhere (the published model was trained on whole ayahs and drops or
holds back letters at a cut), and on phone recordings and rooms.

| File | What |
|---|---|
| `model.int8.onnx` | the model, 36 MB, int8 |
| `tokens.txt` | its alphabet |
| `delays.json` | how late it marks each sound, in seconds, against where the sound begins; the engine takes this off |
| `LICENSE` | MIT, as the model it is trained from |

## Use

```sh
git clone https://github.com/spa5k/tawqit && cd tawqit && uv sync
# put these files in data/vendor/tawqit-small/
uv run tawqit recording.mp3
```

## How good it is

On 238 passages by 8 reciters it was not trained on, each given with no hint of where in the Quran it is:

| | quran-asr-small | tawqit-letters |
|---|---|---|
| Words found, of 10,959 | 10,936 | 10,955 |
| Right words it is unsure of | 2.2% | 0.2% |
| With background noise: ayah ends within 20 ms | 75% | 81% |

Timings within 20 ms of where the sound starts or stops, at ayah edges and pauses: 87 to 95% on
clean audio. Each figure is reproduced by a script in the repository's `experiments/`.

## What it was trained on

- Recitations from [EveryAyah](https://everyayah.com), 16 reciters, the training list of
  quran-asr-small. That site states no licence for its recordings.
- Phone recitations from [tarteel-ai/tlog](https://huggingface.co/datasets/tarteel-ai/tlog) (CC BY 4.0).
- Room responses from [OpenSLR 28](https://www.openslr.org/28/) (Apache-2.0), to hear the audio in real rooms.

Riwayah Hafs only.
