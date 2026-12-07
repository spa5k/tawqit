"""Experiment 11, step 3: what does Cohere Transcribe 2 write for Quran recitation?

Letter error against the text on experiment 2's quiet passages, with alif and hamza left out
of both: the Quran's spelling and today's differ there.

    python -I experiments/exp11_cohere/read.py MODEL_DIR PASSAGES.json CACHE_DIR [limit] [show]
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_dir, passages_path, cache = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 20
show = int(sys.argv[5]) if len(sys.argv) > 5 else 3
FOLD = {"ى": "ي", "ئ": "ي", "ؤ": "و", "ة": "ه", "ک": "ك", "ی": "ي"}
LETTERS = set("بتثجحخدذرزسشصضطظعغفقكلمنهوي")


def skeleton(text: str) -> str:
    return "".join(c for c in (FOLD.get(ch, ch) for ch in text) if c in LETTERS)


def edits(a: str, b: str) -> int:
    prev = list(range(len(b) + 1))
    for i in range(1, len(a) + 1):
        cur = [i] + [0] * len(b)
        for j in range(1, len(b) + 1):
            cur[j] = min(cur[j - 1] + 1, prev[j] + 1, prev[j - 1] + (a[i - 1] != b[j - 1]))
        prev = cur
    return prev[-1]


device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(model_dir)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
passages = json.loads(Path(passages_path).read_text())
passages = passages[:: max(len(passages) // limit, 1)][:limit]
wrong = total = 0
seconds, started = 0.0, time.time()
marked = 0
for k, p in enumerate(passages):
    wave = np.load(Path(cache) / f"{p['index']:04d}.npz")["wave"].astype(np.float32) / 32767
    seconds += wave.shape[0] / 16000
    inputs = processor.apply_transcription_request(wave, language="ar").to(device, dtype=model.dtype)
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=440)
    hyp = processor.decode(out, skip_special_tokens=True, audio_chunk_index=inputs.audio_chunk_index)[0]
    ref = " ".join(p["words"])
    e = edits(skeleton(hyp), skeleton(ref))
    wrong += e; total += len(skeleton(ref))
    marked += bool(re.search("[ً-ْ]", hyp))
    if k < show:
        print(f"{p['reciter'][:20]} {p['surah']}:{p['ayahs']}  ({e} of {len(skeleton(ref))} letters differ)\n  text  {ref[:150]}\n  wrote {hyp[:150]}")
took = time.time() - started
print(f"{Path(model_dir).name}: {len(passages)} passages, {seconds / 60:.1f} min in {took:.0f} s ({seconds / took:.0f}x real time on {device}); "
      f"letter error without alif and hamza {wrong / total:.2%}; wrote harakat in {marked} of {len(passages)}")
