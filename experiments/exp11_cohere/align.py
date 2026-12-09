"""Experiment 11, step 2: time the words of experiment 2's quiet passages with Cohere
Transcribe 2 used as a forced aligner, and score its word edges against the signal, beside
the engine's own (see passages.py).

    python -I experiments/exp11_cohere/align.py MODEL_DIR PASSAGES.json CACHE_DIR OUT.json [spelling] [limit]

`spelling` is how the Quran's words are written for it: plain (marks dropped, the default),
alif (the small alif written as a letter) or full (as printed, marks and all).
"""
import json, re, sys, time
from pathlib import Path
import numpy as np
import torch
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

model_dir, passages_path, cache, out_path = sys.argv[1:5]
spelling = sys.argv[5] if len(sys.argv) > 5 else "plain"
limit = int(sys.argv[6]) if len(sys.argv) > 6 else None

MARKS = re.compile("[\u064b-\u065f\u0670\u06d6-\u06ed\u0640\u08d3-\u08ff]")


def written(word: str) -> str:
    """A word of the Uthmani text as ordinary Arabic is written, without its marks."""
    if spelling == "full":
        return word
    word = word.replace("\u0671", "\u0627")  # alif wasla
    if spelling == "alif":
        word = word.replace("\u0670", "\u0627")  # the small alif above, as a letter
    return MARKS.sub("", word)


device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
processor = AutoProcessor.from_pretrained(model_dir)
model = AutoModelForSpeechSeq2Seq.from_pretrained(model_dir, dtype=torch.float32).to(device).eval()
passages = json.loads(Path(passages_path).read_text())[:limit]
done, seconds, started = [], 0.0, time.time()
for p in passages:
    wave = np.load(Path(cache) / f"{p['index']:04d}.npz")["wave"].astype(np.float32) / 32767
    seconds += wave.shape[0] / 16000
    rows = [written(w).split() for w in p["words"]]  # a basmala is one row of four words
    text = " ".join(" ".join(r) for r in rows)
    inputs = processor.apply_transcription_request(wave, language="ar").to(device, dtype=model.dtype)
    with torch.inference_mode():
        enc = model.model.encoder(inputs.input_features, attention_mask=inputs.attention_mask, output_hidden_states=True)
        logits = model.get_alignment_logits(enc, inputs.input_features, inputs.attention_mask)
    got = processor.align_word_timestamps(text, logits, inputs.attention_mask, language="ar", audio_chunk_index=inputs.audio_chunk_index)
    got = got[0] if isinstance(got, list) else got
    chunks = got["chunks"]
    entry = {"index": p["index"], "error": got.get("alignment_error"), "unaligned": len(got.get("unaligned_words") or [])}
    if len(chunks) == sum(len(r) for r in rows):
        at, starts, ends = 0, [], []
        for r in rows:
            starts.append(chunks[at]["timestamp"][0])
            ends.append(chunks[at + len(r) - 1]["timestamp"][1])
            at += len(r)
        entry.update(starts=starts, ends=ends)
    else:
        entry["mismatch"] = [len(chunks), sum(len(r) for r in rows)]
    done.append(entry)
took = time.time() - started
Path(out_path).write_text(json.dumps(done))

# ---- score, as experiment 2 does: how far outside the truth span each edge falls
def outside(t, early, late):
    return min(t - early, 0.0) + max(t - late, 0.0)


kinds = ["ayah_start", "ayah_end", "pause_start", "pause_end", "hiss_start"]
errors = {who: {k: [] for k in kinds} for who in ("engine", "cohere")}
timed = [d for d in done if "starts" in d]
by_index = {p["index"]: p for p in passages}
for d in timed:
    p = by_index[d["index"]]
    for kind, row, early, late in p["checks"]:
        for who, src in (("engine", p), ("cohere", d)):
            t = src["starts"][row] if kind.endswith("start") else src["ends"][row]
            errors[who][kind].append(outside(t, early, late))
print(f"{Path(model_dir).name}, spelling '{spelling}', on {device}: {len(timed)} of {len(done)} passages timed in full; "
      f"{seconds / 60:.1f} min of audio in {took:.0f} s ({seconds / took:.0f}x real time)")
problems = [d for d in done if "starts" not in d or d["error"]]
if problems:
    print("  not timed in full:", [(d["index"], d.get("mismatch"), d["error"]) for d in problems][:8])
print(f"{'':30} {'n':>5} {'bias':>7} {'median':>7} {'p90':>7} {'<=20ms':>7} {'<=50ms':>7} {'<=100ms':>7} {'>300ms':>7}")
names = {"ayah_start": "ayah start", "ayah_end": "ayah end", "pause_start": "word start after a pause", "pause_end": "word end before a pause", "hiss_start": "word start, no pause (hiss)"}
for kind in kinds:
    for who in ("engine", "cohere"):
        e = np.array(errors[who][kind]); a = np.abs(e)
        if e.size:
            print(f"{names[kind] + ', ' + who:36} {e.size:>5} {np.median(e) * 1000:>+7.0f} {np.median(a) * 1000:>7.0f} {np.percentile(a, 90) * 1000:>7.0f} "
                  f"{(a <= 0.02).mean():>7.1%} {(a <= 0.05).mean():>7.1%} {(a <= 0.1).mean():>7.1%} {(a > 0.3).mean():>7.1%}")
