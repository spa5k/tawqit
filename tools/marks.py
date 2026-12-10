"""For each recording, how strongly a word starts at each moment of it: the marks `tawqit --marks` reads.

    python tools/marks.py MODEL_FOLDER OUT_FOLDER FILE [FILE ...]

The model is Cohere Transcribe 2 trained further on recitation (experiments/exp12_transcribe).
Of its outputs only one is used: for each 10 ms of sound, two numbers (logits) saying how
strongly a word starts there and how strongly one ends. It is given no text. What it writes
for a recording is OUT_FOLDER/NAME.npy, NAME being the recording's folder and file name as
`tawqit` names its results; a file ending .npz is a test passage as experiment 2 caches them.

This needs torch and transformers from its main branch, not the project's environment, and
a graphics card to be quick: a 16 GB one hears about 850 hours in an hour.

The model heard at most 28 s at a time in training, so a recording is heard in windows of
that length which overlap, and of each window the two seconds at either end are another
window's to answer.
"""

import argparse
import subprocess
import time
from pathlib import Path

import numpy as np

RATE = 16000
MARK_S = 0.01
WINDOW_S, MARGIN_S = 28.0, 2.0


def edge_logits(model, processor, wave: np.ndarray, device, batch: int = 8) -> np.ndarray:
    """Two logits for each 10 ms of a recording of any length: a word starts here, a word ends here."""
    import torch

    hop, margin, step = int((WINDOW_S - 2 * MARGIN_S) * RATE), int(MARGIN_S * RATE), int(MARK_S * RATE)
    out = np.zeros((wave.shape[0] // step + 1, 2), dtype=np.float32)
    firsts = list(range(0, max(wave.shape[0], 1), hop))
    for b in range(0, len(firsts), batch):
        mine = firsts[b : b + batch]
        spans = [(max(a - margin, 0), min(a + hop + margin, wave.shape[0])) for a in mine]
        inputs = processor.apply_transcription_request([wave[lo:hi] for lo, hi in spans], language="ar").to(device, dtype=model.dtype)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            encoded = model.model.encoder(inputs.input_features, attention_mask=inputs.attention_mask, output_hidden_states=True)
            logits = model.get_alignment_logits(encoded, inputs.input_features, inputs.attention_mask).word_boundary_logits
        logits = logits.float().cpu().numpy()
        for k, (a, (lo, _)) in enumerate(zip(mine, spans)):
            heard = min(int(inputs.attention_mask[k].sum()), logits.shape[1])
            first, to = (a - lo) // step, a // step  # where the window's own stretch begins, in its frames and in the recording's
            count = min((a + hop - lo) // step, heard) - first
            count = min(count, out.shape[0] - to)
            if count > 0:
                out[to : to + count] = logits[k, first : first + count]
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("model", help="folder with the trained model's files")
    parser.add_argument("out", type=Path)
    parser.add_argument("files", nargs="+", type=Path)
    args = parser.parse_args()
    import torch
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
    processor = AutoProcessor.from_pretrained(args.model)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(args.model, dtype=torch.float32).to(device).eval()
    args.out.mkdir(parents=True, exist_ok=True)
    started, heard = time.time(), 0.0
    for file in args.files:
        if file.suffix == ".npz":
            wave, name = np.load(file)["wave"].astype(np.float32) / 32767, file.stem
        else:
            done = subprocess.run(
                ["ffmpeg", "-v", "error", "-nostdin", "-i", str(file), "-vn", "-ac", "1", "-ar", str(RATE), "-f", "f32le", "-"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, check=True,
            )  # fmt: skip
            wave, name = np.frombuffer(done.stdout, dtype=np.float32).copy(), "_".join(file.resolve().with_suffix("").parts[-2:])
        np.save(args.out / f"{name}.npy", edge_logits(model, processor, wave, device).astype(np.float16))
        heard += wave.shape[0] / RATE
    took = time.time() - started
    print(f"{len(args.files)} recordings, {heard / 60:.1f} min, in {took:.0f} s: {heard / took:.0f}x real time", flush=True)


if __name__ == "__main__":
    main()
