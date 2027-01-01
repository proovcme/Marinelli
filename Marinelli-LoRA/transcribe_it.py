import os

"""Decode short local 16 kHz clips with mlx-whisper. No network transfer."""

from pathlib import Path
import os, json, time
import mlx.core as mx
from mlx_whisper import audio, decoding, load_models
import soundfile as sf

root = Path(os.environ["MARINELLI_DATA"])
bank = root / "voices/M-2024/cast/short/season-vc"
modelpath = root / "whisper-small-mlx"
mx.set_cache_limit(256 * 1024**2)
while not (modelpath / "weights.npz").exists():
    time.sleep(2)
m = load_models.load_model(modelpath, dtype=mx.float16)
options = decoding.DecodingOptions(
    language="it", without_timestamps=True, temperature=0, sample_len=62
)
folder = Path("local/transcripts")
folder.mkdir(exist_ok=True, parents=True)
for ep in [7, 1, 2, 3, 4, 5, 6]:
    for row in json.loads((bank / f"e{ep}.json").read_text()):
        if (
            row["end"] - row["start"] < 2.8
            or (ep == 1 and row["start"] < 160)
            or row["file"] == "e5-1201.199.wav"
        ):
            continue
        f = bank / row["file"]
        dest = folder / (f.stem + ".json")
        if dest.exists():
            continue
        x, s = sf.read(f, dtype="float32")
        assert s == 16000
        mel = audio.log_mel_spectrogram(audio.pad_or_trim(mx.array(x)))
        result = decoding.decode(m, mel.astype(mx.float16), options)
        row.update(
            text=result.text,
            logprob=float(result.avg_logprob),
            no_speech=float(result.no_speech_prob),
            episode=ep,
        )
        dest.write_text(json.dumps(row, ensure_ascii=False))
        print(f.stem, round(row["logprob"], 2), row["text"], flush=True)
