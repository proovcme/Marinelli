import os

"""Cache frozen VoxCPM2 teacher-forced conditioning to train only the acoustic DiT."""

import os, json, time
from pathlib import Path
import numpy as np
import mlx.core as mx
from mlx_audio.tts.utils import load_model

root = Path(os.environ["MARINELLI_DATA"])
bank = root / "voices/M-2024/cast/short/season-vc"
modelpath = root / "VoxCPM2-8bit"
local = Path("local")


def usable(row):
    name = row["file"]
    return (
        row["episode"] in range(1, 8)
        and name
        not in {
            "e1-2147.457.wav",
            "e1-2101.391.wav",
            "e5-1201.199.wav",
            "e5-1868.166.wav",
            "e1-1559.291.wav",
            "e1-1612.257.wav",
            "e1-1827.191.wav",
        }
        and row["logprob"] >= -0.32
        and row["no_speech"] < 0.5
        and 10 < len(row["text"]) < 170
        and row["similarity"] >= 0.59
        and 80 <= row["hz"] < 215
        and row["end"] - row["start"] >= 2.8
    )


def encode(m, path, text):
    # Each target patch is only visible after the state predicting it.
    y = m._encode_wav(str(path), padding_mode="right")
    ids = mx.array([m._tokenize(text) + [m.audio_start_token]], dtype=mx.int32)
    txt = m.base_lm.embed_tokens(ids)
    assert not m.args.lm_config.use_mup
    dtype = txt.dtype
    a = m.enc_to_lm_proj(m.feat_encoder(y[None].astype(dtype)))
    prefix = txt.shape[1]
    h, _ = m.base_lm(mx.concatenate([txt, a], axis=1))
    h = mx.concatenate([h[:, :prefix], m.fsq_layer(h[:, prefix:])], axis=1)
    mask_audio = mx.concatenate([mx.zeros_like(txt), a], axis=1)
    r, _ = m.residual_lm(m.fusion_concat_proj(mx.concatenate([h, mask_audio], axis=-1)))
    mu = mx.concatenate(
        [
            m.lm_to_dit_proj(h[:, prefix - 1 : -1]),
            m.res_to_dit_proj(r[:, prefix - 1 : -1]),
        ],
        axis=-1,
    )[0]
    assert len(mu) == len(y)
    mx.eval(mu, y)
    return np.asarray(mu.astype(mx.float32)), np.asarray(
        y.transpose(0, 2, 1).astype(mx.float32)
    )


if __name__ == "__main__":
    mx.set_cache_limit(350 * 1024**2)
    folder = local / "cache"
    folder.mkdir(exist_ok=True, parents=True)
    m = load_model(str(modelpath))
    manifest = []
    for f in sorted((local / "transcripts").glob("*.json")):
        row = json.loads(f.read_text())
        if not usable(row):
            continue
        path = bank / row["file"]
        dest = folder / (f.stem + ".npz")
        if not dest.exists():
            mu, y = encode(m, path, row["text"])
            assert np.isfinite(mu).all() and np.isfinite(y).all()
            np.savez(dest, mu=mu, y=y, text=row["text"])
        row["split"] = "val" if row["episode"] == 7 else "train"
        manifest.append(row)
        print(
            row["split"],
            path.name,
            len(manifest),
            round(mx.get_peak_memory() / 1e9, 2),
            flush=True,
        )
    (local / "candidates.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2)
    )
