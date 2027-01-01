"""Local speech check. One loaded GigaAM process per studio worker."""

import os, json, sys, contextlib

with contextlib.redirect_stdout(sys.stderr):
    import torch, gigaam

    torch.set_num_threads(3)
    model = gigaam.load_model("v3_e2e_rnnt", device="cpu", fp16_encoder=False)
for line in sys.stdin:
    try:
        with contextlib.redirect_stdout(sys.stderr):
            a = model.transcribe(line.strip(), word_timestamps=True)
        result = dict(
            text=a.text,
            words=[[w.text, float(w.start), float(w.end)] for w in a.words or []],
        )
    except Exception as exc:
        result = dict(error=repr(exc))
    print(json.dumps(result, ensure_ascii=False), flush=True)
