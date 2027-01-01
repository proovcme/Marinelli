import os
from pathlib import Path
import concurrent.futures as cf, subprocess, hashlib, time, os

root = Path(os.environ["MARINELLI_DATA"]) / "whisper-small-mlx"
root.mkdir(exist_ok=True)
os.chdir(root)
url = "https://huggingface.co/mlx-community/whisper-small-mlx/resolve/45f3915923c7a79a5a5b5a7d909d39aeb0e5630e/weights.npz"
size = 481307592
step = 16 * 1024**2
dst = Path("weights.npz")
digest = "55b6674c9b339702d486e2b1573839a66f8ec8f821ed2886993ef717a86b09f5"


def fetch(a):
    n = min(step, size - a)
    f = Path(f"part-{a:010d}")
    if f.exists() and f.stat().st_size == n:
        return f
    for i in range(8):
        result = subprocess.run(
            [
                "curl",
                "-fsSL",
                "--connect-timeout",
                "20",
                "--speed-time",
                "35",
                "--speed-limit",
                "4096",
                "--max-filesize",
                str(n),
                "-r",
                f"{a}-{a + n - 1}",
                url,
                "-o",
                str(f) + ".partial",
                "-w",
                "%{http_code}",
            ],
            capture_output=True,
        )
        tmp = Path(str(f) + ".partial")
        if (
            result.stdout == b"206"
            and result.returncode == 0
            and tmp.stat().st_size == n
        ):
            tmp.rename(f)
            print(time.ctime(), a, flush=True)
            return f
        print("retry", a, result.stdout, result.returncode, flush=True)
        time.sleep(2 + i)
    raise RuntimeError(a)


if not dst.exists():
    with cf.ThreadPoolExecutor(12) as pool:
        chunks = list(pool.map(fetch, range(0, size, step)))
    h = hashlib.sha256()
    with open("weights.tmp", "wb") as out:
        for f in chunks:
            x = f.read_bytes()
            out.write(x)
            h.update(x)
    assert h.hexdigest() == digest, h.hexdigest()
    os.replace("weights.tmp", dst)
    for f in chunks:
        f.unlink()
    print("verified", flush=True)
config = root / "config.json"
if not config.exists():
    subprocess.run(
        ["curl", "-fsSL", url.rsplit("/", 1)[0] + "/config.json", "-o", "config.tmp"],
        check=True,
    )
    os.replace("config.tmp", config)
