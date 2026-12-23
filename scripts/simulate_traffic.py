"""Send news articles to a running API, normal at first and then drifted.

    python scripts/simulate_traffic.py                    # 2 minutes normal, 2 minutes drifted
    python scripts/simulate_traffic.py --normal 60 --drift 0

Uses unseen articles from the prepared test split (`dvc repro prepare` first). The drifted
part is mostly science and tech, cut to headline length, with some English mixed in.
"""

import argparse
import random
import sys
import time
from pathlib import Path

import httpx

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from newsops.data import load_split  # noqa: E402

ENGLISH = "This is an English article that the Urdu model was never trained to read."


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--url", default="http://localhost:8000")
    p.add_argument("--normal", type=int, default=120, help="seconds of normal traffic")
    p.add_argument("--drift", type=int, default=120, help="seconds of drifted traffic")
    p.add_argument("--rps", type=float, default=15)
    a = p.parse_args()

    rng = random.Random(0)
    df = load_split("test")
    everything = df["text"].tolist()
    science = df.loc[df["label"] == "science_tech", "text"].tolist()

    def drifted() -> str:
        if rng.random() < 0.1:
            return ENGLISH
        return rng.choice(science if rng.random() < 0.7 else everything)[:120]

    with httpx.Client(base_url=a.url, timeout=10) as http:
        phases = [("normal", a.normal, lambda: rng.choice(everything)), ("drifted", a.drift, drifted)]
        for name, seconds, pick in phases:
            sent = failed = 0
            end = time.monotonic() + seconds
            while time.monotonic() < end:
                failed += http.post("/predict", json={"text": pick()}).status_code != 200
                sent += 1
                time.sleep(rng.expovariate(a.rps))
            if sent:
                print(f"{name}: sent {sent}, failed {failed}, drift {http.get('/drift').json()['psi']}")


if __name__ == "__main__":
    main()
