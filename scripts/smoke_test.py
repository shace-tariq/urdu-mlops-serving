"""Check a running API from the outside. Used by CI and after a deploy.

    python scripts/smoke_test.py http://localhost:8000
"""

import json
import sys
import time
import urllib.error
import urllib.request

EXAMPLES = {
    "sports": "پاکستان کرکٹ ٹیم نے آج سری لنکا کو ہرا کر سیریز اپنے نام کر لی",
    "business": "اسٹاک مارکیٹ میں تیزی کے بعد ڈالر کی قیمت میں کمی ریکارڈ کی گئی",
}


def call(url: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body else None
    req = urllib.request.Request(url, data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.load(r)


def wait_until_healthy(base: str, seconds: int = 120) -> dict:
    deadline = time.monotonic() + seconds
    while True:
        try:
            return call(f"{base}/health")
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            if time.monotonic() > deadline:
                raise SystemExit(f"{base} is not healthy after {seconds}s: {e}") from None
            time.sleep(2)


def main() -> None:
    base = (sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8000").rstrip("/")
    print("health:", wait_until_healthy(base))
    for expected, text in EXAMPLES.items():
        got = call(f"{base}/predict", {"text": text})
        print(f"{expected}: got {got['label']} ({got['confidence']:.2f})")
        if got["label"] != expected or not got["in_scope"]:
            raise SystemExit(f"Wrong answer: {got}")
    if call(f"{base}/predict", {"text": "An English sentence about nothing in particular"})["in_scope"]:
        raise SystemExit("English text should be out of scope")
    print("OK")


if __name__ == "__main__":
    main()
