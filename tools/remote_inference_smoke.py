"""Send a small structured request to a remote FoodLMM-compatible endpoint."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from urllib import request


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--endpoint", required=True)
    parser.add_argument("--image", type=Path, required=True)
    args = parser.parse_args()

    payload = {
        "image_base64": __import__("base64").b64encode(args.image.read_bytes()).decode("ascii"),
        "prompt": "Identify each visible food item and return structured item predictions.",
    }
    http_request = request.Request(
        args.endpoint,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with request.urlopen(http_request, timeout=60) as response:
        result = json.loads(response.read().decode("utf-8"))
    if not isinstance(result.get("items"), list):
        raise ValueError("Remote response must contain an items list.")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
