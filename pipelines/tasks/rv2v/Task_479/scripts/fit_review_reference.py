"""Apply the Owner's CSS-only sizing request to a newly rendered review HTML."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path


def fit_reference(html: str) -> str:
    original = ".reference img{height:auto;max-height:none}"
    replacement = ".reference img{height:auto;max-height:min(42vh,320px);object-fit:contain}"
    if html.count(original) != 1:
        raise ValueError("trusted Reference style changed; inspect before adapting")
    return html.replace(original, replacement, 1)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--trusted-html", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.trusted_html.read_text(encoding="utf-8")
    result = fit_reference(source)
    with args.output.open("x", encoding="utf-8") as handle:
        handle.write(result)
    print(json.dumps({
        "trusted_html_sha256": hashlib.sha256(source.encode()).hexdigest(),
        "adapted_html_sha256": hashlib.sha256(result.encode()).hexdigest(),
        "change": "one CSS declaration; media, scripts and identity unchanged",
    }))


if __name__ == "__main__":
    main()
