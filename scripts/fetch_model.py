#!/usr/bin/env python3
"""Download an encoder into the local HuggingFace cache. A deliberate, separate act.

The model code runs with `local_files_only=True`, so a cache miss raises rather
than downloading mid-screening. This script is how you fill the cache.

    uv run python scripts/fetch_model.py              # the configured encoder
    uv run python scripts/fetch_model.py --encoder biobert
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from gramsaathi.model.encoder import KNOWN_ENCODERS, ModelConfig  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--encoder", default=None, help=f"one of {sorted(KNOWN_ENCODERS)} or a HF id"
    )
    args = parser.parse_args()

    config = ModelConfig.from_yaml()
    name = KNOWN_ENCODERS.get(args.encoder, args.encoder) if args.encoder else config.encoder

    print(f"downloading {name} (this is a few hundred MB)")
    from transformers import AutoModel, AutoTokenizer

    AutoTokenizer.from_pretrained(name)
    AutoModel.from_pretrained(name)
    print(f"cached. `local_files_only=True` will now find {name}.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
