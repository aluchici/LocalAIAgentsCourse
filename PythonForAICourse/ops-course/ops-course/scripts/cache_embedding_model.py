#!/usr/bin/env python3
"""Download the small embedding model once and store it inside the course folder,
so the labs run fully offline afterwards (EMBED_PROVIDER=sentence_transformers).

    python scripts/cache_embedding_model.py
    python scripts/cache_embedding_model.py --model sentence-transformers/all-MiniLM-L6-v2

Behind the bank proxy, set HF_ENDPOINT to your internal Hugging Face mirror
(e.g. an Artifactory remote) before running. For an air-gapped image, run this
on a build machine and copy models/all-MiniLM-L6-v2 into the image.
"""
import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--out", default=str(ROOT / "models" / "all-MiniLM-L6-v2"))
    a = ap.parse_args()
    from sentence_transformers import SentenceTransformer

    m = SentenceTransformer(a.model, device="cpu")
    m.save(a.out)
    print(f"saved {a.model} to {a.out}  (dim {m.get_sentence_embedding_dimension()})")


if __name__ == "__main__":
    main()
