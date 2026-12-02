"""Check that the manuals, pinned models, corpus and Ollama model are in place (no model loading).

    python scripts/check_setup.py
"""
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from environment import HF_LLM_DIR, MODEL_CACHE, SOURCE_PDF_ROOT  # noqa: E402

# SHA-256 of the exact PDF files used during development (see docs/MANUALS.md)
EXPECTED_PDFS = {
    "Land Cruiser Manual.pdf": "91f703426883e5ee913add8fbfbd94e3899ceaa79e58181a24277a5425f04f7d",
    "BMW Manual.pdf": "09c4409a5c34df67b84534ca4a86e14e366d86f0e6356212653cf3cfa900066a",
    "Ford Bronco Manual.pdf": "cfc12308dad8451a4c7c240cd778b9e3bf872cf3e1c63e6297ebe7db50ec9b47",
    "Mustang Manual.pdf": "75466d0054e0385f907082c2099ad9ae54bea578c91e3e98a40e5adc5915dbcd",
    "Porshe Manual.pdf": "17eede25b9d0e5a3ca739a374d950da0a677db14d1eb493a2a3e193516967076",
}
MODELS = ["sentence-transformers/all-MiniLM-L6-v2", "cross-encoder/ms-marco-MiniLM-L-6-v2",
          "cross-encoder/nli-MiniLM2-L6-H768"]


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def main():
    ok = True
    print(f"Manuals folder: {SOURCE_PDF_ROOT}")
    for name, expected in EXPECTED_PDFS.items():
        path = SOURCE_PDF_ROOT / name
        if not path.is_file():
            print(f"  MISSING   {name}"); ok = False
        elif sha256(path) != expected:
            print(f"  DIFFERENT {name} (a different edition; answers and evaluations may differ)")
        else:
            print(f"  ok        {name}")
    print(f"Model cache: {MODEL_CACHE}")
    for repo in MODELS:
        snapshots = MODEL_CACHE / ("models--" + repo.replace("/", "--")) / "snapshots"
        found = snapshots.is_dir() and any(snapshots.iterdir())
        print(f"  {'ok     ' if found else 'MISSING'}   {repo}")
        ok &= found
    print(f"Optional Hugging Face LLM: {HF_LLM_DIR} -> {'present' if (HF_LLM_DIR / 'config.json').is_file() else 'not downloaded (only needed for backend=huggingface)'}")
    corpora = sorted((ROOT / "results").glob("ingestion-*.json"))
    if corpora:
        corpus = json.loads(corpora[-1].read_text(encoding="utf-8"))
        print(f"Corpus: {corpora[-1].name} ({len(corpus.get('units', []))} units, sha256 {corpus.get('corpus_sha256', '')[:12]}...)")
    else:
        print("Corpus: MISSING - run `python ingest.py`"); ok = False
    try:
        import requests
        tags = requests.get("http://127.0.0.1:11434/api/tags", timeout=3).json()
        names = {m.get("name") for m in tags.get("models", [])}
        print(f"Ollama: running; qwen2.5:3b {'present' if 'qwen2.5:3b' in names else 'MISSING - run `ollama pull qwen2.5:3b`'}")
        ok &= "qwen2.5:3b" in names
    except Exception:
        print("Ollama: not reachable at 127.0.0.1:11434 (required at start-up)"); ok = False
    print("\nReady." if ok else "\nNot ready yet - see the items above.")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
