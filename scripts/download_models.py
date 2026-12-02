"""Download the pinned Hugging Face models used by the application into ./models.

    python scripts/download_models.py               # embedder, reranker, NLI verifier (~0.4 GB)
    python scripts/download_models.py --with-hf-llm # also Qwen2.5-3B-Instruct for the optional
                                                    # Hugging Face backend (~6 GB)
    python scripts/download_models.py --dry-run     # show what would be downloaded

The revisions are the exact snapshots used during development. The Ollama model is
obtained separately with `ollama pull qwen2.5:3b`.
"""
import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# repository id -> pinned revision (commit) used during development
PINNED = {
    "sentence-transformers/all-MiniLM-L6-v2": "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",   # dense retrieval
    "cross-encoder/ms-marco-MiniLM-L-6-v2": "233902d25c440f23af6f7d6e94d2946bac0bee0a",     # reranking / scoring
    "cross-encoder/nli-MiniLM2-L6-H768": "b95119ce93d3e065de6214e38cd4a97b0f2f2c6d",        # NLI verification
}
HF_LLM = ("Qwen/Qwen2.5-3B-Instruct", "aa8e72537993ba99e69dfaafa59ed015b17504d1")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--with-hf-llm", action="store_true", help="also download Qwen2.5-3B-Instruct (~6 GB)")
    parser.add_argument("--dry-run", action="store_true", help="print the plan without downloading")
    args = parser.parse_args()

    # environment.configure() makes the application offline; downloading needs the hub.
    for key in ("HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE"):
        os.environ.pop(key, None)
    from environment import HF_LLM_DIR, MODEL_CACHE

    plan = [(repo, rev, "cache", MODEL_CACHE) for repo, rev in PINNED.items()]
    if args.with_hf_llm:
        plan.append((*HF_LLM, "local_dir", HF_LLM_DIR))
    for repo, rev, kind, target in plan:
        print(f"{repo}@{rev[:12]} -> {target}")
    if args.dry_run:
        return

    from huggingface_hub import snapshot_download
    for repo, rev, kind, target in plan:
        target.mkdir(parents=True, exist_ok=True)
        if kind == "cache":
            snapshot_download(repo_id=repo, revision=rev, cache_dir=str(target))
        else:
            snapshot_download(repo_id=repo, revision=rev, local_dir=str(target))
    print("Done. The application reads these snapshots offline.")


if __name__ == "__main__":
    main()
