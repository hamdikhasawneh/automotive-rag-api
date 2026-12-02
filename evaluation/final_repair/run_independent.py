import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import Pipeline, ROOT as PIPELINE_ROOT


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    folder = ROOT / "final_repair"
    questions_path = folder / "independent_questions.json"
    key_path = folder / "independent_key.json"
    results_path = folder / "independent_results.jsonl"
    manifest_path = folder / "independent_freeze_manifest.json"

    if results_path.exists() or manifest_path.exists():
        raise RuntimeError("Independent freeze/run already exists; refusing to rerun.")

    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if [q["id"] for q in questions] != [q["id"] for q in key]:
        raise RuntimeError("Independent questions and key are not aligned.")
    if len(questions) < 20:
        raise RuntimeError("Independent evaluation must contain at least 20 questions.")

    manifest = {
        "questions_sha256": sha256(questions_path),
        "key_sha256": sha256(key_path),
        "pipeline_version": "qwen-source-spans-5-repaired",
        "question_count": len(questions),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pipe = Pipeline()
    with results_path.open("x", encoding="utf-8") as output:
        for case in questions:
            record = pipe.ask(case["question"], [], persist=False)
            output.write(json.dumps({"id": case["id"], **record}, ensure_ascii=False) + "\n")
            output.flush()
            print(case["id"], record["status"], round(record["seconds"], 2), flush=True)


if __name__ == "__main__":
    run()
