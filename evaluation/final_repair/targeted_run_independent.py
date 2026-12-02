import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pipeline import Pipeline


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def run():
    folder = ROOT / "final_repair"
    questions_path = folder / "targeted_independent_questions.json"
    key_path = folder / "targeted_independent_key.json"
    results_path = folder / "targeted_independent_results.jsonl"
    manifest_path = folder / "targeted_independent_freeze_manifest.json"
    if results_path.exists() or manifest_path.exists():
        raise RuntimeError("Targeted independent freeze/run already exists; refusing to rerun.")
    questions = json.loads(questions_path.read_text(encoding="utf-8"))
    key = json.loads(key_path.read_text(encoding="utf-8"))
    if [row["id"] for row in questions] != [row["id"] for row in key]:
        raise RuntimeError("Independent questions and key are not aligned.")
    manifest = {
        "questions_sha256": sha256(questions_path),
        "key_sha256": sha256(key_path),
        "pipeline_version": "qwen-source-spans-6-targeted-repair",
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
