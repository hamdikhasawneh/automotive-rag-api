"""One frozen run. Only public question text enters Pipeline.ask."""
import hashlib
import json
from pathlib import Path

from pipeline import MODEL_NAME, Pipeline, ROOT


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream,"sha256").hexdigest()


def run():
    folder=ROOT/"holdout"
    frozen=json.loads((folder/"FREEZE_MANIFEST.json").read_text(encoding="utf8"))
    for path,expected in frozen["sha256"].items():
        if digest(ROOT/path)!=expected:
            raise RuntimeError(f"Freeze mismatch: {path}")
    pipe=Pipeline()
    if (pipe.model_record["digest"]!=frozen["ollama_digest"] or MODEL_NAME!=frozen["model"]
            or pipe.corpus["corpus_sha256"]!=frozen["corpus_sha256"]
            or pipe.options!=frozen["options"]):
        raise RuntimeError("Runtime configuration differs from the freeze")
    public=json.loads((folder/"questions.json").read_text(encoding="utf8"))
    with (folder/"results.jsonl").open("x",encoding="utf8") as output:
        for case in public:
            record=pipe.ask(case["question"],[],persist=False)
            output.write(json.dumps({"id":case["id"],**record},ensure_ascii=False)+"\n")
            output.flush()
            print(case["id"],record["status"],round(record["seconds"],2),flush=True)


if __name__=="__main__":
    run()
