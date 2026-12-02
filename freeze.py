"""Freeze once; local installed models and data only."""
import importlib.metadata
import json
from datetime import datetime, timezone
from pathlib import Path

from holdout_run import digest
from pipeline import Pipeline, ROOT, MODEL_NAME
from environment import model_path


def freeze():
    pipe=Pipeline()
    folder=ROOT/"holdout"
    corpus=sorted((ROOT/"results").glob("ingestion-*.json"))[-1]
    vectors=ROOT/"cache"/f"vectors-{pipe.corpus['corpus_sha256']}.npy"
    files=[*ROOT.glob("*.py"),*ROOT.glob("tests/*.py"),ROOT/"audit/check.py",
           ROOT/"manuals.json",folder/"key.json",folder/"questions.json",corpus,vectors]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in files}
    key=json.loads((folder/"key.json").read_text(encoding="utf8"))
    questions=json.loads((folder/"questions.json").read_text(encoding="utf8"))
    assert questions==[{k:c[k] for k in ("id","question")} for c in key["cases"]]
    paths={m["file"]:Path(m["path"]) for m in pipe.manuals}
    import pymupdf
    anchors=[("Ford Bronco Manual.pdf",19,["up to four","certain period of time","*if equipped"]),
             ("Porshe Manual.pdf",12,["front center console","rear armrest","on the doors","overfull"]),
             ("Mustang Manual.pdf",10,["Accept on the touchscreen","phone button","Reject on the touchscreen"]),
             ("Ford Bronco Manual.pdf",10,["Accept on the touchscreen","phone button","Reject on the touchscreen"]),
             ("BMW Manual.pdf",19,["20 or 40 seconds","depending on vehicle equipment","push notification"]),
             ("Land Cruiser Manual.pdf",6,["radar sensor cover"])]
    for name,page,quotes in anchors:
        with pymupdf.open(paths[name]) as doc:
            raw=" ".join(doc[page-1].get_text().split()).casefold()
            assert all(q.casefold() in raw for q in quotes),(name,page)
    with pymupdf.open(paths["Land Cruiser Manual.pdf"]) as doc:
        assert len(doc)==30
        assert not any(any(w in pg.get_text().casefold() for w in ["price","cost","$"]) for pg in doc)
    models={}
    for name in ["sentence-transformers/all-MiniLM-L6-v2","cross-encoder/ms-marco-MiniLM-L-6-v2"]:
        path=Path(model_path(name))
        models[name]={"snapshot":path.name,"sha256":{str(p.relative_to(path)):digest(p)
                       for p in path.rglob("*") if p.is_file()}}
    manifest=dict(utc=datetime.now(timezone.utc).isoformat(),sha256=hashes,model=MODEL_NAME,
        ollama_digest=pipe.model_record["digest"],options=pipe.options,num_predict=220,keep_alive="2h",
        embeddings_and_reranker=models,corpus_sha256=pipe.corpus["corpus_sha256"],
        prompt_sha256=pipe.prompt_sha256,pdfs={m["file"]:m["sha256"] for m in pipe.manuals},
        packages={n:importlib.metadata.version(n) for n in ("gradio","pymupdf","torch","sentence-transformers","rank-bm25")})
    with (folder/"FREEZE_MANIFEST.json").open("x",encoding="utf8") as f:
        json.dump(manifest,f,indent=2)
    print("Verified PDF anchors and froze implementation, questions, key and local models.",flush=True)


if __name__=="__main__":
    freeze()
