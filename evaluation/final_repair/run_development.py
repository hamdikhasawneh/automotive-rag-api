import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from pipeline import Pipeline


def run():
    old=[]
    for prefix,n in (("V",7),("H",5),("N",5)):
        for i in range(1,n+1):
            key=f"{prefix}{i}" if prefix=="N" else f"{prefix}{i:02}"
            p=ROOT/"results"/f"{key}.json"
            if p.is_file():
                old.append((key,json.loads(p.read_text(encoding="utf8"))["question"]))
    old.extend((r["id"],r["question"]) for r in map(json.loads,(ROOT/"holdout/results.jsonl").read_text(encoding="utf8").splitlines()))
    assert len(old)==19
    pipe=Pipeline()
    with (ROOT/"final_repair/development.jsonl").open("x",encoding="utf8") as out:
        for id,q in old:
            record=pipe.ask(q,[],persist=False)
            out.write(json.dumps(dict(id=id,**record),ensure_ascii=False)+"\n")
            out.flush()
            print(id,record["status"],round(record["seconds"],2),flush=True)


if __name__=="__main__":run()
