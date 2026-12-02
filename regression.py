import json,pathlib,statistics,sys
from pipeline import Pipeline
root=pathlib.Path.cwd()
v2=root.with_name('working_chatbot_v2')
reg=json.loads((v2/'results/regression-h01-h05.json').read_text(encoding='utf8'))
qs=[(c['id'],c['question']) for c in json.loads((v2/'holdout/QUESTIONS_AND_ANSWER_KEY.json').read_text(encoding='utf8'))['questions']]
qs += [(k,v['question']) for k,v in reg['cases'].items()]
known=json.loads((root.with_name('working_chatbot_v3')/'holdout/key.json').read_text(encoding='utf-8-sig'))
qs += [(c['id'],c['question']) for c in known]
p=Pipeline()
for k,q in qs:
 r=p.ask(q,persist=False)
 (root/'results'/f'{k}.json').write_text(json.dumps(r,ensure_ascii=False),encoding='utf8')
 print(k,r['status'],round(r['seconds'],2),flush=True)
