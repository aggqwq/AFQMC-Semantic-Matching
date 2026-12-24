"""Freeze on val only. Test uses previously frozen rules."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from matcher.base import ROOT, save, read, rows, metrics
from .balanced import choose

p=argparse.ArgumentParser()
p.add_argument('split',choices=['val','test'])
p.add_argument('--original',action='store_true')
args=p.parse_args()
split=args.split
assert not args.original or split=='val'
r=ROOT/'runs/full'
out=r/'balanced42'
out.mkdir(exist_ok=True)
original=['svm','bilstm','bert','bert_swap','qwen']
target={'autodl42':original}
if not args.original:
    target.update(fast_macbert=['bert_swap'],fast_bert=['bert_swap'])
d=rows(split)
y=np.array([x['y'] for x in d])
key=hashlib.sha256(json.dumps(d,sort_keys=True).encode()).hexdigest()
scores={}
raw={}
for run,models in target.items():
    path=r/run/'evaluation'/f"{split}_{len(d)}_{'-'.join(models)}"
    result=read(path/'results.json')
    for model in models:
        group=model if run=='autodl42' else run
        a=result[model]
        assert a['n']==len(d) and a['coverage']==1 and a['dataset_digest']==key
        pred=[json.loads(l) for l in (path/(model+'.jsonl')).read_bytes().splitlines()]
        assert len(pred)==len(y) and all(all(u[t]==v[t] for t in ('id','a','b','y')) for u,v in zip(pred,d))
        s=np.array([[v['score'],v['reverse_score']] for v in pred])
        assert np.isfinite(s).all()
        assert all(int(z>=a['threshold'])==v['pred'] and int(w>=a['threshold'])==v['reverse_pred'] for (z,w),v in zip(s,pred))
        assert np.isclose(metrics(y,s[:,0]>=a['threshold'])['f1'],a['f1'])
        scores[group]=s
        raw[group]=dict(threshold=a['threshold'],accuracy=a['accuracy'],f1=a['f1'])
if not args.original:
    scores['two_fast_mean']=(scores['fast_bert']+scores['fast_macbert'])/2
for m in list(scores):
    if m not in ('svm','bilstm','qwen'):
        scores[m+'_sym']=np.repeat(scores[m].mean(1,keepdims=True),2,axis=1)
lock=out/'selection.json'
if split=='val':
    rules={m:choose(y,z[:,0]) for m,z in scores.items()}
    selected=max(rules,key=lambda m:rules[m]['mean'])
    if not args.original:
        assert not (out/'test.json').exists()
        save(lock,dict(selected=selected,rules=rules,criterion='0.5*Accuracy+0.5*positive_F1',validation_id=key))
else:
    frozen=read(lock)
    rules=frozen['rules']
    selected=frozen['selected']
    assert set(rules)==set(scores) and frozen['validation_id']!=key
print(split,len(y),'chosen_on_val',selected)
summary={}
for name,z in scores.items():
    threshold=rules[name]['threshold']
    pred=z[:,0]>=threshold
    rev=z[:,1]>=threshold
    m=metrics(y,pred)
    avg=(m['accuracy']+m['f1'])/2
    flips=float(np.mean(pred!=rev))
    summary[name]=dict(threshold=threshold,**m,mean=avg,flip_rate=flips,positive_rate=float(pred.mean()),both_correct=float(((pred==y)&(rev==y)).mean()),fp=int((pred&(y==0)).sum()),fn=int(((~pred)&(y==1)).sum()))
    print(f"{name:21} t={threshold:8.5f} acc={m['accuracy']:.4f} P={m['precision']:.4f} R={m['recall']:.4f} F1={m['f1']:.4f} mean={avg:.4f} flip={flips:.4f}")
save(out/(split+('_baseline' if args.original else '')+'.json'),dict(split=split,n=len(y),dataset_digest=key,selected=selected,original=raw,calibrated=summary))
