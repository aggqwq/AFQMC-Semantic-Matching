"""Run the rule that won on validation. No test labels needed."""
import argparse, os
os.environ.setdefault("HF_HUB_OFFLINE","1")
from matcher.base import ROOT,read
from matcher.predict import Predictor

p=argparse.ArgumentParser()
p.add_argument("a")
p.add_argument("b")
p.add_argument("--device",default="cuda",choices=["cuda","cpu","auto"])
p.add_argument("--model",help="optional key from selection.json")
args=p.parse_args()
sel=read(ROOT/"runs/full/balanced42/selection.json")
key=args.model or sel["selected"]
cut=sel["rules"][key]["threshold"]
base=key.removesuffix("_sym")
sym=key.endswith("_sym")
models=["fast_bert","fast_macbert"] if base=="two_fast_mean" else [base]
scores=[]
for m in models:
    run=m if m.startswith("fast_") else "autodl42"
    name="bert_swap" if m.startswith("fast_") else m
    opt=argparse.Namespace(device=args.device,run=run,quick=False,seed=42,batch_size=None)
    predictor=Predictor(name,opt)
    rows=[(args.a,args.b)]
    if sym:rows.append((args.b,args.a))
    vals=predictor.score(rows)
    scores.extend(float(z) for z in vals)
    del predictor
s=sum(scores)/len(scores)
print(dict(model=key,score=s,threshold=cut,label=int(s>=cut),meaning="意图相近" if s>=cut else "意图不同"))
