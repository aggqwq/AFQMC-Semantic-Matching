import time,math,sys,json
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer,get_linear_schedule_with_warmup
from matcher.base import ROOT,rows,pairs,gold,read,save,seed_all,parser,model_info,location
from .balanced import choose
from tqdm import tqdm

p=parser('Cached pair training')
p.add_argument('--base',choices=['bert','macbert'],default='macbert')
p.add_argument('--epochs',type=int,default=4)
p.add_argument('--swap',action='store_true')
p.add_argument('--lr',type=float,default=3e-5)
p.add_argument('--bench',action='store_true')
args=p.parse_args()
bs=args.batch_size or 64
assert torch.cuda.is_bf16_supported() and args.device=='cuda'
seed_all(args.seed)
dev='cuda'
path=ROOT/'weights'/args.base
cfg=dict(epochs=args.epochs,lr=args.lr,batch_size=bs,max_length=128,weight_decay=0.01,swap_probability=0.5 if args.swap else 0.,warmup=0.1,precision='bf16 autocast',optimizer='fused AdamW',schedule='linear',selection='mean(acc,F1)')
name='bert_swap' if args.swap else 'bert'
dest=location(args)/name
if not args.bench:
    assert not (dest/'info.json').exists(), 'choose a new run'
    dest.mkdir(exist_ok=True,parents=True)
info=model_info(args,name,cfg)
info.update(pretrained=read(path/'source.json') if args.base=='macbert' else read(ROOT/'weights.lock.json')['bert'])
tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
def create():
    return AutoModelForSequenceClassification.from_pretrained(path,num_labels=2,local_files_only=True,weights_only=True).to(dev)
start=time.perf_counter()
def encode(data,dual):
    a,b=zip(*pairs(data))
    ids=tok(list(a+b),truncation=True,max_length=62,add_special_tokens=False)['input_ids']
    seq=[]; first=[]
    for u,v in zip(ids[:len(a)],ids[len(a):]):
        for x,y in ([(u,v),(v,u)] if dual else [(u,v)]):
            first.append(len(x)+2)
            seq.append([tok.cls_token_id]+x+[tok.sep_token_id]+y+[tok.sep_token_id])
    width=max(map(len,seq))
    lengths=np.array(list(map(len,seq)))
    ids=np.zeros((len(seq),width),np.int64)
    for i,s in enumerate(seq):ids[i,:len(s)]=s
    tokens=torch.as_tensor(ids,device=dev)
    ar=torch.arange(width,device=dev)[None,:]
    mask=ar<torch.tensor(lengths,device=dev)[:,None]
    typ=(ar>=torch.tensor(first,device=dev)[:,None]) & mask
    return (tokens,mask.long(),typ.long()),lengths,torch.tensor(gold(data),device=dev)

def batch(cache,idx,yidx):
    arrays,lengths,labels=cache
    w=int(lengths[idx].max())
    select=torch.tensor(idx,device=dev)
    return [x.index_select(0,select)[:,:w] for x in arrays],labels[torch.tensor(yidx,device=dev)]

tr=rows('train'); va=rows('val')
training=encode(tr,True); valid=encode(va,False)
info['cache_seconds']=time.perf_counter()-start
print('cache_seconds',info['cache_seconds'])
def step(model,opt,data,amp):
    (ids,mask,typ),labels=data
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda',dtype=torch.bfloat16,enabled=amp):
        loss=model(input_ids=ids,attention_mask=mask,token_type_ids=typ,labels=labels).loss
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
    opt.step()
    return loss.detach()

if args.bench:
    model=create().train()
    opt=torch.optim.AdamW(model.parameters(),lr=2e-5,fused=True)
    order=np.random.default_rng(42).permutation(len(tr))
    log=[]
    for size,amp in [(16,False),(16,True),(64,True),(128,True)]:
        torch.cuda.reset_peak_memory_stats()
        for i in range(-4,1024//size):
            if i==0:
                torch.cuda.synchronize()
                start=time.perf_counter()
            ids=order[i*size:(i+1)*size] if i>=0 else order[:size]
            loss=step(model,opt,batch(training,2*ids,ids),amp)
        torch.cuda.synchronize()
        elapsed=time.perf_counter()-start
        assert loss.isfinite()
        log.append(dict(batch=size,bf16=amp,seconds=elapsed,pairs_s=1024/elapsed,peak_MiB=torch.cuda.max_memory_allocated()/2**20))
        print(log[-1])
        save(ROOT/'runs/setup/benchmark.json',log)
    sys.exit(0)
model=create()
groups=[{'params':[v for k,v in model.named_parameters() if (k.endswith('bias') or 'LayerNorm' in k)==flag],'weight_decay':0.0 if flag else .01} for flag in [True,False]]
opt=torch.optim.AdamW(groups,lr=cfg['lr'],fused=True)
nstep=math.ceil(len(tr)/bs)*args.epochs
sched=get_linear_schedule_with_warmup(opt,round(nstep*.1),nstep)
rng=np.random.default_rng(args.seed)
aug=np.random.default_rng(args.seed+1)
best=-1.;hist=[]
torch.cuda.reset_peak_memory_stats()
start=time.perf_counter()
for epoch in range(1,args.epochs+1):
    model.train()
    order=rng.permutation(len(tr))
    swaps=aug.random(len(tr))<cfg['swap_probability']
    tot=torch.zeros((),device=dev)
    for k in tqdm(range(0,len(tr),bs),desc=f'{args.base} {epoch}',mininterval=3):
        idx=order[k:k+bs]
        vals=batch(training,2*idx+swaps[k:k+bs],idx)
        tot+=step(model,opt,vals,True)*len(idx)
        sched.step()
    assert tot.isfinite()
    model.eval()
    scores=[]
    with torch.inference_mode():
        for k in range(0,len(va),128):
            idx=np.arange(k,min(k+128,len(va)))
            (ids,mask,typ),_=batch(valid,idx,idx)
            scores.append(model(input_ids=ids,attention_mask=mask,token_type_ids=typ).logits.softmax(-1)[:,1])
    scores=torch.cat(scores).cpu().numpy()
    m=choose(gold(va),scores)
    hist.append(dict(epoch=epoch,train_loss=tot.item()/len(tr),swapped=int(swaps.sum()),**m))
    print(hist[-1])
    save(dest/'history.json',hist)
    if m['mean']>best:
        best=m['mean']
        model.save_pretrained(dest,safe_serialization=True)
        tok.save_pretrained(dest)
        np.save(dest/'val_scores.npy',scores)
        info.update(best_epoch=epoch,threshold=m['threshold'],val=m)
info.update(train_n=len(tr),val_n=len(va),device='cuda',train_seconds=time.perf_counter()-start,train_peak_mib=torch.cuda.max_memory_allocated()/2**20)
save(dest/'info.json',info)
