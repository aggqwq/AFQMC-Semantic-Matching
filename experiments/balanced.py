import numpy as np
from matcher.base import metrics

def choose(y,s):
    y,s=np.asarray(y),np.asarray(s)
    assert len(y)==len(s) and np.isfinite(s).all()
    order=np.argsort(-s,kind='stable')
    end=np.r_[s[order][1:]!=s[order][:-1],True]
    k=np.arange(1,len(y)+1)[end]
    tp=np.cumsum(y[order])[end]
    accuracy=(len(y)-y.sum()-k+2*tp)/len(y)
    f1=2*tp/(k+y.sum())
    i=int((accuracy+f1).argmax())
    t=float(s[order][end][i])
    m=metrics(y,s>=t)
    assert np.isclose(m['accuracy'],accuracy[i]) and np.isclose(m['f1'],f1[i])
    return dict(threshold=t,mean=(m['accuracy']+m['f1'])/2,**m)
