from time import perf_counter
from copy import deepcopy
from itertools import product
import pandas as pd
import numpy as np
import torch
from torch import nn
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import (average_precision_score as ap, precision_recall_curve,
                             f1_score, confusion_matrix)
from threadpoolctl import threadpool_limits

threads = threadpool_limits(1)
torch.set_num_threads(1)
df = pd.read_pickle('sample.pkl')
a,b,c = [df[df.split==s] for s in ('train','val','test')]
y,v,w = [g.Label.ne('BENIGN').to_numpy(dtype=int) for g in (a,b,c)]
cols = df.columns[:-2]
pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
pipe.fit(a[cols])
X,V,T = [np.ascontiguousarray(pipe.transform(g[cols]),dtype='float32') for g in (a,b,c)]
# Simulate a tenfold unit error in the two rate measurements.
shift = c[cols].copy()
for name in ['Flow Bytes/s','Flow Packets/s']:
    shift[name] *= 10.
S = np.ascontiguousarray(pipe.transform(shift),dtype='float32')
curves, trials, results, predictions = [], [], [], {}
class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = nn.Sequential(nn.Linear(X.shape[1],64),nn.LayerNorm(64),nn.GELU())
        self.block = nn.Sequential(nn.Linear(64,32),nn.LayerNorm(32),nn.GELU(),
                                   nn.Dropout(.25),nn.Linear(32,64))
        self.end = nn.Linear(64,1)
    def forward(self,x):
        h = self.start(x)
        return self.end(h+self.block(h)).flatten()

def fit(kind,param,seed):
    if kind!='MLP':
        model = (LogisticRegression(C=param,max_iter=1500,class_weight='balanced') if kind=='LR'
                 else HistGradientBoostingClassifier(max_depth=param,class_weight='balanced',
                         early_stopping=False,random_state=seed))
        model.fit(X,y)
        return lambda z:model.predict_proba(z)[:,1],0
    torch.manual_seed(seed)
    model = Residual()
    opt = torch.optim.AdamW(model.parameters(),lr=param[0],weight_decay=param[1])
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y==0).sum()/y.sum(),dtype=torch.float32))
    @torch.no_grad()
    def predict(z):
        model.eval()
        return model(torch.from_numpy(z)).sigmoid().numpy()
    best = -1
    for epoch in range(1,31):
        model.train()
        total = 0
        for i in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            l = loss(model(torch.from_numpy(X)[i]),torch.tensor(y,dtype=torch.float32)[i])
            l.backward()
            opt.step()
            total += l.item()*len(i)
        score = ap(v,predict(V))
        curves.append([seed,str(param),epoch,total/len(y),score])
        if score>best:
            best,state,last = score,deepcopy(model.state_dict()),epoch
        if epoch-last>=5: break
    model.load_state_dict(state)
    return predict,sum(p.numel() for p in model.parameters())

locked = []
for kind,grid in [('LR',[.01,.1,1]),('Tree',[3,6,10]),('MLP',list(product([.001,.003],[.0001,.01])))]:
    best = -1
    for param in grid:
        start = perf_counter()
        pred,n = fit(kind,param,42)
        elapsed = perf_counter()-start
        score = ap(v,pred(V))
        trials.append([kind,str(param),score,elapsed])
        print(trials[-1],flush=True)
        if score>best:
            best,chosen,first = score,param,(pred,n,elapsed)
    for seed in ([42,1024,2026] if kind=='MLP' else [42]):
        if seed==42:
            pred,n,elapsed = first
        else:
            start = perf_counter()
            pred,n = fit(kind,chosen,seed)
            elapsed = perf_counter()-start
        p,r,h = precision_recall_curve(v,pred(V))
        f = 2*p*r/(p+r+1e-15)
        threshold = h[f[:-1].argmax()]
        locked.append((kind,seed,chosen,pred,n,elapsed,threshold))

for kind,seed,param,pred,n,elapsed,h in locked:
    pred(T[:1000])
    times = []
    for _ in range(25):
        start = perf_counter()
        pred(T[:1000])
        times.append(1000*(perf_counter()-start))
    for scenario,z in [('test',T),('shift',S)]:
        scores = pred(z)
        labels = scores>=h
        if scenario=='test':
            predictions[kind+str(seed)] = scores
        tn,fp,fn,tp = confusion_matrix(w,labels).ravel()
        results.append([kind,seed,str(param),scenario,h,ap(w,scores),tp/max(tp+fp,1),
                        tp/(tp+fn),fp/(tn+fp),f1_score(w,labels,average='macro'),
                        f1_score(w,labels,average='weighted'),elapsed,np.median(times),n,tn,fp,fn,tp])
for name,data,header in [
    ('benchmark',results,'model seed config scenario threshold AP precision recall FPR macroF1 weightedF1 seconds ms1000 params TN FP FN TP'),
    ('trials',trials,'model config valAP seconds'),
    ('curves',curves,'seed config epoch loss valAP')]:
    pd.DataFrame(data,columns=header.split()).to_csv('results/'+name+'.csv',index=False)
pd.DataFrame(predictions,index=c.index).to_csv('results/scores.csv')
np.save('standardized.npy',T)
