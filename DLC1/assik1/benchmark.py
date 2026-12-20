"""Parts B-D: tune and benchmark Logistic Regression, HistGradientBoosting and a PyTorch MLP.

Reads sample.pkl from prepare.py. Writes results/benchmark.csv, trials.csv, curves.csv,
scores.csv and standardized.npy (test inputs after scaling, used by report.py).
"""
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

# Use one CPU thread for every model so train and inference times are comparable.
threads = threadpool_limits(1)
torch.set_num_threads(1)

# --- Data and preprocessing ----------------------------------------------------
df = pd.read_pickle('sample.pkl')
# a/b/c = train/validation/test rows; y/v/w = their binary labels (1 = attack).
a,b,c = [df[df.split==s] for s in ('train','val','test')]
y,v,w = [g.Label.ne('BENIGN').to_numpy(dtype=int) for g in (a,b,c)]
# All columns except Label and split are features.
cols = df.columns[:-2]
# Median imputer and standard scaler are fitted on train only, then applied to val and test.
pipe = make_pipeline(SimpleImputer(strategy='median'), StandardScaler())
pipe.fit(a[cols])
X,V,T = [np.ascontiguousarray(pipe.transform(g[cols]),dtype='float32') for g in (a,b,c)]
# Simulate a tenfold unit error in the two rate measurements.
# Shift test: same test rows and labels, but two rate features are multiplied by 10 before scaling.
shift = c[cols].copy()
for name in ['Flow Bytes/s','Flow Packets/s']:
    shift[name] *= 10.
S = np.ascontiguousarray(pipe.transform(shift),dtype='float32')
# Collected outputs: learning curves, tuning trials, final metrics, test scores.
curves, trials, results, predictions = [], [], [], {}

class Residual(nn.Module):
    """MLP: input -> 64 units, then a 64->32->64 residual block, then one output logit.

    The residual (skip) connection lets the block learn a correction to the 64-unit
    representation, and the 32-unit bottleneck limits capacity. LayerNorm, GELU and
    Dropout(0.25) provide normalization, non-linearity and regularization.
    """
    def __init__(self):
        super().__init__()
        # First hidden layer.
        self.start = nn.Sequential(nn.Linear(X.shape[1],64),nn.LayerNorm(64),nn.GELU())
        # Residual branch: bottleneck to 32 units, dropout, back to 64.
        self.block = nn.Sequential(nn.Linear(64,32),nn.LayerNorm(32),nn.GELU(),
                                   nn.Dropout(.25),nn.Linear(32,64))
        # Output layer: one logit (attack score before sigmoid).
        self.end = nn.Linear(64,1)
    def forward(self,x):
        h = self.start(x)
        # Skip connection: add the block output to its input.
        return self.end(h+self.block(h)).flatten()

def fit(kind,param,seed):
    """Train one model on train data.

    kind: 'LR', 'Tree' or 'MLP'; param: C, max_depth or (lr, weight_decay).
    Returns (predict function giving attack probabilities, trainable parameter count).
    """
    if kind!='MLP':
        # Both baselines use class_weight='balanced' to handle class imbalance.
        model = (LogisticRegression(C=param,max_iter=1500,class_weight='balanced') if kind=='LR'
                 else HistGradientBoostingClassifier(max_depth=param,class_weight='balanced',
                         early_stopping=False,random_state=seed))
        model.fit(X,y)
        return lambda z:model.predict_proba(z)[:,1],0
    torch.manual_seed(seed)
    model = Residual()
    # AdamW with the learning rate and weight decay being tuned.
    opt = torch.optim.AdamW(model.parameters(),lr=param[0],weight_decay=param[1])
    # Class-weighted loss: pos_weight = (#benign / #attack) in train.
    loss = nn.BCEWithLogitsLoss(pos_weight=torch.tensor((y==0).sum()/y.sum(),dtype=torch.float32))
    @torch.no_grad()
    def predict(z):
        # Evaluation mode turns dropout off; sigmoid turns logits into probabilities.
        model.eval()
        return model(torch.from_numpy(z)).sigmoid().numpy()
    best = -1
    # At most 30 epochs with mini-batches of 512 rows in random order.
    for epoch in range(1,31):
        model.train()
        total = 0
        for i in torch.randperm(len(y)).split(512):
            opt.zero_grad()
            l = loss(model(torch.from_numpy(X)[i]),torch.tensor(y,dtype=torch.float32)[i])
            l.backward()
            opt.step()
            total += l.item()*len(i)
        # Validation PR-AUC (average precision) after each epoch.
        score = ap(v,predict(V))
        curves.append([seed,str(param),epoch,total/len(y),score])
        # Checkpoint: keep a copy of the weights from the best epoch so far.
        if score>best:
            best,state,last = score,deepcopy(model.state_dict()),epoch
        # Early stopping: stop after 5 epochs without improvement.
        if epoch-last>=5: break
    # Restore the best checkpoint.
    model.load_state_dict(state)
    return predict,sum(p.numel() for p in model.parameters())

# --- Tuning on validation and threshold selection ----------------------------------
locked = []
# Grids: C for LR, max_depth for the tree, (lr, weight_decay) for the MLP.
for kind,grid in [('LR',[.01,.1,1]),('Tree',[3,6,10]),('MLP',list(product([.001,.003],[.0001,.01])))]:
    best = -1
    # Train each setting with seed 42 and keep the one with the best validation AP.
    for param in grid:
        start = perf_counter()
        pred,n = fit(kind,param,42)
        elapsed = perf_counter()-start
        score = ap(v,pred(V))
        trials.append([kind,str(param),score,elapsed])
        print(trials[-1],flush=True)
        if score>best:
            best,chosen,first = score,param,(pred,n,elapsed)
    # The MLP is retrained with three seeds; the baselines run once.
    for seed in ([42,1024,2026] if kind=='MLP' else [42]):
        if seed==42:
            pred,n,elapsed = first
        else:
            start = perf_counter()
            pred,n = fit(kind,chosen,seed)
            elapsed = perf_counter()-start
        # Sweep thresholds on validation and pick the one with the highest attack-class F1.
        p,r,h = precision_recall_curve(v,pred(V))
        f = 2*p*r/(p+r+1e-15)
        threshold = h[f[:-1].argmax()]
        # Lock the threshold: it is not changed on test.
        locked.append((kind,seed,chosen,pred,n,elapsed,threshold))

# --- Test evaluation, latency and shift test ------------------------------------------
for kind,seed,param,pred,n,elapsed,h in locked:
    # Latency: one warm-up call, then the median of 25 timed predictions on 1,000 flows (ms).
    pred(T[:1000])
    times = []
    for _ in range(25):
        start = perf_counter()
        pred(T[:1000])
        times.append(1000*(perf_counter()-start))
    # Evaluate on the normal test set and on the shifted copy, with the locked threshold.
    for scenario,z in [('test',T),('shift',S)]:
        scores = pred(z)
        labels = scores>=h
        if scenario=='test':
            predictions[kind+str(seed)] = scores
        tn,fp,fn,tp = confusion_matrix(w,labels).ravel()
        # Columns: AP, precision, recall, FPR, macro/weighted F1, train time, latency, params, confusion counts.
        results.append([kind,seed,str(param),scenario,h,ap(w,scores),tp/max(tp+fp,1),
                        tp/(tp+fn),fp/(tn+fp),f1_score(w,labels,average='macro'),
                        f1_score(w,labels,average='weighted'),elapsed,np.median(times),n,tn,fp,fn,tp])

# --- Save results ----------------------------------------------------------------
for name,data,header in [
    ('benchmark',results,'model seed config scenario threshold AP precision recall FPR macroF1 weightedF1 seconds ms1000 params TN FP FN TP'),
    ('trials',trials,'model config valAP seconds'),
    ('curves',curves,'seed config epoch loss valAP')]:
    pd.DataFrame(data,columns=header.split()).to_csv('results/'+name+'.csv',index=False)
# Test-set scores of every model, indexed like sample.pkl (used for error analysis).
pd.DataFrame(predictions,index=c.index).to_csv('results/scores.csv')
np.save('standardized.npy',T)
