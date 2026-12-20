"""Part D: summary table, learning curves, confusion matrices and error cases.

Reads results/benchmark.csv, curves.csv, scores.csv, manifest.csv, sample.pkl and
standardized.npy. Writes results/summary.csv, learning.png, confusion.png and cases.csv.
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from threadpoolctl import threadpool_limits
threadpool_limits(1)
r = 'results/'

# --- Summary table --------------------------------------------------------------
b = pd.read_csv(r+'benchmark.csv')
# Metric columns from AP to params.
metrics = list(b.columns[5:14])
# Mean for each model and scenario; add ± sample std when there are several seeds (MLP).
summary = b.groupby(['scenario','model'])[metrics].agg(lambda s:f'{s.mean():.5f}' + (f' ± {s.std():.5f}' if len(s)>1 else ''))
summary.to_csv(r+'summary.csv')
print(summary.T)

# --- Learning curves (Figure: learning.png) -------------------------------------------
curves = pd.read_csv(r+'curves.csv')
fig,axes = plt.subplots(1,2,figsize=(10,3.5))
# Plot train loss and validation AP per epoch for the chosen MLP setting, one line per seed.
for seed,g in curves[curves.config==b.iloc[-1].config].groupby('seed'):
    for ax,k in zip(axes,['loss','valAP']):
        ax.plot(g.epoch,g[k],marker='.',label=seed)
        ax.set(xlabel='Epoch',ylabel=k)
        ax.legend()
fig.tight_layout()
fig.savefig(r+'learning.png',dpi=140)

# --- Confusion matrices (Figure: confusion.png) ----------------------------------------
test = b[b.scenario=='test']
# One matrix per model run (LR, Tree, three MLP seeds); the sixth panel is left empty.
fig,axes = plt.subplots(2,3,figsize=(11,6))
for ax,(_,row) in zip(axes.flat,test.iterrows()):
    cm = row[['TN','FP','FN','TP']].to_numpy(int).reshape(2,2)
    ConfusionMatrixDisplay(cm,display_labels=['Benign','Attack']).plot(ax=ax,colorbar=False,cmap='Blues')
    ax.set_title(f'{row.model} · {row.seed}')
axes.flat[-1].axis('off')
fig.tight_layout()
fig.savefig(r+'confusion.png',dpi=140)

# --- Error cases ----------------------------------------------------------------
df = pd.read_pickle('sample.pkl')
a,c = [df[df.split==s] for s in ['train','test']]
p = pd.read_csv(r+'scores.csv',index_col=0)
assert p.index.equals(c.index)
# Decisions of MLP (seed 42) and Tree using their locked validation thresholds.
m = p.MLP42>=test.iloc[2].threshold
tree = p.Tree42>=test.iloc[1].threshold
# Three cases: (1) a Bot attack the MLP misses, (2) the benign flow with the highest MLP score
# (false alarm), (3) a DDoS flow the MLP catches but the tree misses.
ids = [c[c.Label.eq('Bot') & ~m].index[0],
       p.loc[c.Label.eq('BENIGN') & m,'MLP42'].idxmax(),
       c[c.Label.eq('DDoS') & m & ~tree].index[0]]
# Rebuild the train-only scaling and find the 20 nearest training flows of each case.
X = make_pipeline(SimpleImputer(strategy='median'),StandardScaler()).fit_transform(a.iloc[:,:-2])
D,I = NearestNeighbors(n_neighbors=20).fit(X).kneighbors(np.load('standardized.npy')[c.index.get_indexer(ids)])
# Table: source row, label, model scores and a few key features of each case.
cases = pd.concat([pd.read_csv(r+'manifest.csv').set_axis(df.index).loc[ids,['capture','row','Label']],p.loc[ids],c.loc[ids,['Flow Duration','Total Fwd Packets','Total Backward Packets','Idle Max','Bwd Packet Length Std']]],axis=1)
# How many of the 20 neighbours are attacks, and the distance to the closest one.
cases['attacks_in_20'] = [a.Label.iloc[i].ne('BENIGN').sum() for i in I]
cases['distance'] = D[:,0]
cases.to_csv(r+'cases.csv')
print(cases.T)
