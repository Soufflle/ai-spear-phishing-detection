from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

out = Path('results')
out.mkdir(exist_ok=True)
files = sorted(Path('data').rglob('*.csv'))
if not files:
    df = pd.read_csv('subset.csv.gz',float_precision='round_trip')
else:
    assert len(files) == 8, 'Extract all eight CIC-IDS2017 MachineLearningCSV files under data/'
    frames = []
    for day, size in zip(['Monday','Tuesday','Wednesday','Thursday','Friday'], [10000,10000,15000,7500,7500]):
        parts = []
        for file in files:
            if file.name.startswith(day):
                d = pd.read_csv(file, encoding='latin1', low_memory=False)
                d.columns = d.columns.str.strip()
                d['Label'] = d.Label.str.replace(r'[^ -~]+','-',regex=True).str.strip()
                d['capture'] = file.name
                d['row'] = np.arange(len(d))+2
                parts.append(d)
        daily = pd.concat(parts, ignore_index=True)
        sample, _ = train_test_split(daily, train_size=size, stratify=daily.Label, random_state=42)
        frames.append(sample.copy())
        del daily, parts, d, sample, _
    df = pd.concat(frames,ignore_index=True)
    df.to_csv('subset.csv.gz',index=False)
df['day'] = df.capture.str.split('-').str[0]
df['split'] = df.day.map({'Thursday':'val','Friday':'test'}).fillna('train')
features = df.columns.drop(['Label','capture','row','day','split'])
x = df[features].astype(float)
print('Sample shape including label',len(df),len(features)+1)
print('Duplicate records',df.duplicated([*features,'Label']).sum())
pd.crosstab(df.Label,df.day).to_csv(out/'raw_counts.csv')
audit = pd.DataFrame({'missing':x.isna().sum(),'positive_inf':x.eq(np.inf).sum(),'negative_inf':x.eq(-np.inf).sum()})
x = x.replace([np.inf,-np.inf],np.nan)
audit['unique'] = x.nunique()
audit['mode_share'] = x.apply(lambda s:s.value_counts(normalize=True,dropna=False).max())
base = x.drop(columns=['Destination Port','Fwd Header Length.1'])
keep = ~base.duplicated()
df, base = df.loc[keep].copy(), base.loc[keep]
train = df.split.eq('train')
t = base[train]
audit['decision'] = 'retain: flow statistic'
audit.loc['Destination Port','decision'] = 'drop: service identifier'
assert x['Fwd Header Length'].equals(x['Fwd Header Length.1'])
audit.loc['Fwd Header Length.1','decision'] = 'drop: repeated field'
audit.loc[t.columns[t.nunique()<=1],'decision'] = 'drop: constant on train'
audit['attack_spearman'] = t.corrwith(df.loc[train,'Label'].ne('BENIGN').astype(int),method='spearman')
audit['day_eta2'] = t.groupby(df.day).transform('mean').var()/t.var()
audit.to_csv(out/'audit.csv')
cols = audit.index[audit.decision.str.startswith('retain')]
print('Further duplicate model inputs',base[cols].duplicated().sum())
df = df.loc[~base[cols].duplicated()].copy()
unit = min((df.split==s).sum()//k for s,k in zip(["train","val","test"],[14,3,3]))
def trim(g,k):
    if len(g)==k*unit: return g
    return g.sample(k*unit,random_state=42)
df = pd.concat([trim(df[df.split==s],k) for s,k in zip(["train","val","test"],[14,3,3])])
df[cols] = base.loc[df.index,cols]
df['key'] = pd.util.hash_pandas_object(df[cols],index=False)
assert df.key.is_unique
for col in ['day','capture','key']:
    assert df.groupby(col).split.nunique().max()==1
pd.crosstab(df.Label,df.split).to_csv(out/'counts.csv')
print(df.split.value_counts(),len(cols))
df[['capture','row','day','split','Label','key']].to_csv(out/'manifest.csv',index=False)
df[[*cols,'Label','split']].to_pickle('sample.pkl')
