"""Part A: build the CIC-IDS2017 sample, audit it and make day-based splits.

Outputs (in results/): raw_counts.csv, audit.csv, counts.csv, manifest.csv.
Also writes sample.pkl, the cleaned model inputs that benchmark.py and report.py read.
"""
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

# Folder for all saved tables and figures.
out = Path('results')
out.mkdir(exist_ok=True)

# --- Load data -------------------------------------------------------------
# Use the eight original CSV files if they are in data/; otherwise use the bundled 50k-row sample.
files = sorted(Path('data').rglob('*.csv'))
if not files:
    # round_trip keeps the float values exactly as they were written.
    df = pd.read_csv('subset.csv.gz',float_precision='round_trip')
else:
    assert len(files) == 8, 'Extract all eight CIC-IDS2017 MachineLearningCSV files under data/'
    frames = []
    # Sample each capture day separately to stay within 8 GiB of RAM (sizes sum to 50,000).
    for day, size in zip(['Monday','Tuesday','Wednesday','Thursday','Friday'], [10000,10000,15000,7500,7500]):
        parts = []
        for file in files:
            if file.name.startswith(day):
                d = pd.read_csv(file, encoding='latin1', low_memory=False)
                # Remove spaces around headers and replace non-ASCII characters in labels.
                d.columns = d.columns.str.strip()
                d['Label'] = d.Label.str.replace(r'[^ -~]+','-',regex=True).str.strip()
                # Keep the source file and CSV row of each flow so it can be traced back.
                d['capture'] = file.name
                d['row'] = np.arange(len(d))+2
                parts.append(d)
        daily = pd.concat(parts, ignore_index=True)
        # Stratify by attack type within the day, with a fixed seed for reproducibility.
        sample, _ = train_test_split(daily, train_size=size, stratify=daily.Label, random_state=42)
        frames.append(sample.copy())
        # Free memory before reading the next day.
        del daily, parts, d, sample, _
    df = pd.concat(frames,ignore_index=True)
    df.to_csv('subset.csv.gz',index=False)

# --- Day-based split --------------------------------------------------------
# Mon-Wed = train, Thursday = validation, Friday = test. Whole days never mix across splits.
df['day'] = df.capture.str.split('-').str[0]
df['split'] = df.day.map({'Thursday':'val','Friday':'test'}).fillna('train')
features = df.columns.drop(['Label','capture','row','day','split'])
x = df[features].astype(float)

# --- Data audit ----------------------------------------------------------------
print('Sample shape including label',len(df),len(features)+1)
print('Duplicate records',df.duplicated([*features,'Label']).sum())
# Class counts per day before cleaning.
pd.crosstab(df.Label,df.day).to_csv(out/'raw_counts.csv')
# Count missing values and +/-Inf for each feature.
audit = pd.DataFrame({'missing':x.isna().sum(),'positive_inf':x.eq(np.inf).sum(),'negative_inf':x.eq(-np.inf).sum()})
# Treat Inf as missing so the train-fitted imputer handles it later.
x = x.replace([np.inf,-np.inf],np.nan)
# Number of distinct values and share of the most common value (finds constant / near-constant columns).
audit['unique'] = x.nunique()
audit['mode_share'] = x.apply(lambda s:s.value_counts(normalize=True,dropna=False).max())

# --- Feature drops and deduplication ------------------------------------------
# Destination Port identifies the service (leakage risk); Fwd Header Length.1 repeats another column.
base = x.drop(columns=['Destination Port','Fwd Header Length.1'])
# Remove repeated feature vectors, keeping the first (earliest day).
keep = ~base.duplicated()
df, base = df.loc[keep].copy(), base.loc[keep]
train = df.split.eq('train')
t = base[train]
# Record the keep/drop decision and reason for every feature.
audit['decision'] = 'retain: flow statistic'
audit.loc['Destination Port','decision'] = 'drop: service identifier'
# Confirm the duplicated header column really is identical before dropping it.
assert x['Fwd Header Length'].equals(x['Fwd Header Length.1'])
audit.loc['Fwd Header Length.1','decision'] = 'drop: repeated field'
# Constant columns are found on train only, so validation/test data do not affect this choice.
audit.loc[t.columns[t.nunique()<=1],'decision'] = 'drop: constant on train'
# Leakage audit: correlation with the attack label, and share of variance explained by capture day (eta squared).
audit['attack_spearman'] = t.corrwith(df.loc[train,'Label'].ne('BENIGN').astype(int),method='spearman')
audit['day_eta2'] = t.groupby(df.day).transform('mean').var()/t.var()
audit.to_csv(out/'audit.csv')
cols = audit.index[audit.decision.str.startswith('retain')]
# After dropping columns, more rows can become identical; remove them so no model input repeats.
print('Further duplicate model inputs',base[cols].duplicated().sum())
df = df.loc[~base[cols].duplicated()].copy()

# --- 70/15/15 sizes --------------------------------------------------------------
# Largest unit such that train:val:test = 14:3:3 (= 70:15:15) fits in every partition.
unit = min((df.split==s).sum()//k for s,k in zip(["train","val","test"],[14,3,3]))
def trim(g,k):
    """Randomly reduce partition g to k*unit rows (seed 42)."""
    if len(g)==k*unit: return g
    return g.sample(k*unit,random_state=42)
df = pd.concat([trim(df[df.split==s],k) for s,k in zip(["train","val","test"],[14,3,3])])
df[cols] = base.loc[df.index,cols]

# --- Overlap checks ----------------------------------------------------------
# Hash each feature vector; every vector must be unique.
df['key'] = pd.util.hash_pandas_object(df[cols],index=False)
assert df.key.is_unique
# Each day, capture file and feature vector must belong to exactly one split.
for col in ['day','capture','key']:
    assert df.groupby(col).split.nunique().max()==1

# --- Save ------------------------------------------------------------------------
# Class counts per split, to show how class distributions shift.
pd.crosstab(df.Label,df.split).to_csv(out/'counts.csv')
print(df.split.value_counts(),len(cols))
# Manifest links each flow used to its source file and row.
df[['capture','row','day','split','Label','key']].to_csv(out/'manifest.csv',index=False)
# Cleaned features + label + split label for the next scripts.
df[[*cols,'Label','split']].to_pickle('sample.pkl')
