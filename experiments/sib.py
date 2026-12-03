import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
from features import load
tm, tt, sm, st = load()
y = tm.set_index('ID')['target']
t = pd.concat([tt, st]); t['d'] = pd.to_datetime(t['점검시행일자'], errors='coerce')
t = t.sort_values(['ID', 'd'])
g = t.groupby('ID')
sig = pd.DataFrame({
  'org': g['점검시행기관명'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else 'NA'),
  'first': g['d'].min().astype(str), 'last': g['d'].max().astype(str), 'n': g.size(),
  'dates': g['d'].agg(lambda s: '|'.join(s.dt.strftime('%Y%m%d').fillna(''))),
})
m = pd.concat([tm[['ID', '점검시행일자']], sm[['ID', '점검시행일자']]]).set_index('ID')
sig['tdate'] = m['점검시행일자']
for keys in [['org'], ['org', 'tdate'], ['org', 'first'], ['org', 'first', 'last'], ['dates'], ['org', 'dates'], ['tdate']]:
    k = sig[keys].astype(str).agg('#'.join, axis=1)
    tr_k = k.loc[tm['ID']]
    df = pd.DataFrame({'k': tr_k.values, 'y': y.loc[tm['ID']].values})
    size = k.value_counts()
    # leave-one-out sibling agreement: for train rows with >=1 other train sibling, majority of siblings == own label?
    cnt = df.groupby(['k', 'y']).size().unstack(fill_value=0)
    tot = cnt.sum(1)
    rows = df.join(cnt, on='k').join(tot.rename('tot'), on='k')
    has = rows['tot'] > 1
    others = rows.loc[has, ['A', 'B', 'C']].values.copy()
    own = rows.loc[has, 'y'].map({'A': 0, 'B': 1, 'C': 2}).values
    others[np.arange(len(own)), own] -= 1
    pred = others.argmax(1)
    from sklearn.metrics import f1_score
    print(keys, 'groups', k.nunique(), 'train rows w/ sibling', has.mean().round(3),
          'sibling-majority acc', (pred == own).mean().round(3), 'F1', round(f1_score(own, pred, average='macro'), 3),
          'test with train sibling', k.loc[sm['ID']].isin(set(tr_k)).mean().round(3))
