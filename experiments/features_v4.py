"""v4: 미사용 컬럼(점검이력비고, 점검반려사유) 피처 추가."""
import numpy as np, pandas as pd
import features as F

def _extra(t):
    t = t.copy()
    b = t['점검이력비고'].fillna('').astype(str).str.strip()
    r = t['점검반려사유'].fillna('').astype(str).str.strip()
    t['비고_has'] = (b != '').astype(int); t['비고_bms'] = (b == 'BMS').astype(int)
    t['비고_other'] = ((b != '') & (b != 'BMS')).astype(int)
    t['비고_17'] = b.str.contains('17년|전수').astype(int)
    t['비고_repair'] = b.str.contains('보수|보강|시급|요망').astype(int)
    t['비고_watch'] = b.str.contains('관찰|주의').astype(int)
    t['반려_has'] = (r != '').astype(int); t['반려_len'] = r.str.len()
    cols = ['비고_has', '비고_bms', '비고_other', '비고_17', '비고_repair', '비고_watch', '반려_has', '반려_len']
    g = t.groupby('ID')
    out = g[cols].agg(['sum', 'mean', 'max']); out.columns = [f'{a}_{s}' for a, s in out.columns]
    out['비고_last_age'] = t[t['비고_has'] == 1].groupby('ID')['경과'].min()
    out['반려_last_age'] = t[t['반려_has'] == 1].groupby('ID')['경과'].min()
    return out

def build(base='2'):
    tm, tt, sm, st = F.load()
    tr = pd.read_pickle(f'tr{base}.pkl'); te = pd.read_pickle(f'te{base}.pkl')
    ex = []
    for m, t in [(tm, tt), (sm, st)]:
        e = _extra(F._prep_trans(t, m))
        ex.append(m[['ID']].merge(e.reset_index(), on='ID', how='left').drop(columns=['ID']))
    assert (tr['ID'].values == tm['ID'].values).all() and (te['ID'].values == sm['ID'].values).all()
    return pd.concat([tr.reset_index(drop=True), ex[0]], axis=1), pd.concat([te.reset_index(drop=True), ex[1]], axis=1)
