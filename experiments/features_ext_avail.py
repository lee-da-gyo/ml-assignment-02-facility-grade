"""가용일 기준 외부 등급 피처: 등급이 확정·기록된 날(시행·종료·작성·진단종료일 중 가장 늦은 날)이 기준일보다 앞선 행만 사용."""
import numpy as np, pandas as pd
from features import load
import features_ext as FE

def build_ext_avail():
    tm, tt, sm, st = load()
    mp = pd.read_pickle('ext_map.pkl')
    p = pd.read_pickle('../data/external/fms.pkl')
    p['d'] = pd.to_datetime(p['점검시행일자'], errors='coerce')
    dates = [pd.to_datetime(p[c], errors='coerce') for c in ['점검시행일자', '점검종료일자', '작성일자', '점검진단종료일자']]
    p['avail'] = pd.concat(dates, axis=1).max(axis=1)
    p['g'] = p['점검진단결과등급'].astype(str).str.strip().str[:1].str.upper().map(FE.GR)
    by = dict(tuple(p.groupby('fac')))
    res = []
    for m, sp in [(tm, 'train'), (sm, 'test')]:
        mm = mp[mp['split'] == sp].set_index('ID'); rows = []
        for i, td in zip(m['ID'], pd.to_datetime(m['점검시행일자'])):
            fac = mm.at[i, 'fac'] if i in mm.index else np.nan
            if isinstance(fac, str):
                r = by[fac]; r = r[(r['avail'] < td) & (r['d'] < td)]
                assert (r['avail'] < td).all() and (r['d'] < td).all()
                f = FE.grade_feats(r, td)
            else:
                f = {}
            f['xg_ambig'] = float(mm.at[i, 'second'] == mm.at[i, 'hit']) if isinstance(fac, str) else np.nan
            f['xg_cov'] = mm.at[i, 'hit'] / mm.at[i, 'rows'] if isinstance(fac, str) else np.nan
            rows.append(f)
        res.append(pd.DataFrame(rows))
    return res

if __name__ == '__main__':
    etr, ete = build_ext_avail()
    tr = pd.concat([pd.read_pickle('tr4.pkl'), etr], axis=1); te = pd.concat([pd.read_pickle('te4.pkl'), ete], axis=1)
    old = pd.read_pickle('tr6.pkl')
    assert list(tr.columns) == list(old.columns), 'column order differs'
    tr.to_pickle('tr7.pkl'); te.to_pickle('te7.pkl')
    print(tr.shape, 'xg_last changed (train):', (tr['xg_last'].fillna(-1) != old['xg_last'].fillna(-1)).sum(),
          '| test:', (te['xg_last'].fillna(-1) != pd.read_pickle('te6.pkl')['xg_last'].fillna(-1)).sum())
