"""외부 원본의 '점검진단결과등급' 중 기준일(마스터 점검시행일자) **이전** 행만 써서 과거 등급 피처를 만든다."""
import numpy as np, pandas as pd
from features import load
GR = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5}

def grade_feats(rows, tdate):
    r = rows[rows['d'] < tdate].sort_values('d', kind='stable')
    assert (r['d'] < tdate).all()
    g = r['g'].dropna(); f = {}
    f['xg_n'] = len(g)
    if len(g) == 0: return f
    age = (tdate - r.loc[g.index, 'd']).dt.days
    f['xg_last'] = g.iloc[-1]; f['xg_last2'] = g.iloc[-2] if len(g) > 1 else np.nan
    f['xg_mean3'] = g.iloc[-3:].mean(); f['xg_mean6'] = g.iloc[-6:].mean(); f['xg_mean'] = g.mean()
    f['xg_max3'] = g.iloc[-3:].max(); f['xg_min3'] = g.iloc[-3:].min()
    for v, nm in [(1, 'A'), (2, 'B'), (3, 'C')]:
        f[f'xg_frac{nm}'] = (g == v).mean(); f[f'xg_frac{nm}_6'] = (g.iloc[-6:] == v).mean()
        hit = age[g == v]; f[f'xg_since{nm}'] = hit.min() if len(hit) else np.nan
    f['xg_last_age'] = age.iloc[-1]
    f['xg_changes'] = (g.diff().fillna(0) != 0).sum(); f['xg_trend'] = g.iloc[-1] - g.iloc[-6:].mean()
    f['xg_run'] = (g[::-1] == g.iloc[-1]).cumprod().sum()  # 마지막 등급 연속 횟수
    half = r[(r['점검진단종류'] == '정기점검-반기별')]['g'].dropna()
    f['xg_half_last'] = half.iloc[-1] if len(half) else np.nan
    prec = r[r['점검진단종류'].isin(['정밀점검', '정밀안전진단'])]
    pg = prec['g'].dropna()
    f['xg_prec_last'] = pg.iloc[-1] if len(pg) else np.nan
    f['xg_prec_age'] = (tdate - prec.loc[pg.index, 'd']).dt.days.iloc[-1] if len(pg) else np.nan
    return f

def build_ext():
    tm, tt, sm, st = load()
    mp = pd.read_pickle('ext_map.pkl')
    p = pd.read_pickle('../data/external/fms.pkl')
    p['d'] = pd.to_datetime(p['점검시행일자'], errors='coerce')
    p['g'] = p['점검진단결과등급'].astype(str).str.strip().str[:1].str.upper().map(GR)
    by = dict(tuple(p.groupby('fac')))
    res = []
    for m, sp in [(tm, 'train'), (sm, 'test')]:
        mm = mp[mp['split'] == sp].set_index('ID')
        rows = []
        for i, td in zip(m['ID'], pd.to_datetime(m['점검시행일자'])):
            fac = mm.at[i, 'fac'] if i in mm.index else np.nan
            f = grade_feats(by[fac], td) if isinstance(fac, str) else {}
            f['xg_ambig'] = float(mm.at[i, 'second'] == mm.at[i, 'hit']) if isinstance(fac, str) else np.nan
            f['xg_cov'] = mm.at[i, 'hit'] / mm.at[i, 'rows'] if isinstance(fac, str) else np.nan
            rows.append(f)
        res.append(pd.DataFrame(rows))
    return res

if __name__ == '__main__':
    etr, ete = build_ext()
    tr = pd.read_pickle('tr4.pkl'); te = pd.read_pickle('te4.pkl')
    tr = pd.concat([tr, etr], axis=1); te = pd.concat([te, ete], axis=1)
    tr.to_pickle('tr6.pkl'); te.to_pickle('te6.pkl'); print(tr.shape, te.shape)
    y = np.load('y.npy')
    print(pd.crosstab(etr['xg_last'], y, normalize='index').round(3), pd.crosstab(etr['xg_last'], y))
