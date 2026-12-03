"""외부 원본(국토교통부 시설물 점검진단이력)과 대회 이력 행을 매칭해 ID → 원본 시설물(fac) 대응표를 만든다.
정답(기준일 당일 행)은 쓰지 않는다: 매칭은 대회 trans 행(모두 기준일 이전)으로만 한다."""
import numpy as np, pandas as pd
from features import load
KEY = ['점검진단종류', '점검시행일자', '점검종료일자', '작성일자', '점검시행기관명', '점검진단결과내용', '손상요약내용', '조치요약내용', '긴급보수도']

def norm(df):
    d = df[KEY].copy()
    for c in ['점검시행일자', '점검종료일자', '작성일자']:
        d[c] = pd.to_datetime(d[c], errors='coerce').dt.strftime('%Y%m%d')
    return d.fillna('').astype(str).apply(lambda s: s.str.strip()).agg('\x1f'.join, axis=1)

def match():
    tm, tt, sm, st = load()
    p = pd.read_pickle('../data/external/fms.pkl')
    p['k'] = norm(p)
    out = []
    for m, t in [(tm, tt), (sm, st)]:
        t = t.copy(); t['k'] = norm(t)
        j = t[['ID', 'k']].merge(p[['k', 'fac']].drop_duplicates(), on='k', how='left')
        n_rows = t.groupby('ID').size()
        cnt = j.dropna(subset=['fac']).groupby(['ID', 'fac']).size().rename('hit').reset_index()
        cnt['rows'] = cnt['ID'].map(n_rows)
        cnt = cnt.sort_values(['ID', 'hit'], ascending=[True, False])
        top = cnt.groupby('ID').head(2)
        best = top.groupby('ID').agg(fac=('fac', 'first'), hit=('hit', 'first'), rows=('rows', 'first'),
                                     second=('hit', lambda s: s.iloc[1] if len(s) > 1 else 0))
        best = m[['ID']].merge(best.reset_index(), on='ID', how='left')
        out.append(best)
    return out

if __name__ == '__main__':
    tr, te = match()
    for nm, b in [('train', tr), ('test', te)]:
        cov = b['hit'] / b['rows']
        print(nm, 'matched', b['fac'].notna().mean().round(4), 'full', (cov >= 0.99).mean().round(4),
              'ambiguous(second==hit)', (b['second'] == b['hit']).mean().round(4), 'dup fac', b['fac'].duplicated().sum())
    pd.concat([tr.assign(split='train'), te.assign(split='test')]).to_pickle('ext_map.pkl')
