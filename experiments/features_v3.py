"""v3: Codex 제안 1 — 점검 유형별(반기/월별/정밀) 최근 이력 피처 추가."""
import numpy as np, pandas as pd
import features as F

SUBSETS = {'half': ['정기점검-반기별'], 'month': ['정기점검-월별'],
           'prec': ['정밀점검', '정밀안전진단'], 'emer': ['긴급특별점검']}


def _extra(t):
    out = pd.DataFrame(index=pd.Index(t['ID'].unique(), name='ID'))
    t = t.copy()
    t['abn'] = (t['긴급num'] >= 3).astype(float)  # 긴급보수도 C 이상
    for nm, kinds in SUBSETS.items():
        s = t[t['점검진단종류'].isin(kinds)].copy()
        s['r'] = s.groupby('ID').cumcount(ascending=False)
        g = s.groupby('ID')
        out[f'{nm}_cnt'] = g.size()
        out[f'{nm}_since'] = g['경과'].min()
        for k in [1, 2, 3]:
            out[f'{nm}_em{k}'] = s[s['r'] == k - 1].set_index('ID')['긴급num']
        for k in [3, 6]:
            w = s[s['r'] < k].groupby('ID')[['긴급num', 'abn', 'dmg', 'neg', 'rep', 'good', '손상_len']].mean()
            w.columns = [f'{nm}_{c}_r{k}' for c in w.columns]
            out = out.join(w)
        out[f'{nm}_emmax_r6'] = s[s['r'] < 6].groupby('ID')['긴급num'].max()
        st = s.dropna(subset=['상태num'])
        last = st.groupby('ID').tail(1).set_index('ID')
        out[f'{nm}_상태_last'] = last['상태num']; out[f'{nm}_상태_age'] = last['경과']
        out[f'{nm}_abn_2y'] = s[s['경과'] <= 730].groupby('ID')['abn'].sum()
        out[f'{nm}_em_trend'] = out[f'{nm}_em1'] - out[f'{nm}_긴급num_r6']
    # 긴급보수도 값별 마지막 발생 후 경과일
    for v in [2, 3, 4, 5]:
        out[f'since_em{v}'] = t[t['긴급num'] == v].groupby('ID')['경과'].min()
    # 마지막 비결측 상태등급 경과일 / 기관 변경
    out['상태_age'] = t.dropna(subset=['상태num']).groupby('ID')['경과'].min()
    org = t.dropna(subset=['점검시행기관명']).groupby('ID')['점검시행기관명']
    out['org_changes'] = org.apply(lambda s: (s != s.shift()).sum() - 1)
    out['org_last_same_mode'] = (org.last() == org.agg(lambda s: s.mode().iloc[0])).astype(float)
    return out


def build():
    tm, tt, sm, st = F.load()
    tr, te, y, cat_cols, ids = F.build()
    ex = []
    for m, t in [(tm, tt), (sm, st)]:
        e = _extra(F._prep_trans(t, m))
        ex.append(m[['ID']].merge(e.reset_index(), on='ID', how='left').drop(columns=['ID']))
    tr = pd.concat([tr.reset_index(drop=True), ex[0]], axis=1)
    te = pd.concat([te.reset_index(drop=True), ex[1]], axis=1)
    return tr, te, y, cat_cols, ids
