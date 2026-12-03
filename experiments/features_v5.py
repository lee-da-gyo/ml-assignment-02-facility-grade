"""v5: v4 + 최근 반기 점검 손상 텍스트의 구체 손상 용어·균열폭 피처."""
import re, numpy as np, pandas as pd
import features as F
TERMS = {'철근': '철근노출', '박락': '박락', '박리': '박리', '균열': '균열', '망상': '망상균열', '누수': '누수', '백태': '백태',
         '부식': '부식', '받침': '받침', '신축': '신축이음', '포장': '포장', '파손': '파손', '세굴': '세굴', '거더': '거더',
         '바닥판': '바닥판', '교각': '교각|교대', '배수': '배수', '보수필요': '보수.*필요|필요.*보수|보수요망|시급', '양호': '양호',
         '주의': '주의|관찰', '예산': '예산', 'C등급': 'C\s*등급', 'D등급': 'D\s*등급', 'B등급': 'B\s*등급'}

def _w(s):
    v = [float(x) for x in re.findall(r'(\d+(?:\.\d+)?)\s*(?:mm|㎜)', s)]
    v = [x for x in v if x < 20]
    return max(v) if v else np.nan

def _extra(t):
    t = t[t['점검진단종류'].isin(['정기점검-반기별', '정밀점검', '정밀안전진단'])].copy()
    t['r'] = t.groupby('ID').cumcount(ascending=False)
    t = t[t['r'] < 3]
    txt = t[['점검진단결과내용', '손상요약내용', '조치요약내용']].fillna('').astype(str).agg(' '.join, axis=1)
    cols = []
    for k, p in TERMS.items():
        t['w_' + k] = txt.str.contains(p).astype(int); cols.append('w_' + k)
    t['w_nterm'] = t[cols].sum(1); t['w_width'] = txt.map(_w); t['w_ncomma'] = t['손상요약내용'].fillna('').astype(str).str.count('[,·/]')
    cols += ['w_nterm', 'w_width', 'w_ncomma']
    g = t.groupby('ID')
    out = g[cols].mean(); out.columns = [c + '_m3' for c in out.columns]
    last = t[t['r'] == 0].set_index('ID')[cols]; last.columns = [c + '_l' for c in cols]
    return out.join(last)

def build(base='4'):
    tm, tt, sm, st = F.load()
    tr = pd.read_pickle(f'tr{base}.pkl'); te = pd.read_pickle(f'te{base}.pkl'); ex = []
    for m, t in [(tm, tt), (sm, st)]:
        e = _extra(F._prep_trans(t, m))
        ex.append(m[['ID']].merge(e.reset_index(), on='ID', how='left').drop(columns=['ID']))
    return pd.concat([tr, ex[0]], axis=1), pd.concat([te, ex[1]], axis=1)
