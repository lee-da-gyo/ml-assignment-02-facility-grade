"""형제 시설물(같은 기관·같은 점검 일정) 그룹 키와, 누수 없는 그룹 타깃 인코딩."""
import numpy as np, pandas as pd
from sklearn.model_selection import StratifiedKFold

KEYS = {'g_org_first': ['org', 'first'], 'g_org_fl': ['org', 'first', 'last'],
        'g_dates': ['dates'], 'g_org_tdate': ['org', 'tdate']}


def group_keys(tm, tt, sm, st):
    """train+test 전체에서 시설물별 그룹 키를 만든다 (target 미사용)."""
    t = pd.concat([tt, st])[['ID', '점검시행일자', '점검시행기관명']].copy()
    t['d'] = pd.to_datetime(t['점검시행일자'], errors='coerce')
    t = t.sort_values(['ID', 'd'], kind='stable')
    g = t.groupby('ID')
    sig = pd.DataFrame({
        'org': g['점검시행기관명'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else 'NA'),
        'first': g['d'].min().astype(str), 'last': g['d'].max().astype(str),
        'dates': g['d'].agg(lambda s: '|'.join(s.dt.strftime('%Y%m%d').fillna(''))),
    })
    m = pd.concat([tm[['ID', '점검시행일자']], sm[['ID', '점검시행일자']]]).set_index('ID')
    sig['tdate'] = m['점검시행일자'].astype(str)
    out = pd.DataFrame(index=sig.index)
    for name, cols in KEYS.items():
        out[name] = sig[cols].astype(str).agg('#'.join, axis=1)
    return out  # index = ID


def _counts(keys_fit, y_fit, keys_apply):
    """keys_fit/y_fit 로 그룹별 A/B/C 개수를 세어 keys_apply 에 붙인다."""
    df = pd.DataFrame({'k': keys_fit, 'y': y_fit})
    cnt = pd.crosstab(df['k'], df['y']).reindex(columns=[0, 1, 2], fill_value=0)
    return cnt.reindex(keys_apply).fillna(0).values


def encode(gk_tr, y_tr, gk_ap, inner=None, seed=0):
    """그룹 타깃 인코딩.
    inner=None : gk_tr 전체 라벨로 gk_ap(다른 데이터)를 인코딩
    inner=k    : gk_tr 자기 자신을 k-fold OOF 로 인코딩 (gk_ap 무시)"""
    feats = {}
    for name in KEYS:
        if inner is None:
            c = _counts(gk_tr[name].values, y_tr, gk_ap[name].values)
        else:
            c = np.zeros((len(gk_tr), 3))
            for a, b in StratifiedKFold(inner, shuffle=True, random_state=seed).split(gk_tr, y_tr):
                c[b] = _counts(gk_tr[name].values[a], y_tr[a], gk_tr[name].values[b])
        tot = c.sum(1)
        feats[f'{name}_n'] = tot
        for j, cl in enumerate('ABC'):
            feats[f'{name}_{cl}'] = c[:, j]
            feats[f'{name}_{cl}r'] = np.where(tot > 0, (c[:, j] + 0.5) / (tot + 1.5), np.nan)
    return pd.DataFrame(feats)


def group_sizes(gk, ids):
    """그룹 크기 (train+test 전체 기준, target 미사용)."""
    return pd.DataFrame({f'{n}_size': gk[n].map(gk[n].value_counts()).loc[ids].values for n in KEYS})
