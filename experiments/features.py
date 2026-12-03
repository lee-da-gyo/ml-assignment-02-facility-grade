"""2차 과제 피처 생성 모듈 (실험용). 최종 노트북에 같은 코드를 옮긴다."""
import re
import numpy as np
import pandas as pd

D = '../data/'
DATE_COLS = ['점검시행일자', '점검종료일자', '작성일자', '점검진단종료일자']
EMERG = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'X': 6}
GRADE = {'A': 1, 'B': 2, 'C': 3, 'D': 4}
CAT_LAST = ['점검진단종류', '점검진단주체구분', '점검시행기관명', '긴급보수도', '붕괴유발부재여부',
            '담당자확인여부', '팀장확인여부', '중성화상태등급', '염화물상태등급', '상태평가등급', '안전성평가등급']
import os
MASK_FUTURE = os.environ.get('MASK_FUTURE', '1') == '1'
DAMAGE = '균열|철근노출|박리|박락|부식|누수|백태|파손|침하|세굴|열화|탈락|변형|손상'
REPAIR = '보수|보강|교체|재포장|정비|공사'
NEG = '불량|미흡|보통|주의|관찰|필요|손상'


def load():
    tm = pd.read_csv(D + 'inspection_train_master.csv')
    tt = pd.read_csv(D + 'inspection_train_trans.csv', low_memory=False)
    sm = pd.read_csv(D + 'inspection_test_master.csv')
    st = pd.read_csv(D + 'inspection_test_trans.csv', low_memory=False)
    return tm, tt, sm, st


def _prep_trans(t, m):
    t = t.copy()
    for c in DATE_COLS:
        t[c] = pd.to_datetime(t[c], errors='coerce')
    t['기준일'] = t['ID'].map(pd.to_datetime(m.set_index('ID')['점검시행일자']))
    if MASK_FUTURE:
        for c in ['점검종료일자', '작성일자', '점검진단종료일자']:
            t.loc[t[c] >= t['기준일'], c] = pd.NaT
    t = t.sort_values(['ID', '점검시행일자', '점검종료일자', '작성일자'], kind='stable', na_position='first').reset_index(drop=True)
    for c in CAT_LAST:
        t[c] = t[c].where(t[c].isna(), t[c].astype(str).str.strip())
    t['긴급num'] = t['긴급보수도'].str.upper().map(EMERG).astype(float)
    t['상태num'] = t['상태평가등급'].str.upper().map(GRADE).astype(float)
    t['안전num'] = t['안전성평가등급'].str.upper().map(GRADE).astype(float)
    t['중성화num'] = t['중성화상태등급'].str.upper().map(GRADE).astype(float)
    t['염화물num'] = t['염화물상태등급'].str.upper().map(GRADE).astype(float)
    t['간격'] = t.groupby('ID')['점검시행일자'].diff().dt.days
    t['소요'] = (t['점검종료일자'] - t['점검시행일자']).dt.days
    t['작성지연'] = (t['작성일자'] - t['점검종료일자']).dt.days
    t['경과'] = (t['기준일'] - t['점검시행일자']).dt.days
    t['rev'] = t.groupby('ID').cumcount(ascending=False)  # 0 = 가장 최근
    for col, nm in [('점검진단결과내용', '결과'), ('손상요약내용', '손상'), ('조치요약내용', '조치')]:
        s = t[col].fillna('').astype(str)
        t[nm + '_len'] = s.str.len()
        t[nm + '_has'] = (s.str.strip() != '').astype(int)
    t['dmg'] = t['손상요약내용'].fillna('').astype(str).str.contains(DAMAGE).astype(int)
    t['rep'] = t['조치요약내용'].fillna('').astype(str).str.contains(REPAIR).astype(int)
    t['neg'] = t['점검진단결과내용'].fillna('').astype(str).str.contains(NEG).astype(int)
    t['good'] = t['점검진단결과내용'].fillna('').astype(str).str.contains('양호|이상없').astype(int)
    t['붕괴Y'] = (t['붕괴유발부재여부'] == 'Y').astype(int)
    t['담당Y'] = (t['담당자확인여부'] == 'Y').astype(int)
    t['담당R'] = (t['담당자확인여부'] == 'R').astype(int)
    t['팀장Y'] = (t['팀장확인여부'] == 'Y').astype(int)
    t['정밀'] = t['점검진단종류'].isin(['정밀점검', '정밀안전진단', '긴급특별점검']).astype(int)
    t['도급'] = (t['점검진단주체구분'] == '도급').astype(int)
    t['장비'] = t['특수장비명'].notna().astype(int)
    t['중성화v'] = t['중성화깊이'].where(t['중성화깊이'].between(0, 100))
    t['염화물v'] = t['염화물함량값'].where(t['염화물함량값'].between(0, 100))
    t['grade_txt'] = (t[['점검진단결과내용', '손상요약내용', '조치요약내용']].fillna('').agg(' '.join, axis=1)
                      .str.extract(r'([A-E])\s*등급')[0].map(EMERG).astype(float))
    return t


def _agg(t):
    g = t.groupby('ID')
    out = pd.DataFrame(index=g.size().index)
    out['n'] = g.size()
    out['first_date'] = g['점검시행일자'].min()
    out['last_date'] = g['점검시행일자'].max()
    num_cols = ['긴급num', '상태num', '안전num', '중성화num', '염화물num', '간격', '소요', '작성지연',
                '결과_len', '손상_len', '조치_len', '결과_has', '손상_has', '조치_has', 'dmg', 'rep', 'neg', 'good',
                '붕괴Y', '담당Y', '담당R', '팀장Y', '정밀', '도급', '장비', '중성화v', '염화물v', 'grade_txt']
    a = g[num_cols].agg(['mean', 'max', 'min', 'last', 'std'])
    a.columns = [f'{c}_{s}' for c, s in a.columns]
    out = out.join(a)
    for c in CAT_LAST:
        out[f'{c}_nunique'] = g[c].nunique()
    # 최근 k건 윈도우 통계
    for k in [3, 5, 10]:
        w = t[t['rev'] < k].groupby('ID')[['긴급num', 'dmg', 'rep', 'neg', 'good', '손상_has', '조치_has',
                                            '상태num', '붕괴Y', '결과_len']].mean()
        w.columns = [f'{c}_r{k}' for c in w.columns]
        out = out.join(w)
    # 최근 1/3/5년 윈도우
    for y in [1, 3, 5]:
        sub = t[t['경과'] <= 365 * y]
        w = sub.groupby('ID').agg(cnt=('ID', 'size'), dmg=('dmg', 'mean'), emer=('긴급num', 'mean'))
        w.columns = [f'{c}_y{y}' for c in w.columns]
        out = out.join(w)
    # 긴급보수도 값별 비율 + 최근 3개 값
    em = pd.crosstab(t['ID'], t['긴급보수도'].fillna('NA'), normalize='index')
    em.columns = [f'긴급비율_{c}' for c in em.columns]
    out = out.join(em)
    for k in [1, 2, 3]:
        out[f'긴급_last{k}'] = t[t['rev'] == k - 1].set_index('ID')['긴급보수도']
    # 최근 범주값
    last = t[t['rev'] == 0].set_index('ID')
    for c in CAT_LAST:
        out[f'{c}_last'] = last[c]
    # 등급 악화 횟수
    for c in ['긴급num', '상태num']:
        d = t.groupby('ID')[c].diff()
        out[f'{c}_up'] = d.gt(0).groupby(t['ID']).sum()
        out[f'{c}_down'] = d.lt(0).groupby(t['ID']).sum()
    # 기관명 (가장 많이 등장)
    out['기관_mode'] = g['점검시행기관명'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    return out.reset_index()


def build():
    tm, tt, sm, st = load()
    y = tm['target'].map({'A': 0, 'B': 1, 'C': 2}).values
    frames = []
    for m, t in [(tm, tt), (sm, st)]:
        tp = _prep_trans(t, m)
        f = m[['ID', '점검시행일자', '점검진단종류', '점검진단주체구분']].copy()
        f['점검시행일자'] = pd.to_datetime(f['점검시행일자'])
        f = f.merge(_agg(tp), on='ID', how='left')
        f['연도'] = f['점검시행일자'].dt.year
        f['월'] = f['점검시행일자'].dt.month
        f['since_last'] = (f['점검시행일자'] - f['last_date']).dt.days
        f['hist_span'] = (f['last_date'] - f['first_date']).dt.days
        f['since_first'] = (f['점검시행일자'] - f['first_date']).dt.days
        f['first_year'] = f['first_date'].dt.year
        f['n_per_year'] = f['n'] / (f['hist_span'] / 365 + 1)
        f = f.drop(columns=['점검시행일자', 'first_date', 'last_date'])
        frames.append(f)
    tr, te = frames
    cat_cols = [c for c in tr.columns if tr[c].dtype == object or str(tr[c].dtype) == 'string']
    cat_cols = [c for c in cat_cols if c != 'ID']
    for c in cat_cols:
        allv = pd.concat([tr[c], te[c]]).astype(str)
        cats = pd.Categorical(allv).categories
        tr[c] = pd.Categorical(tr[c].astype(str), categories=cats)
        te[c] = pd.Categorical(te[c].astype(str), categories=cats)
    return tr, te, y, cat_cols, sm['ID'].values
