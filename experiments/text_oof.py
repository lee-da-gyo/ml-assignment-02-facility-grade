"""TF-IDF(문자 n-gram) + 로지스틱회귀로 텍스트 기반 클래스 확률을 OOF로 만든다."""
import sys, warnings
import numpy as np, pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from scipy.sparse import hstack
from features import load
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')

tm, tt, sm, st = load()
y = tm['target'].map({'A': 0, 'B': 1, 'C': 2}).values
TXT = ['점검진단결과내용', '손상요약내용', '조치요약내용', '점검시행기관명', '점검이력비고']


def docs(t, m, last_k):
    t = t.copy()
    t['d'] = pd.to_datetime(t['점검시행일자'], errors='coerce')
    t = t.sort_values(['ID', 'd'], kind='stable')
    if last_k:
        t = t.groupby('ID').tail(last_k)
    s = t[TXT].fillna('').astype(str).agg(' | '.join, axis=1)
    return s.groupby(t['ID']).agg(' || '.join).reindex(m['ID']).fillna('').values


def text_oof(last_k, C=2.0, seed=42):
    dtr, dte = docs(tt, tm, last_k), docs(st, sm, last_k)
    oof = np.zeros((len(dtr), 3)); pte = np.zeros((len(dte), 3))
    skf = StratifiedKFold(5, shuffle=True, random_state=seed)
    for a, b in skf.split(dtr, y):
        v1 = TfidfVectorizer(analyzer='char_wb', ngram_range=(2, 4), min_df=3, max_features=100000, sublinear_tf=True)
        v2 = TfidfVectorizer(analyzer='word', ngram_range=(1, 2), min_df=2, max_features=50000, sublinear_tf=True)
        Xa = hstack([v1.fit_transform(dtr[a]), v2.fit_transform(dtr[a])]).tocsr()
        Xb = hstack([v1.transform(dtr[b]), v2.transform(dtr[b])]).tocsr()
        Xt = hstack([v1.transform(dte), v2.transform(dte)]).tocsr()
        clf = LogisticRegression(C=C, max_iter=3000, class_weight='balanced')
        clf.fit(Xa, y[a])
        oof[b] = clf.predict_proba(Xb); pte += clf.predict_proba(Xt) / 5
    return oof, pte


if __name__ == '__main__':
    for k in [5, 20, 0]:
        oof, pte = text_oof(k)
        print('last_k', k, 'text-only OOF F1', round(f1_score(y, oof.argmax(1), average='macro'), 4), flush=True)
        np.save(f'txt_oof_k{k}.npy', oof); np.save(f'txt_te_k{k}.npy', pte)
