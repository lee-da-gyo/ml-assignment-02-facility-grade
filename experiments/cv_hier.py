"""Codex 제안 4: C vs A/B, A vs B 조건부 이진 모델 결합. 3분류 OOF와 같은 분할에서 비교."""
import sys, os, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore')
D_ = os.environ.get('DATA', '2')
tr = pd.read_pickle(f'tr{D_}.pkl'); y = np.load('y.npy'); X = tr.drop(columns=['ID'])
LP = dict(objective='binary', n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8,
          subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, n_jobs=1, max_cat_to_onehot=8, cat_smooth=20)
XP = dict(n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5, min_child_weight=2,
          reg_lambda=2, tree_method='hist', enable_categorical=True, max_cat_to_onehot=8, n_jobs=1)

def run(kind, task, a, b, seed):
    if task == 'C':
        idx = a; yy = (y[a] == 2).astype(int)
    else:
        idx = a[y[a] != 2]; yy = (y[idx] == 0).astype(int)
    w = compute_sample_weight('balanced', yy)
    m = (lgb.LGBMClassifier(**LP, random_state=seed) if kind == 'lgb' else xgb.XGBClassifier(**XP, random_state=seed))
    m.fit(X.iloc[idx], yy, sample_weight=w)
    return kind, task, b, m.predict_proba(X.iloc[b])[:, 1]

SEEDS = [42, 7, 2024]; rows = []; t0 = time.time()
for ss in [42, 123, 2025]:
    folds = list(StratifiedKFold(5, shuffle=True, random_state=ss).split(X, y))
    res = Parallel(n_jobs=15)(delayed(run)(k, tk, a, b, sd) for k in ['lgb', 'xgb'] for tk in ['C', 'A'] for sd in SEEDS for a, b in folds)
    q = np.zeros(len(y)); r = np.zeros(len(y))
    for k, tk, b, p in res:
        (q if tk == 'C' else r)[b] += p / (2 * len(SEEDS))
    P = np.c_[(1 - q) * r, (1 - q) * (1 - r), q]
    np.save(f'oof_hier_s{ss}.npy', P)
    s = f1_score(y, P.argmax(1), average='macro')
    base = np.load('oof_fixed_600.npy') if ss == 42 else None
    out = {'hier': round(s, 4)}
    if base is not None:
        for wgt in [0.3, 0.5, 0.7]:
            out[f'mix{wgt}'] = round(f1_score(y, (wgt * P + (1 - wgt) * base).argmax(1), average='macro'), 4)
    print(ss, out, f1_score(y, P.argmax(1), average=None).round(3), flush=True); rows.append(s)
print('mean', np.mean(rows).round(4), 'std', np.std(rows, ddof=1).round(4), round(time.time() - t0), 's')
