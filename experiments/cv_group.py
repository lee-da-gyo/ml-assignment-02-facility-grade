"""시설물 그룹 분할 민감도: 매칭된 원본 시설물 키(없으면 ID)를 그룹으로 StratifiedGroupKFold."""
import os, sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore')
y = np.load('y.npy')
mp = pd.read_pickle('ext_map.pkl'); mp = mp[mp.split == 'train']
LGBP = dict(objective='multiclass', num_class=3, n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, class_weight='balanced',
            n_jobs=1, max_cat_to_onehot=8, cat_smooth=20)
XGBP = dict(n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5, min_child_weight=2,
            reg_lambda=2, tree_method='hist', enable_categorical=True, max_cat_to_onehot=8, n_jobs=1)

def run(X, kind, a, b, seed):
    if kind == 'lgb':
        m = lgb.LGBMClassifier(**LGBP, random_state=seed); m.fit(X.iloc[a], y[a])
    else:
        m = xgb.XGBClassifier(**XGBP, random_state=seed); m.fit(X.iloc[a], y[a], sample_weight=compute_sample_weight('balanced', y[a]))
    return kind, b, m.predict_proba(X.iloc[b])

for D in sys.argv[1:]:
    tr = pd.read_pickle(f'tr{D}.pkl'); X = tr.drop(columns=['ID'])
    grp = tr[['ID']].merge(mp[['ID', 'fac']], on='ID', how='left')
    groups = grp['fac'].fillna(grp['ID']).values
    out = []
    for ss in [42, 123, 2025]:
        folds = list(StratifiedGroupKFold(5, shuffle=True, random_state=ss).split(X, y, groups))
        res = Parallel(n_jobs=15)(delayed(run)(X, k, a, b, sd) for k in ['lgb', 'xgb'] for sd in [42, 7, 2024] for a, b in folds)
        oof = np.zeros((len(y), 3))
        for k, b, p in res: oof[b] += p / 6
        out.append(f1_score(y, oof.argmax(1), average='macro'))
    print(f'DATA={D} group-CV', np.round(out, 4), 'mean', round(np.mean(out), 4), 'std', round(np.std(out, ddof=1), 4), flush=True)
