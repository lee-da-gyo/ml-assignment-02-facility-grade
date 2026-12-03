"""모델 다양성 앙상블: LGB, XGB + ExtraTrees + LGB(extra_trees, 작은 잎) 를 같은 분할에서 비교."""
import os, time, warnings, itertools
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore')
D_ = os.environ.get('DATA', '4')
tr = pd.read_pickle(f'tr{D_}.pkl'); y = np.load('y.npy'); X = tr.drop(columns=['ID'])
Xn = X.copy()
for c in Xn.columns:
    if isinstance(Xn[c].dtype, pd.CategoricalDtype): Xn[c] = Xn[c].cat.codes
Xn = Xn.astype(float).fillna(-999)
LGBP = dict(objective='multiclass', num_class=3, n_estimators=600, learning_rate=0.03, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1, class_weight='balanced',
            n_jobs=1, max_cat_to_onehot=8, cat_smooth=20)
XGBP = dict(n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5, min_child_weight=2,
            reg_lambda=2, tree_method='hist', enable_categorical=True, max_cat_to_onehot=8, n_jobs=1)

def run(kind, a, b, seed):
    if kind == 'lgb':
        m = lgb.LGBMClassifier(**LGBP, random_state=seed); m.fit(X.iloc[a], y[a]); return kind, b, m.predict_proba(X.iloc[b])
    if kind == 'lgbx':
        m = lgb.LGBMClassifier(**{**LGBP, 'num_leaves': 15, 'extra_trees': True, 'n_estimators': 1200, 'colsample_bytree': 0.3},
                               random_state=seed); m.fit(X.iloc[a], y[a]); return kind, b, m.predict_proba(X.iloc[b])
    if kind == 'xgb':
        m = xgb.XGBClassifier(**XGBP, random_state=seed)
        m.fit(X.iloc[a], y[a], sample_weight=compute_sample_weight('balanced', y[a])); return kind, b, m.predict_proba(X.iloc[b])
    m = ExtraTreesClassifier(500, min_samples_leaf=2, max_features=0.3, class_weight='balanced_subsample', n_jobs=1, random_state=seed)
    m.fit(Xn.iloc[a], y[a]); return kind, b, m.predict_proba(Xn.iloc[b])

K = ['lgb', 'xgb', 'lgbx', 'et']; SEEDS = [42, 7, 2024]; res_all = {}
t0 = time.time()
for ss in [42, 123, 2025]:
    folds = list(StratifiedKFold(5, shuffle=True, random_state=ss).split(X, y))
    res = Parallel(n_jobs=15)(delayed(run)(k, a, b, sd) for k in K for sd in SEEDS for a, b in folds)
    oof = {k: np.zeros((len(y), 3)) for k in K}
    for k, b, p in res: oof[k][b] += p / len(SEEDS)
    np.savez(f'div_{D_}_s{ss}.npz', **oof); res_all[ss] = oof
    print(ss, {k: round(f1_score(y, v.argmax(1), average='macro'), 4) for k, v in oof.items()}, round(time.time() - t0), flush=True)
rows = {}
for r in range(1, 5):
    for combo in itertools.combinations(K, r):
        rows['+'.join(combo)] = [f1_score(y, np.mean([res_all[s][k] for k in combo], 0).argmax(1), average='macro') for s in res_all]
df = pd.DataFrame(rows, index=list(res_all)).T; df['mean'] = df.mean(1); print(df.sort_values('mean', ascending=False).round(4).head(10))
