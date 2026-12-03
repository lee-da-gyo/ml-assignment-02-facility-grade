"""고정 트리 수(600/700) CV. DATA 환경변수로 피처 캐시 선택."""
import sys, time, warnings, os
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore'); os.environ['PYTHONWARNINGS'] = 'ignore'

if '--rebuild' in sys.argv:
    from features import build
    tr, te, y, _, _ = build(); tr.to_pickle('tr2.pkl'); te.to_pickle('te2.pkl'); np.save('y.npy', y)
D_ = os.environ.get('DATA','2'); tr = pd.read_pickle(f'tr{D_}.pkl'); te = pd.read_pickle(f'te{D_}.pkl'); y = np.load('y.npy')
X = tr.drop(columns=['ID']); Xt = te.drop(columns=['ID'])
TAG = next((a[6:] for a in sys.argv if a.startswith('--tag=')), 'v2')
LGBP = dict(objective='multiclass', num_class=3, learning_rate=0.03, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1,
            class_weight='balanced', n_estimators=3000, n_jobs=1, max_cat_to_onehot=8, cat_smooth=20)
XGBP = dict(n_estimators=3000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=2, reg_lambda=2, tree_method='hist', enable_categorical=True,
            max_cat_to_onehot=8, early_stopping_rounds=150, eval_metric='mlogloss', n_jobs=1)


NL = int(os.environ.get('NL', 600)); NX = int(os.environ.get('NX', 700))
def run(kind, a, b, seed):
    fit_i = a
    if kind == 'lgb':
        m = lgb.LGBMClassifier(**{**LGBP, 'n_estimators': NL}, random_state=seed)
        m.fit(X.iloc[fit_i], y[fit_i])
    else:
        p = {**XGBP, 'n_estimators': NX}; p.pop('early_stopping_rounds')
        m = xgb.XGBClassifier(**p, random_state=seed)
        m.fit(X.iloc[fit_i], y[fit_i], sample_weight=compute_sample_weight('balanced', y[fit_i]), verbose=False)
    return kind, b, m.predict_proba(X.iloc[b]), m.predict_proba(Xt)


SEEDS = [42, 7, 2024]
SPLITS = [42, 123, 2025] if '--three' in sys.argv else [42]
t0 = time.time()
rows = []
for ss in SPLITS:
    folds = list(StratifiedKFold(5, shuffle=True, random_state=ss).split(X, y))
    res = Parallel(n_jobs=15)(delayed(run)(k, a, b, sd) for k in ['lgb', 'xgb'] for sd in SEEDS for a, b in folds)
    oof = {k: np.zeros((len(X), 3)) for k in ['lgb', 'xgb']}; pte = {k: np.zeros((len(Xt), 3)) for k in ['lgb', 'xgb']}
    for k, b, p, pt in res:
        oof[k][b] += p / len(SEEDS); pte[k] += pt / (len(SEEDS) * 5)
    ens = (oof['lgb'] + oof['xgb']) / 2
    r = {k: f1_score(y, v.argmax(1), average='macro') for k, v in oof.items()}
    r['ens'] = f1_score(y, ens.argmax(1), average='macro'); rows.append(r)
    print(ss, {k: round(v, 4) for k, v in r.items()}, flush=True)
    if ss == 42:
        np.save(f'oof_{TAG}.npy', ens); np.save(f'te_{TAG}.npy', (pte['lgb'] + pte['xgb']) / 2)
df = pd.DataFrame(rows); print('mean', df.mean().round(4).to_dict(), 'std', df.std().round(4).to_dict(), round(time.time() - t0), 's')
