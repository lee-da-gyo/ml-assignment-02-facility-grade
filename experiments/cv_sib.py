"""형제 그룹 타깃 인코딩을 fold 안에서 계산해 LightGBM / XGBoost CV."""
import sys, time, warnings, os
import numpy as np, pandas as pd, lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
from features import load
from sibling import group_keys, encode, group_sizes
warnings.filterwarnings('ignore'); os.environ['PYTHONWARNINGS'] = 'ignore'

tm, tt, sm, st = load()
gk = group_keys(tm, tt, sm, st)
gk_tr = gk.loc[tm['ID']].reset_index(drop=True); gk_te = gk.loc[sm['ID']].reset_index(drop=True)
tr = pd.read_pickle('tr.pkl'); te = pd.read_pickle('te.pkl'); y = np.load('y.npy')
X = tr.drop(columns=['ID']); Xt = te.drop(columns=['ID'])
X = pd.concat([X, group_sizes(gk, tm['ID'])], axis=1); Xt = pd.concat([Xt, group_sizes(gk, sm['ID'])], axis=1)
MODEL = next((a[8:] for a in sys.argv if a.startswith('--model=')), 'lgb')
TAG = next((a[6:] for a in sys.argv if a.startswith('--tag=')), f'sib_{MODEL}')
NO_TE = '--no-te' in sys.argv

LGBP = dict(objective='multiclass', num_class=3, learning_rate=0.03, num_leaves=31, min_child_samples=30,
            subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0, verbose=-1,
            class_weight='balanced', n_estimators=3000, n_jobs=1, max_cat_to_onehot=8, cat_smooth=20)
XGBP = dict(n_estimators=3000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5,
            min_child_weight=2, reg_lambda=2, tree_method='hist', enable_categorical=True,
            max_cat_to_onehot=8, early_stopping_rounds=150, eval_metric='mlogloss', n_jobs=2)


def run(a, b, seed):
    Xa, Xb, Xtt = X.iloc[a].reset_index(drop=True), X.iloc[b].reset_index(drop=True), Xt.copy()
    if not NO_TE:
        ga = gk_tr.iloc[a].reset_index(drop=True)
        Xa = pd.concat([Xa, encode(ga, y[a], None, inner=5, seed=seed)], axis=1)
        Xb = pd.concat([Xb, encode(ga, y[a], gk_tr.iloc[b].reset_index(drop=True))], axis=1)
        Xtt = pd.concat([Xtt.reset_index(drop=True), encode(ga, y[a], gk_te)], axis=1)
    if MODEL == 'lgb':
        m = lgb.LGBMClassifier(**LGBP, random_state=seed)
        m.fit(Xa, y[a], eval_set=[(Xb, y[b])], callbacks=[lgb.early_stopping(150, verbose=False)])
    else:
        m = xgb.XGBClassifier(**XGBP, random_state=seed)
        m.fit(Xa, y[a], sample_weight=compute_sample_weight('balanced', y[a]), eval_set=[(Xb, y[b])], verbose=False)
    return b, m.predict_proba(Xb), m.predict_proba(Xtt)


t0 = time.time()
SEEDS = [42, 7, 2024] if '--seeds' in sys.argv else [42]
split_seeds = [42, 123] if '--two' in sys.argv else [42]
scores = []
for ss in split_seeds:
    folds = list(StratifiedKFold(5, shuffle=True, random_state=ss).split(X, y))
    res = Parallel(n_jobs=15 if MODEL == 'lgb' else 7)(delayed(run)(a, b, sd) for sd in SEEDS for a, b in folds)
    oof = np.zeros((len(X), 3)); pte = np.zeros((len(Xt), 3))
    for b, p, pt in res:
        oof[b] += p / len(SEEDS); pte += pt / len(res)
    s = f1_score(y, oof.argmax(1), average='macro'); scores.append(s)
    print(f'split {ss} OOF macro F1 {s:.4f}', flush=True)
    if ss == 42:
        np.save(f'oof_{TAG}.npy', oof); np.save(f'te_{TAG}.npy', pte)
print('mean', round(np.mean(scores), 4), round(time.time() - t0, 1), 's')
