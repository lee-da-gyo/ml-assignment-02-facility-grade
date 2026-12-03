import sys, time, warnings
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore')
sys.stdout.reconfigure(encoding='utf-8')

REBUILD = '--rebuild' in sys.argv
if REBUILD:
    from features import build
    tr, te, y, cat_cols, ids = build()
    tr.to_pickle('tr.pkl'); te.to_pickle('te.pkl'); np.save('y.npy', y)
tr = pd.read_pickle('tr.pkl'); y = np.load('y.npy')
te = pd.read_pickle('te.pkl')
X = tr.drop(columns=['ID']); Xt = te.drop(columns=['ID'])
for a in sys.argv:
    if a.startswith('--txt='):
        for k in a[6:].split(','):
            o = np.load(f'txt_oof_k{k}.npy'); p = np.load(f'txt_te_k{k}.npy')
            for j, cl in enumerate('ABC'):
                X[f'txt{k}_{cl}'] = o[:, j]; Xt[f'txt{k}_{cl}'] = p[:, j]
TAG = next((a[6:] for a in sys.argv if a.startswith('--tag=')), 'lgb')
drop = [a[7:] for a in sys.argv if a.startswith('--drop=')]
for d in drop:
    X = X.drop(columns=[c for c in X.columns if d in c]); Xt = Xt[X.columns]
print('shape', X.shape, flush=True)

params = dict(objective='multiclass', num_class=3, learning_rate=0.0117, num_leaves=35, min_child_samples=16,
              subsample=0.88, subsample_freq=1, colsample_bytree=0.38, reg_lambda=0.058, reg_alpha=0.0035,
              min_split_gain=0.208, cat_smooth=23.1, cat_l2=9.65, verbose=-1,
              class_weight='balanced', n_estimators=6000, n_jobs=1, max_cat_to_onehot=8)


def run(a, b, seed):
    m = lgb.LGBMClassifier(**params, random_state=seed)
    m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(150, verbose=False)])
    return b, m.predict_proba(X.iloc[b]), m.best_iteration_, m.booster_.feature_importance('gain'), m.predict_proba(Xt)


t0 = time.time()
skf = StratifiedKFold(5, shuffle=True, random_state=42)
SEEDS = [42, 7, 2024] if '--seeds' in sys.argv else [42]
res = Parallel(n_jobs=15)(delayed(run)(a, b, sd) for sd in SEEDS for a, b in skf.split(X, y))
oof = np.zeros((len(X), 3)); imp = np.zeros(X.shape[1]); pte = np.zeros((len(Xt), 3))
for b, p, it, g, pt in res:
    oof[b] += p / len(SEEDS); imp += g; pte += pt / len(res)
    print('fold iters', it, round(f1_score(y[b], p.argmax(1), average='macro'), 4))
print('OOF macro F1', round(f1_score(y, oof.argmax(1), average='macro'), 4), round(time.time() - t0, 1), 's')
np.save(f'oof_{TAG}.npy', oof); np.save(f'te_{TAG}.npy', pte)
print(pd.Series(imp, index=X.columns).sort_values(ascending=False).head(25).round(0).to_string())
