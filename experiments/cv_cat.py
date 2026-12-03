import sys, time, warnings
import numpy as np, pandas as pd
from catboost import CatBoostClassifier
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')

tr = pd.read_pickle('tr.pkl'); te = pd.read_pickle('te.pkl'); y = np.load('y.npy')
X = tr.drop(columns=['ID']); Xt = te.drop(columns=['ID'])
cats = [c for c in X.columns if str(X[c].dtype) == 'category']
for c in cats:
    X[c] = X[c].astype(str); Xt[c] = Xt[c].astype(str)
TAG = next((a[6:] for a in sys.argv if a.startswith('--tag=')), 'cat')
depth = int(next((a[8:] for a in sys.argv if a.startswith('--depth=')), 6))
acw = next((a[6:] for a in sys.argv if a.startswith('--acw=')), 'Balanced')


def run(a, b, seed):
    m = CatBoostClassifier(loss_function='MultiClass', iterations=4000, learning_rate=0.04, depth=depth,
                           l2_leaf_reg=5, auto_class_weights=None if acw == 'None' else acw, random_seed=seed,
                           od_type='Iter', od_wait=200, thread_count=3, verbose=False, cat_features=cats)
    m.fit(X.iloc[a], y[a], eval_set=(X.iloc[b], y[b]), use_best_model=True)
    return b, m.predict_proba(X.iloc[b]), m.get_best_iteration(), m.predict_proba(Xt)


t0 = time.time()
skf = StratifiedKFold(5, shuffle=True, random_state=42)
SEEDS = [42, 7, 2024] if '--seeds' in sys.argv else [42]
res = Parallel(n_jobs=5)(delayed(run)(a, b, sd) for sd in SEEDS for a, b in skf.split(X, y))
oof = np.zeros((len(X), 3)); pte = np.zeros((len(Xt), 3))
for b, p, it, pt in res:
    oof[b] += p / len(SEEDS); pte += pt / len(res)
    print('fold iters', it, round(f1_score(y[b], p.argmax(1), average='macro'), 4))
print('OOF macro F1', round(f1_score(y, oof.argmax(1), average='macro'), 4), round(time.time() - t0, 1), 's')
np.save(f'oof_{TAG}.npy', oof); np.save(f'te_{TAG}.npy', pte)
