import sys, time, warnings
import numpy as np, pandas as pd, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore'); sys.stdout.reconfigure(encoding='utf-8')

tr = pd.read_pickle('tr.pkl'); te = pd.read_pickle('te.pkl'); y = np.load('y.npy')
X = tr.drop(columns=['ID']); Xt = te.drop(columns=['ID'])
TAG = next((a[6:] for a in sys.argv if a.startswith('--tag=')), 'xgb')


def run(a, b, seed):
    m = xgb.XGBClassifier(n_estimators=3000, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5,
                          min_child_weight=2, reg_lambda=2, tree_method='hist', enable_categorical=True,
                          max_cat_to_onehot=8, early_stopping_rounds=150, eval_metric='mlogloss', n_jobs=2,
                          random_state=seed)
    m.fit(X.iloc[a], y[a], sample_weight=compute_sample_weight('balanced', y[a]),
          eval_set=[(X.iloc[b], y[b])], verbose=False)
    return b, m.predict_proba(X.iloc[b]), m.best_iteration, m.predict_proba(Xt)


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
