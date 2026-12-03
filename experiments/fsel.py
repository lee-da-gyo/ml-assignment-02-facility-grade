"""중요도 기반 피처 선택: fold 안에서 계산한 gain 중요도 하위 피처를 제거했을 때 OOF가 오르는지 확인."""
import sys, json, warnings, os
import numpy as np, pandas as pd, lightgbm as lgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore'); os.environ['PYTHONWARNINGS'] = 'ignore'
tr = pd.read_pickle('tr.pkl'); y = np.load('y.npy'); X0 = tr.drop(columns=['ID'])
bp = json.load(open('best_lgb.json'))['best_params'] if os.path.exists('best_lgb.json') else {}
cw = bp.pop('cw', 'balanced')
P = dict(objective='multiclass', num_class=3, verbose=-1, n_jobs=1, n_estimators=4000, random_state=42,
         subsample_freq=1, max_cat_to_onehot=8, learning_rate=0.03, num_leaves=31, min_child_samples=30,
         subsample=0.8, colsample_bytree=0.5, reg_lambda=1.0, cat_smooth=20)
P.update(bp)
if cw == 'balanced': P['class_weight'] = 'balanced'
elif cw == 'sqrt':
    cnt = np.bincount(y); w = np.sqrt(cnt.max() / cnt); P['class_weight'] = {i: float(w[i]) for i in range(3)}
SPLITS = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(X0, y)) for s in (42, 123)]


def fit(cols, a, b):
    m = lgb.LGBMClassifier(**P)
    m.fit(X0.iloc[a][cols], y[a], eval_set=[(X0.iloc[b][cols], y[b])], callbacks=[lgb.early_stopping(150, verbose=False)])
    return b, m.predict_proba(X0.iloc[b][cols]), m.booster_.feature_importance('gain')


def evaluate(cols):
    jobs = [(si, a, b) for si, f in enumerate(SPLITS) for a, b in f]
    res = Parallel(n_jobs=10)(delayed(fit)(cols, a, b) for _, a, b in jobs)
    oofs = [np.zeros((len(X0), 3)) for _ in SPLITS]; imp = np.zeros(len(cols))
    for (si, _, _), (b, p, g) in zip(jobs, res):
        oofs[si][b] = p; imp += g
    return np.mean([f1_score(y, o.argmax(1), average='macro') for o in oofs]), pd.Series(imp, index=cols)


cols = list(X0.columns)
s, imp = evaluate(cols); print('all', len(cols), round(s, 4), flush=True)
order = imp.sort_values(ascending=False).index.tolist()
best = (s, cols)
for k in [180, 140, 110, 80, 60, 40]:
    c = order[:k]; sk, _ = evaluate(c); print('top', k, round(sk, 4), flush=True)
    if sk > best[0]: best = (sk, c)
json.dump({'score': best[0], 'cols': best[1]}, open('fsel.json', 'w'), ensure_ascii=False)
print('best', len(best[1]), round(best[0], 4))
