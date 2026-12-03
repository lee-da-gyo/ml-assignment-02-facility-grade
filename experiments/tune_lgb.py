"""Optuna로 LightGBM 하이퍼파라미터 탐색. 평가: 5-fold × 2개 분할 시드의 OOF Macro F1 평균."""
import sys, json, warnings, os
import numpy as np, pandas as pd, lightgbm as lgb, optuna
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score
warnings.filterwarnings('ignore'); os.environ['PYTHONWARNINGS'] = 'ignore'
optuna.logging.set_verbosity(optuna.logging.WARNING)

tr = pd.read_pickle('tr.pkl'); y = np.load('y.npy'); X = tr.drop(columns=['ID'])
SPLITS = [list(StratifiedKFold(5, shuffle=True, random_state=s).split(X, y)) for s in (42, 123)]


def fit(params, a, b):
    m = lgb.LGBMClassifier(**params)
    m.fit(X.iloc[a], y[a], eval_set=[(X.iloc[b], y[b])], callbacks=[lgb.early_stopping(150, verbose=False)])
    return b, m.predict_proba(X.iloc[b])


def score(params):
    jobs = [(si, a, b) for si, folds in enumerate(SPLITS) for a, b in folds]
    res = Parallel(n_jobs=10)(delayed(fit)(params, a, b) for _, a, b in jobs)
    oofs = [np.zeros((len(X), 3)) for _ in SPLITS]
    for (si, _, _), (b, p) in zip(jobs, res):
        oofs[si][b] = p
    return float(np.mean([f1_score(y, o.argmax(1), average='macro') for o in oofs]))


def objective(trial):
    p = dict(objective='multiclass', num_class=3, verbose=-1, n_jobs=1, n_estimators=4000, random_state=42,
             subsample_freq=1, max_cat_to_onehot=8,
             learning_rate=trial.suggest_float('learning_rate', 0.01, 0.08, log=True),
             num_leaves=trial.suggest_int('num_leaves', 7, 127, log=True),
             min_child_samples=trial.suggest_int('min_child_samples', 5, 80),
             subsample=trial.suggest_float('subsample', 0.5, 1.0),
             colsample_bytree=trial.suggest_float('colsample_bytree', 0.15, 0.9),
             reg_lambda=trial.suggest_float('reg_lambda', 1e-3, 30, log=True),
             reg_alpha=trial.suggest_float('reg_alpha', 1e-3, 10, log=True),
             min_split_gain=trial.suggest_float('min_split_gain', 0, 0.5),
             cat_smooth=trial.suggest_float('cat_smooth', 1, 50),
             cat_l2=trial.suggest_float('cat_l2', 1, 30),
             max_depth=trial.suggest_categorical('max_depth', [-1, 4, 6, 8]),
             extra_trees=trial.suggest_categorical('extra_trees', [False, True]))
    cw = trial.suggest_categorical('cw', ['balanced', 'sqrt', 'none'])
    if cw == 'balanced':
        p['class_weight'] = 'balanced'
    elif cw == 'sqrt':
        cnt = np.bincount(y); w = np.sqrt(cnt.max() / cnt); p['class_weight'] = {i: float(w[i]) for i in range(3)}
    return score(p)


if __name__ == '__main__':
    study = optuna.create_study(direction='maximize', sampler=optuna.samplers.TPESampler(seed=42))
    study.enqueue_trial(dict(learning_rate=0.03, num_leaves=31, min_child_samples=30, subsample=0.8,
                             colsample_bytree=0.5, reg_lambda=1.0, reg_alpha=0.001, min_split_gain=0.0,
                             cat_smooth=20, cat_l2=10, max_depth=-1, extra_trees=False, cw='balanced'))
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    for i in range(n):
        study.optimize(objective, n_trials=1)
        t = study.trials[-1]
        print(i, round(t.value, 4), 'best', round(study.best_value, 4), flush=True)
        json.dump({'best_value': study.best_value, 'best_params': study.best_params,
                   'top': sorted([(tt.value, tt.params) for tt in study.trials if tt.value], key=lambda x: -x[0])[:5]},
                  open('best_lgb.json', 'w'), indent=1)
