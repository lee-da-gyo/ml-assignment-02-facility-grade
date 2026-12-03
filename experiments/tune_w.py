"""OOF 확률에 클래스별 가중치를 곱해 Macro F1이 최대가 되는 가중치를 찾는다 (중첩 CV로 과적합 점검)."""
import sys, itertools
import numpy as np
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
y = np.load('y.npy')
oof = sum(np.load(f'oof_{t}.npy') for t in sys.argv[1:]) / (len(sys.argv) - 1)
grid = np.round(np.arange(0.5, 2.51, 0.05), 2)


def best_w(p, yy):
    best = (-1, None)
    for wa, wc in itertools.product(grid, grid):
        s = f1_score(yy, (p * [wa, 1, wc]).argmax(1), average='macro')
        if s > best[0]: best = (s, (wa, 1, wc))
    return best


print('raw', round(f1_score(y, oof.argmax(1), average='macro'), 4))
s, w = best_w(oof, y); print('tuned (in-sample)', round(s, 4), w)
# 중첩 점검: 4/5로 가중치 찾고 1/5에 적용
pred = np.zeros(len(y), int)
for a, b in StratifiedKFold(5, shuffle=True, random_state=0).split(oof, y):
    _, ww = best_w(oof[a], y[a]); pred[b] = (oof[b] * ww).argmax(1)
print('tuned (nested)', round(f1_score(y, pred, average='macro'), 4))
