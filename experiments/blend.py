import sys
import numpy as np
from sklearn.metrics import f1_score
y = np.load('y.npy')
tags = sys.argv[1:]
O = {t: np.load(f'oof_{t}.npy') for t in tags}
for t in tags:
    print(t, round(f1_score(y, O[t].argmax(1), average='macro'), 4))
for w in np.arange(0, 1.01, 0.1):
    if len(tags) == 2:
        p = w * O[tags[0]] + (1 - w) * O[tags[1]]
        print(f'w={w:.1f}', round(f1_score(y, p.argmax(1), average='macro'), 4))
