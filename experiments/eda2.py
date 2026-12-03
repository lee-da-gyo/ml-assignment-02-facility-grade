import pandas as pd, numpy as np, sys, re
sys.stdout.reconfigure(encoding='utf-8')
D='../data/'
tm=pd.read_csv(D+'inspection_train_master.csv'); tt=pd.read_csv(D+'inspection_train_trans.csv',low_memory=False)
tt['d']=pd.to_datetime(tt['점검시행일자'],errors='coerce'); tt=tt.sort_values(['ID','d'],kind='stable')
tt=tt.merge(tm[['ID','target']],on='ID')
txt=tt[['점검진단결과내용','손상요약내용','조치요약내용','점검이력비고']].fillna('').agg(' '.join,axis=1)
g=txt.str.extract(r'([A-E])\s*등급')[0]
print('grade mention rate',g.notna().mean())
tt['g']=g
lastg=tt.dropna(subset=['g']).groupby('ID').tail(1)
print(pd.crosstab(lastg['g'],lastg['target']))
# 긴급보수도 last k
for k in [1,2,3]:
    x=tt.groupby('ID').nth(-k)
    print('k',k); print(pd.crosstab(x['긴급보수도'].fillna('NA'),x['target'],normalize='index').round(2))
# 점검진단종류 in trans among last row
x=tt.groupby('ID').tail(1)
print(pd.crosstab(x['점검진단종류'],x['target']))
# gap target - last
