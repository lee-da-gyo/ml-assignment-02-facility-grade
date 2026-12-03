import pandas as pd, numpy as np, sys
sys.stdout.reconfigure(encoding='utf-8')
D='../data/'
tm=pd.read_csv(D+'inspection_train_master.csv'); tt=pd.read_csv(D+'inspection_train_trans.csv',low_memory=False)
sm=pd.read_csv(D+'inspection_test_master.csv'); st=pd.read_csv(D+'inspection_test_trans.csv',low_memory=False)
for m,t,n in [(tm,tt,'train'),(sm,st,'test')]:
    t=t.copy(); t['d']=pd.to_datetime(t['점검시행일자'],errors='coerce')
    t['td']=t['ID'].map(pd.to_datetime(m.set_index('ID')['점검시행일자']))
    print(n,'before',(t.d<t.td).mean(),'equal',(t.d==t.td).mean(),'after',(t.d>t.td).mean())
    last=t.sort_values(['ID','d']).groupby('ID').tail(1)
    print(n,'last row date==target date:',(last.d==last.td).mean(), 'last>target', (last.d>last.td).mean())
# relation of target with grades at last row
t=tt.copy(); t['d']=pd.to_datetime(t['점검시행일자'],errors='coerce'); t=t.sort_values(['ID','d'])
last=t.groupby('ID').tail(1).merge(tm[['ID','target']],on='ID')
for c in ['상태평가등급','안전성평가등급','긴급보수도','점검진단종류']:
    print(pd.crosstab(last[c].fillna('NA'),last['target']))
print(tm['점검진단종류'].value_counts()); print(pd.crosstab(tm['점검진단종류'],tm['target']))
print(tt['상태평가등급'].value_counts(dropna=False))
print(tt['점검진단결과내용'].value_counts().head(20))
