"""외부 데이터 원본(data/external/fms_raw.csv)을 실험 스크립트용 fms.pkl로 바꾼다.
노트북 2-0장과 같은 처리: Unnamed 열 제거, 시설물 키 fac = 노선명|시설물명."""
import pandas as pd

ext = pd.read_csv('../data/external/fms_raw.csv', encoding='cp949', low_memory=False)
ext = ext.loc[:, ~ext.columns.str.startswith('Unnamed')]
ext['fac'] = ext['노선명'].astype(str) + '|' + ext['시설물명'].astype(str)
ext.to_pickle('../data/external/fms.pkl')
print(ext.shape, ext['fac'].nunique())
