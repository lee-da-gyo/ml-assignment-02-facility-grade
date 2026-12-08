"""최종 제출용 재현 노트북 v3 생성 (v2 + 외부 공공데이터의 '기준일 이전' 점검진단결과등급 피처)."""
import nbformat as nbf

nb = nbf.v4.new_notebook()
C = []
md = lambda s: C.append(nbf.v4.new_markdown_cell(s.strip()))
code = lambda s: C.append(nbf.v4.new_code_cell(s.strip()))

# ---------------------------------------------------------------- 개요
md(r"""
# 2차 과제: 머신러닝 컴피티션 — 최종 리더보드 점수 재현 노트북

- **과제**: 시설물별 과거 점검·진단 이력(trans)으로 다음 점검의 상태등급(A/B/C)을 예측하는 다중분류
- **평가지표**: Macro F1 (세 등급의 F1을 단순 평균 → 소수 등급 C의 성능이 점수에 크게 작용)
- **최종 결과**: Kaggle Private Macro F1 **0.914710 (14명 중 1위)**
- **재현 방법**: 이 노트북을 위에서부터 끝까지 실행하면 제출 파일 두 개가 생성됩니다. 로컬(Windows) 실행에서 두 파일 모두 실제 Kaggle 제출 파일과 3,115행 전부 일치함을 확인했습니다.
  - Colab(Linux)에서도 처음부터 끝까지 오류 없이 실행됨을 확인했습니다(약 29분). 피처 행렬과 LightGBM 결과는 로컬과 완전히 같지만, XGBoost는 OS·CPU에 따라 부동소수점 계산이 미세하게 달라 OOF가 0.0001 수준으로 다르고 테스트 예측이 몇 행 바뀔 수 있습니다(Colab 확인: 4차 1행, 3차 OOF 0.8964 / 등급별 개수 1~2개 차이).
  - `final_submission.csv`: **최종 리더보드에 반영된 3차 제출** (외부 등급 시행일 기준, Private 0.914710 / Public 0.903169) → 7-1장
  - `submission_v4_avail.csv`: **4차 제출** (외부 등급 가용일 기준, Private 0.900519 / Public 0.888384) → 5~7장에서 분석하는 대표 모델
  - 예상 출력 (4차, 분할 시드 42): LightGBM OOF 0.8803, XGBoost OOF 0.8770, 앙상블 OOF 0.8799 — 분할 시드 3개 반복 평균 0.881 ± 0.002, 시설물 그룹 분할 0.878 ± 0.002 (8장). 3차의 앙상블 OOF는 0.8956입니다.
  - 예상 실행 시간: Colab(2 CPU) 기준 약 30분 (두 제출 학습, 외부 데이터 다운로드 포함)
- **최종 선택 경위**: 마감 전에 4차 하나만 최종으로 선택하려 했으나 선택 체크가 저장되지 않았습니다(0/2). 그래서 Kaggle 규칙대로 Public 상위 두 제출(3차·4차)이 자동 선택되었고, 둘 중 Private이 높은 **3차가 최종 점수**로 쓰였습니다. 4차만 반영되었더라도 Private 0.900519로 순위(1위)는 같습니다.
- **외부 데이터 사용**: 공공데이터포털 「국토교통부_시설물 점검진단이력」(이용허락범위 제한 없음)에서 대회 데이터에 없는 `점검진단결과등급` 컬럼의 **기준일 이전 값만** 과거 등급 피처로 사용합니다.
  - 기준일 당일 이후의 원본 행(= 정답이 들어 있는 행)은 **사용하지 않으며**, 이를 `assert`로 검증합니다 (2-0, 4-5장).
  - 외부 등급은 **결과가 확정·기록된 날(가용일)이 기준일보다 앞선 것만** 씁니다. 시행일만 기준으로 하면 결과가 기준일 이후에 작성된 등급이 섞이므로, 더 엄격한 가용일 기준을 대표 모델(4차)로 삼았습니다. 시행일 기준(3차)은 리더보드 재현을 위해 7-1장에서 함께 학습합니다 (4-5장).

## 노트북 구성
1. 환경 설정 (라이브러리 버전 고정)
2. 데이터 로드 및 EDA (+ 외부 데이터)
3. 누수 점검 (기준일 이후 날짜 확인)
4. 피처 생성 — 1차 과제 피처 아이디어를 확장 + 점검이력비고 + 외부 과거 등급
5. 모델 학습 — LightGBM + XGBoost, Stratified 5-Fold × 모델 시드 3개
6. 검증 결과 — 분류 리포트, 혼동행렬, 피처 중요도
7. 제출 파일 생성 — 4차(가용일), 7-1. 최종 리더보드 제출(3차, 시행일) 재현
8. 실험 기록 및 결론·한계
""")

# ---------------------------------------------------------------- 1. 환경
md(r"""
# 1. 환경 설정
결과를 그대로 재현하려면 트리 모델 라이브러리 버전이 같아야 합니다 (버전이 다르면 트리 분할이 달라져 일부 예측이 바뀔 수 있음).
아래 셀은 설치된 버전이 다르면 지정 버전을 설치합니다. Colab 기본 런타임에서는 **재시작 없이** 설치 후 그대로 이어서 실행됩니다. 이미 불러온 라이브러리의 버전을 바꿔야 하는 경우에만 런타임이 자동 재시작되며, 그때는 다시 처음부터 실행해 주세요 (두 번째 실행부터는 설치를 건너뜁니다).
""")
code(r"""
import sys, subprocess, importlib.metadata as md_

REQUIRED = {'pandas': '2.3.3', 'numpy': '2.4.6', 'scikit-learn': '1.9.0', 'lightgbm': '4.7.0', 'xgboost': '3.4.1'}

def installed(pkg):
    try:
        return md_.version(pkg)
    except md_.PackageNotFoundError:
        return None

mismatch = {p: v for p, v in REQUIRED.items() if installed(p) != v}
IN_COLAB = 'google.colab' in sys.modules or installed('google-colab') is not None
if mismatch and IN_COLAB:
    print('버전 고정 설치:', mismatch)
    subprocess.check_call([sys.executable, '-m', 'pip', 'install', '-q'] + [f'{p}=={v}' for p, v in mismatch.items()])
    # Colab 기본 런타임은 numpy만 미리 불러와 둡니다. 바뀐 라이브러리를 아직 불러오지 않았다면 재시작 없이 바로 이어서 실행됩니다.
    loaded = [p for p in mismatch if {'scikit-learn': 'sklearn'}.get(p, p) in sys.modules]
    if loaded:
        print('이미 불러온 라이브러리의 버전이 바뀌었습니다 → 런타임을 재시작합니다. 재시작 후 처음부터 다시 실행하세요:', loaded)
        import os; os.kill(os.getpid(), 9)
    print('설치 완료 (재시작 없이 계속 진행)')
elif mismatch:
    print('경고: 다음 라이브러리 버전이 기준과 다릅니다(결과가 일부 달라질 수 있음):', {p: installed(p) for p in mismatch})
else:
    print('라이브러리 버전 일치:', REQUIRED)
""")
code(r"""
import os, sys, warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import sklearn, lightgbm as lgb, xgboost as xgb
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import f1_score, classification_report, confusion_matrix
from sklearn.utils.class_weight import compute_sample_weight
warnings.filterwarnings('ignore')
os.environ['PYTHONWARNINGS'] = 'ignore'   # 병렬 worker 경고 숨김

SPLIT_SEED = 42                 # fold 분할 시드
MODEL_SEEDS = [42, 7, 2024]     # 모델 시드 3개 평균 (분산 감소)
N_FOLDS = 5
LABELS = ['A', 'B', 'C']

print('python', sys.version.split()[0], '| pandas', pd.__version__, '| numpy', np.__version__,
      '| sklearn', sklearn.__version__, '| lightgbm', lgb.__version__, '| xgboost', xgb.__version__)
""")

# ---------------------------------------------------------------- 2. 데이터, EDA
md(r"""
# 2. 데이터 로드 및 EDA
> Colab에서는 구글 드라이브 `MyDrive/data/`, 로컬에서는 이 노트북 기준 `../data/` 폴더를 사용합니다.
""")
code(r"""
try:
    from google.colab import drive
    drive.mount('/content/drive')
    DATA_PATH = '/content/drive/MyDrive/data/'
except ImportError:
    DATA_PATH = '../data/'
assert os.path.exists(f'{DATA_PATH}inspection_train_master.csv'), f'데이터 경로를 확인하세요: {DATA_PATH}'

train_master_df = pd.read_csv(f'{DATA_PATH}inspection_train_master.csv')
train_trans_df = pd.read_csv(f'{DATA_PATH}inspection_train_trans.csv', low_memory=False)
test_master_df = pd.read_csv(f'{DATA_PATH}inspection_test_master.csv')
test_trans_df = pd.read_csv(f'{DATA_PATH}inspection_test_trans.csv', low_memory=False)

print('train master', train_master_df.shape, '| train trans', train_trans_df.shape)
print('test  master', test_master_df.shape, '| test  trans', test_trans_df.shape)
print('train/test ID 중복:', len(set(train_master_df['ID']) & set(test_master_df['ID'])))
""")
md(r"""
### 2-0. 외부 데이터: 국토교통부 시설물 점검진단이력 (공공데이터포털)
- 출처: [공공데이터포털 15130443](https://www.data.go.kr/data/15130443/fileData.do) → 건설CALS 대용량 자료 「국토교통부_시설물 점검진단이력 목록.csv」 (CP949, 407,471행, 데이터 기준일 2026-08-03, 이용허락범위 제한 없음)
- 대회 이력 데이터와 같은 컬럼에 더해 **`점검진단결과등급`**(각 점검의 시설물 상태등급 A/B/C/…), `노선명`, `시설물명`이 들어 있습니다.
- 이 등급은 대회 타깃과 같은 종류의 값이므로, **예측 기준일 이전 점검의 등급만** 사용합니다. 기준일 당일 이후 행은 정답 정보이므로 피처 계산에서 제외합니다.
- 파일이 없으면 아래 셀이 건설CALS에서 직접 내려받습니다 (약 75MB). Colab에서는 Drive의 `data/external/`에 저장됩니다.
""")
code(r"""
EXT_PATH = f'{DATA_PATH}external/fms_raw.csv'
if not os.path.exists(EXT_PATH):
    import requests
    os.makedirs(os.path.dirname(EXT_PATH), exist_ok=True)
    r = requests.post('https://www.calspia.go.kr/io/tm/selectIoTmDwnlFl.do', timeout=600,
                      data={'bsnMno': 'undefined', 'bsnFlSeCd': 'TM100', 'reqUsr': 'PBL_DATA_PTL',
                            'atchIdMno': 'FILE_000000000216123', 'flSn': '1'})
    r.raise_for_status()
    open(EXT_PATH, 'wb').write(r.content)

ext_df = pd.read_csv(EXT_PATH, encoding='cp949', low_memory=False)
ext_df = ext_df.loc[:, ~ext_df.columns.str.startswith('Unnamed')]
ext_df['fac'] = ext_df['노선명'].astype(str) + '|' + ext_df['시설물명'].astype(str)   # 원본 시설물 키
print('외부 데이터', ext_df.shape, '| 시설물 수', ext_df['fac'].nunique())
print(ext_df['점검진단결과등급'].value_counts().head(5).to_dict())
""")
md(r"""
### 2-1. 타깃 분포
B가 73%, C가 6.5%로 매우 불균형합니다. Macro F1은 C의 F1이 1/3 비중을 차지하므로, 모델 학습 시 **클래스 가중치(balanced)** 로 소수 등급을 보완합니다.
""")
code(r"""
dist = train_master_df['target'].value_counts().reindex(LABELS)
fig, ax = plt.subplots(figsize=(4, 3))
ax.bar(LABELS, dist.values, color=['#4C78A8', '#9D9D9D', '#E45756'])
for i, v in enumerate(dist.values):
    ax.text(i, v, f'{v}\n({v / dist.sum():.1%})', ha='center', va='bottom', fontsize=9)
ax.set_title('Target distribution (train)'); ax.set_ylim(0, dist.max() * 1.25)
plt.tight_layout(); plt.show()
""")
md(r"""
### 2-2. 이력 특성과 등급의 관계
피처 설계의 근거를 확인합니다.
- **최근 긴급보수도**: 최근 점검의 긴급보수도가 B이면 다음 등급도 B일 확률이 높고(88%), A·C이면 A·C 비율이 커집니다 → 최근값·최근 k건 통계를 피처로 사용
- **이력 건수**: 이력이 적은(신규) 시설물은 A 비율이 높고, 이력이 많을수록 C 비율이 커집니다 → 이력 건수·기간·점검 빈도 피처
""")
code(r"""
_t = train_trans_df.copy()
_t['_d'] = pd.to_datetime(_t['점검시행일자'], errors='coerce')
_last = _t.sort_values(['ID', '_d'], kind='stable').groupby('ID').tail(1).set_index('ID')
_eda = train_master_df.set_index('ID')[['target']].join(_last[['긴급보수도']])
_eda['이력건수'] = _t.groupby('ID').size()

print('[최근 점검의 긴급보수도 × 다음 등급] (행 비율)')
display(pd.crosstab(_eda['긴급보수도'].fillna('결측'), _eda['target'], normalize='index').round(3))
print('[이력 건수 5분위 × 다음 등급] (행 비율)')
display(pd.crosstab(pd.qcut(_eda['이력건수'], 5), _eda['target'], normalize='index').round(3))
""")

# ---------------------------------------------------------------- 3. 누수 점검
md(r"""
# 3. 누수 점검: 예측 기준일 이후 정보
마스터의 `점검시행일자`가 예측 기준일입니다. 이력의 `점검시행일자`는 모두 기준일 이전이지만, 같은 이력 행의 **종료일·작성일·진단종료일은 기준일 이후로 기록된 경우**가 있습니다.
이 값들은 예측 시점에는 알 수 없는 정보이므로, 피처 생성 전에 **기준일 이후(같은 날 포함) 날짜는 결측 처리**합니다.
(1차 과제에서는 이런 행 전체를 제거했지만, 2차에서는 점검 사실·등급 정보는 기준일 이전에 존재하므로 행은 유지하고 미래 날짜 값만 지웠습니다. 두 방식의 CV 차이는 없었습니다.)
""")
code(r"""
DATE_COLS = ['점검시행일자', '점검종료일자', '작성일자', '점검진단종료일자']

def future_date_report(t, m):
    base = t['ID'].map(pd.to_datetime(m.set_index('ID')['점검시행일자']))
    return {c: int((pd.to_datetime(t[c], errors='coerce') >= base).sum()) for c in DATE_COLS}

print('train: 기준일 이후(같은 날 포함) 날짜 행 수', future_date_report(train_trans_df, train_master_df))
print('test : 기준일 이후(같은 날 포함) 날짜 행 수', future_date_report(test_trans_df, test_master_df))
""")

# ---------------------------------------------------------------- 4. 피처
md(r"""
# 4. 피처 생성
1차 과제에서 만든 피처 아이디어(점검 간격·소요일, 최근 1/3년 점검 횟수, 긴급보수도 순서형 변환, 등급 악화 횟수, 손상·조치 텍스트 키워드, 중성화 이상치 처리 등)를 함수로 정리하고 다음을 확장했습니다.
- 모든 수치 이력 컬럼에 mean / max / min / last / std 일괄 적용
- 최근 3·5·10건 / 최근 1·3·5년 윈도우 통계 (최근 상태 변화 강조)
- 긴급보수도 값별 비율과 최근 3건의 값
- 범주형 원값(최근 기관명, 최다 점검 기관 등)을 LightGBM/XGBoost의 네이티브 범주로 사용 (외부 등급 없이 학습한 v2에서 피처 중요도 1위가 기관명)

## 4-1. 이력 행 단위 전처리
- 날짜는 `errors='coerce'`로 변환하고 **기준일 이후 종료·작성 날짜는 결측 처리** (3장)
- 같은 시행일의 행이 여럿이면 종료일·작성일 순으로 정렬해 '가장 최근 행'을 결정적으로 정함
- 등급형 컬럼은 순서형 숫자로 변환: 긴급보수도 A=1 … E=5, X(사용 제한)=6 / 상태등급 A=1 … D=4
- 측정값(중성화 깊이·염화물 함량)은 0~100 범위를 벗어난 이상치를 결측 처리
""")
code(r"""
EMERG = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5, 'X': 6}   # X = 사용 제한(가장 심각)
GRADE = {'A': 1, 'B': 2, 'C': 3, 'D': 4}
CAT_LAST = ['점검진단종류', '점검진단주체구분', '점검시행기관명', '긴급보수도', '붕괴유발부재여부',
            '담당자확인여부', '팀장확인여부', '중성화상태등급', '염화물상태등급', '상태평가등급', '안전성평가등급']
DAMAGE = '균열|철근노출|박리|박락|부식|누수|백태|파손|침하|세굴|열화|탈락|변형|손상'   # 손상 유형 키워드
REPAIR = '보수|보강|교체|재포장|정비|공사'                                         # 실제 보수 조치 키워드
NEG = '불량|미흡|보통|주의|관찰|필요|손상'                                         # '양호'가 아닌 결과 표현


def prep_trans(t, m):
    t = t.copy()
    for c in DATE_COLS:
        t[c] = pd.to_datetime(t[c], errors='coerce')
    t['기준일'] = t['ID'].map(pd.to_datetime(m.set_index('ID')['점검시행일자']))
    for c in ['점검종료일자', '작성일자', '점검진단종료일자']:          # 미래 날짜 결측 처리
        t.loc[t[c] >= t['기준일'], c] = pd.NaT
    assert (t['점검시행일자'] < t['기준일']).all()
    assert not (t[DATE_COLS].max(axis=1) >= t['기준일']).any(), '기준일 이후 날짜가 남아 있습니다'
    t = t.sort_values(['ID', '점검시행일자', '점검종료일자', '작성일자'], kind='stable',
                      na_position='first').reset_index(drop=True)
    for c in CAT_LAST:
        t[c] = t[c].where(t[c].isna(), t[c].astype(str).str.strip())
    t['긴급num'] = t['긴급보수도'].str.upper().map(EMERG).astype(float)
    t['상태num'] = t['상태평가등급'].str.upper().map(GRADE).astype(float)
    t['안전num'] = t['안전성평가등급'].str.upper().map(GRADE).astype(float)
    t['중성화num'] = t['중성화상태등급'].str.upper().map(GRADE).astype(float)
    t['염화물num'] = t['염화물상태등급'].str.upper().map(GRADE).astype(float)
    t['간격'] = t.groupby('ID')['점검시행일자'].diff().dt.days            # 직전 점검과의 간격
    t['소요'] = (t['점검종료일자'] - t['점검시행일자']).dt.days            # 점검 소요일
    t['작성지연'] = (t['작성일자'] - t['점검종료일자']).dt.days           # 결과 작성 지연일
    t['경과'] = (t['기준일'] - t['점검시행일자']).dt.days                 # 기준일까지 경과일
    t['rev'] = t.groupby('ID').cumcount(ascending=False)                  # 0 = 가장 최근 이력
    for col, nm in [('점검진단결과내용', '결과'), ('손상요약내용', '손상'), ('조치요약내용', '조치')]:
        s = t[col].fillna('').astype(str)
        t[nm + '_len'] = s.str.len()
        t[nm + '_has'] = (s.str.strip() != '').astype(int)
    t['dmg'] = t['손상요약내용'].fillna('').astype(str).str.contains(DAMAGE).astype(int)
    t['rep'] = t['조치요약내용'].fillna('').astype(str).str.contains(REPAIR).astype(int)
    t['neg'] = t['점검진단결과내용'].fillna('').astype(str).str.contains(NEG).astype(int)
    t['good'] = t['점검진단결과내용'].fillna('').astype(str).str.contains('양호|이상없').astype(int)
    t['붕괴Y'] = (t['붕괴유발부재여부'] == 'Y').astype(int)
    t['담당Y'] = (t['담당자확인여부'] == 'Y').astype(int)
    t['담당R'] = (t['담당자확인여부'] == 'R').astype(int)
    t['팀장Y'] = (t['팀장확인여부'] == 'Y').astype(int)
    t['정밀'] = t['점검진단종류'].isin(['정밀점검', '정밀안전진단', '긴급특별점검']).astype(int)
    t['도급'] = (t['점검진단주체구분'] == '도급').astype(int)
    t['장비'] = t['특수장비명'].notna().astype(int)
    t['중성화v'] = t['중성화깊이'].where(t['중성화깊이'].between(0, 100))
    t['염화물v'] = t['염화물함량값'].where(t['염화물함량값'].between(0, 100))
    t['grade_txt'] = (t[['점검진단결과내용', '손상요약내용', '조치요약내용']].fillna('').agg(' '.join, axis=1)
                      .str.extract(r'([A-E])\s*등급')[0].map(EMERG).astype(float))   # 텍스트 속 'X등급'
    return t
""")
md(r"""
## 4-2. 시설물(ID) 단위 집계
| 피처 묶음 | 내용 | 의도 |
|---|---|---|
| 전체 이력 통계 | 수치 컬럼 28개 × mean/max/min/last/std | 장기 상태 수준과 변동성 |
| 범주 고유값 수·최근값 | 점검 종류·기관·등급 컬럼 11개 | 관리 주체·최근 상태 |
| 최근 k건 (3/5/10) | 긴급보수도·손상·조치·결과 플래그 평균 | 최근 악화 신호 |
| 최근 y년 (1/3/5) | 점검 횟수·손상 비율·긴급보수도 평균 | 최근 점검 빈도 증가 |
| 긴급보수도 분포 | 값별 비율 + 최근 3건 값 | 긴급 보수 이력의 누적·추세 |
| 등급 악화/개선 횟수 | 긴급보수도·상태평가 등급 증감 횟수 | 상태 추세 |
| 최다 점검 기관 | 기관명 최빈값 | 지역·관리 기관별 판정 경향 |
""")
code(r"""
def agg_by_id(t):
    g = t.groupby('ID')
    out = pd.DataFrame(index=g.size().index)
    out['n'] = g.size()
    out['first_date'] = g['점검시행일자'].min()
    out['last_date'] = g['점검시행일자'].max()
    num_cols = ['긴급num', '상태num', '안전num', '중성화num', '염화물num', '간격', '소요', '작성지연',
                '결과_len', '손상_len', '조치_len', '결과_has', '손상_has', '조치_has', 'dmg', 'rep', 'neg', 'good',
                '붕괴Y', '담당Y', '담당R', '팀장Y', '정밀', '도급', '장비', '중성화v', '염화물v', 'grade_txt']
    a = g[num_cols].agg(['mean', 'max', 'min', 'last', 'std'])    # last: 결측이 아닌 마지막 값
    a.columns = [f'{c}_{s}' for c, s in a.columns]
    out = out.join(a)
    for c in CAT_LAST:
        out[f'{c}_nunique'] = g[c].nunique()
    for k in [3, 5, 10]:
        w = t[t['rev'] < k].groupby('ID')[['긴급num', 'dmg', 'rep', 'neg', 'good', '손상_has', '조치_has',
                                            '상태num', '붕괴Y', '결과_len']].mean()
        w.columns = [f'{c}_r{k}' for c in w.columns]
        out = out.join(w)
    for y in [1, 3, 5]:
        sub = t[t['경과'] <= 365 * y]
        w = sub.groupby('ID').agg(cnt=('ID', 'size'), dmg=('dmg', 'mean'), emer=('긴급num', 'mean'))
        w.columns = [f'{c}_y{y}' for c in w.columns]
        out = out.join(w)
    em = pd.crosstab(t['ID'], t['긴급보수도'].fillna('NA'), normalize='index')
    em.columns = [f'긴급비율_{c}' for c in em.columns]
    out = out.join(em)
    for k in [1, 2, 3]:
        out[f'긴급_last{k}'] = t[t['rev'] == k - 1].set_index('ID')['긴급보수도']   # 원값(결측 포함)
    last = t[t['rev'] == 0].set_index('ID')
    for c in CAT_LAST:
        out[f'{c}_last'] = last[c]
    for c in ['긴급num', '상태num']:
        d = t.groupby('ID')[c].diff()
        out[f'{c}_up'] = d.gt(0).groupby(t['ID']).sum()
        out[f'{c}_down'] = d.lt(0).groupby(t['ID']).sum()
    out['기관_mode'] = g['점검시행기관명'].agg(lambda s: s.mode().iloc[0] if s.notna().any() else np.nan)
    return out.reset_index()
""")
md(r"""
## 4-3. 마스터와 결합 + 기간 피처
- 기준일의 연도·월, 마지막 점검 후 경과일, 이력 기간, 연평균 점검 횟수
- 범주형은 pandas `category`로 변환 (범주 목록은 train+test의 **값 목록만** 합친 것으로 target 정보는 쓰지 않음)
""")
code(r"""
def build_features(m, t):
    f = m[['ID', '점검시행일자', '점검진단종류', '점검진단주체구분']].copy()
    f['점검시행일자'] = pd.to_datetime(f['점검시행일자'])
    f = f.merge(agg_by_id(prep_trans(t, m)), on='ID', how='left')
    f['연도'] = f['점검시행일자'].dt.year
    f['월'] = f['점검시행일자'].dt.month
    f['since_last'] = (f['점검시행일자'] - f['last_date']).dt.days
    f['hist_span'] = (f['last_date'] - f['first_date']).dt.days
    f['since_first'] = (f['점검시행일자'] - f['first_date']).dt.days
    f['first_year'] = f['first_date'].dt.year
    f['n_per_year'] = f['n'] / (f['hist_span'] / 365 + 1)
    return f.drop(columns=['점검시행일자', 'first_date', 'last_date'])


train = build_features(train_master_df, train_trans_df)
test = build_features(test_master_df, test_trans_df)
print('기본 피처', train.shape, test.shape)
""")
md(r"""
## 4-4. 점검이력비고·점검반려사유 피처
1·2차 기본 피처에서 쓰지 않았던 두 텍스트 컬럼입니다. 예를 들어 비고가 'BMS'인 이력이 있는 train 시설물 261곳 중 A 등급은 0곳이었습니다.
비고 유무·'BMS'·'17년 전수조사'·보수/관찰 표현, 반려 유무·길이를 시설물별 합계·비율·최댓값과 마지막 기록 후 경과일로 집계합니다.
(분할 시드 3개 반복 CV: 0.7469 → 0.7488, 단독 효과는 작음 — 8장)
""")
code(r"""
def remark_feats(t, m):
    t = prep_trans(t, m)
    b = t['점검이력비고'].fillna('').astype(str).str.strip()
    r = t['점검반려사유'].fillna('').astype(str).str.strip()
    t['비고_has'] = (b != '').astype(int); t['비고_bms'] = (b == 'BMS').astype(int)
    t['비고_other'] = ((b != '') & (b != 'BMS')).astype(int)
    t['비고_17'] = b.str.contains('17년|전수').astype(int)
    t['비고_repair'] = b.str.contains('보수|보강|시급|요망').astype(int)
    t['비고_watch'] = b.str.contains('관찰|주의').astype(int)
    t['반려_has'] = (r != '').astype(int); t['반려_len'] = r.str.len()
    cols = ['비고_has', '비고_bms', '비고_other', '비고_17', '비고_repair', '비고_watch', '반려_has', '반려_len']
    g = t.groupby('ID')
    out = g[cols].agg(['sum', 'mean', 'max']); out.columns = [f'{a}_{s}' for a, s in out.columns]
    out['비고_last_age'] = t[t['비고_has'] == 1].groupby('ID')['경과'].min()
    out['반려_last_age'] = t[t['반려_has'] == 1].groupby('ID')['경과'].min()
    return m[['ID']].merge(out.reset_index(), on='ID', how='left').drop(columns=['ID'])


train = pd.concat([train, remark_feats(train_trans_df, train_master_df)], axis=1)
test = pd.concat([test, remark_feats(test_trans_df, test_master_df)], axis=1)
print('+ 비고·반려 피처', train.shape, test.shape)
""")
md(r"""
## 4-5. 외부 데이터의 과거 점검진단결과등급 피처
1. **시설물 매칭**: 대회 이력 행(모두 기준일 이전)과 외부 원본 행을 9개 컬럼(점검 종류·시행/종료/작성일·기관·결과/손상/조치 내용·긴급보수도)으로 맞춰, 대회 ID마다 가장 많이 일치하는 원본 시설물(`노선명|시설물명`)을 찾습니다.
   - 매칭에는 대회 이력 행만 쓰고, 기준일 당일 행(정답 행)은 쓰지 않습니다.
   - 이력이 완전히 같은 시설물이 여럿이면(약 8%) 동률 중 첫 번째를 쓰고, 동률 여부(`xg_ambig`)를 피처로 남깁니다.
2. **등급의 가용일 정의**: 점검 등급은 점검을 시작한 날이 아니라 **결과가 확정·기록된 뒤**에야 알 수 있습니다. 그래서 각 원본 행의 가용일을
   `가용일 = max(점검시행일자, 점검종료일자, 작성일자, 점검진단종료일자)` (결측 날짜는 제외)로 정의하고, **가용일 < 기준일** 인 행의 `점검진단결과등급`(A=1 … E=5)만 사용합니다.
   - 시행일만 기준으로 하면 시행은 기준일 전이지만 결과 작성·종료가 기준일 당일 이후인 행이 섞입니다. 이런 행 때문에 직전 등급이 달라지는 시설물이 train 104곳, test 85곳 있었고, 가용일 기준에서는 이 행들을 빼고 그 이전 등급을 씁니다.
3. **과거 등급 피처**: 직전 등급, 직전 2번째 등급, 최근 3·6건 평균/최대/최소, 등급별 비율, 등급별 마지막 발생 후 경과일, 등급 변화 횟수·추세, 마지막 등급 연속 횟수, 반기 점검·정밀점검의 마지막 등급
4. **누수 검증**: 피처 계산에 쓴 모든 원본 행의 시행일과 가용일이 기준일보다 앞선다는 것을 `assert`로 확인합니다.
5. **3차 제출 재현·비교용**: 시행일만 기준으로 한 버전(`ext_tr_start`)도 함께 계산합니다. 6-1장의 같은 분할 비교와 7-1장의 3차 제출(최종 리더보드 반영) 재현에 씁니다.
""")
code(r"""
MATCH_KEY = ['점검진단종류', '점검시행일자', '점검종료일자', '작성일자', '점검시행기관명',
             '점검진단결과내용', '손상요약내용', '조치요약내용', '긴급보수도']
EXT_GRADE = {'A': 1, 'B': 2, 'C': 3, 'D': 4, 'E': 5}


def row_key(df):
    d = df[MATCH_KEY].copy()
    for c in ['점검시행일자', '점검종료일자', '작성일자']:
        d[c] = pd.to_datetime(d[c], errors='coerce').dt.strftime('%Y%m%d')
    return d.fillna('').astype(str).apply(lambda s: s.str.strip()).agg('\x1f'.join, axis=1)


ext_df['k'] = row_key(ext_df)
ext_df['d'] = pd.to_datetime(ext_df['점검시행일자'], errors='coerce')
ext_df['g'] = ext_df['점검진단결과등급'].astype(str).str.strip().str[:1].str.upper().map(EXT_GRADE)
ext_df['avail'] = pd.concat([pd.to_datetime(ext_df[c], errors='coerce') for c in DATE_COLS], axis=1).max(axis=1)  # 등급 가용일
ext_by_fac = dict(tuple(ext_df.groupby('fac')))
ext_key = ext_df[['k', 'fac']].drop_duplicates()


def match_facility(m, t):
    t = t[['ID']].assign(k=row_key(t))
    j = t.merge(ext_key, on='k', how='left')
    cnt = j.dropna(subset=['fac']).groupby(['ID', 'fac']).size().rename('hit').reset_index()
    cnt['rows'] = cnt['ID'].map(t.groupby('ID').size())
    cnt = cnt.sort_values(['ID', 'hit'], ascending=[True, False])
    best = cnt.groupby('ID').head(2).groupby('ID').agg(
        fac=('fac', 'first'), hit=('hit', 'first'), rows=('rows', 'first'),
        second=('hit', lambda s: s.iloc[1] if len(s) > 1 else 0))
    return m[['ID']].merge(best.reset_index(), on='ID', how='left').set_index('ID')


def grade_feats(rows, tdate):
    r = rows[rows['d'] < tdate].sort_values('d', kind='stable')      # 기준일 이전 행만
    assert (r['d'] < tdate).all()
    g = r['g'].dropna(); f = {'xg_n': len(g)}
    if len(g) == 0:
        return f
    age = (tdate - r.loc[g.index, 'd']).dt.days
    f['xg_last'] = g.iloc[-1]; f['xg_last2'] = g.iloc[-2] if len(g) > 1 else np.nan
    f['xg_mean3'] = g.iloc[-3:].mean(); f['xg_mean6'] = g.iloc[-6:].mean(); f['xg_mean'] = g.mean()
    f['xg_max3'] = g.iloc[-3:].max(); f['xg_min3'] = g.iloc[-3:].min()
    for v, nm in [(1, 'A'), (2, 'B'), (3, 'C')]:
        f[f'xg_frac{nm}'] = (g == v).mean(); f[f'xg_frac{nm}_6'] = (g.iloc[-6:] == v).mean()
        hit = age[g == v]; f[f'xg_since{nm}'] = hit.min() if len(hit) else np.nan
    f['xg_last_age'] = age.iloc[-1]
    f['xg_changes'] = (g.diff().fillna(0) != 0).sum(); f['xg_trend'] = g.iloc[-1] - g.iloc[-6:].mean()
    f['xg_run'] = (g[::-1] == g.iloc[-1]).cumprod().sum()             # 마지막 등급 연속 횟수
    half = r[r['점검진단종류'] == '정기점검-반기별']['g'].dropna()
    f['xg_half_last'] = half.iloc[-1] if len(half) else np.nan
    prec = r[r['점검진단종류'].isin(['정밀점검', '정밀안전진단'])]
    pg = prec['g'].dropna()
    f['xg_prec_last'] = pg.iloc[-1] if len(pg) else np.nan
    f['xg_prec_age'] = (tdate - prec.loc[pg.index, 'd']).dt.days.iloc[-1] if len(pg) else np.nan
    return f


def ext_feats(m, t, mode='avail'):
    # mode='avail': 가용일 < 기준일 (4차, 대표 모델) / mode='start': 시행일 < 기준일 (3차, 리더보드 반영)
    mm = match_facility(m, t)
    rows = []
    for i, td in zip(m['ID'], pd.to_datetime(m['점검시행일자'])):
        fac = mm.at[i, 'fac']
        if isinstance(fac, str):
            r = ext_by_fac[fac]
            if mode == 'avail':
                r = r[(r['avail'] < td) & (r['d'] < td)]
                assert (r['avail'] < td).all(), '기준일 당일 이후에 확정된 등급이 남아 있습니다'
            f = grade_feats(r, td)
        else:
            f = {}
        f['xg_ambig'] = float(mm.at[i, 'second'] == mm.at[i, 'hit']) if isinstance(fac, str) else np.nan
        f['xg_cov'] = mm.at[i, 'hit'] / mm.at[i, 'rows'] if isinstance(fac, str) else np.nan
        rows.append(f)
    print(f'[{mode}] 매칭률 {mm["fac"].notna().mean():.4f} | 이력 전체 일치 {(mm["hit"] / mm["rows"] >= 0.99).mean():.4f} '
          f'| 동률 {(mm["second"] == mm["hit"]).mean():.4f}')
    return pd.DataFrame(rows), mm


(ext_tr, mm_tr), (ext_te, _) = ext_feats(train_master_df, train_trans_df), ext_feats(test_master_df, test_trans_df)
(ext_tr_start, _), (ext_te_start, _) = (ext_feats(train_master_df, train_trans_df, 'start'),
                                        ext_feats(test_master_df, test_trans_df, 'start'))
print('가용일 기준에서 직전 등급이 달라진 시설물: train',
      int((ext_tr['xg_last'].fillna(-1) != ext_tr_start['xg_last'].fillna(-1)).sum()),
      '| test', int((ext_te['xg_last'].fillna(-1) != ext_te_start['xg_last'].fillna(-1)).sum()))

train = pd.concat([train, ext_tr], axis=1)
test = pd.concat([test, ext_te], axis=1)
print('+ 외부 과거 등급 피처', train.shape, test.shape)
print('[직전 외부 등급(가용일 기준) × train 타깃] (행 비율)')
display(pd.crosstab(ext_tr['xg_last'], train_master_df['target'], normalize='index').round(3))
""")
md(r"""
**해석**: 직전 점검의 등급이 다음 등급과 대부분 같습니다. 그래도 등급이 바뀌는 경우가 있으므로, 직전 등급을 그대로 예측값으로 쓰는 규칙보다 기존 이력 피처와 함께 모델에 넣는 편이 더 정확합니다. 가용일 기준 모델(4차)의 반복 CV는 0.881입니다 (8장).

## 4-6. 범주형 변환 및 학습 행렬
""")
code(r"""
is_text = lambda s: pd.api.types.is_object_dtype(s) or pd.api.types.is_string_dtype(s)
cat_cols = [c for c in train.columns if c != 'ID' and is_text(train[c])]
for c in cat_cols:
    tr_s, te_s = train[c].astype(object).fillna('nan').astype(str), test[c].astype(object).fillna('nan').astype(str)
    cats = sorted(set(tr_s) | set(te_s))
    train[c] = pd.Categorical(tr_s, categories=cats)
    test[c] = pd.Categorical(te_s, categories=cats)

y = train_master_df['target'].map({'A': 0, 'B': 1, 'C': 2}).values
X = train.drop(columns=['ID'])
X_test = test.drop(columns=['ID'])

assert (train['ID'].values == train_master_df['ID'].values).all() and (test['ID'].values == test_master_df['ID'].values).all()
assert list(X.columns) == list(X_test.columns)
print('X', X.shape, '| X_test', X_test.shape, '| 범주형', len(cat_cols))
""")

# ---------------------------------------------------------------- 5. 모델
md(r"""
# 5. 모델 학습
- **모델**: LightGBM, XGBoost (둘 다 클래스 가중치 balanced)
- **검증**: Stratified 5-Fold (분할 시드 42) × 모델 시드 3개 → OOF 예측으로 Macro F1 계산
- **트리 개수 고정 (early stopping 미사용)**: 검증 fold로 early stopping을 하면 그 fold의 OOF 점수가 낙관적으로 편향됩니다. 그래서 트리 개수를 고정했습니다 (LightGBM 600, XGBoost 700 — 분할 시드 3개 반복 CV에서 400/600/900 후보 비교, 8장 참고).
- **테스트 예측**: 15개(5 fold × 3 시드) 모델의 확률 평균
- `n_jobs=1`(모델 내부 스레드)은 **재현을 위해 변경 금지**입니다. XGBoost는 스레드 수에 따라 결과가 달라집니다. 대신 fold 단위로 병렬 실행합니다.
""")
code(r"""
LGB_PARAMS = dict(objective='multiclass', num_class=3, n_estimators=600, learning_rate=0.03, num_leaves=31,
                  min_child_samples=30, subsample=0.8, subsample_freq=1, colsample_bytree=0.5, reg_lambda=1.0,
                  class_weight='balanced', max_cat_to_onehot=8, cat_smooth=20, verbose=-1,
                  n_jobs=1)   # 재현용: 변경 금지
XGB_PARAMS = dict(n_estimators=700, learning_rate=0.03, max_depth=5, subsample=0.8, colsample_bytree=0.5,
                  min_child_weight=2, reg_lambda=2, tree_method='hist', enable_categorical=True, max_cat_to_onehot=8,
                  n_jobs=1)   # 재현용: 변경 금지


def fit_one(kind, tr_idx, va_idx, seed):
    if kind == 'lgb':
        m = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed)
        m.fit(X.iloc[tr_idx], y[tr_idx])
        imp = m.booster_.feature_importance('gain')
    else:
        m = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)
        m.fit(X.iloc[tr_idx], y[tr_idx], sample_weight=compute_sample_weight('balanced', y[tr_idx]))
        imp = None
    return kind, va_idx, m.predict_proba(X.iloc[va_idx]), m.predict_proba(X_test), imp


folds = list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SPLIT_SEED).split(X, y))
jobs = [(k, a, b, s) for k in ['lgb', 'xgb'] for s in MODEL_SEEDS for a, b in folds]
results = Parallel(n_jobs=min(15, os.cpu_count() or 1))(delayed(fit_one)(*j) for j in jobs)

oof = {k: np.zeros((len(X), 3)) for k in ['lgb', 'xgb']}
pred = {k: np.zeros((len(X_test), 3)) for k in ['lgb', 'xgb']}
lgb_gain = np.zeros(X.shape[1])
for kind, va_idx, p_va, p_te, imp in results:
    oof[kind][va_idx] += p_va / len(MODEL_SEEDS)
    pred[kind] += p_te / (len(MODEL_SEEDS) * N_FOLDS)
    if imp is not None:
        lgb_gain += imp

for k, name in [('lgb', 'LightGBM'), ('xgb', 'XGBoost')]:
    fold_scores = [f1_score(y[b], oof[k][b].argmax(1), average='macro') for _, b in folds]
    print(f'{name:8s} OOF Macro F1 {f1_score(y, oof[k].argmax(1), average="macro"):.4f} '
          f'| fold별 {np.round(fold_scores, 4)}')
""")

# ---------------------------------------------------------------- 6. 결과
md(r"""
# 6. 앙상블 및 검증 결과
두 모델의 확률을 0.5:0.5로 평균합니다. 가중치는 OOF에 맞춰 튜닝하지 않고 **사전에 고정**했습니다 (분산 감소 목적, OOF 과적합 방지).
""")
code(r"""
W_LGB = 0.5
oof_ens = W_LGB * oof['lgb'] + (1 - W_LGB) * oof['xgb']
pred_ens = W_LGB * pred['lgb'] + (1 - W_LGB) * pred['xgb']
oof_label = oof_ens.argmax(1)

print(f'Ensemble OOF Macro F1: {f1_score(y, oof_label, average="macro"):.4f}\n')
print(classification_report(y, oof_label, target_names=LABELS, digits=4))

cm = confusion_matrix(y, oof_label)
fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
for ax, mat, title, fmt in [(axes[0], cm, 'Confusion matrix (count)', 'd'),
                            (axes[1], cm / cm.sum(1, keepdims=True), 'Confusion matrix (row %)', '.2f')]:
    ax.imshow(mat, cmap='Blues')
    ax.set_xticks(range(3)); ax.set_xticklabels(LABELS); ax.set_yticks(range(3)); ax.set_yticklabels(LABELS)
    ax.set_xlabel('Predicted'); ax.set_ylabel('True'); ax.set_title(title)
    for i in range(3):
        for j in range(3):
            ax.text(j, i, format(mat[i, j], fmt), ha='center', va='center',
                    color='white' if mat[i, j] > mat.max() * 0.6 else 'black')
plt.tight_layout(); plt.show()
""")
md(r"""
**해석**: 외부 과거 등급을 넣기 전에는 C 재현율이 약 0.5였고, 놓친 C 대부분이 B로 예측됐습니다. 과거 등급을 넣은 뒤에는 C를 크게 더 잘 맞힙니다. 남은 오류는 주로 직전 등급과 다음 등급이 달라진 경우(등급 상향·하향)입니다.
클래스별 확률 가중치 보정도 시도했지만, 중첩 검증에서 점수가 오르지 않아 채택하지 않았습니다 (8장).

### 피처 중요도 (LightGBM gain, 15개 모델 합계)
""")
code(r"""
gain = pd.Series(lgb_gain, index=X.columns)
top = (gain / gain.sum()).sort_values(ascending=False).head(20)
display(top.rename('gain 비율').round(4).to_frame())


def feature_group(c):
    if c.startswith('xg_'):
        return 'external past grades'
    if c.startswith(('비고_', '반려_')):
        return 'remarks / rejection'
    if c in ('기관_mode', '점검시행기관명_last') or c.startswith('점검시행기관명'):
        return 'inspection agency'
    if c.startswith(('긴급', '긴급num')):
        return 'emergency repair level'
    if any(k in c for k in ['결과_', '손상_', '조치_', 'dmg', 'rep', 'neg', 'good', 'grade_txt']):
        return 'text (length/keywords)'
    if any(k in c for k in ['간격', '소요', '작성지연', 'since', 'hist_span', 'first_year', 'n_per_year', '연도', '월']) or c == 'n':
        return 'time / frequency'
    if any(k in c for k in ['상태', '안전', '중성화', '염화물']):
        return 'condition grades / measurements'
    if any(k in c for k in ['cnt_y', 'dmg_y', 'emer_y']):
        return 'recent-years window'
    return 'others (approval, type, etc.)'


grp = (gain / gain.sum()).groupby(gain.index.map(feature_group)).sum().sort_values()
fig, ax = plt.subplots(figsize=(6, 3.2))
ax.barh(grp.index, grp.values, color='#4C78A8')
ax.set_xlabel('share of total gain'); ax.set_title('LightGBM feature importance by group')
plt.tight_layout(); plt.show()
""")
md(r"""
**해석**: 외부 과거 등급 묶음(특히 직전 등급과 최근 평균 등급)이 가장 중요합니다. 시설물 상태등급은 시간에 따라 천천히 변하므로 직전 등급이 가장 강한 신호입니다.
외부 데이터가 없던 v2에서는 **점검 기관**이 1위였습니다. 같은 기관이 관리하는 시설물끼리 등급 판정 경향이 공유되는 것으로 보이며, 지금도 기관·시점·텍스트 피처가 등급 변화 여부를 보조합니다.
""")

# ---------------------------------------------------------------- 7. 제출
md(r"""
## 6-1. 같은 분할에서 세 버전 비교 (외부 데이터 효과와 시점 기준의 영향)
아래 세 피처 행렬을 **같은 fold 분할**(분할 시드 42·123·2025)로 학습해 비교합니다. 모델·하이퍼파라미터는 5장과 같습니다.
1. 대회 데이터만 (외부 등급 피처 제거)
2. 외부 등급 — 시행일 기준 (3차, 최종 리더보드 반영)
3. 외부 등급 — 가용일 기준 (4차, **대표 모델**)

무작위 Stratified 5-Fold와 함께, **매칭된 원본 시설물 단위로 묶은 StratifiedGroupKFold**도 계산합니다. 같은 원본 시설물로 매칭된 ID(이력이 같은 쌍둥이 등)가 학습·검증에 나뉘어 들어가 점수가 부풀려지는지 확인하기 위해서입니다.

> 이 비교는 모델 180개 × 2를 학습하므로 시간이 오래 걸립니다(로컬 16코어 약 13분, Colab은 1시간 이상). 기본값은 `RUN_ABLATION = False`이며, 환경변수 `RUN_ABLATION=1`로 실행했을 때의 출력이 이 노트북에 저장되어 있습니다. 제출 파일 생성에는 영향이 없습니다.
""")
code(r"""
from sklearn.model_selection import StratifiedGroupKFold
RUN_ABLATION = os.environ.get('RUN_ABLATION', '0') == '1'

xg_cols = [c for c in X.columns if c.startswith('xg_')]
VARIANTS = {'대회 데이터만': X.drop(columns=xg_cols),
            '외부 등급 (시행일 기준, 3차)': X.assign(**{c: ext_tr_start[c].values for c in xg_cols}),
            '외부 등급 (가용일 기준, 4차)': X}
groups = mm_tr.loc[train_master_df['ID'], 'fac'].fillna(pd.Series(train_master_df['ID'].values,
                                                                   index=train_master_df['ID'])).values


def oof_macro_f1(Xv, folds_):
    def one(kind, a, b, seed):
        if kind == 'lgb':
            m = lgb.LGBMClassifier(**LGB_PARAMS, random_state=seed); m.fit(Xv.iloc[a], y[a])
        else:
            m = xgb.XGBClassifier(**XGB_PARAMS, random_state=seed)
            m.fit(Xv.iloc[a], y[a], sample_weight=compute_sample_weight('balanced', y[a]))
        return b, m.predict_proba(Xv.iloc[b])
    res = Parallel(n_jobs=min(15, os.cpu_count() or 1))(
        delayed(one)(k, a, b, s) for k in ['lgb', 'xgb'] for s in MODEL_SEEDS for a, b in folds_)
    p = np.zeros((len(y), 3))
    for b, pb in res:
        p[b] += pb / (2 * len(MODEL_SEEDS))
    return f1_score(y, p.argmax(1), average='macro')


if RUN_ABLATION:
    rows = []
    for name, Xv in VARIANTS.items():
        rnd = [oof_macro_f1(Xv, list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=s).split(Xv, y)))
               for s in [42, 123, 2025]]
        grp = [oof_macro_f1(Xv, list(StratifiedGroupKFold(N_FOLDS, shuffle=True, random_state=s).split(Xv, y, groups)))
               for s in [42, 123, 2025]]
        rows.append({'버전': name, '피처 수': Xv.shape[1],
                     '무작위 CV (42/123/2025)': ' / '.join(f'{v:.4f}' for v in rnd),
                     '무작위 평균±표준편차': f'{np.mean(rnd):.4f} ± {np.std(rnd, ddof=1):.4f}',
                     '그룹 CV 평균±표준편차': f'{np.mean(grp):.4f} ± {np.std(grp, ddof=1):.4f}'})
    display(pd.DataFrame(rows).set_index('버전'))
else:
    print('RUN_ABLATION=False: 비교를 건너뜁니다. 저장된 결과는 8-2장 표를 참고하세요.')
""")
md(r"""
**해석**
- 외부 등급을 넣으면 0.75 → 0.88 수준으로 오릅니다. 점수 향상의 거의 전부가 과거 등급 정보에서 나옵니다.
- 시행일 기준(0.894)보다 가용일 기준(0.881)이 약 0.013 낮습니다. 즉 **시행일 기준 점수의 일부는 기준일 이후에 작성된 등급에서 나왔을 수 있으므로**, 예측 시점에 알 수 있었던 정보만 쓰는 가용일 기준을 대표 모델로 택했습니다. Kaggle Private에서도 시행일 기준(3차)이 0.014 높았습니다 (0.9147 vs 0.9005).
- 시설물 그룹 분할 점수가 무작위 분할과 거의 같아서(차이 0.003 이내), 같은 원본 시설물이 학습·검증에 나뉘어 생기는 점수 부풀림은 크지 않습니다.
""")

md(r"""
# 7. 제출 파일 생성
## 7-0. 4차 제출 (가용일 기준, 대표 모델) → `submission_v4_avail.csv`
5~6장에서 학습·분석한 모델의 테스트 예측입니다. Kaggle 4차 제출(Private 0.900519, Public 0.888384)과 같은 파일입니다.
""")
code(r"""
submit = test_master_df[['ID']].copy()
submit['target'] = np.array(LABELS)[pred_ens.argmax(1)]

assert len(submit) == len(test_master_df) and submit['ID'].is_unique and submit['target'].isin(LABELS).all()
submit.to_csv('submission_v4_avail.csv', index=False, lineterminator='\n')     # OS와 무관하게 LF로 저장
if DATA_PATH.startswith('/content/drive'):
    submit.to_csv(f'{DATA_PATH}submission_v4_avail.csv', index=False, lineterminator='\n')   # Colab 세션 종료 대비

print(submit.shape)
print(submit['target'].value_counts(normalize=True).reindex(LABELS).round(4))
submit.head()
""")

md(r"""
## 7-1. 최종 리더보드 제출 (3차, 시행일 기준) 재현 → `final_submission.csv`
Kaggle 최종 리더보드(Private 0.914710, 1위)에 반영된 것은 3차 제출입니다 (경위는 맨 위 개요와 8-2장).
3차는 외부 과거 등급을 **시행일 < 기준일** 기준으로 거른 버전입니다. 그래서 외부 등급 피처(`xg_` 열)만 4-5장의 `ext_tr_start` / `ext_te_start` 값으로 바꾸고, 나머지 피처·모델·하이퍼파라미터·분할·시드는 5장과 똑같이 학습합니다.
로컬(Windows) 실행 결과는 실제 3차 제출 파일과 3,115행 전부 일치합니다. Colab(Linux)에서는 XGBoost의 플랫폼별 부동소수점 차이로 몇 행이 다를 수 있습니다 (맨 위 개요 참고).
""")
code(r"""
xg_cols = [c for c in X.columns if c.startswith('xg_')]
X_avail, X_test_avail = X, X_test
X = X_avail.assign(**{c: ext_tr_start[c].values for c in xg_cols})          # fit_one이 쓰는 학습 행렬을 3차용으로 교체
X_test = X_test_avail.assign(**{c: ext_te_start[c].values for c in xg_cols})
results_v3 = Parallel(n_jobs=min(15, os.cpu_count() or 1))(delayed(fit_one)(*j) for j in jobs)
X, X_test = X_avail, X_test_avail                                            # 4차 행렬로 되돌림

oof_v3 = {k: np.zeros((len(X), 3)) for k in ['lgb', 'xgb']}
pred_v3 = {k: np.zeros((len(X_test), 3)) for k in ['lgb', 'xgb']}
for kind, va_idx, p_va, p_te, _ in results_v3:
    oof_v3[kind][va_idx] += p_va / len(MODEL_SEEDS)
    pred_v3[kind] += p_te / (len(MODEL_SEEDS) * N_FOLDS)
oof_ens_v3 = W_LGB * oof_v3['lgb'] + (1 - W_LGB) * oof_v3['xgb']
pred_ens_v3 = W_LGB * pred_v3['lgb'] + (1 - W_LGB) * pred_v3['xgb']
print(f'3차(시행일 기준) Ensemble OOF Macro F1: {f1_score(y, oof_ens_v3.argmax(1), average="macro"):.4f}')

submit_v3 = test_master_df[['ID']].copy()
submit_v3['target'] = np.array(LABELS)[pred_ens_v3.argmax(1)]
assert len(submit_v3) == len(test_master_df) and submit_v3['ID'].is_unique and submit_v3['target'].isin(LABELS).all()
submit_v3.to_csv('final_submission.csv', index=False, lineterminator='\n')
if DATA_PATH.startswith('/content/drive'):
    submit_v3.to_csv(f'{DATA_PATH}final_submission.csv', index=False, lineterminator='\n')

print('3차와 4차의 예측이 다른 행:', int((submit_v3['target'] != submit['target']).sum()))
print(submit_v3['target'].value_counts().reindex(LABELS).to_dict())
""")

# ---------------------------------------------------------------- 8. 실험 기록 / 결론
md(r"""
# 8. 실험 기록
## 8-1. 탐색 단계 (분할 시드 42, 검증 fold로 early stopping)
초기 탐색은 아래 방식으로 빠르게 비교했습니다. 이 방식은 early stopping에 검증 fold를 써서 점수가 약간 낙관적입니다 (8-2에서 보정).

| 실험 | OOF Macro F1 | 판단 |
|---|---|---|
| Baseline (DecisionTree, 과제 제공) | 0.6609 | 출발점 |
| LightGBM + 집계 피처 (num_leaves=15) | 0.7461 | 부스팅으로 전환 |
| + 텍스트 TF-IDF 로지스틱 확률 스태킹 | 0.7350 | 하락 → 미채택 |
| + 클래스별 확률 가중치 보정 | 0.7422 (중첩 검증) | 하락 → 미채택 |
| CatBoost (Balanced) | 0.6819 | 미채택 |
| XGBoost | 0.7447 | 앙상블 후보 |
| LightGBM (num_leaves=31, min_child_samples=30) | 0.7483 | |
| LightGBM + XGBoost (0.5:0.5) — **1차 제출 (Kaggle Public 0.75673)** | 0.7497 | |

## 8-2. 최종 검증 프로토콜 (분할 시드 42·123·2025 반복, 평균 ± 표준편차)
전문가 검토에서 (1) early stopping 편향, (2) 기준일 이후 날짜 사용 문제를 지적받아 수정하고, 분할 시드 3개로 다시 비교했습니다.
fold·분할 간 표준편차가 0.005~0.007이므로, 모델 선택에서는 **0.005 이하 차이를 의미 있는 개선으로 보지 않는다**는 경험적 기준을 썼습니다 (정식 통계 검정 결과는 아닙니다).

| 구성 (기준일 이후 날짜 결측 처리) | LightGBM | XGBoost | 앙상블 |
|---|---|---|---|
| early stopping을 학습 fold 내부 15% 홀드아웃으로 | 0.734 | 0.737 | 0.737 ± 0.005 |
| 트리 개수 고정 400 / 500 | 0.742 | 0.735 | 0.745 ± 0.008 |
| **트리 개수 고정 600 / 700 (최종)** | **0.742** | **0.742** | **0.747 ± 0.007** |
| 트리 개수 고정 900 / 1000 | 0.740 | 0.745 | 0.746 ± 0.007 |
| 600 / 700 + 점검이력비고·반려 피처 | 0.744 | 0.744 | 0.749 ± 0.005 |
| 600 / 700 + 비고·반려 + 외부 과거 등급 (시행일 기준, 3차 리더보드 반영) | 0.892 | 0.892 | 0.894 ± 0.003 |
| **600 / 700 + 비고·반려 + 외부 과거 등급 (가용일 기준, 4차 대표 모델)** | **0.881** | **0.878** | **0.881 ± 0.002** |

시설물 그룹 분할(매칭된 원본 시설물 단위 StratifiedGroupKFold, 분할 시드 3개) 결과도 같은 순서로 0.753 / 0.892 / **0.878**로, 무작위 분할과 거의 같았습니다 (6-1장).

- 외부 과거 등급만으로 만든 규칙(직전 등급 = 예측)은 Macro F1 0.824(가용일 기준)입니다. 기존 피처와 결합한 모델이 이보다 약 +0.06 높습니다.
- 외부 원본에서 기준일 **당일** 행의 등급은 train 타깃과 98.7% 일치했습니다. 즉 그 행이 정답 행이므로 피처 계산에서 제외했습니다.
- 처음에는 시행일만 기준으로 걸렀습니다(시행일 < 기준일). 검토 과정에서 "시행은 기준일 전이지만 결과 작성·종료가 기준일 당일 이후인 등급"이 섞인다는 지적을 받았습니다. 그래서 가용일 기준으로 바꾸고 `assert`로 검증했습니다. 이 변경으로 CV가 0.013 낮아졌지만, 예측 시점에 실제로 알 수 있는 정보만 쓰는 쪽을 택했습니다.

- 기준일 이후 날짜를 결측 처리하기 전후의 점수 차이는 없었습니다 (0.738 → 0.737, 홀드아웃 방식 기준).
- 앙상블은 개별 모델보다 평균 +0.005 높고 분할 간 편차도 비슷하거나 작아, 사전에 정한 대로 0.5:0.5를 유지했습니다.

### Kaggle 제출 기록
| 제출 | 내용 | CV (분할 3개 평균) | Public | Private (최종) |
|---|---|---|---|---|
| 1차 | LightGBM + XGBoost, 검증 fold early stopping | 0.7497 (분할 42, 낙관적) | 0.75673 | 0.78020 |
| 2차 | 트리 수 고정·누수 처리 (외부 데이터 없음) | 0.747 | 0.75385 | 0.77917 |
| **3차 (최종 리더보드 반영, 7-1장)** | + 비고·반려 + 외부 과거 등급 (시행일 기준) | 0.894 | 0.90317 | **0.91471 (1위)** |
| **4차 (대표 모델, 5~7장)** | + 비고·반려 + 외부 과거 등급 (**가용일 기준**) | **0.881** | 0.88838 | 0.90052 |

- CV와 Public의 차이는 네 제출 모두 0.01 이내였습니다. Private(테스트의 약 70%)은 네 제출 모두 CV보다 0.02~0.03 높았지만, 제출 간 순서(3차 > 4차 > 1차 > 2차)는 CV·Public·Private에서 같았습니다.
- 최종 선택 체크가 저장되지 않아 Kaggle이 Public 상위 두 제출(3차·4차)을 자동 선택했고, Private이 높은 3차가 최종 점수가 되었습니다. 그래서 이 노트북은 두 제출을 모두 재현합니다 (7장, 7-1장).

## 8-3. 시도했지만 채택하지 않은 실험
| 실험 | 결과 | 판단 |
|---|---|---|
| Optuna 하이퍼파라미터 탐색 (LightGBM, 60회) | 탐색에 쓴 분할에서 +0.004, 다른 분할 재검증에서 −0.005 | 탐색 분할에 과적합 → 미채택 |
| gain 중요도 기반 피처 선택 (상위 40~180개) | 전체 226개가 최고 | 미채택 |
| 형제 시설물(같은 기관·같은 점검 일정) 그룹 타깃 인코딩 (fold 내부 계산) | 0.7443 → 0.7437 | 미채택 |
| 텍스트 모델 확률을 앙상블에 혼합 | 가중치에 따라 ±0.003 등락 | 일관된 개선 없음 |
| 시설물 ID 번호 피처 | 0.7461 → 0.7433 | 미채택 |
| 쌍둥이 시설물(이력 동일) 다수 등급으로 예측 덮어쓰기 | 최대 +0.001 | 미채택 |
| 점검 유형별(반기/월별/정밀) 최근 이력 피처 (Codex 검토 제안) | 0.7469 → 0.7463 | 미채택 |
| C 대 A/B, A 대 B 조건부 이진 모델 결합 (Codex 검토 제안) | 0.7469 → 0.7427 | 미채택 |
| 구체 손상 용어(철근노출·박락 등)·균열폭 수치 피처 | 0.7488 → 0.7486 | 미채택 |
| ExtraTrees·변형 LightGBM 추가 앙상블 | 0.7449 ~ 0.7463 | 미채택 |

# 9. 결론 및 한계
- **최종 순위**: Kaggle Private **0.914710, 14명 중 1위** (3차 제출, 시행일 기준). 더 엄격한 가용일 기준의 4차도 Private 0.900519로, 단독으로 반영되었어도 같은 1위입니다.
- **성능**: Baseline(CV 0.661) → 대회 데이터만 쓴 v2 0.747 → 외부 과거 등급(가용일 기준)을 더한 4차 **0.881** (분할 시드 3개 평균; 시설물 그룹 분할 0.878).
  - 대회 데이터만으로는 0.75 근처에서 여러 실험이 모두 정체했습니다. 놓친 C 시설물 상당수는 직전까지 '대체로 양호'·긴급보수도 A로만 기록되어 이력에 신호가 없었습니다. 가장 큰 개선은 모델이 아니라 **누락된 핵심 정보(과거 등급)를 찾아 넣는 것**에서 나왔습니다.
  - 외부 데이터는 결과가 기준일 전에 확정·기록된 행(가용일 < 기준일)만 사용했고, 기준일 당일 행(정답과 98.7% 일치)은 쓰지 않았음을 assert로 확인했습니다.
  - Public 리더보드는 테스트 일부만으로 계산되어 변동이 크므로, 모델 선택은 리더보드가 아닌 반복 CV로 했습니다.
- **쌍둥이 시설물**: train의 약 25%는 다른 train 시설물과 점검 이력(날짜·종류·기관·긴급보수도)과 기준일이 완전히 같고, 같은 그룹 안에서 다수 등급과 일치하는 비율이 약 92%입니다.
  - test에도 약 25%가 이런 train 쌍둥이를 가집니다.
  - 따라서 random K-Fold가 test 상황을 잘 반영하지만, 점수의 일부는 이런 쌍둥이를 맞히는 데서 나옵니다.
  - 그룹 타깃 인코딩을 추가해도 개선이 없었던 이유이기도 합니다.
- **한계**:
  - 외부 데이터의 시설물 매칭은 이력 내용 일치로 추정한 것입니다. 이력이 완전히 같은 시설물(약 8%)은 매칭이 모호해서 동률 후보 중 첫 번째를 쓰고, 동률 여부를 피처(`xg_ambig`)로 넣었습니다.
  - 외부 원본 시설물 키 126개가 train과 test에 함께 매칭됩니다. 그룹 분할 CV가 무작위 분할과 거의 같아서 영향은 작은 것으로 보지만, 매칭 자체가 추정이라는 한계는 남습니다.
  - 가용일은 원본에 기록된 날짜로 정의했습니다. 실제 결과 공개 시점이 이 날짜보다 늦을 가능성은 데이터로 확인할 수 없습니다.
  - 남은 오류 대부분은 등급이 직전과 달라지는 시설물로, 등급 변화 시점을 예측하는 것이 다음 과제입니다.
  - 기관명 의존도가 높아, 새로운 기관이 관리하는 시설물에는 일반화가 약할 수 있습니다.
  - 텍스트는 키워드·길이 수준만 활용했습니다.
- **향후 개선 방향**:
  - 기관 단위 GroupKFold로 일반화 성능을 점검합니다.
  - 점검 결과 텍스트에 한국어 문장 임베딩을 적용합니다.
  - 직전 등급에서 '등급이 바뀔지'를 따로 예측하는 변화 감지 모델을 붙여, 남은 오류(등급 상향·하향)를 줄입니다.
""")

nb['cells'] = C
nb['metadata'] = {'kernelspec': {'display_name': 'Python 3', 'language': 'python', 'name': 'python3'},
                  'language_info': {'name': 'python'}}
nbf.write(nb, 'facility_grade_reproduction.ipynb')
print('written')
