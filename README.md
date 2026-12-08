<div align="center">

# 🏗️ 시설물 상태등급 예측

**시설물의 과거 점검·진단 이력으로 다음 점검의 상태등급(A/B/C)을 맞히는 다중분류 프로젝트**

<sub><i>Facility grade classification · Macro F1 · LightGBM + XGBoost · 공공데이터 결합</i></sub>

<sub>🏆 <b>Kaggle Private 0.9147 · 14명 중 1위</b> (3차, 외부 등급 시행일 기준)<br><b>대표 모델</b>: 외부 등급 가용일 기준 (4차) · Private 0.9005 · 무작위 CV 0.881 · 시설물 그룹 CV 0.878</sub>

<sub>대학원 머신러닝 수업 2차 과제 · Kaggle 비공개 대회 (개인) · 2026.12</sub>

<br>

![Python](https://img.shields.io/badge/Python-3-3776AB?style=flat-square&logo=python&logoColor=white)
![LightGBM](https://img.shields.io/badge/LightGBM-4.7-9ACD32?style=flat-square)
![XGBoost](https://img.shields.io/badge/XGBoost-3.4-EB5E28?style=flat-square)
![Rank](https://img.shields.io/badge/Kaggle-1st%20%2F%2014-FFD700?style=flat-square)
![Kaggle private](https://img.shields.io/badge/Kaggle%20private-0.915-20BEFF?style=flat-square)
![CV](https://img.shields.io/badge/Group%20CV%20Macro%20F1-0.878-20BEFF?style=flat-square)
![License](https://img.shields.io/badge/license-MIT-lightgrey?style=flat-square)

</div>

<br>

## ⚡ 30초 요약

| | |
|:---|:---|
| **문제** | 시설물별 과거 점검 이력(trans)과 기본 정보(master)로 다음 점검의 상태등급 A/B/C를 예측한다. 평가는 Macro F1이라 소수 등급 C(약 6.5%)의 성능이 점수를 크게 좌우한다 |
| **결과** | **Kaggle Private 0.9147, 14명 중 1위** (2위 0.822). 더 엄격한 가용일 기준의 대표 모델(4차)도 Private 0.9005로 같은 1위 수준이다. 대회 데이터만 쓴 제출(Private 0.780)보다 +0.13 |
| **핵심 기여** | ① 대회 데이터만으로는 약 0.75에서 막히는 것을 여러 시도로 확인했다 ② 공공데이터 「국토교통부_시설물 점검진단이력」의 과거 등급을 이력 내용 일치로 대회 ID에 매칭했다 (매칭률 99.9%) ③ 외부 등급의 **가용일**(결과가 확정·기록된 날)이 예측 기준일보다 앞선 행만 쓰도록 누수를 막고 `assert`로 검증했다 ④ 같은 외부 시설물이 train/fold에 갈라지는 누수를 시설물 그룹 CV로 점검했다 |
| **배운 점** | 시행일만 기준으로 자른 첫 버전은 CV 0.894, Kaggle public 0.903이었다. 결과 기록일까지 따지는 엄격한 기준으로 바꾸자 0.881로 내려갔다. 점수가 더 낮아도 **실제 예측 시점에 알 수 있는 정보만 쓰는 버전**을 대표 모델로 삼았다. 다만 마감 때 최종 선택 체크가 저장되지 않아 Kaggle이 3차·4차를 자동 선택했고, Private이 높은 3차가 최종 점수가 되었다. 그래서 노트북이 두 제출을 모두 재현하도록 했다. 제출 간 순위는 CV·Public·Private에서 같았다 |
| **바로 보기** | 📓 [재현 노트북](notebooks/facility_grade_reproduction.ipynb) · 📄 [노트북 PDF](reports/notebook.pdf) · 🏁 [Kaggle 제출 기록](reports/kaggle_submissions.csv) · 🧪 [실험 목록](experiments/README.md) |

<br>

## 📑 목차
1. [프로젝트 개요](#1-프로젝트-개요)
2. [핵심 결과](#2-핵심-결과)
3. [파이프라인](#3-파이프라인)
4. [외부 데이터와 누수 점검](#4-외부-데이터와-누수-점검)
5. [검증 전략](#5-검증-전략)
6. [실험 기록](#6-실험-기록)
7. [프로젝트 구조](#7-프로젝트-구조)
8. [실행 방법](#8-실행-방법)
9. [한계](#9-한계)

<br>

## 1. 프로젝트 개요

| 항목 | 내용 |
|---|---|
| 데이터 | train 4,672개 시설물, test 3,115개 시설물. master(기본 정보)와 trans(점검 이력) 두 표 |
| 타깃 | 다음 점검 상태등급 A / B / C (train 비율 약 20% / 73% / 7%) |
| 평가지표 | Macro F1 (세 등급 F1의 단순 평균) |
| 제약 | 제출한 리더보드 결과를 노트북 하나로 재현해야 한다 |

<br>

## 2. 핵심 결과

세 버전을 **같은 분할**에서 비교했다 (노트북 6-1장).

| 버전 | 피처 수 | 무작위 CV (시드 42 / 123 / 2025) | 무작위 평균 ± 표준편차 | 시설물 그룹 CV | Kaggle Public / Private |
|---|---:|---|---|---|---|
| 대회 데이터만 | 252 | 0.753 / 0.743 / 0.751 | 0.749 ± 0.005 | 0.753 ± 0.003 | 0.757 / 0.780 (1차) |
| 외부 등급, 시행일 기준 (3차, 리더보드 반영) | 278 | 0.896 / 0.896 / 0.890 | 0.894 ± 0.003 | 0.892 ± 0.002 | 0.903 / **0.9147** |
| **외부 등급, 가용일 기준 (4차, 대표 모델)** | 278 | 0.880 / 0.883 / 0.879 | **0.881 ± 0.002** | **0.878 ± 0.002** | 0.888 / 0.9005 |

- 참고 기준선: 외부 직전 등급을 그대로 예측값으로 쓰는 규칙은 Macro F1 0.824이다. 모델은 이 규칙보다 약 +0.06 높다.
- 최종 모델의 등급별 F1 (분할 시드 42 OOF): A 0.908 · B 0.959 · **C 0.773**.
- 0.005 이하의 차이는 시드에 따른 흔들림 수준으로 보고 개선으로 치지 않았다. 형식적인 통계 검정은 아니다.

<br>

## 3. 파이프라인

```
master + trans ──► ID 단위 이력 집계 피처 (최근 k건·1/3/5년 윈도우 통계, 긴급보수도 비율, 등급 악화 횟수, 비고·반려 사유)
                                    │
공공데이터 점검진단이력 ──► 이력 행 매칭으로 원본 시설물 찾기 ──► 가용일 < 기준일 인 과거 등급만
                                    │                         (직전 등급, 최근 평균, 등급 변화, 매칭 모호성)
                                    ▼
           LightGBM 600 트리 + XGBoost 700 트리 (class weight balanced, 0.5 : 0.5 평균)
           StratifiedKFold 5 × 모델 시드 3개 [42, 7, 2024]
                                    ▼
                         argmax ──► final_submission.csv
```

- 재현성: 모델마다 `n_jobs=1`로 두고 fold를 joblib으로 병렬 처리했다. 라이브러리 버전을 고정했고 CSV를 LF 줄바꿈으로 저장했다.
- 노트북을 처음부터 끝까지 실행하면 CSV 두 개가 나오고, 각각 실제 Kaggle 제출 파일과 3,115행 모두 같다.
  - `final_submission.csv`: 3차 (리더보드 반영, Private 0.9147)
  - `submission_v4_avail.csv`: 4차 (대표 모델, Private 0.9005)

<br>

## 4. 외부 데이터와 누수 점검

- **출처**: 공공데이터포털 「국토교통부_시설물 점검진단이력」 ([data.go.kr 15130443](https://www.data.go.kr/data/15130443/fileData.do)), 이용허락범위 제한 없음. 약 40만 행, 7,838개 시설물이다.
- **허용 여부**: 이번 대회에서는 외부 데이터 사용이 허용되었다.
- **매칭**: 대회 이력 행과 원본 행을 9개 열의 조합 키로 맞추고, 일치하는 행이 가장 많은 원본 시설물을 고른다. 이력이 같은 시설물이 여럿인 경우(약 8%)는 `xg_ambig` 피처로 모델에 알린다.
- **누수 차단**: 원본에는 예측 대상 점검의 등급도 들어 있다. 기준일 당일 행은 타깃과 98.65% 일치한다. 그래서 다음 두 조건을 모두 만족하는 행만 사용한다.
  - `가용일 = max(점검시행일자, 점검종료일자, 작성일자, 점검진단종료일자) < 기준일`
  - `점검시행일자 < 기준일`
  - 노트북에서 `assert`로 조건 위반이 0건인지 확인한다.
- **기준 변경의 영향**: 시행일 기준에서 가용일 기준으로 바꾸자 직전 등급이 달라진 시설물은 train 104개, test 85개였다. CV는 0.894에서 0.881로 내려갔다.

<br>

## 5. 검증 전략

| 검증 | 방법 | 목적 |
|---|---|---|
| 무작위 CV | StratifiedKFold(5), 분할 시드 42 / 123 / 2025 | 기본 성능, 시드 흔들림 |
| 시설물 그룹 CV | StratifiedGroupKFold(5), 그룹 = 매칭된 원본 시설물 키 (없으면 ID) | 같은 원본 시설물이 학습·검증에 갈라질 때 생기는 부풀림 점검 |

최종 버전은 그룹 CV(0.878)와 무작위 CV(0.881)의 차이가 0.003이라, 그룹 누수로 인한 부풀림은 작다고 판단했다.

<br>

## 6. 실험 기록

대회 데이터만으로는 아래 시도가 모두 약 0.75에서 멈췄다. 자세한 목록은 [experiments/README.md](experiments/README.md)에 있다.

| 시도 | 결과 |
|---|---|
| 점검 유형별 피처, 손상 용어·균열폭 피처 | 개선 없음 |
| 비고·반려 사유 피처 | +0.002 (잡음 수준이지만 유지) |
| 형제 시설물 그룹 타깃 인코딩 | 개선 없음 |
| 클래스별 확률 가중치 조정 (중첩 CV) | 개선 없음 |
| Optuna 하이퍼파라미터 탐색 | 개선 없음 |
| 계층 이진 모델 (C vs A/B → A vs B) | 개선 없음 |
| ExtraTrees 등 다양성 앙상블 | 개선 없음 |
| **공공데이터 과거 등급 결합** | **+0.13** |

<br>

## 7. 프로젝트 구조

```
ml-assignment-02-facility-grade/
├── notebooks/
│   ├── facility_grade_reproduction.ipynb   # 최종 재현 노트북 (실행 결과 포함)
│   └── make_notebook.py                    # 노트북 생성 스크립트
├── experiments/                            # 실험 스크립트 (채택하지 않은 시도 포함)
│   ├── README.md
│   └── results/                            # 튜닝·피처 선택 결과 JSON
├── reports/
│   ├── notebook.pdf                        # 노트북 PDF 출력본
│   └── kaggle_submissions.csv              # Kaggle 제출 기록
├── data/                                   # (Git 제외) 대회 데이터와 외부 원본
├── requirements.txt
└── LICENSE
```

<br>

## 8. 실행 방법

```bash
pip install -r requirements.txt
```

1. 대회 CSV 4개를 `data/`에 둔다. 대회 데이터는 재배포할 수 없어 저장소에 넣지 않았다.
   - `inspection_train_master.csv`, `inspection_train_trans.csv`, `inspection_test_master.csv`, `inspection_test_trans.csv`
2. `notebooks/facility_grade_reproduction.ipynb`를 처음부터 끝까지 실행한다.
   - 외부 원본(`data/external/fms_raw.csv`, 약 75MB)이 없으면 노트북이 건설CALS에서 자동으로 내려받는다.
   - Colab에서는 Google Drive의 `MyDrive/data/`를 데이터 폴더로 쓴다.
3. `notebooks/`에 `final_submission.csv`(3차, 리더보드 반영)와 `submission_v4_avail.csv`(4차)가 생성된다.
   - 세 버전 비교(6-1장)는 오래 걸려 기본으로 꺼져 있다. 환경변수 `RUN_ABLATION=1`로 켠다.
4. 재현 범위: 로컬(Windows)에서는 두 CSV가 실제 Kaggle 제출 파일과 3,115행 전부 일치한다. Colab(Linux)에서도 오류 없이 약 29분에 끝까지 실행되며, 피처와 LightGBM 결과는 같다. 다만 XGBoost의 OS·CPU별 부동소수점 차이로 테스트 예측이 몇 행 다를 수 있다 (Colab 확인: 4차 1행, 3차 OOF 0.8964 vs 0.8956).

<br>

## 9. 한계

- 대회 ID와 원본 시설물의 매칭은 이력 내용으로 추정한 것이다. 이력이 같은 시설물(약 8%)은 매칭이 모호하다.
- train과 test가 같은 원본 시설물 키를 공유하는 경우가 126개 있다.
- 가용일은 원본에 기록된 날짜 열로 정의했다. 실제로 등급이 공개된 시점과 다를 수 있다.
- 외부 등급에 크게 기대는 모델이라, 외부 이력이 없는 새 시설물에서는 성능이 크게 떨어질 수 있다 (대회 데이터만 쓴 모델은 약 0.75).

<br>

## License

코드는 [MIT License](LICENSE)를 따른다. 대회 데이터는 포함하지 않으며, 외부 데이터는 공공데이터포털의 이용 조건을 따른다.
