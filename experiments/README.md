# 실험 스크립트

최종 결과는 `notebooks/facility_grade_reproduction.ipynb` 하나로 재현됩니다.
이 폴더는 그 과정에서 돌린 실험 기록이며, 채택하지 않은 시도도 그대로 남겼습니다.

## 실행 전 준비
- 대회 CSV 4개를 저장소의 `data/`에 둡니다.
- 외부 원본을 `data/external/fms_raw.csv`에 둡니다. 노트북을 한 번 실행하면 자동으로 내려받습니다.
- 그다음 `experiments/` 폴더 안에서 실행합니다.
  - `python prep_external.py`: 외부 원본을 `fms.pkl`로 바꿉니다.
  - 중간 산출물(`tr*.pkl`, `oof_*.npy`)은 같은 폴더에 생기며 Git에서 제외됩니다.

## 스크립트 목록
| 분류 | 파일 | 내용 | 결과 |
|---|---|---|---|
| EDA | `eda.py`, `eda2.py` | 분포와 결측 확인 | – |
| 피처 | `features.py` | 기본 이력 집계 피처 (tr2/te2) | 기준선 |
| | `features_v3.py` | 점검 유형별 최근 이력 | 채택 안 함 |
| | `features_v4.py` | 점검이력비고, 반려사유 피처 (tr4/te4) | 채택 (+0.002, 잡음 수준) |
| | `features_v5.py` | 손상 용어, 균열폭 피처 | 채택 안 함 |
| 외부 데이터 | `prep_external.py` | 외부 원본 정제 | – |
| | `ext_match.py` | 대회 ID와 원본 시설물 매칭 (`ext_map.pkl`) | 매칭률 99.9% |
| | `features_ext.py` | 과거 등급, **시행일** 기준 (tr6/te6) | 비교용 (CV 0.894) |
| | `features_ext_avail.py` | 과거 등급, **가용일** 기준 (tr7/te7) | **최종** (CV 0.881) |
| 모델·검증 | `cv_lgb.py`, `cv_xgb.py`, `cv_cat.py`, `cv_lgb_tuned.py` | 단일 모델 CV | – |
| | `tune_lgb.py` | Optuna 탐색 (`results/best_lgb.json`, 최고 0.745) | 미채택 |
| | `cv_v2.py`, `cv_v2b.py`, `cv_fixed.py` | 학습 fold 내부 홀드아웃 early stopping | – |
| | `cv_fx.py` | 고정 트리 수(600/700) CV, 최종 설정 | **최종** |
| | `cv_group.py` | 시설물 그룹 StratifiedGroupKFold | 그룹 CV 0.878 |
| 채택 안 한 시도 | `sibling.py`, `sib.py`, `cv_sib.py` | 형제 시설물 그룹 타깃 인코딩 | 개선 없음 |
| | `tune_w.py` | 클래스별 확률 가중치 (중첩 CV) | 개선 없음 |
| | `fsel.py` | 중요도 기반 피처 제거 (`results/fsel.json`) | 개선 없음 |
| | `text_oof.py` | TF-IDF + 로지스틱회귀 OOF | 개선 없음 |
| | `cv_hier.py` | C vs A/B, A vs B 계층 이진 모델 | 개선 없음 |
| | `cv_div.py` | ExtraTrees 등 다양성 앙상블 | 개선 없음 |
| | `blend.py` | OOF 가중 결합 | – |
