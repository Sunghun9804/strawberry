# Strawberry Disease YOLO-seg Pipeline (MVP)

딸기 질병 이미지 데이터를 기반으로 **Ultralytics YOLO Instance Segmentation (YOLO-seg)** 모델을 학습·검증·추론하는 전체 파이프라인입니다.

환경 기준:
- OS: Windows
- Shell: CMD
- Python: Conda 환경
- Framework: Ultralytics YOLO (Segment Task)

------------------------------------------------------------
## 1. 프로젝트 구조
------------------------------------------------------------
```
.
├─ scripts/                # 파이프라인 실행 스크립트
│  ├─ 00_inspect.py
│  ├─ 01_convert_to_yolo_seg.py
│  ├─ 02_verify.py
│  ├─ 03_train.py
│  └─ 04_predict.py
│
├─ configs/                # 설정 파일 참조 사본
│  ├─ data.yaml
│  └─ classes.json
│
├─ data/
│  └─ yolo/
│     ├─ data.yaml
│     ├─ classes.json
│     ├─ images/
│     └─ labels/
│
├─ reports/                # 경량 요약 산출물(버전/검증/경로 등)
│
└─ runs/                   # 학습 결과(기본적으로 Git 제외)
```

------------------------------------------------------------
## 2. 환경 재현(필수)
------------------------------------------------------------

환경 정보는 아래 파일에 기록되어 있습니다:
```
- reports/environment.yml
- reports/requirements.txt
- reports/yolo_checks.txt
- reports/versions.txt
```
Conda 환경 생성 예시:
```
conda env create -f reports\environment.yml
conda activate strawberry
```
또는 pip 기반 설치:
```
pip install -r reports\requirements.txt
```
------------------------------------------------------------
## 3. 실행 순서 (Windows CMD 기준)
------------------------------------------------------------

루트 경로 설정:
```
set ROOT=D:\strawberry
cd /d %ROOT%
```
------------------------------------------------------------
### 3-1. Inspect (데이터 구조 점검)
------------------------------------------------------------
```
python scripts\00_inspect.py --raw .\data\raw --out .\reports\inspect_report.json
```
산출물:
- reports\inspect_report.json

------------------------------------------------------------
### 3-2. Convert (LabelMe/COCO → YOLO-seg 변환)
------------------------------------------------------------
```
python scripts\01_convert_to_yolo_seg.py --raw .\data\raw --out .\data\yolo
```
산출물:
- data\yolo\images\
- data\yolo\labels\

------------------------------------------------------------
### 3-3. Verify (YOLO 데이터셋 검증)
------------------------------------------------------------
```
python scripts\02_verify.py --data .\data\yolo --out .\reports\verify_summary.json
```
산출물:
- reports\verify_summary.json

------------------------------------------------------------
### 3-4. Train (YOLO-seg 학습)
------------------------------------------------------------
```
python scripts\03_train.py --data .\data\yolo\data.yaml --img 512 --epochs 30 --name strawberry_mvp

학습 결과 위치:
- runs\segment\strawberry_mvp\
- weights\best.pt
- results.csv

best.pt 위치 확인:

where /r . best*.pt
```
------------------------------------------------------------
### 3-5. Predict (추론 실행)
------------------------------------------------------------
```
python scripts\04_predict.py --weights .\runs\segment\strawberry_mvp\weights\best.pt --source .\data\yolo\images\test --out .\reports\pred_test

산출물:
- reports\pred_test\ (예측 이미지)
```
------------------------------------------------------------
## 4. 결과 요약
------------------------------------------------------------

- best.pt 경로: reports\bestpt_paths.txt
- 학습 로그(results.csv) 경로: reports\results_paths.txt
- 환경/버전 정보: reports\versions.txt
- YOLO 설치 점검: reports\yolo_checks.txt

------------------------------------------------------------
## 5. GitHub 업로드 정책
------------------------------------------------------------

포함:
- scripts/
- configs/
- data/yolo/data.yaml
- data/yolo/classes.json
- reports/*.txt
- reports/*.json
- reports/*.csv
- README.md

제외:
- data/raw/
- data/yolo/images/
- data/yolo/labels/
- runs/
- *.pt (가중치 파일)
- 대용량 이미지

------------------------------------------------------------
## 6. 전체 실행 요약 (한눈에 보기)
------------------------------------------------------------
```
set ROOT=D:\strawberry
cd /d %ROOT%

python scripts\00_inspect.py --raw .\data\raw --out .\reports\inspect_report.json
python scripts\01_convert_to_yolo_seg.py --raw .\data\raw --out .\data\yolo
python scripts\02_verify.py --data .\data\yolo --out .\reports\verify_summary.json
python scripts\03_train.py --data .\data\yolo\data.yaml --img 512 --epochs 30 --name strawberry_mvp
python scripts\04_predict.py --weights .\runs\segment\strawberry_mvp\weights\best.pt --source .\data\yolo\images\test --out .\reports\pred_test
```
------------------------------------------------------------
## 7. 재현 원칙
------------------------------------------------------------

1. data/raw 및 runs 폴더는 GitHub에 포함하지 않는다.
2. 환경은 environment.yml 또는 requirements.txt로 재현한다.
3. best.pt는 공유가 필요할 경우 Git LFS를 사용한다.
4. 모든 실험은 reports에 요약 로그를 남긴다.

------------------------------------------------------------
## 8. 프로젝트 목적
------------------------------------------------------------

- 딸기 질병 인스턴스 세그멘테이션 모델 구현
- YOLO-seg 기반 학습/검증 자동화
- 재현 가능한 데이터 파이프라인 구축
- GitHub 포트폴리오 제출 가능 상태로 정리