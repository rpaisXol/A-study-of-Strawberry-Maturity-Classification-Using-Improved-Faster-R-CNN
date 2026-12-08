# 🍓 A study of Strawberry Maturity Classification Using Improved Faster R-CNN

### IJIBC (2024) 논문 PyTorch 구현 코드 — Improved Faster R-CNN (MobileNetV3-Large FPN + RoI Align) & DenseNet-121

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-2.1+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TorchVision](https://img.shields.io/badge/TorchVision-0.16+-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![Paper](https://img.shields.io/badge/Paper-IJIBC%202024-4B8BBE?style=flat-square)
![DOI](https://img.shields.io/badge/DOI-10.7236%2FIJIBC.2024.16.4.133-00599C?style=flat-square)
![Tests](https://img.shields.io/badge/Tests-6%20Passed-success?style=flat-square)

> **본 저장소는 논문 *「A study of Strawberry Maturity Classification Using Improved Faster R-CNN」* (IJIBC, 2024)의 방법론을 PyTorch로 구현·재현한 코드입니다.**  
> 경량 백본 **MobileNetV3-Large FPN**과 **MultiScaleRoIAlign**을 적용한 개선된 Faster R-CNN으로 딸기의 위치를 탐지하고, 크롭된 딸기 패치를 **DenseNet-121** 분류기로 7단계 성숙도(`Flower` ~ `Overripe`)로 판별하는 2단계 파이프라인을 구현합니다.

---

## 📄 논문 정보 (Paper Reference)
- **제목**: A study of Strawberry Maturity Classification Using Improved Faster R-CNN
- **저자**: Taewook Kim, Heejun Youn, Seunghyun Lee, Soonchul Kwon (Kwangwoon University)
- **학술지**: *International Journal of Internet, Broadcasting and Communication (IJIBC)*, Vol. 16, No. 4, pp. 133–140, 2024
- **DOI**: `10.7236/IJIBC.2024.16.4.133`
- **원문 링크**: [KoreaScience 논문 페이지 바로가기](https://koreascience.kr/article/JAKO202435143233702.pub)

### 논문 방법론 ➔ 코드 구현 매핑
| 논문 핵심 요소 | 구현 파일 | 코드 구현 방식 |
| :--- | :--- | :--- |
| **경량 백본 (MobileNetV3-Large FPN)** | `models.py` | `fasterrcnn_mobilenet_v3_large_fpn` 사전학습 백본 로드 후 `FastRCNNPredictor`를 2클래스(배경/딸기)로 교체 |
| **공간 정밀도 개선 (RoI Align)** | `models.py` | `torchvision` Faster R-CNN에 내장된 `MultiScaleRoIAlign`을 그대로 활용해 RoI 양자화 오차 제거 |
| **7단계 성숙도 패치 분류 (DenseNet-121)** | `models.py`, `train_classification.py` | ImageNet 사전학습 `densenet121`의 분류 헤드를 7클래스 선형층으로 교체 및 클래스 불균형 가중치 학습 |
| **딸기 데이터셋 통합 및 전처리** | `data_prepare.py`, `training_utils.py` | `random`·`tagged` LabelMe 원본을 COCO JSON으로 통합, 패치 크롭, 중복 이미지 그룹핑 기반 70/15/15 분할 |
| **Precision / Recall / F1 / mAP 평가** | `evaluation.py`, `report_metrics.py` | 101-point 보간 AP(IoU `0.50:0.05:0.95`), GT 패치 분류, End-to-End 7클래스 평가 및 그래프·CSV 자동 추출 |

---

## 📌 논문 구현 핵심 특징
1. **Improved Faster R-CNN 기반 1단계 딸기 탐지 (`models.py`, `train_detection.py`)**:
   - 무거운 ResNet 계열 대신 **MobileNetV3-Large FPN** 백본과 **MultiScaleRoIAlign**을 적용해 추론 속도와 작은 객체(꽃·어린 딸기) 탐지 정밀도를 동시에 확보.
   - 1단계에서는 모든 성숙도를 단일 클래스(`strawberry`)로 통합 탐지해 바운딩 박스 회귀 정확도에 집중.
2. **DenseNet-121 기반 2단계 7단계 성숙도 분류 (`models.py`, `train_classification.py`)**:
   - 탐지된 영역을 원본 해상도에서 크롭(`224×224`)해 `Flower(0)`, `Small Green(1)`, `Green(2)`, `White(3)`, `Turning Red(4)`, `Red(5)`, `Overripe(6)` 7단계로 분류.
   - 클래스 간 최대 4.7배 불균형을 완화하기 위해 역빈도 제곱근(`sqrt(N / n_c)`) 가중치 손실과 `macro_f1` 기준 최적 모델 선택 적용.
3. **데이터 누수 차단 전처리 및 분할 (`data_prepare.py`, `training_utils.py`)**:
   - 이질적인 LabelMe 라벨(`"small g"`, `"green, 11.5, -1, 0.4"` 등)을 정규화하고 알 수 없는 라벨은 즉시 예외 처리(Fail-Fast).
   - SHA-256 파일 해시로 동일 이미지를 묶어 **원본 이미지 단위 70/15/15 분할(`splits.json`)** 을 생성함으로써 탐지기·분류기 간 패치 누수를 차단.
4. **저VRAM GPU 대응 학습 루프 (`train_detection.py`, `train_classification.py`, `training_utils.py`)**:
   - CUDA FP16 혼합 정밀도(AMP) + 샘플 수 기반 그래디언트 누적(`optimizer_step`) + AMP 오버플로 시 스케줄러 보호 로직 구현.
5. **3중 분리 평가 및 시각화 추론 (`evaluation.py`, `inference.py`, `report_metrics.py`)**:
   - 탐지 단독(`detection`), 정답 박스 분류(`gt_patch_classification`), 전체 7클래스 연결(`end_to_end`) 지표를 분리 계산해 병목 지점을 명확히 진단.
   - 평가와 추론이 동일한 크롭 함수(`classify_boxes`)를 공유하며, 원본 복사본에 시각화해 겹친 박스 입력 오염을 방지.
6. **핵심 불변 조건 회귀 테스트 (`test_regressions.py`)**:
   - 초소형 더미 모델과 임시 픽스처로 라벨 매핑, 101-point AP, 그래디언트 누적, 추론 크롭 무오염, 학습·평가 파이프라인을 자동 검증.

---

## 🚀 1. 로컬 개발 환경 및 실행 가이드

### 1.1. 가상환경 활성화
```bash
# Conda 환경 예시
conda activate strawberry

# Windows PowerShell (venv)
.\.venv\Scripts\Activate.ps1

# macOS / Linux (venv)
source .venv/bin/activate
```

### 1.2. 필수 라이브러리 설치 및 GPU 확인
```bash
pip install -r requirements.txt

# PyTorch CUDA GPU 인식 여부 확인
python test.py
```

### 1.3. 데이터셋 다운로드 및 패치 준비
[Zenodo 공개 데이터셋 (10.5281/zenodo.10957909)](https://zenodo.org/records/10957909)에서 원본 압축 파일(`strawberry_img_random`, `strawberry_img_tagged`)을 내려받아 프로젝트 루트에 배치한 뒤, 아래 명령어로 `dataset_prepared/`에 COCO JSON, 크롭 패치, `labels.csv`, `splits.json`을 생성합니다.
```bash
python main.py prepare
```

### 1.4. 전체 파이프라인 학습 (권장)
이미 준비된 `dataset_prepared/`가 있으면 `prepare`를 건너뛰고 1단계 탐지 모델(30 Epoch) → 2단계 분류 모델(30 Epoch) 순으로 학습해 `checkpoints/`에 저장합니다.
```bash
# 전체 파이프라인 일괄 실행
python main.py train_all

# 단계별 개별 학습
python main.py train_det
python main.py train_cls
```
- VRAM이 부족한 환경에서는 `--det_batch 1`, `--cls_batch 8` 또는 `--no_amp` 옵션으로 조절할 수 있습니다(`python main.py train_all --help` 참조).

### 1.5. 모델 성능 평가 및 리포트 생성
학습된 최적 가중치로 검증(`val`) 또는 테스트(`test`) 세트를 평가하고 학습 곡선·혼동행렬·PR/ROC 그래프와 CSV를 생성합니다.
```bash
python main.py evaluate \
  --det_weights checkpoints/best_detection_model.pth \
  --cls_weights checkpoints/best_classification_model.pth \
  --split val \
  --no_xlsx
```
- 저장된 학습/평가 로그만으로 리포트만 다시 생성하려면 `python main.py report --checkpoint_dir checkpoints --no_xlsx`를 실행합니다.

### 1.6. 단일 이미지 추론 및 결과 시각화
```bash
python main.py inference \
  --image sample.jpg \
  --det_weights checkpoints/best_detection_model.pth \
  --cls_weights checkpoints/best_classification_model.pth \
  --output result.jpg
```

### 1.7. 단위/회귀 테스트 실행 (6개 테스트 검증)
```bash
python -m unittest test_regressions -v
```
- **테스트 커버리지**: `small g` 라벨 매핑 및 경계 밖 박스 클리핑, 101-point AP 엣지 케이스, 샘플 가중 그래디언트 누적 정확성, 추론 시 원본 픽셀 크롭 무오염, 더미 픽스처 기반 탐지·분류 학습/평가 완주, 8×8 공간 혼동행렬 집계 검증.

---

## 📊 2. 데이터셋 출처·구성 및 재현 검증 성능

### 2.1. 데이터셋 출처 (Dataset Source)
- **데이터셋명**: Dataset for *"Predicting the growth trajectory and yield of greenhouse strawberries based on knowledge-guided computer vision"* (`KGCV_Strawberry`)
- **저자**: Qi Yang, Zhenong Jin (2024-04-10)
- **DOI**: `10.5281/zenodo.10957909`
- **라이선스**: CC BY 4.0 (`cc-by-4.0`)
- **다운로드 링크**: [Zenodo Record 10957909](https://zenodo.org/records/10957909)

### 2.2. 데이터셋 분할 (`dataset_prepared/splits.json`)
| 구분 | Train (70%) | Val (15%) | Test (15%) | 합계 |
| :--- | ---: | ---: | ---: | ---: |
| **원본 이미지** | 1,033장 | 222장 | 222장 | **1,477장** |
| **딸기 객체(패치)** | 2,826개 | 595개 | 571개 | **3,992개** |

- **클래스별 객체 수**: `Flower` 537 / `Small Green` 673 / `Green` 898 / `White` 729 / `Turning Red` 296 / `Red` 668 / `Overripe` 191

### 2.3. 기준선(30 Epochs) 검증 세트(`val`) 재현 결과
| 평가 범위 | 선택 기준 | 주요 지표 |
| :--- | :--- | :--- |
| **1단계 Detection (이진 딸기 탐지)** | Val `AP50:95` (Epoch 13) | `AP50 = 91.83%`, `AP50:95 = 56.23%`, `F1 = 87.73%` |
| **2단계 GT-Patch Classification** | Val `Macro F1` (Epoch 23) | `Accuracy = 87.39%`, `Macro F1 = 86.57%` |
| **End-to-End 7-Class Detection** | 탐지 점수 × 분류 확률 | `AP50 = 77.19%`, `AP50:95 = 48.10%`, `Macro F1 = 78.03%` |

> **재현 비교 참고:** 논문 원문에 모든 학습 하이퍼파라미터·데이터 분할 프로토콜·평가 세부가 공개되어 있지 않아, 본 코드는 이미지 단위 70/15/15 분할과 101-point AP(IoU `0.50:0.05:0.95`, `maxDet=100`) 기준으로 독립 재현 및 검증을 수행했습니다.

### 2.4. 선택적 추론·파인튜닝 옵션 (Opt-in)
- `--cls_tta`: 분류기 좌우 반전 Test-Time Augmentation 적용
- `--det_min_size 1024`: 탐지기 입력 최소 해상도 상향 (탐지 `AP50:95`는 `58.15%`로 상승하나 End-to-End `AP50`은 기준선이 우수해 기본값은 `800` 유지)
- `--init_weights`, `--label_smoothing`, `--crop_jitter`, `--patience`: 분류기 파인튜닝 제어 옵션

---

## 📂 3. 파이썬 코드 구조 및 주요 CLI 커맨드

### 3.1. 파이썬 모듈 구성
| 파일 경로 | 역할 설명 | 비고 |
| :--- | :--- | :--- |
| `main.py` | 전체 파이프라인 통합 CLI 진입점 | 7개 서브커맨드 제공 |
| `data_prepare.py` | 두 LabelMe 데이터셋 COCO 병합 및 분류 패치 추출 | Fail-Fast 라벨 검증 |
| `convert_to_coco.py` | 단일 LabelMe 폴더용 COCO 변환·패치 추출 보조 CLI | `data_prepare` 규칙 공유 |
| `dataset.py` | 탐지용·분류용 PyTorch `Dataset` 및 증강 Transform 정의 | 좌우 반전 박스 연동 |
| `models.py` | Improved Faster R-CNN(MobileNetV3-Large FPN) 및 DenseNet-121 정의 | 논문 핵심 모델 구현 |
| `training_utils.py` | 시드 고정, AMP `GradScaler`, 샘플 가중 누적, `splits.json` 관리 | 중복 이미지 해시 그룹핑 |
| `train_detection.py` | 1단계 Faster R-CNN 탐지 모델 학습 루프 | SGD + 웜업/스텝 감쇠 |
| `train_classification.py` | 2단계 DenseNet-121 성숙도 분류 모델 학습 루프 | AdamW + 클래스 가중치 |
| `evaluation.py` | 101-point AP, GT 패치 분류, End-to-End 3중 평가 | 8×8 공간 혼동행렬 포함 |
| `inference.py` | 학습된 두 모델 연결 추론 및 바운딩 박스/라벨 렌더링 | 원본 복사본 시각화 |
| `report_metrics.py` | 학습·평가 로그 기반 PNG/SVG 그래프 및 CSV/Excel 생성 | 재학습 없이 실행 가능 |
| `test_regressions.py` | 핵심 전처리·AP·누적·추론·학습 회귀 테스트 스위트 | 6개 단위/통합 테스트 |
| `test.py` | PyTorch CUDA GPU 인식 확인 스크립트 | 환경 점검용 |

### 3.2. 주요 CLI 서브커맨드 (`main.py`)
| 커맨드 | 동작 설명 | 주요 출력 경로 |
| :--- | :--- | :--- |
| `python main.py prepare` | 데이터 병합, 패치 크롭, 70/15/15 분할 생성 | `dataset_prepared/` |
| `python main.py train_det` | 1단계 탐지 모델 단독 학습 | `checkpoints/best_detection_model.pth` |
| `python main.py train_cls` | 2단계 분류 모델 단독 학습/파인튜닝 | `checkpoints/best_classification_model.pth` |
| `python main.py train_all` | `prepare` → `train_det` → `train_cls` 일괄 실행 | `checkpoints/` |
| `python main.py evaluate` | 검증/테스트 3중 평가 및 리포트 자동 생성 | `checkpoints/evaluation_*.json` |
| `python main.py report` | 저장된 로그로 학습 곡선·혼동행렬·PR/ROC 추출 | `checkpoints/reports/` |
| `python main.py inference` | 단일 이미지 딸기 탐지·성숙도 분류 시각화 | `--output` 지정 경로 |

---

## 🛠️ 기술 스택 (Tech Stack)
- **Deep Learning**: Python 3.10+, PyTorch (`>=2.1.0`), TorchVision (`>=0.16.0`)
- **Models**: Improved Faster R-CNN (MobileNetV3-Large FPN + MultiScaleRoIAlign), DenseNet-121
- **Data & Metrics**: NumPy (`>=1.24.0`), pandas (`>=2.0.0`), Pillow (`>=10.0.0`), OpenCV (`>=4.8.0`), scikit-learn (`>=1.3.0`)
- **Visualization & Test**: Matplotlib (`>=3.7.0`), tqdm (`>=4.65.0`), Python `unittest`
