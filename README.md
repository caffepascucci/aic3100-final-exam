# AIC3100 Kaggle 시험 연습 프로젝트

Kaggle Digit Recognizer 형식의 데이터를 PyTorch CNN으로 학습하는 연습용 프로젝트입니다.

## 데이터 위치

CSV 파일은 아래처럼 `data` 폴더 안에 둡니다.

```text
data/
  train.csv
  test.csv
```

`train.csv`에는 다음 column이 있어야 합니다.

- `label`
- `pixel0`부터 `pixel783`

`test.csv`에는 다음 column만 있으면 됩니다.

- `pixel0`부터 `pixel783`

## 파일 설명

- `model.py`: 28x28 grayscale 이미지용 CNN 모델
- `experiment.py`: train/validation split, 여러 config 자동 실험, validation accuracy 저장
- `make_submission.py`: `best_config.json`을 읽고 전체 train data로 재학습한 뒤 `submission.csv` 생성
- `requirements.txt`: 필요한 Python package 목록
- `README.md`: 실행 방법

## Colab에서 실행하는 방법

1. 이 프로젝트 폴더를 Google Drive에 업로드하거나, Colab 세션에 직접 업로드합니다.

2. Colab에서 GPU를 켭니다.

```text
런타임 > 런타임 유형 변경 > 하드웨어 가속기 > T4 GPU
```

3. Google Drive를 사용하는 경우 Colab에서 Drive를 mount합니다.

```python
from google.colab import drive
drive.mount('/content/drive')
```

4. 프로젝트 폴더로 이동합니다. 경로는 본인 Drive 위치에 맞게 바꾸면 됩니다.

```bash
%cd /content/drive/MyDrive/aic3100-final-exam
```

5. package를 설치합니다.

```bash
pip install -r requirements.txt
```

Colab에는 보통 `torch`, `torchvision`이 이미 설치되어 있습니다. 설치가 오래 걸리거나 충돌이 나면 Colab 기본 PyTorch를 사용하고, 부족한 package만 따로 설치해도 됩니다.

## 실험 실행

기본 config들을 모두 실행합니다.

```bash
python experiment.py
```

실행 결과:

- `data/train.csv`를 train/validation으로 분리
- 여러 CNN config 자동 학습
- validation accuracy 계산
- 전체 실험 결과를 `experiment_results.csv`로 저장
- 가장 좋은 config를 `best_config.json`으로 저장

빠른 테스트용으로 첫 번째 config만 실행할 수도 있습니다.

```bash
python experiment.py --max-configs 1
```

자주 쓰는 옵션 예시:

```bash
python experiment.py --data-dir data --output-dir . --validation-size 0.15
```

## 제출 파일 생성

`best_config.json`이 생성된 뒤 아래 명령을 실행합니다.

```bash
python make_submission.py
```

이 스크립트는 다음 작업을 수행합니다.

- `best_config.json` 읽기
- 전체 `data/train.csv`로 다시 학습
- `data/test.csv` 예측
- `submission.csv` 저장

`submission.csv` 형식:

```text
ImageId,Label
1,0
2,1
...
```

저장할 때 `index=False`를 사용합니다.

## 추가 옵션

최종 재학습 epoch 수를 직접 바꾸고 싶으면 `--epochs`를 사용합니다.

```bash
python make_submission.py --epochs 15
```

출력 폴더를 바꾸고 싶으면 `--output-dir`를 사용합니다.

```bash
python experiment.py --output-dir outputs
python make_submission.py --output-dir outputs
```

Kaggle 자동 제출 기능은 포함하지 않았습니다.
