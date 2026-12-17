# SKAB 시계열 이상 탐지 실습

이 저장소는 수업 실습을 위해 원본 **SKAB (Skoltech Anomaly Benchmark)** 저장소에서 필요한 파일(`data/`, `core/`, `notebooks/`)만 추려 재구성한 실습용 리포지토리입니다.

## 원본 출처 및 라이선스
- **Original Repository:** [waico/SKAB](https://github.com/waico/skab)
- 원본 데이터셋 및 코드의 저작권과 라이선스는 원본 저장소의 `LICENSE` 파일을 따릅니다.

---

## 폴더 구성
- `data/`: SKAB v0.9 센서 데이터셋 (`anomaly-free`, `valve1`, `valve2`, `other`, 총 35개 CSV 파일)
- `core/`: 평가 지표 계산 및 공통 모듈
- `notebooks/`: 이상 탐지 알고리즘별 실습 노트북 (`LSTM_AE.ipynb` 외 다수)

### 포함된 노트북 목록 (`notebooks/`)
- `LSTM_AE.ipynb` (LSTM Autoencoder — **주요 실습**)
- `Conv_AE.ipynb` (Convolutional Autoencoder)
- `Vanilla_AE.ipynb` (Feed-Forward Autoencoder)
- `Vanilla_LSTM.ipynb` (Vanilla LSTM)
- `isolation_forest.ipynb` (Isolation Forest)
- `ArimaFD.ipynb` (ARIMA-based Fault Detection)
- `mscred.ipynb` (MSCRED)
- `MSET.ipynb` (Multivariate State Estimation Technique)
- `t2_SKAB.ipynb` (Hotelling's T-squared)
- `t2_with_q_SKAB.ipynb` (PCA-based T-squared + Q statistics)[cite: 4]

## 데이터셋 컬럼 설명
각 CSV 파일은 테스트베드 센서에서 수집된 다변량 시계열 데이터로, 아래 컬럼으로 구성됩니다.

| 컬럼명 | 설명 | 단위 |
| :--- | :--- | :--- |
| `datetime` | 데이터가 데이터베이스에 기록된 시각 | `YYYY-MM-DD hh:mm:ss` |
| `Accelerometer1RMS` | 진동 가속도 1 | g |
| `Accelerometer2RMS` | 진동 가속도 2 | g |
| `Current` | 전기 모터 전류량 | A (Ampere) |
| `Pressure` | 워터 펌프 이후 루프 내부 압력 | Bar |
| `Temperature` | 엔진 본체 온도 | °C |
| `Thermocouple` | 순환 루프 내부 유체 온도 | °C |
| `Voltage` | 전기 모터 전압 | V (Volt) |
| `RateRMS` | 루프 내부 유체 순환 유량 | L/min |
| `anomaly` | 이상 여부 레이블 (단일 시점) | `0` (정상) / `1` (이상) |
| `changepoint` | 집단 이상(Collective anomaly) 시작점 | `0` / `1` |

## 실습 환경 설정 (Conda / Python 3.11)
원본 저장소는 Poetry 기반이지만, 본 실습에서는 Conda 가상환경과 PyCharm 사용을 권장합니다.

```bash
conda create -n skab-master python=3.11
conda activate skab-master
pip install tensorflow scikit-learn pandas numpy matplotlib nbconvert
