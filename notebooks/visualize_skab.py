import os
import glob
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates

# ---------------------------------------------------------
# 1. 경로 및 옵션 설정
# ---------------------------------------------------------
DATA_DIR = "data"                 # notebooks/ 폴더 안에서 실행 시 "../data"로 변경
OUTPUT_DIR = "skab_plots"         # 그래프 이미지가 저장될 폴더
SHOW_SPLIT_LINE = True            # True: Train(360)/Val(40)/Test(400~) 분할 구간 표시
TRAIN_TOTAL_ROWS = 400            # SKAB 실습 기준 앞부분 정상 구간 행 수
VAL_SPLIT = 0.1                   # 검증 데이터 비율 (400행 중 10% = 40행)

os.makedirs(OUTPUT_DIR, exist_ok=True)

# anomaly-free.csv를 제외한 34개 결함 파일 목록 수집 (정렬)
csv_files = sorted(glob.glob(os.path.join(DATA_DIR, "*", "*.csv")))
fault_files = [f for f in csv_files if "anomaly-free" not in f.replace("\\", "/")]

print(f"총 {len(fault_files)}개의 결함 파일을 시각화합니다...")

# ---------------------------------------------------------
# 2. 34개 파일 반복 시각화 및 저장
# ---------------------------------------------------------
for idx, csv_path in enumerate(fault_files, start=1):
    # 데이터 로드
    df = pd.read_csv(csv_path, sep=";", index_col="datetime", parse_dates=True)
    sensor_cols = [col for col in df.columns if col not in ["anomaly", "changepoint"]]
    anomaly_df = df[df["anomaly"] == 1]

    # 파일명에서 제목 추출 (예: data/valve1/0.csv -> valve1_0)
    parts = csv_path.replace("\\", "/").split("/")
    file_title = f"{parts[-2]}_{parts[-1].replace('.csv', '')}"

    # 4행 2열 서브플롯 생성
    fig, axes = plt.subplots(nrows=4, ncols=2, figsize=(16, 12), sharex=True)
    axes = axes.flatten()
    fig.suptitle(f"SKAB Raw Sensor Measurements: {file_title} ({len(df)} rows)", fontsize=15, fontweight="bold", y=0.98)

    # 분할 경계 인덱스 계산 (행 개수가 400행 이상일 때만 표시)
    train_end_idx = int(TRAIN_TOTAL_ROWS * (1 - VAL_SPLIT))  # 360
    has_split = SHOW_SPLIT_LINE and len(df) > TRAIN_TOTAL_ROWS

    for i, col in enumerate(sensor_cols):
        ax = axes[i]

        # 분할 구간 배경 및 경계선 표시
        if has_split:
            t_start = df.index[0]
            t_train_end = df.index[train_end_idx]
            t_val_end = df.index[TRAIN_TOTAL_ROWS]
            ax.axvspan(t_start, t_train_end, color="#2563EB", alpha=0.07, label="Train (~360)" if i == 0 else None)
            ax.axvspan(t_train_end, t_val_end, color="#0D9488", alpha=0.14, label="Val (~40)" if i == 0 else None)
            ax.axvline(t_val_end, color="#0F766E", linestyle="--", linewidth=1.1, alpha=0.8)

        # 전체 센서값 (회청색 실선)
        ax.plot(df.index, df[col], color="#64748B", linewidth=0.8, alpha=0.9, label="Sensor value" if i == 0 else None)

        # 이상치 구간 (빨간색 점)
        if not anomaly_df.empty:
            ax.scatter(
                anomaly_df.index,
                anomaly_df[col],
                color="#DC2626",
                s=6,
                zorder=5,
                label="Labeled anomaly" if i == 0 else None,
            )

        ax.set_title(col, fontsize=11, pad=6)
        ax.set_ylabel("Measured value", fontsize=9)
        ax.tick_params(axis="both", labelsize=8)

        # 첫 번째 그래프에만 범례 표시
        if i == 0:
            ax.legend(loc="upper right", fontsize=8, frameon=True, ncol=2)

        # 맨 아래 행에만 X축 시간 라벨 표시
        if i >= 6:
            ax.set_xlabel("Timestamp", fontsize=9)
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%d %H:%M"))

    plt.tight_layout(rect=[0, 0, 1, 0.965])
    save_path = os.path.join(OUTPUT_DIR, f"{file_title}.png")
    plt.savefig(save_path, dpi=150)
    plt.close(fig)  # 메모리 절약을 위해 반드시 close

    print(f"[{idx:02d}/{len(fault_files)}] 저장 완료: {save_path}")

print("\n모든 그래프 저장이 완료되었습니다!")
