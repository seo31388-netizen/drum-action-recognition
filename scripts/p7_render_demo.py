"""
p7_render_demo.py : p6_demo.py 가 만든 예측(csv)을 원본 영상 위에 그려 데모 영상을 만든다.

실행:  python scripts/p7_render_demo.py
       python scripts/p7_render_demo.py <영상 경로> <예측 csv 경로> <저장할 mp4 경로>

화면 구성
  위쪽 띠   : 예측한 동작 + 확신도(막대), 정답, 틀리면 WRONG 표시
  테두리    : 예측한 동작에 맞춘 가상 조명 (BASE / BUILD-UP / TRANSITION / CLIMAX)
  아래쪽 띠 : 영상 전체의 정답(TRUE)과 예측(PRED)을 색으로 나란히 표시, 흰 선이 현재 위치

원본 영상은 레포에 없으므로, 영상 파일이 있는 PC에서만 실행된다. torch 는 쓰지 않는다.
"""
import csv
import shutil
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
NAME = "continuous_p2_front_s1"
VIDEO = ROOT / "data" / "test_videos" / "song" / f"{NAME}.mp4"
PRED = ROOT / "results" / f"demo_{NAME}_predictions.csv"
OUT = ROOT / "demo" / f"demo_{NAME}.mp4"

# 클래스별 표시 이름, 조명 이름, 색(BGR)
SHOW = {"hihat": ("HI-HAT", "BASE", (48, 160, 240)),
        "snare": ("SNARE ROLL", "BUILD-UP", (96, 157, 42)),
        "fill": ("TOM FILL", "TRANSITION", (196, 79, 123)),
        "crash": ("CRASH", "CLIMAX", (69, 69, 214))}
FONT = cv2.FONT_HERSHEY_DUPLEX


def load_predictions(path):
    with open(path, encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["t0"], r["t1"], r["conf"] = float(r["start_sec"]), float(r["end_sec"]), float(r["confidence"])
        r["mid"] = (r["t0"] + r["t1"]) / 2
    return rows


def make_strip(rows, width, duration):
    """아래쪽 띠: 정답 줄과 예측 줄을 미리 그려 둔다."""
    strip = np.full((74, width, 3), 24, np.uint8)
    x = lambda t: int(110 + (width - 120) * min(max(t / duration, 0), 1))
    step = rows[1]["mid"] - rows[0]["mid"] if len(rows) > 1 else 0.625
    for r in rows:
        a, b = x(r["mid"] - step / 2), x(r["mid"] + step / 2) + 1
        if r["true"]:
            cv2.rectangle(strip, (a, 8), (b, 34), SHOW[r["true"]][2], -1)
        cv2.rectangle(strip, (a, 40), (b, 66), SHOW[r["pred"]][2], -1)
    cv2.putText(strip, "TRUE", (12, 28), FONT, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    cv2.putText(strip, "PRED", (12, 60), FONT, 0.6, (230, 230, 230), 1, cv2.LINE_AA)
    return strip, x


def render(video, pred_csv, out):
    rows = load_predictions(pred_csv)
    mids = np.array([r["mid"] for r in rows])
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS)
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    strip, xpos = make_strip(rows, W, n / fps)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + "_noaudio.mp4")
    writer = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), fps, (W, H))
    streak, last = 0, None
    for i in range(n):
        ok, frame = cap.read()
        if not ok:
            break
        t = i / fps
        r = rows[int(np.argmin(np.abs(mids - t)))]            # 지금 시각에 가장 가까운 조각의 예측
        name, light, color = SHOW[r["pred"]]
        if r is not last:                                      # 같은 예측이 몇 조각째 이어지는지 (빌드업 세기)
            streak = streak + 1 if last is not None and last["pred"] == r["pred"] else 1
            last = r
        # 1) 가상 조명: 테두리. 빌드업은 이어질수록 두꺼워지고, 클라이맥스는 흰 선을 덧댄다.
        thick = {"hihat": 14, "snare": min(14 + 4 * streak, 46), "fill": 30, "crash": 46}[r["pred"]]
        cv2.rectangle(frame, (0, 0), (W - 1, H - 1), color, thick)
        if r["pred"] == "crash":
            cv2.rectangle(frame, (26, 26), (W - 27, H - 27), (255, 255, 255), 4)
        # 2) 위쪽 띠: 예측, 확신도, 정답
        bar = frame[0:92]
        cv2.addWeighted(bar, 0.15, np.zeros_like(bar), 0.85, 0, dst=bar)
        cv2.putText(frame, "PRED", (24, 40), FONT, 1.0, (235, 235, 235), 2, cv2.LINE_AA)
        cv2.putText(frame, name, (120, 40), FONT, 1.1, color, 2, cv2.LINE_AA)
        cv2.putText(frame, f"confidence {r['conf'] * 100:3.0f}%", (24, 76), FONT, 0.7, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.rectangle(frame, (250, 60), (250 + 200, 78), (90, 90, 90), 1)
        cv2.rectangle(frame, (250, 60), (250 + int(200 * r["conf"]), 78), color, -1)
        cv2.putText(frame, "LIGHT", (500, 76), FONT, 0.8, (235, 235, 235), 1, cv2.LINE_AA)
        cv2.putText(frame, light, (590, 76), FONT, 0.8, color, 2, cv2.LINE_AA)
        if r["true"]:
            tname, _, tcolor = SHOW[r["true"]]
            cv2.putText(frame, "TRUE", (W - 430, 40), FONT, 0.9, (235, 235, 235), 2, cv2.LINE_AA)
            cv2.putText(frame, tname, (W - 340, 40), FONT, 0.9, tcolor, 2, cv2.LINE_AA)
            if r["true"] != r["pred"]:
                cv2.rectangle(frame, (W - 430, 54), (W - 290, 84), (40, 40, 230), -1)
                cv2.putText(frame, "WRONG", (W - 420, 77), FONT, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
        else:
            cv2.putText(frame, "TRUE  (changing)", (W - 430, 40), FONT, 0.9, (170, 170, 170), 2, cv2.LINE_AA)
        # 3) 아래쪽 띠: 전체 흐름 + 현재 위치
        frame[H - 74:H] = strip
        px = xpos(t)
        cv2.line(frame, (px, H - 74), (px, H - 1), (255, 255, 255), 2)
        # 4) 처음 4초: 클래스 이름 자막
        if t < 4:
            cv2.rectangle(frame, (0, H - 130), (W, H - 78), (24, 24, 24), -1)
            xx = 24
            cv2.putText(frame, "CLASSES", (xx, H - 96), FONT, 0.8, (235, 235, 235), 1, cv2.LINE_AA)
            xx += 150
            for key in ("hihat", "snare", "fill", "crash"):
                cv2.rectangle(frame, (xx, H - 116), (xx + 22, H - 94), SHOW[key][2], -1)
                cv2.putText(frame, SHOW[key][0], (xx + 32, H - 96), FONT, 0.8, (235, 235, 235), 1, cv2.LINE_AA)
                xx += 60 + 17 * len(SHOW[key][0])
        writer.write(frame)
    cap.release()
    writer.release()
    # 원본 소리를 다시 붙인다 (ffmpeg 가 있을 때만)
    if shutil.which("ffmpeg"):
        subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(tmp), "-i", str(video), "-map", "0:v", "-map", "1:a?",
                        "-c:v", "libx264", "-preset", "veryfast", "-crf", "22", "-pix_fmt", "yuv420p",
                        "-c:a", "aac", "-shortest", str(out)], check=True)
        try:
            tmp.unlink()
        except OSError:
            pass                      # 임시 파일을 못 지워도 결과 영상은 이미 만들어졌다
    else:
        tmp.replace(out)
    print(f"데모 영상 저장: {out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    render(Path(a[0]) if len(a) > 0 else VIDEO, Path(a[1]) if len(a) > 1 else PRED, Path(a[2]) if len(a) > 2 else OUT)
