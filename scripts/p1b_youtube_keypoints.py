"""
p1b_youtube_keypoints.py : 공개 영상(유튜브)의 정해 둔 구간 -> 3D 관절 좌표(.npz)   [실험 5]

  data/youtube_sources.csv  (동작, 영상 ID, 시작 초, 끝 초, 제목, 채널, 메모)  를 읽어서
  data/youtube_videos/<영상 ID>.mp4  의 그 구간만
  data/raw_keypoints_youtube/<동작>/<동작>_yt_<영상 ID>_<시작>-<끝>.npz  로 저장한다.

- 좌표 추출 방식(MediaPipe Pose 설정, 저장 형식)은 p1_create_raw_keypoints.py 와 똑같다.
- 직접 찍은 영상은 24fps 인데 유튜브 영상은 25~30fps 다. 조각 하나(30프레임)가 똑같이 1.25초가 되도록
  1/24초 간격의 시각마다 가장 가까운 프레임을 골라 24fps 로 맞춘다.
- 영상 파일은 레포에 올리지 않는다. 받는 방법 (yt-dlp 필요):
    yt-dlp -f "bv*[height<=480]" --remux-video mp4 -o "data/youtube_videos/%(id)s.%(ext)s" -- <영상 ID>

실행:  python scripts/p1b_youtube_keypoints.py
결과:  npz 파일들 + results/youtube_quality.csv (사람 인식률, 팔꿈치·손목 visibility)
"""
import csv
import os
import sys

import cv2
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from p1_create_raw_keypoints import ROOT, new_pose_model

SOURCES = os.path.join(ROOT, "data", "youtube_sources.csv")
VIDEO_DIR = os.path.join(ROOT, "data", "youtube_videos")
OUT_DIR = os.path.join(ROOT, "data", "raw_keypoints_youtube")
TARGET_FPS = 24.0            # 직접 찍은 영상과 같은 fps
ARM = [13, 14, 15, 16]       # 팔꿈치, 손목


def clip_name(cls, vid, start, end):
    return f"{cls}_yt_{vid}_{int(float(start))}-{int(float(end))}"


def extract(video_path, out_path, start, end):
    """구간 [start, end) 를 24fps 로 읽어 관절 좌표를 저장하고 품질 숫자를 돌려준다."""
    cap = cv2.VideoCapture(video_path)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    cap.set(cv2.CAP_PROP_POS_FRAMES, int(round(start * fps)))
    src = int(round(start * fps))            # 지금 읽을 원본 프레임 번호
    n_out = int((end - start) * TARGET_FPS)
    pose = new_pose_model()
    rows, missed, frame = [], 0, None
    for k in range(n_out):
        want = int(round((start + k / TARGET_FPS) * fps))    # k번째 출력 프레임에 쓸 원본 프레임
        while src <= want:
            ok, f = cap.read()
            if not ok:
                break
            frame, src = f, src + 1
        if frame is None:
            break
        res = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if res.pose_world_landmarks:
            for i, lm in enumerate(res.pose_world_landmarks.landmark):
                rows.append({"frame": k, "landmark": i, "x": lm.x, "y": -lm.y, "z": lm.z,
                             "visibility": lm.visibility})
        else:
            missed += 1
    cap.release()
    pose.close()
    arr = pd.DataFrame(rows).to_numpy()
    np.savez(out_path, data=arr)
    det = n_out - missed
    vis = arr.reshape(-1, 33, 6)[:, ARM, 5].mean() if det else 0.0
    return {"frames": n_out, "detected": det, "detect_rate": det / max(n_out, 1), "arm_visibility": float(vis),
            "src_fps": fps}


def main():
    with open(SOURCES, encoding="utf-8-sig") as f:
        sources = [r for r in csv.DictReader(f) if r["class"] and r.get("use", "1") != "0"]      # use=0 은 품질이 나빠 버린 구간
    report = []
    for r in sources:
        cls, vid, start, end = r["class"], r["video_id"], float(r["start"]), float(r["end"])
        name = clip_name(cls, vid, start, end)
        out = os.path.join(OUT_DIR, cls, name + ".npz")
        os.makedirs(os.path.dirname(out), exist_ok=True)
        video = os.path.join(VIDEO_DIR, vid + ".mp4")
        if not os.path.exists(video):
            print(f"  영상 없음 (먼저 내려받기): {video}")
            continue
        q = extract(video, out, start, end)
        print(f"  {name}: {q['frames']}프레임 중 사람 인식 {q['detected']}개 ({q['detect_rate'] * 100:.0f}%), "
              f"팔꿈치·손목 visibility {q['arm_visibility']:.2f}", flush=True)
        report.append({"clip": name, "class": cls, "video_id": vid, "start": start, "end": end, **q})
    os.makedirs(os.path.join(ROOT, "results"), exist_ok=True)
    pd.DataFrame(report).to_csv(os.path.join(ROOT, "results", "youtube_quality.csv"), index=False, encoding="utf-8-sig")
    print("\n완료!  results/youtube_quality.csv")


if __name__ == "__main__":
    main()
