# p1: 내가 찍은 영상(로컬 mp4) -> 3D 관절 좌표(.npz)
# 교수님 원본 p1은 유튜브 URL을 받아 처리했는데, 이 버전은
# data/raw_videos/<클래스>/*.mp4  ->  data/raw_keypoints/<클래스>/*.npz   (학습용)
# data/test_videos/<클래스>/*.mp4 ->  data/test_keypoints/<클래스>/*.npz  (테스트용)
# 로 폴더째 처리한다. 좌표 추출 방식(extract_3d_keypoints)은 원본과 똑같다.
#
# 실행:  python scripts/p1_create_raw_keypoints.py          (학습 + 테스트 영상 모두)
#        python scripts/p1_create_raw_keypoints.py youtube  (아래 YOUTUBE 목록을 받아서 학습 폴더에 추가)
#            ※ youtube 모드는 결과에 쓰지 않았다 (pytubefix 가 막혀 내려받지 못했고, 목록의 구간도 확인 전).
#              실제로 쓴 공개 영상은 p1b_youtube_keypoints.py + data/youtube_sources.csv 로 처리했다 [실험5].
#        python scripts/p1_create_raw_keypoints.py train    (학습 영상만)
#        python scripts/p1_create_raw_keypoints.py test     (테스트 영상만)
import os
import sys
import cv2
import numpy as np
import pandas as pd
import mediapipe as mp
from tqdm import tqdm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOBS = {
    "train": (os.path.join(ROOT, "data", "raw_videos"),  os.path.join(ROOT, "data", "raw_keypoints")),
    "test":  (os.path.join(ROOT, "data", "test_videos"), os.path.join(ROOT, "data", "test_keypoints")),
}
VIDEO_EXT = (".mp4", ".mov", ".m4v")

mp_pose = mp.solutions.pose

# ── 유튜브 학습 영상 목록 ─────────────────────────────────────────
# (링크, 시작 초, 끝 초) : 내 클래스 정의에 맞는 구간만 적는다.
#   - 전신(최소 상체+팔)이 보이는 구간만
#   - 하이햇 구간에 킥/스네어가 섞여 있으면 쓰지 않기
#   - 보고서에 출처(제목, 링크, 구간)를 그대로 적을 것
YOUTUBE = {
    # 구간 확인 전인 줄은 # 로 막아 둠. 영상을 보고 (시작 초, 끝 초)를 적은 뒤 # 를 지우면 사용됨.
    "hihat": [
        ("https://www.youtube.com/watch?v=rS2NF7hZSu0", 19, 34),      # Lesson 8: Eighth-Note Time (라이드 구간 제외)
        ("https://www.youtube.com/watch?v=tr88KmjQzIg", 7, 40),       # 사용자가 찾은 하이햇 영상 (0:07~0:40)
        ("https://www.youtube.com/watch?v=tr88KmjQzIg", 537, 545),    # 같은 영상의 다른 구간 (8:57~9:05)
        # ("https://www.youtube.com/watch?v=IhnHfTg1OaA", 0, 0),   # Eighth Note Drill: Playing the Hi Hat Cymbals
    ],
    "snare": [
        ("https://www.youtube.com/watch?v=txVIFlbbvfs", 43, 57),      # Lesson 18: Single-Stroke Rolls
        ("https://www.youtube.com/watch?v=QHdvN0PmBw8", 3, 32),       # 사용자가 찾은 스네어 쇼츠 (0:03~0:32)
        ("https://www.youtube.com/watch?v=wUNmIy1752g", 5, 30),       # 사용자가 찾은 스네어 (0:05~0:30, 템포 다름)
        # ("https://www.youtube.com/watch?v=Fj0SeWV5d_c", 0, 0),   # Single Stroke Roll - Dr. John Wooton (느림/빠름 구간 나눠 2개로)
    ],
    "fill": [
        ("https://www.youtube.com/watch?v=lswphtIcCAA", 44, 73),    # Lesson 9: The Toms - Ex.2 basic fill #1 (설명 타임스탬프)
        ("https://www.youtube.com/watch?v=lswphtIcCAA", 73, 103),   # Lesson 9: The Toms - Ex.3 basic fill #2
        ("https://www.youtube.com/watch?v=lswphtIcCAA", 103, 132),  # Lesson 9: The Toms - Ex.4 basic fill #3
        ("https://www.youtube.com/watch?v=Qu5HPpzMEP4", 26, 124),   # 6 BEST Tom Fills - Fill One (0:26~2:04, 설명 섞였으면 줄이기)
    ],
    "crash": [
        ("https://www.youtube.com/watch?v=VJF8V1nVNYk", 15, 37),      # Lesson 6: The Crash Cymbal
        ("https://www.youtube.com/watch?v=yOqCcauqYSw", 0, 7),        # 사용자가 찾은 크래시 쇼츠 (0:00~0:07)
        # ("https://www.youtube.com/watch?v=v2fANuliUpo", 0, 0),   # How to Hit a Crash Cymbal - Steve Smith
    ],
}


def new_pose_model():
    # 영상마다 새로 만든다. 이전 영상의 추적 상태가 다음 영상에 섞이지 않게.
    return mp_pose.Pose(
        static_image_mode=False,
        model_complexity=2,
        smooth_landmarks=True,
        enable_segmentation=False,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5,
    )


def extract_3d_keypoints(video_path, out_path, start_sec=None, end_sec=None):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"  ⚠ 영상을 열 수 없음 (형식 확인): {video_path}")
        return
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    first = int(start_sec * fps) if start_sec is not None else 0
    last = int(end_sec * fps) if end_sec is not None else total
    if first:
        cap.set(cv2.CAP_PROP_POS_FRAMES, first)
    total = last - first
    pose_model = new_pose_model()
    rows, frame_idx, missed = [], 0, 0

    with tqdm(total=total, desc=os.path.basename(video_path), ascii=True, leave=False) as pbar:
        while True:
            ret, frame = cap.read()
            if not ret or frame_idx >= total:
                break
            res = pose_model.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            if res.pose_world_landmarks:
                for i, lm in enumerate(res.pose_world_landmarks.landmark):
                    rows.append({"frame": frame_idx, "landmark": i,
                                 "x": lm.x, "y": -lm.y, "z": lm.z,   # y 뒤집기 (Unity 좌표)
                                 "visibility": lm.visibility})
            else:
                missed += 1
            frame_idx += 1
            pbar.update(1)
    cap.release()
    pose_model.close()

    np.savez(out_path, data=pd.DataFrame(rows).to_numpy())
    detected = frame_idx - missed
    print(f"  📌 {os.path.basename(out_path)}  프레임 {frame_idx}개 중 사람 인식 {detected}개"
          + (f"  ⚠ 인식 실패 {missed}개" if missed else ""))


def process(video_root, keypoint_root):
    classes = sorted(d for d in os.listdir(video_root) if os.path.isdir(os.path.join(video_root, d)))
    for cls in classes:
        videos = sorted(f for f in os.listdir(os.path.join(video_root, cls)) if f.lower().endswith(VIDEO_EXT))
        if not videos:
            continue
        os.makedirs(os.path.join(keypoint_root, cls), exist_ok=True)
        print(f"\n[{cls}] 영상 {len(videos)}개")
        for v in videos:
            out = os.path.join(keypoint_root, cls, os.path.splitext(v)[0] + ".npz")
            if os.path.exists(out):
                print(f"  건너뜀 (이미 있음): {os.path.basename(out)}")
                continue
            extract_3d_keypoints(os.path.join(video_root, cls, v), out)


def process_youtube():
    from pytubefix import YouTube           # 교수님 원본 p1과 같은 라이브러리
    _, keypoint_root = JOBS["train"]
    dl_dir = os.path.join(ROOT, "data", "youtube_videos")   # 영상 원본 (GitHub에 올리지 않기)
    os.makedirs(dl_dir, exist_ok=True)
    for cls, items in YOUTUBE.items():
        for n, (url, start, end) in enumerate(items, 1):
            yt = YouTube(url)
            vid = yt.video_id
            name = f"{cls}_yt{n:02d}_{vid}_{int(start)}-{int(end)}"
            out = os.path.join(keypoint_root, cls, name + ".npz")
            os.makedirs(os.path.dirname(out), exist_ok=True)
            if os.path.exists(out):
                print(f"  건너뜀 (이미 있음): {name}")
                continue
            path = os.path.join(dl_dir, f"{vid}.mp4")
            if not os.path.exists(path):
                yt.streams.filter(file_extension="mp4", progressive=True).order_by("resolution").desc().first() \
                    .download(output_path=dl_dir, filename=f"{vid}.mp4")
            print(f"\n[{cls}] {yt.title}  ({start}~{end}초)")
            extract_3d_keypoints(path, out, start, end)


def main():
    which = sys.argv[1:] or ["train", "test"]
    if "youtube" in which:
        process_youtube()
        which = [w for w in which if w != "youtube"]
    for job in which:
        video_root, keypoint_root = JOBS[job]
        print(f"\n===== {job}: {video_root}")
        process(video_root, keypoint_root)
    print("\n완료!")


if __name__ == "__main__":
    main()
