"""
exp_common.py : 실험 공용 코드 (p5_run_experiments.py 가 불러서 쓴다)

실험 설정(cfg)에서 바꿀 수 있는 것  ── 한 실험에서는 이 중 하나만 바꾼다
  split   : "random" (p2와 같은 무작위 분리)  |  "angle" (각도 기준 분리)          [실험1]
  coord   : "raw" (카메라 기준 원본 좌표)      |  "body" (몸 기준 좌표)             [실험2]
  augment : None | [각도, ...]  학습 데이터를 세로축으로 돌린 복사본 추가           [실험2]
  feature : "pos" (관절 위치 그대로)           |  "motion" (평균 자세를 뺀 움직임)  [실험3]
  joints  : "all" (전신 33개)                  |  "upper" (상체 14개)               [실험3]
  model   : "mlp" | "lstm" | "cnn"                                                  [실험4]
  extra   : None | "youtube"  공개 영상(다른 드러머) 조각을 학습 데이터에 추가       [실험5]

데이터
  raw_keypoints  : 세션 1 (동작별로 따로 친 연주를 정면·측면·뒷면 3대로 동시에 촬영)  -> 학습에 쓴다
  test_keypoints : 세션 2 (네 동작을 이어서 친 연주를 정면·뒷면 2대로 동시에 촬영)    -> 학습에 절대 쓰지 않는다
  raw_keypoints_youtube : 공개 영상(유튜브)에서 라벨에 맞는 구간만 뽑은 것. 출처는 data/youtube_sources.csv
                          -> 실험5에서만 쓴다 (학습에 추가하거나, "다른 드러머" 평가용으로)

평가 숫자 3개
  ① 처음 보는 각도   : 정면(+뒷면)으로 배워 측면을 맞히기, 측면(+뒷면)으로 배워 정면을 맞히기. 두 결과의 평균. (세션 1 안에서)
  ② 같은 각도 새 영상 : 정면이 들어간 학습으로, 세션 2의 정면 영상(front2)을 맞히기.
  ③ 뒷면 새 영상     : 같은 모델로, 세션 2의 뒷면 영상(back2)을 맞히기. 뒷면은 몸이 많이 가려지는 각도다.
  모두 30 epoch을 끝까지 학습한 뒤의 정확도이고, seed를 바꿔 5번 돌린 평균이다.
"""
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parent.parent
TRAIN_DIR = ROOT / "data" / "raw_keypoints"
TEST_DIR = ROOT / "data" / "test_keypoints"
EXTRA_DIR = ROOT / "data" / "raw_keypoints_youtube"      # [실험5] 공개 영상 (다른 드러머)

SEQ_LENGTH = 30      # 한 조각(윈도우)의 프레임 수   (교수님 p2와 동일)
STRIDE = 15          # 조각을 몇 프레임씩 밀며 자를지 (교수님 p2와 동일)
VAL_RATIO = 0.2
SPLIT_SEED = 42      # p2와 같은 seed -> 베이스라인과 똑같은 영상이 val로 빠진다
BATCH_SIZE = 16      # p3와 동일
EPOCHS = 30          # p3와 동일
LEARNING_RATE = 0.001
SEEDS = (42, 1, 2, 3, 4)

# MediaPipe 33관절: 0~10 얼굴, 11·12 어깨, 13·14 팔꿈치, 15·16 손목, 17~22 손,
#                   23·24 골반, 25·26 무릎, 27·28 발목, 29~32 발
JOINT_SETS = {
    "all": list(range(33)),          # 전신 33개 (베이스라인)
    "upper": list(range(11, 25)),    # 상체 14개: 어깨, 팔꿈치, 손목, 손, 골반
}


# ───────────────────────── 1. 불러오기와 분리 ─────────────────────────
def load_keypoints(npz_path):
    """npz -> (좌표 (T,33,3), visibility (T,33)).  사람을 찾은 프레임만 들어 있다."""
    d = np.load(npz_path, allow_pickle=True)["data"].astype(np.float64)
    d = d[np.lexsort((d[:, 1], d[:, 0]))]                  # 프레임, 관절 순으로 정렬
    d = d.reshape(-1, 33, 6)
    return d[:, :, 2:5].astype(np.float32), d[:, :, 5].astype(np.float32)


def view_of(path):
    """파일 이름에서 촬영 각도를 읽는다.  hihat_p2_front_s1 -> front,  ..._front2_... -> front"""
    m = re.search(r"_(front|side|back)", path.name)
    return m.group(1) if m else "other"


def list_videos(folder):
    class_dirs = sorted(p for p in folder.iterdir() if p.is_dir() and p.name != "song")
    labels = {d.name: i for i, d in enumerate(class_dirs)}
    return {d.name: sorted(d.glob("*.npz")) for d in class_dirs}, labels


def list_extra(labels):
    """[실험5] 공개 영상 조각 목록 [(경로, 라벨)]. 클래스 번호는 직접 찍은 데이터의 labels 를 그대로 쓴다."""
    if not EXTRA_DIR.exists():
        return []
    return [(p, labels[d.name]) for d in sorted(EXTRA_DIR.iterdir()) if d.is_dir() and d.name in labels
            for p in sorted(d.glob("*.npz"))]


def source_video(path):
    """공개 영상 조각 이름에서 원본 영상 ID를 읽는다.  snare_yt_Fj0SeWV5d_c_30-55 -> Fj0SeWV5d_c"""
    m = re.match(r".+?_yt_(.+)_\d+-\d+$", path.stem)
    return m.group(1) if m else path.stem


def split_random(videos, labels):
    """p2_create_dataset.py 와 똑같은 무작위 분리 (클래스마다 영상 1개가 val로 빠진다)."""
    rng = np.random.default_rng(SPLIT_SEED)
    train, val = [], []
    for name, paths in videos.items():
        paths = list(paths)
        rng.shuffle(paths)
        n_val = min(max(1, round(len(paths) * VAL_RATIO)), len(paths) - 1)
        val += [(p, labels[name]) for p in paths[:n_val]]
        train += [(p, labels[name]) for p in paths[n_val:]]
    return train, val


def split_by_angle(videos, labels, held_out):
    """[실험1] 각도 기준 분리: 모든 클래스에서 held_out 각도 영상을 val로, 나머지를 train으로."""
    train, val = [], []
    for name, paths in videos.items():
        for p in paths:
            (val if view_of(p) == held_out else train).append((p, labels[name]))
    return train, val


# ───────────────────────── 2. 전처리 ─────────────────────────
def normalize_body(pts):
    """[실험2] 몸 기준 좌표. 프레임마다 골반 가운데를 원점으로 옮기고,
    어깨선(왼->오른)이 항상 x축을 향하게 세로축(y) 둘레로 돌린다."""
    hip = (pts[:, 23] + pts[:, 24]) / 2
    m = pts - hip[:, None, :]
    sh = m[:, 12] - m[:, 11]
    ang = np.arctan2(sh[:, 2], sh[:, 0])
    c, s = np.cos(-ang)[:, None], np.sin(-ang)[:, None]
    out = m.copy()
    out[..., 0] = c * m[..., 0] - s * m[..., 2]
    out[..., 2] = s * m[..., 0] + c * m[..., 2]
    return out


def rotate_y(pts, deg):
    """[실험2] 회전 증강. 몸 전체를 세로축 둘레로 deg도 돌린다 = 카메라를 옆으로 옮겨 찍은 효과."""
    hip = (pts[:, 23] + pts[:, 24]) / 2
    m = pts - hip[:, None, :]
    a = np.radians(deg)
    out = m.copy()
    out[..., 0] = np.cos(a) * m[..., 0] - np.sin(a) * m[..., 2]
    out[..., 2] = np.sin(a) * m[..., 0] + np.cos(a) * m[..., 2]
    return out + hip[:, None, :]


def make_windows(pts):
    """(T,33,3) -> 30프레임 조각들. p2와 같은 방식."""
    return [pts[s:s + SEQ_LENGTH] for s in range(0, len(pts) - SEQ_LENGTH + 1, STRIDE)]


def to_features(clips, cfg):
    """조각 (N,30,33,3) -> 모델 입력 (N,30,F)."""
    x = clips[:, :, JOINT_SETS[cfg.get("joints", "all")], :]      # [실험3] 관절 선택
    x = x.reshape(len(x), SEQ_LENGTH, -1)
    if cfg.get("feature", "pos") == "motion":                     # [실험3] 위치 -> 움직임
        x = x - x.mean(axis=1, keepdims=True)                     # 조각의 평균 자세를 뺀다
    return x.astype(np.float32)


def build(items, cfg, train):
    """영상 목록 -> (X, y)."""
    clips, ys = [], []
    for path, label in items:
        pts, _ = load_keypoints(path)
        variants = [pts]
        if train and cfg.get("augment"):                          # 증강은 학습 데이터에만
            variants += [rotate_y(pts, a) for a in cfg["augment"]]
        for v in variants:
            if cfg.get("coord", "raw") == "body":
                v = normalize_body(v)
            w = make_windows(v)
            clips += w
            ys += [label] * len(w)
    X = to_features(np.stack(clips), cfg)
    return X, np.asarray(ys, dtype=np.int64)


# ───────────────────────── 3. 모델 ─────────────────────────
class ActionMLP(nn.Module):
    """베이스라인 (p3와 같은 구조). 조각 전체를 한 줄로 펴서 넣는다."""
    def __init__(self, n_feat, n_cls):
        super().__init__()
        self.net = nn.Sequential(nn.Flatten(), nn.Linear(SEQ_LENGTH * n_feat, 128), nn.ReLU(),
                                 nn.Linear(128, 64), nn.ReLU(), nn.Linear(64, n_cls))

    def forward(self, x):
        return self.net(x)


class ActionLSTM(nn.Module):
    """[실험4] LSTM. 프레임을 시간 순서대로 읽고, 마지막에 남은 기억으로 분류한다."""
    def __init__(self, n_feat, n_cls, hidden=64):
        super().__init__()
        self.lstm = nn.LSTM(n_feat, hidden, batch_first=True)
        self.fc = nn.Linear(hidden, n_cls)

    def forward(self, x):
        out, _ = self.lstm(x)
        return self.fc(out[:, -1])


class ActionCNN(nn.Module):
    """[실험4] 1D-CNN. 5프레임짜리 짧은 움직임 패턴을 찾고, 조각 전체에서 평균을 낸다.
    평균을 내므로 타격이 조각의 앞에 있든 뒤에 있든 같은 결과가 나온다."""
    def __init__(self, n_feat, n_cls, ch=64):
        super().__init__()
        self.conv = nn.Sequential(nn.Conv1d(n_feat, ch, 5, padding=2), nn.ReLU(),
                                  nn.Conv1d(ch, ch, 5, padding=2), nn.ReLU())
        self.fc = nn.Linear(ch, n_cls)

    def forward(self, x):
        return self.fc(self.conv(x.transpose(1, 2)).mean(dim=2))


MODELS = {"mlp": ActionMLP, "lstm": ActionLSTM, "cnn": ActionCNN}


# ───────────────────────── 4. 학습과 평가 ─────────────────────────
def confusion(y_true, y_pred, n_cls):
    cm = np.zeros((n_cls, n_cls), dtype=int)
    for t, p in zip(y_true, y_pred):
        cm[t, p] += 1
    return cm


def train_model(Xtr, ytr, cfg, seed, n_cls):
    """p3와 같은 설정(Adam, lr 0.001, batch 16, 30 epoch)으로 학습한 모델을 돌려준다."""
    torch.manual_seed(seed)
    model = MODELS[cfg.get("model", "mlp")](Xtr.shape[2], n_cls)
    opt = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.CrossEntropyLoss()
    X, y = torch.from_numpy(Xtr), torch.from_numpy(ytr)
    g = torch.Generator().manual_seed(seed)
    for _ in range(EPOCHS):
        model.train()
        perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(perm), BATCH_SIZE):
            b = perm[i:i + BATCH_SIZE]
            opt.zero_grad()
            loss_fn(model(X[b]), y[b]).backward()
            opt.step()
    return model.eval()


def predict(model, X):
    with torch.no_grad():
        return model(torch.from_numpy(X)).argmax(1).numpy()


def fit_and_score(train, evals, cfg, n_cls, seeds):
    """train 으로 학습해서 evals = {이름: 영상목록} 각각의 정확도와 혼동 행렬을 낸다 (seed 여러 개)."""
    Xtr, ytr = build(train, cfg, True)
    sets = {k: build(v, cfg, False) for k, v in evals.items() if v}
    scale = 1.0
    if cfg.get("feature", "pos") == "motion":
        scale = 1.0 / float(Xtr.std())        # 움직임 값은 몇 cm로 작다 -> 학습 데이터 표준편차로 나눠 크기를 맞춘다
    acc = {k: [] for k in sets}
    cm = {k: np.zeros((n_cls, n_cls), dtype=int) for k in sets}
    first = None
    for s in seeds:
        model = train_model(Xtr * scale, ytr, cfg, s, n_cls)
        first = first or model
        for k, (X, y) in sets.items():
            p = predict(model, X * scale)
            acc[k].append(float((p == y).mean()))
            cm[k] += confusion(y, p, n_cls)
    return acc, cm, {"n_train": int(len(ytr)), "n_feat": int(Xtr.shape[2]), "scale": scale, "model": first}


def run_experiment(cfg, seeds=SEEDS):
    """설정 하나를 평가한다. 돌려주는 값은 평균(%), 표준편차(%), 혼동 행렬."""
    videos, labels = list_videos(TRAIN_DIR)
    test_videos, _ = list_videos(TEST_DIR)
    test = [(p, labels[c]) for c, ps in test_videos.items() if c in labels for p in ps]
    test_front = [t for t in test if view_of(t[0]) == "front"]      # 세션 2 정면 (front2)
    test_back = [t for t in test if view_of(t[0]) == "back"]        # 세션 2 뒷면 (back2)
    n_cls = len(labels)
    out = {"cfg": cfg, "labels": list(labels)}

    if cfg.get("split", "angle") == "random":            # 베이스라인: p2와 같은 무작위 분리
        train, val = split_random(videos, labels)
        acc, cm, info = fit_and_score(train, {"val": val, "test": test_front, "back": test_back}, cfg, n_cls, seeds)
        out.update(val_random=np.mean(acc["val"]) * 100, val_random_std=np.std(acc["val"]) * 100,
                   same=np.mean(acc["test"]) * 100, same_std=np.std(acc["test"]) * 100,
                   cm_val=cm["val"], cm_same=cm["test"], n_train=info["n_train"], n_feat=info["n_feat"],
                   model=info["model"], scale=info["scale"])
        if "back" in acc:
            out.update(back=np.mean(acc["back"]) * 100, back_std=np.std(acc["back"]) * 100, cm_back=cm["back"])
        return out

    # 각도 기준 분리: 두 방향을 모두 돌린다
    tr_a, val_side = split_by_angle(videos, labels, "side")      # 정면(+뒷면)으로 학습 -> 측면 평가
    tr_b, val_front = split_by_angle(videos, labels, "front")    # 측면(+뒷면)으로 학습 -> 정면 평가
    evals_a = {"side": val_side, "test": test_front, "back": test_back}
    extra = list_extra(labels)
    if cfg.get("extra") == "youtube":        # [실험5] 공개 영상 조각을 학습에만 추가 (검증·테스트는 그대로)
        tr_a, tr_b = tr_a + extra, tr_b + extra
    elif cfg.get("eval_extra"):              # 학습에 쓰지 않은 공개 영상 = 다른 드러머로 평가
        evals_a["other"] = extra
    acc_a, cm_a, info = fit_and_score(tr_a, evals_a, cfg, n_cls, seeds)
    acc_b, cm_b, _ = fit_and_score(tr_b, {"front": val_front}, cfg, n_cls, seeds)
    cross = (np.array(acc_a["side"]) + np.array(acc_b["front"])) / 2
    out.update(cross=cross.mean() * 100, cross_std=cross.std() * 100,
               to_side=np.mean(acc_a["side"]) * 100, to_front=np.mean(acc_b["front"]) * 100,
               same=np.mean(acc_a["test"]) * 100, same_std=np.std(acc_a["test"]) * 100,
               cm_cross=cm_a["side"] + cm_b["front"], cm_same=cm_a["test"],
               n_train=info["n_train"], n_feat=info["n_feat"], model=info["model"], scale=info["scale"])
    if "back" in acc_a:
        out.update(back=np.mean(acc_a["back"]) * 100, back_std=np.std(acc_a["back"]) * 100, cm_back=cm_a["back"])
    if "other" in acc_a:
        out.update(other=np.mean(acc_a["other"]) * 100, other_std=np.std(acc_a["other"]) * 100, cm_other=cm_a["other"])
    return out


def run_leave_one_video_out(cfg, seeds=SEEDS):
    """[실험5] 공개 영상을 학습에 넣었을 때, '학습에 없던 또 다른 드러머'도 맞히는지 본다.
    공개 영상을 원본 영상 단위로 하나씩 빼고(같은 영상의 조각은 함께 뺀다) 나머지로 학습해, 뺀 영상을 맞힌다.
    학습 = 세션 1 정면(+뒷면) + 나머지 공개 영상.  돌려주는 값: 조각 전체 정확도(%)의 seed 평균·표준편차, 혼동 행렬."""
    videos, labels = list_videos(TRAIN_DIR)
    n_cls = len(labels)
    base, _ = split_by_angle(videos, labels, "side")
    extra = list_extra(labels)
    ids = sorted({source_video(p) for p, _ in extra})
    hit = np.zeros(len(seeds))
    total = 0
    cm = np.zeros((n_cls, n_cls), dtype=int)
    per_video = {}
    for vid in ids:
        held = [e for e in extra if source_video(e[0]) == vid]
        rest = [e for e in extra if source_video(e[0]) != vid]
        acc, c, _ = fit_and_score(base + rest, {"held": held}, cfg, n_cls, seeds)
        n = int(c["held"].sum()) // len(seeds)
        hit += np.array(acc["held"]) * n
        total += n
        cm += c["held"]
        per_video[vid] = (float(np.mean(acc["held"]) * 100), n)
    acc_all = hit / max(total, 1)
    return {"other": acc_all.mean() * 100, "other_std": acc_all.std() * 100, "cm_other": cm,
            "per_video": per_video, "labels": list(labels)}
