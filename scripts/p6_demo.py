"""
p6_demo.py : 저장된 최종 모델(checkpoints/exp_final.pth)로 처음 보는 영상(세션 2)을 예측한다.

실행:  python scripts/p6_demo.py

하는 일
  1) 세션 2 테스트 영상(정면 front2, 뒷면 back2)을 예측해서 클래스별 precision / recall / F1 을 낸다.
     -> results/final_model_report.md
  2) 네 동작을 이어서 친 연주(continuous)를 0.625초(15프레임)마다 예측한다.
     30프레임(1.25초) 조각 하나마다 예측 라벨과 확신도(softmax 확률)가 하나씩 나온다.
     -> results/demo_<이름>_predictions.csv , results/demo_<이름>_timeline.png

p5_run_experiments.py 를 먼저 돌려서 checkpoints/exp_final.pth 가 있어야 한다.
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as E

OUT = E.ROOT / "results"
CKPT = E.ROOT / "checkpoints" / "exp_final"
SONG_DIR = E.TEST_DIR / "song"
FPS = 24.0          # 이 프로젝트의 영상은 모두 24fps


def load_model():
    """exp_final.json 에 적힌 설정대로 모델을 만들고 가중치를 불러온다."""
    info = json.loads(CKPT.with_suffix(".json").read_text(encoding="utf-8"))
    model = E.MODELS[info["cfg"].get("model", "mlp")](info["n_feat"], len(info["labels"]))
    model.load_state_dict(torch.load(CKPT.with_suffix(".pth"), map_location="cpu", weights_only=True))
    return model.eval(), info


def frame_numbers(npz_path):
    """사람을 찾은 프레임 번호들 (영상에서 몇 번째 프레임인지)."""
    d = np.load(npz_path, allow_pickle=True)["data"]
    return np.unique(d[:, 0].astype(np.int64))


def predict_file(model, info, npz_path):
    """키포인트 파일 하나 -> 조각마다 (시작 초, 끝 초, 클래스별 확률)."""
    cfg = info["cfg"]
    pts, _ = E.load_keypoints(npz_path)
    frames = frame_numbers(npz_path)
    if cfg.get("coord", "raw") == "body":
        pts = E.normalize_body(pts)
    starts = list(range(0, len(pts) - E.SEQ_LENGTH + 1, E.STRIDE))
    clips = np.stack([pts[s:s + E.SEQ_LENGTH] for s in starts])
    X = E.to_features(clips, cfg) * info["scale"]            # 학습 때와 똑같은 전처리
    with torch.no_grad():
        prob = torch.softmax(model(torch.from_numpy(X)), dim=1).numpy()
    t0 = np.array([frames[s] / FPS for s in starts])
    t1 = np.array([(frames[s + E.SEQ_LENGTH - 1] + 1) / FPS for s in starts])
    return t0, t1, prob


def prf(cm):
    """혼동 행렬(행=정답, 열=예측) -> 클래스별 precision, recall, F1."""
    tp = np.diag(cm).astype(float)
    precision = tp / np.maximum(cm.sum(0), 1)       # 그 클래스라고 답한 것 중 맞은 비율
    recall = tp / np.maximum(cm.sum(1), 1)          # 실제 그 클래스인 것 중 찾아낸 비율
    f1 = 2 * precision * recall / np.maximum(precision + recall, 1e-9)
    return precision, recall, f1


def evaluate_test(model, info):
    """1) 세션 2 테스트 영상: 각도별 정확도와 클래스별 precision / recall / F1."""
    labels = info["labels"]
    videos, _ = E.list_videos(E.TEST_DIR)
    lines = ["# 최종 모델의 세션 2 테스트 결과", "",
             f"모델: checkpoints/exp_final.pth ({info['tag']}, seed 42 하나). 조각(30프레임) 단위로 채점.", ""]
    for view, title in (("front", "정면 (front2)"), ("back", "뒷면 (back2)")):
        cm = np.zeros((len(labels), len(labels)), dtype=int)
        for cls, paths in videos.items():
            for p in paths:
                if E.view_of(p) != view:
                    continue
                _, _, prob = predict_file(model, info, p)
                for k in prob.argmax(1):
                    cm[labels.index(cls), k] += 1
        if cm.sum() == 0:
            continue
        precision, recall, f1 = prf(cm)
        acc = np.diag(cm).sum() / cm.sum() * 100
        print(f"\n[세션 2 {title}] 정확도 {acc:.1f}%  (조각 {cm.sum()}개)")
        lines += [f"## 세션 2 {title}: 정확도 {acc:.1f}% (조각 {cm.sum()}개)", "",
                  "| 클래스 | 조각 수 | precision | recall | F1 |", "|---|---|---|---|---|"]
        for i, name in enumerate(labels):
            print(f"  {name:6s} 조각 {cm[i].sum():3d}개   precision {precision[i]*100:5.1f}%   "
                  f"recall {recall[i]*100:5.1f}%   F1 {f1[i]*100:5.1f}%")
            lines.append(f"| {name} | {cm[i].sum()} | {precision[i]*100:.1f}% | {recall[i]*100:.1f}% | {f1[i]*100:.1f}% |")
        lines += ["", "혼동 행렬 (행 = 정답, 열 = 예측, 조각 수)", "",
                  "| | " + " | ".join(labels) + " |", "|---|" + "---|" * len(labels)]
        lines += [f"| **{name}** | " + " | ".join(str(v) for v in cm[i]) + " |" for i, name in enumerate(labels)]
        lines.append("")
    (OUT / "final_model_report.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def true_label(timeline, t0, t1):
    """조각 전체가 한 구간 안에 들어 있으면 그 구간의 동작, 아니면 '' (동작이 바뀌는 중)."""
    for s, e, name in timeline:
        if t0 >= s and t1 <= e:
            return name
    return ""


def demo_continuous(model, info, name):
    """2) 이어서 친 연주: 조각마다 예측 + 확신도를 csv와 그림으로 저장."""
    labels = info["labels"]
    npz = SONG_DIR / f"{name}.npz"
    tl_path = SONG_DIR / f"{name}_timeline.csv"
    if not npz.exists():
        return
    timeline = []
    if tl_path.exists():
        with open(tl_path, encoding="utf-8") as f:
            timeline = [(float(r["start_sec"]), float(r["end_sec"]), r["label"]) for r in csv.DictReader(f)]
    t0, t1, prob = predict_file(model, info, npz)
    pred = prob.argmax(1)
    rows, n_ok, n_all = [], 0, 0
    for i in range(len(pred)):
        truth = true_label(timeline, t0[i], t1[i])
        ok = "" if not truth else ("O" if truth == labels[pred[i]] else "X")
        n_all += bool(truth)
        n_ok += ok == "O"
        rows.append([f"{t0[i]:.2f}", f"{t1[i]:.2f}", labels[pred[i]], f"{prob[i, pred[i]]:.3f}", truth, ok]
                    + [f"{v:.3f}" for v in prob[i]])
    with open(OUT / f"demo_{name}_predictions.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["start_sec", "end_sec", "pred", "confidence", "true", "correct"] + [f"p_{x}" for x in labels])
        w.writerows(rows)
    acc = n_ok / max(n_all, 1) * 100
    print(f"\n[{name}] 조각 {len(pred)}개, 정답이 있는 조각 {n_all}개 중 {n_ok}개 맞음 ({acc:.1f}%)")
    wrong = [r for r in rows if r[5] == "X"]
    for r in wrong[:12]:
        print(f"  틀림 {float(r[0]):6.2f}~{float(r[1]):6.2f}초  정답 {r[4]:6s} -> 예측 {r[2]:6s} (확신도 {float(r[3])*100:.0f}%)")
    if len(wrong) > 12:
        print(f"  ... 틀린 조각 {len(wrong)}개 전체는 results/demo_{name}_predictions.csv 에 있습니다.")
    plot_timeline(name, labels, timeline, t0, t1, prob, acc)


def plot_timeline(name, labels, timeline, t0, t1, prob, acc):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ko = any("Malgun" in f.name for f in font_manager.fontManager.ttflist)
    if ko:
        plt.rcParams["font.family"] = "Malgun Gothic"
    T = (lambda k, e: k) if ko else (lambda k, e: e)
    color = {"crash": "#d64545", "fill": "#7b4fc4", "hihat": "#f0a030", "snare": "#2a9d60"}
    pred = prob.argmax(1)
    mid = (t0 + t1) / 2
    fig, (a1, a2) = plt.subplots(2, 1, figsize=(12, 4.2), sharex=True, gridspec_kw={"height_ratios": [1.3, 1]})
    for s, e, lab in timeline:                                   # 윗줄: 정답
        a1.barh(1, e - s, left=s, height=0.8, color=color.get(lab, "gray"))
        a1.text((s + e) / 2, 1, lab, ha="center", va="center", color="white", fontsize=10)
    step = E.STRIDE / FPS
    for i in range(len(pred)):                                   # 아랫줄: 예측 (조각 하나 = 0.625초 칸)
        a1.barh(0, step, left=mid[i] - step / 2, height=0.8, color=color.get(labels[pred[i]], "gray"))
    a1.set_yticks([0, 1])
    a1.set_yticklabels([T("예측", "predicted"), T("정답", "true")])
    a1.set_title(T(f"{name}: 구간별 예측 (정답이 있는 조각의 정확도 {acc:.1f}%)",
                   f"{name}: prediction over time (accuracy on labelled windows {acc:.1f}%)"))
    a2.plot(mid, prob.max(1) * 100, color="#333333", lw=1.2)
    a2.set_ylim(0, 105)
    a2.set_ylabel(T("확신도 (%)", "confidence (%)"))
    a2.set_xlabel(T("시간 (초)", "time (s)"))
    handles = [plt.Rectangle((0, 0), 1, 1, color=color[x]) for x in labels]
    a2.legend(handles, labels, ncol=4, loc="lower right", fontsize=8, framealpha=0.9)
    fig.tight_layout()
    fig.savefig(OUT / f"demo_{name}_timeline.png", dpi=150)
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    model, info = load_model()
    print(f"최종 모델: {info['tag']}  설정 {info['cfg']}")
    evaluate_test(model, info)
    for name in ("continuous_p2_front_s1", "continuous_p2_back_s1"):
        demo_continuous(model, info, name)
    print(f"\n저장: {OUT}  (final_model_report.md, demo_*_predictions.csv, demo_*_timeline.png)")


if __name__ == "__main__":
    main()
