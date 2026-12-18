"""
p5b_experiment5.py : [실험5] 공개 영상(다른 드러머)을 학습 데이터에 추가한다.

실행:  python scripts/p5b_experiment5.py          (seed 5개)
       python scripts/p5b_experiment5.py quick    (빠른 확인용, seed 2개)

먼저 p5_run_experiments.py 를 돌려 checkpoints/exp_final.json (실험4까지의 최종 설정)이 있어야 한다.
기존 실험(E0~E4b)은 다시 돌리지 않고, 최종 설정 E4b 에서 한 가지만 바꾼다.

  진단    : 학습 데이터가 연주자 1명의 연주뿐이라 다른 사람에게 통하는지 모른다.
            -> E4b 모델을 학습에 쓰지 않은 공개 영상 조각으로 평가해 본다 (④ 다른 드러머).
  바꾼 것 : 학습 데이터에 공개 영상 조각 추가 (cfg["extra"] = "youtube").  나머지 설정은 E4b 와 같다.
  결과    : ① 처음 보는 각도  ② 세션 2 정면  ③ 세션 2 뒷면  (기존과 같은 평가)
            ④ 다른 드러머 : 공개 영상을 원본 영상 단위로 하나씩 빼고 학습해서, 뺀 영상을 맞히기

결과 파일: results/exp5_summary.md, results/exp5_log.txt, results/cm_exp5_other.png,
           results/summary.md 맨 아래에 E5 줄 추가,  checkpoints/exp5_youtube.{pth,json}
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import exp_common as E

OUT = E.ROOT / "results"
CKPT = E.ROOT / "checkpoints"


def log(msg=""):
    print(msg, flush=True)
    with open(OUT / "exp5_log.txt", "a", encoding="utf-8") as f:
        f.write(msg + "\n")


def recalls(cm):
    return cm.diagonal() / np.maximum(cm.sum(1), 1) * 100


def main():
    seeds = E.SEEDS[:2] if "quick" in sys.argv[1:] else E.SEEDS
    (OUT / "exp5_log.txt").write_text("", encoding="utf-8")
    base_cfg = json.loads((CKPT / "exp_final.json").read_text(encoding="utf-8"))["cfg"]
    videos, labels = E.list_videos(E.TRAIN_DIR)
    names = list(labels)
    extra = E.list_extra(labels)

    log(f"[실험5] 공개 영상(다른 드러머) 추가.  seed {len(seeds)}개 평균.  출발 설정(E4b): {base_cfg}")
    log("\n공개 영상 조각")
    n_clip = {}
    for path, lab in extra:
        pts, _ = E.load_keypoints(path)
        n = len(E.make_windows(pts))
        n_clip[path.stem] = n
        log(f"  {names[lab]:6s} {path.stem:36s} 프레임 {len(pts):4d}  조각 {n:3d}")
    for c in names:
        own = sum(len(E.make_windows(E.load_keypoints(p)[0])) for p in videos[c] if E.view_of(p) != "side")
        pub = sum(n_clip[p.stem] for p, lab in extra if names[lab] == c)
        vids = len({E.source_video(p) for p, lab in extra if names[lab] == c})
        log(f"  -> {c:6s} 직접 찍은 학습 조각(정면+뒷면) {own:3d}개,  공개 영상 조각 {pub:3d}개 (영상 {vids}개)")

    t = time.time()
    log("\n[E4b] 공개 영상 없이 학습 (기존 최종 모델과 같은 설정). 공개 영상은 평가에만 쓴다.")
    r4 = E.run_experiment({**base_cfg, "eval_extra": True}, seeds)
    log(f"  ① 처음 보는 각도 {r4['cross']:.1f}% (±{r4['cross_std']:.1f}) [정면→측면 {r4['to_side']:.1f} / 측면→정면 {r4['to_front']:.1f}]   "
        f"② 세션 2 정면 {r4['same']:.1f}% (±{r4['same_std']:.1f})   ③ 세션 2 뒷면 {r4['back']:.1f}% (±{r4['back_std']:.1f})")
    log(f"  ④ 다른 드러머(공개 영상 전체) {r4['other']:.1f}% (±{r4['other_std']:.1f})   [{time.time() - t:.0f}초]")
    log("     클래스별 recall: " + ", ".join(f"{n} {v:.1f}%" for n, v in zip(names, recalls(r4["cm_other"])) if r4["cm_other"].sum(1)[names.index(n)]))

    t = time.time()
    log("\n[E5] 학습 데이터에 공개 영상 조각 추가")
    cfg5 = {**base_cfg, "extra": "youtube"}
    r5 = E.run_experiment(cfg5, seeds)
    log(f"  ① 처음 보는 각도 {r5['cross']:.1f}% (±{r5['cross_std']:.1f}) [정면→측면 {r5['to_side']:.1f} / 측면→정면 {r5['to_front']:.1f}]   "
        f"② 세션 2 정면 {r5['same']:.1f}% (±{r5['same_std']:.1f})   ③ 세션 2 뒷면 {r5['back']:.1f}% (±{r5['back_std']:.1f})   "
        f"학습 조각 {r5['n_train']}개 [{time.time() - t:.0f}초]")
    for key, title in (("cm_cross", "① 처음 보는 각도"), ("cm_same", "② 세션 2 정면"), ("cm_back", "③ 세션 2 뒷면")):
        log(f"     {title} 클래스별 recall  E4b: " + ", ".join(f"{n} {v:.1f}" for n, v in zip(names, recalls(r4[key])))
            + "   E5: " + ", ".join(f"{n} {v:.1f}" for n, v in zip(names, recalls(r5[key]))))

    t = time.time()
    log("\n[E5] ④ 다른 드러머: 공개 영상을 하나씩 빼고 학습해서 뺀 영상을 맞히기")
    lo = E.run_leave_one_video_out(cfg5, seeds)
    log(f"  ④ 다른 드러머 {lo['other']:.1f}% (±{lo['other_std']:.1f})   [{time.time() - t:.0f}초]")
    for vid, (a, n) in lo["per_video"].items():
        log(f"     뺀 영상 {vid}: {a:.1f}% (조각 {n}개)")
    log("     클래스별 recall: " + ", ".join(f"{n} {v:.1f}%" for n, v in zip(names, recalls(lo["cm_other"])) if lo["cm_other"].sum(1)[names.index(n)]))

    # ── 표 ──
    lines = ["| 실험 | 설정 | ① 처음 보는 각도 | ② 세션 2 정면 | ③ 세션 2 뒷면 | ④ 다른 드러머(공개 영상) |", "|---|---|---|---|---|---|",
             f"| E4b | 공개 영상 없이 학습 | {r4['cross']:.1f}% (±{r4['cross_std']:.1f}) | {r4['same']:.1f}% (±{r4['same_std']:.1f}) | "
             f"{r4['back']:.1f}% (±{r4['back_std']:.1f}) | {r4['other']:.1f}% (±{r4['other_std']:.1f}) |",
             f"| E5 | + 공개 영상 추가 | {r5['cross']:.1f}% (±{r5['cross_std']:.1f}) | {r5['same']:.1f}% (±{r5['same_std']:.1f}) | "
             f"{r5['back']:.1f}% (±{r5['back_std']:.1f}) | {lo['other']:.1f}% (±{lo['other_std']:.1f}) |", "",
             "④ E4b: 공개 영상 조각 전체를 평가.  E5: 공개 영상을 원본 영상 단위로 하나씩 빼고 학습해, 뺀 영상을 평가한 것을 합침.", ""]
    (OUT / "exp5_summary.md").write_text("\n".join(lines), encoding="utf-8")
    summ = OUT / "summary.md"
    old = [l for l in summ.read_text(encoding="utf-8").splitlines() if not l.startswith("| E5 ")]
    old.append(f"| E5 | + 공개 영상 추가 (다른 드러머) | {r5['cross']:.1f}% (±{r5['cross_std']:.1f}) | "
               f"{r5['same']:.1f}% (±{r5['same_std']:.1f}) | {r5['back']:.1f}% (±{r5['back_std']:.1f}) |  |")
    summ.write_text("\n".join(old) + "\n", encoding="utf-8")

    # ── 그림: ④ 다른 드러머 혼동 행렬 (E4b / E5) ──
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ko = any("Malgun" in f.name for f in font_manager.fontManager.ttflist)
    if ko:
        plt.rcParams["font.family"] = "Malgun Gothic"
    T = (lambda k, e: k) if ko else (lambda k, e: e)
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
    for ax, (cm, title) in zip(axes, ((r4["cm_other"], T(f"E4b: 다른 드러머 (공개 영상) {r4['other']:.1f}%", f"E4b: other drummers {r4['other']:.1f}%")),
                                      (lo["cm_other"], T(f"E5: 다른 드러머 (하나씩 빼고 학습) {lo['other']:.1f}%", f"E5: other drummers (leave-one-out) {lo['other']:.1f}%")))):
        pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
        ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
        ax.set_xticks(range(len(names)))
        ax.set_xticklabels(names)
        ax.set_yticks(range(len(names)))
        ax.set_yticklabels(names)
        ax.set_xlabel(T("예측", "predicted"))
        ax.set_ylabel(T("정답", "true"))
        ax.set_title(title, fontsize=10)
        for i in range(len(names)):
            for j in range(len(names)):
                txt = f"{pct[i, j]:.0f}" if cm[i].sum() else "-"
                ax.text(j, i, txt, ha="center", va="center", color="white" if pct[i, j] > 55 else "black")
    fig.tight_layout()
    fig.savefig(OUT / "cm_exp5_other.png", dpi=150)
    plt.close(fig)

    torch.save(r5["model"].state_dict(), CKPT / "exp5_youtube.pth")
    with open(CKPT / "exp5_youtube.json", "w", encoding="utf-8") as f:
        json.dump({"tag": "E5", "cfg": cfg5, "labels": r5["labels"], "scale": r5["scale"], "n_feat": r5["n_feat"],
                   "note": "seed 42, 정면(+뒷면) 영상 + 공개 영상 조각으로 학습한 모델"}, f, ensure_ascii=False, indent=2)
    log(f"\n결과 저장: {OUT / 'exp5_summary.md'}")


if __name__ == "__main__":
    main()
