"""
p5_run_experiments.py : 실험 4개를 순서대로 돌리고 결과를 results/ 폴더에 저장한다.

실행:  python scripts/p5_run_experiments.py          (전체, seed 5개)
       python scripts/p5_run_experiments.py quick    (빠른 확인용, seed 2개)

실험 흐름 (앞 실험에서 가장 좋았던 설정을 다음 실험의 출발점으로 삼고, 한 번에 하나만 바꾼다)
  E0  베이스라인        : p2와 같은 무작위 분리, 원본 좌표, 전신, MLP
  실험1 데이터 분리      : 무작위 분리 -> 각도 기준 분리
  실험2 입력 표현        : (전신/상체) x (위치/움직임)  2x2 비교
  실험3 카메라 각도 다루기: 그대로 / 몸 기준 좌표(각도 정보 없애기) / 회전 증강(여러 각도 보여주기)
  실험4 모델 구조        : MLP / LSTM / 1D-CNN
"""
import csv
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
ROT = [-90, -60, -30, 30, 60, 90]


def log(msg=""):
    print(msg, flush=True)
    OUT.mkdir(exist_ok=True)
    with open(OUT / "log.txt", "a", encoding="utf-8") as f:     # 화면에 나온 내용을 파일에도 남긴다
        f.write(msg + "\n")


def run(tag, name, cfg, seeds, table):
    t = time.time()
    r = E.run_experiment(cfg, seeds)
    r.update(tag=tag, name=name)
    table.append(r)
    back = f"뒷면 새 영상 {r['back']:5.1f}% (±{r['back_std']:.1f})   " if "back" in r else ""
    if "cross" in r:
        log(f"  {tag:4s} {name:34s} 처음 보는 각도 {r['cross']:5.1f}% (±{r['cross_std']:.1f})   "
            f"같은 각도 새 영상 {r['same']:5.1f}% (±{r['same_std']:.1f})   {back}[{time.time() - t:.0f}초]")
    else:
        log(f"  {tag:4s} {name:34s} val(무작위 분리) {r['val_random']:5.1f}%   "
            f"같은 각도 새 영상 {r['same']:5.1f}% (±{r['same_std']:.1f})   {back}[{time.time() - t:.0f}초]")
    return r


def best_of(rows):
    return max(rows, key=lambda r: r["cross"])


def main():
    seeds = E.SEEDS[:2] if "quick" in sys.argv[1:] else E.SEEDS
    OUT.mkdir(exist_ok=True)
    CKPT.mkdir(exist_ok=True)
    (OUT / "log.txt").write_text("", encoding="utf-8")
    table = []
    log(f"seed {len(seeds)}개 평균. '처음 보는 각도'(높을수록 카메라 위치가 달라져도 통함), "
        f"'같은 각도 새 영상'(세션 2 정면), '뒷면 새 영상'(세션 2 뒷면, 몸이 많이 가려지는 각도)\n")

    log("[E0] 베이스라인")
    e0 = run("E0", "무작위 분리, 원본, 전신, MLP", {"split": "random"}, seeds, table)

    log("\n[실험1] 데이터 분리 방식")
    e1 = run("E1", "각도 기준 분리", {}, seeds, table)

    log("\n[실험2] 입력 표현: (전신/상체) x (위치/움직임)")
    e2 = [e1,
          run("E2a", "상체 + 위치", {"joints": "upper"}, seeds, table),
          run("E2b", "전신 + 움직임", {"feature": "motion"}, seeds, table),
          run("E2c", "상체 + 움직임", {"joints": "upper", "feature": "motion"}, seeds, table)]
    b2 = best_of(e2)
    log(f"  -> 실험2에서 고른 설정: {b2['tag']} {b2['name']}")

    log("\n[실험3] 카메라 각도 다루기")
    e3 = [b2,
          run("E3a", "+ 몸 기준 좌표 (각도 없애기)", {**b2["cfg"], "coord": "body"}, seeds, table),
          run("E3b", "+ 회전 증강 (여러 각도 보여주기)", {**b2["cfg"], "augment": ROT}, seeds, table)]
    b3 = best_of(e3)
    log(f"  -> 실험3에서 고른 설정: {b3['tag']} {b3['name']}")

    log("\n[실험4] 모델 구조")
    e4 = [b3,
          run("E4a", "MLP -> LSTM", {**b3["cfg"], "model": "lstm"}, seeds, table),
          run("E4b", "MLP -> 1D-CNN", {**b3["cfg"], "model": "cnn"}, seeds, table)]
    b4 = best_of(e4)
    log(f"  -> 실험4에서 고른 설정: {b4['tag']} {b4['name']}")

    save_tables(table, [b2, b3, b4])
    save_plots(table, e0, e1, b2, b3, b4)
    for r, fname in ((e1, "exp_position_mlp"), (b4, "exp_final")):
        torch.save(r["model"].state_dict(), CKPT / f"{fname}.pth")
        with open(CKPT / f"{fname}.json", "w", encoding="utf-8") as f:
            json.dump({"tag": r["tag"], "cfg": r["cfg"], "labels": r["labels"], "scale": r["scale"],
                       "n_feat": r["n_feat"], "note": "seed 42, 정면(+뒷면) 영상으로 학습한 모델"},
                      f, ensure_ascii=False, indent=2)
    log(f"\n결과 저장: {OUT}")
    log("  summary.md / summary.csv : 표     summary.png : 막대 그래프     cm_*.png : 혼동 행렬")


def save_tables(table, chosen):
    chosen_tags = {r["tag"] for r in chosen}
    with open(OUT / "summary.csv", "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(["tag", "설정", "처음 보는 각도(%)", "표준편차", "정면학습->측면(%)", "측면학습->정면(%)",
                    "같은 각도 새 영상(%)", "표준편차", "뒷면 새 영상(%)", "표준편차", "학습 조각 수", "입력 차원", "cfg"])
        for r in table:
            bk = [f"{r['back']:.1f}", f"{r['back_std']:.1f}"] if "back" in r else ["", ""]
            if "cross" in r:
                w.writerow([r["tag"], r["name"], f"{r['cross']:.1f}", f"{r['cross_std']:.1f}", f"{r['to_side']:.1f}",
                            f"{r['to_front']:.1f}", f"{r['same']:.1f}", f"{r['same_std']:.1f}", *bk, r["n_train"],
                            r["n_feat"], json.dumps(r["cfg"], ensure_ascii=False)])
            else:
                w.writerow([r["tag"], r["name"], f"(val {r['val_random']:.1f})", "", "", "", f"{r['same']:.1f}",
                            f"{r['same_std']:.1f}", *bk, r["n_train"], r["n_feat"], json.dumps(r["cfg"], ensure_ascii=False)])
    lines = ["| 실험 | 설정 | 처음 보는 각도 | 같은 각도 새 영상 | 뒷면 새 영상 | 선택 |", "|---|---|---|---|---|---|"]
    for r in table:
        mark = "✔" if r["tag"] in chosen_tags else ""
        bk = f"{r['back']:.1f}% (±{r['back_std']:.1f})" if "back" in r else "-"
        if "cross" in r:
            lines.append(f"| {r['tag']} | {r['name']} | {r['cross']:.1f}% (±{r['cross_std']:.1f}) | "
                         f"{r['same']:.1f}% (±{r['same_std']:.1f}) | {bk} | {mark} |")
        else:
            lines.append(f"| {r['tag']} | {r['name']} | (무작위 분리 val {r['val_random']:.1f}%) | "
                         f"{r['same']:.1f}% (±{r['same_std']:.1f}) | {bk} | |")
    (OUT / "summary.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def save_plots(table, e0, e1, b2, b3, b4):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    ko = any("Malgun" in f.name for f in font_manager.fontManager.ttflist)
    if ko:
        plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    T = (lambda k, e: k) if ko else (lambda k, e: e)

    # 1) 요약 막대 그래프
    rows = [r for r in table if "cross" in r]
    x = np.arange(len(rows))
    fig, ax = plt.subplots(figsize=(11, 4.5))
    has_back = all("back" in r for r in rows)
    w = 0.27 if has_back else 0.4
    ax.bar(x - w if has_back else x - 0.2, [r["cross"] for r in rows], w, yerr=[r["cross_std"] for r in rows],
           label=T("처음 보는 각도", "unseen angle"), color="#2a78d6")
    ax.bar(x if has_back else x + 0.2, [r["same"] for r in rows], w, yerr=[r["same_std"] for r in rows],
           label=T("같은 각도 새 영상 (세션 2 정면)", "new take, front view"), color="#f0a030")
    if has_back:
        ax.bar(x + w, [r["back"] for r in rows], w, yerr=[r["back_std"] for r in rows],
               label=T("뒷면 새 영상 (세션 2 뒷면)", "new take, back view"), color="#9aa0a6")
    ax.axhline(25, color="gray", ls=":", lw=1)
    ax.set_xticks(x)
    ax.set_xticklabels([r["tag"] for r in rows])
    ax.set_ylabel(T("정확도 (%)", "accuracy (%)"))
    ax.set_ylim(0, 105)
    ax.legend(loc="lower right")
    ax.set_title(T("실험별 정확도 (점선 = 찍었을 때 25%)", "Accuracy per experiment (dotted = chance 25%)"))
    fig.tight_layout()
    fig.savefig(OUT / "summary.png", dpi=150)
    plt.close(fig)

    # 2) 혼동 행렬: 전후를 나란히
    def pair(fname, left, right, lt, rt):
        fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.4))
        for ax, (cm, title) in zip(axes, ((left, lt), (right, rt))):
            pct = cm / np.maximum(cm.sum(1, keepdims=True), 1) * 100
            ax.imshow(pct, cmap="Blues", vmin=0, vmax=100)
            labels = e1["labels"]
            ax.set_xticks(range(len(labels)))
            ax.set_xticklabels(labels)
            ax.set_yticks(range(len(labels)))
            ax.set_yticklabels(labels)
            ax.set_xlabel(T("예측", "predicted"))
            ax.set_ylabel(T("정답", "true"))
            ax.set_title(title, fontsize=10)
            for i in range(len(labels)):
                for j in range(len(labels)):
                    ax.text(j, i, f"{pct[i, j]:.0f}", ha="center", va="center",
                            color="white" if pct[i, j] > 55 else "black")
        fig.tight_layout()
        fig.savefig(OUT / fname, dpi=150)
        plt.close(fig)

    pair("cm_exp1_split.png", e0["cm_same"], e1["cm_same"],
         T("E0 무작위 분리: 정면 새 영상", "E0 random split: new front take"),
         T("E1 각도 기준 분리: 정면 새 영상", "E1 angle split: new front take"))
    pair("cm_exp2_input.png", e1["cm_cross"], b2["cm_cross"],
         T("E1 전신+위치: 처음 보는 각도", "E1 all joints + position: unseen angle"),
         T(f"{b2['tag']} {b2['name']}: 처음 보는 각도", f"{b2['tag']}: unseen angle"))
    pair("cm_exp3_angle.png", b2["cm_cross"], b3["cm_cross"],
         T(f"{b2['tag']}: 처음 보는 각도", f"{b2['tag']}: unseen angle"),
         T(f"{b3['tag']} {b3['name']}: 처음 보는 각도", f"{b3['tag']}: unseen angle"))
    pair("cm_exp4_model.png", b3["cm_cross"], b4["cm_cross"],
         T(f"{b3['tag']}: 처음 보는 각도", f"{b3['tag']}: unseen angle"),
         T(f"{b4['tag']} {b4['name']}: 처음 보는 각도", f"{b4['tag']}: unseen angle"))
    pair("cm_final_same_angle.png", e1["cm_same"], b4["cm_same"],
         T("E1 (위치): 정면 새 영상", "E1 (position): new front take"),
         T(f"{b4['tag']} (최종): 정면 새 영상", f"{b4['tag']} (final): new front take"))
    if "cm_back" in b4:        # 카메라 각도별 테스트: 같은 연주(세션 2)를 정면과 뒷면에서 본 결과
        pair("cm_final_by_angle.png", b4["cm_same"], b4["cm_back"],
             T(f"{b4['tag']} (최종): 세션 2 정면", f"{b4['tag']} (final): session 2 front"),
             T(f"{b4['tag']} (최종): 세션 2 뒷면", f"{b4['tag']} (final): session 2 back"))


if __name__ == "__main__":
    main()
