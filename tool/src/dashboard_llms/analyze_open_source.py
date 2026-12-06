"""
Analysis of the open-source (Ollama) runs: P1-P4 metrics, QM scores and Mann-Whitney U.

Run from anywhere:  python tool/src/dashboard_llms/analyze_open_source.py

Paper prompt -> repo folder:
    P1 -> prompt_1_a   P2 -> prompt_2_a   P3 (call context) -> prompt_4_a   P4 (rules) -> prompt_5_a
Outputs go to tool/src/dashboard_llms/output_open_source/.
"""
import json
import os
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu

from process import XLSXProcessor  # reuses the original Excel/score code

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "test_results" / "individual_practices"
GT_XLSX = HERE / "input" / "Missing practices in WsvdBench_GroundTruth_V3.xlsx"
QM_WEIGHTS = HERE / "output_weights" / "qm_weights.json"
VUL_FUNCS = HERE / "input" / "vul_functions.json"
OUT = HERE / "output_open_source"

MODELS = {  # folder -> display name
    "llama3.1_8b": "llama3.1:8b",
    "gpt-oss_20b": "gpt-oss:20b",
    "gpt-oss_120b": "gpt-oss:120b",
    "qwen3.8_27b": "qwen3.8:27b",
    "qwen3-coder_30b": "qwen3-coder:30b",
    "gemma4_31b": "gemma4:31b",
    "qwen2.5-coder_32b": "qwen2.5-coder:32b",
}
PROMPTS = {"P1": "prompt_1_a", "P2": "prompt_2_a", "P3": "prompt_4_a", "P4": "prompt_5_a"}
PRACTICES = [str(i) for i in range(1, 17)]
LABELS = [0, 1, "NA"]

# Original study (Yarotskyi et al.), Macro F1, for the comparison table.
API_F1 = {
    "gpt-4.1":          {"P1": 0.8932, "P2": 0.9300, "P3": 0.7474, "P4": 0.9020},
    "gpt-4.1-mini":     {"P1": 0.8080, "P2": 0.7900, "P3": 0.7192, "P4": 0.8397},
    "gemini-2.5-flash": {"P1": 0.7732, "P2": 0.6790, "P3": None,   "P4": 0.7744},
    "gpt-4o-mini":      {"P1": 0.6092, "P2": 0.6910, "P3": 0.4187, "P4": 0.7380},
    "gpt-3.5-turbo":    {"P1": 0.5213, "P2": 0.4740, "P3": 0.3172, "P4": 0.5451},
}


def enc(v):
    return "NA" if pd.isna(v) else int(v)


def macro_metrics(y_true, y_pred):
    acc = float(np.mean([a == b for a, b in zip(y_true, y_pred)]))
    pr, rc, f1 = [], [], []
    for lab in LABELS:
        tp = sum(a == lab and b == lab for a, b in zip(y_true, y_pred))
        fp = sum(a != lab and b == lab for a, b in zip(y_true, y_pred))
        fn = sum(a == lab and b != lab for a, b in zip(y_true, y_pred))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        pr.append(p)
        rc.append(r)
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return acc, float(np.mean(pr)), float(np.mean(rc)), float(np.mean(f1))


def practice_f1(y_true, y_pred):
    """Macro F1 over the labels present in truth or prediction (one practice)."""
    f1 = []
    for lab in LABELS:
        if not any(a == lab or b == lab for a, b in zip(y_true, y_pred)):
            continue
        tp = sum(a == lab and b == lab for a, b in zip(y_true, y_pred))
        fp = sum(a != lab and b == lab for a, b in zip(y_true, y_pred))
        fn = sum(a == lab and b != lab for a, b in zip(y_true, y_pred))
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f1.append(2 * p * r / (p + r) if p + r else 0.0)
    return float(np.mean(f1))


def count_invalid(json_path):
    """Functions whose JSON entry lacks a full 16-practice result."""
    data = json.load(open(json_path, encoding="utf-8"))
    total = bad = 0
    for top in data.values():
        for methods in top["versions"].values():
            for det in methods.values():
                total += 1
                if not isinstance(det, dict):  # empty string = no answer saved
                    bad += 1
                    continue
                res = det.get("results")
                if res is None or len(res) != 16 or "applicable" not in det:
                    bad += 1
    return total, bad


def pick_json(folder):
    """The folder may hold several partial runs: use the one with most complete entries."""
    cands = sorted(folder.glob("template_practices_result_*.json"))
    if not cands:
        return None
    return max(cands, key=lambda p: (-count_invalid(p)[1], -len(p.name), p.name == "template_practices_result_1.json"))


def mw(x, y):
    x, y = np.asarray(x, float), np.asarray(y, float)
    try:
        u, p = mannwhitneyu(x, y, alternative="two-sided")
    except ValueError:
        return float("nan"), 1.0, float("nan")
    if np.isnan(p):  # all values identical in both groups -> no evidence of a difference
        p = 1.0
    return float(u), float(p), float(u / (len(x) * len(y)))


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "excels").mkdir(exist_ok=True)
    proc = XLSXProcessor(str(HERE))

    gt = pd.read_excel(GT_XLSX)
    gt.columns = gt.columns.map(str)
    ids = ["Parent File", "FileName", "Method"]

    # ground-truth QM scores (same weights/aggregation as the model scores)
    gt_xlsx_out = OUT / "excels" / "gt_score.xlsx"
    proc.process_score_divide_na(str(QM_WEIGHTS), str(GT_XLSX), str(gt_xlsx_out), str(OUT / "excels" / "gt_score.json"))
    gt_scores = pd.read_excel(gt_xlsx_out)[ids + ["score"]].rename(columns={"score": "gt_score"})

    vul = json.load(open(VUL_FUNCS, encoding="utf-8"))

    def is_vul(file_name, method):
        base, ver = file_name.rsplit("_", 1)
        return method in vul.get(base, {}).get(ver, [])

    rows, prac_rows, score_rows, mw_rows = [], [], [], []

    for folder, disp in MODELS.items():
        for pname, pfolder in PROMPTS.items():
            jpath = pick_json(RESULTS / folder / pfolder)
            if jpath is None:
                print("MISSING", folder, pfolder)
                continue
            print("using", jpath.relative_to(RESULTS))
            tag = f"{folder}_{pname}"
            xl = OUT / "excels" / f"{tag}.xlsx"
            proc.save_to_excel_individual_practice(str(jpath), str(xl), str(OUT / "excels" / f"{tag}_na.xlsx"))
            pred = pd.read_excel(xl)
            pred.columns = pred.columns.map(str)
            m = gt.merge(pred, on=ids, suffixes=("_r", "_p"))
            yt, yp = [], []
            for p in PRACTICES:
                yt += [enc(v) for v in m[p + "_r"]]
                yp += [enc(v) for v in m[p + "_p"]]
            acc, pre, rec, f1 = macro_metrics(yt, yp)
            n_fn, n_bad = count_invalid(jpath)
            rows.append(dict(model=disp, prompt=pname, n_functions=len(m), accuracy=acc, precision=pre,
                             recall=rec, f1=f1, json_functions=n_fn, incomplete_entries=n_bad))
            for p in PRACTICES:
                prac_rows.append(dict(model=disp, prompt=pname, practice=int(p),
                                      f1=practice_f1([enc(v) for v in m[p + "_r"]], [enc(v) for v in m[p + "_p"]])))

            # QM score from the model's classifications
            sc_xlsx = OUT / "excels" / f"{tag}_score.xlsx"
            proc.process_score_divide_na(str(QM_WEIGHTS), str(xl), str(sc_xlsx), str(OUT / "excels" / f"{tag}_score.json"))
            sc = pd.read_excel(sc_xlsx)[ids + ["score"]]
            sc = sc.merge(gt_scores, on=ids, how="left")
            sc["version"] = sc["FileName"].str.rsplit("_", n=1).str[1]
            sc["vulnerable"] = [is_vul(f, mt) for f, mt in zip(sc["FileName"], sc["Method"])]
            sc.insert(0, "prompt", pname)
            sc.insert(0, "model", disp)
            score_rows.append(sc)

            # Mann-Whitney U (two-sided)
            sec = sc[sc.version == "Vx0"]["score"]
            vxa = sc[sc.version == "VxA"]["score"]
            u, p, auc = mw(sec, vxa)
            vul_s, ok_s = sc[sc.vulnerable]["score"], sc[~sc.vulnerable]["score"]
            u2, p2, auc2 = mw(ok_s, vul_s)
            mw_rows.append(dict(model=disp, prompt=pname,
                                n_Vx0=len(sec), n_VxA=len(vxa),
                                median_Vx0=sec.median(), median_VxA=vxa.median(), U=u, p=p, AUC=auc,
                                n_nonvul=len(ok_s), n_vul=len(vul_s),
                                median_nonvul=ok_s.median(), median_vul=vul_s.median(), U_all=u2, p_all=p2, AUC_all=auc2))

    metrics = pd.DataFrame(rows)
    pracs = pd.DataFrame(prac_rows)
    scores = pd.concat(score_rows, ignore_index=True)
    mwdf = pd.DataFrame(mw_rows)

    # Reference: does the ground-truth score itself separate Vx0 from VxA?
    g = scores[(scores.model == scores.model.iloc[0]) & (scores.prompt == "P1")]
    u, p, auc = mw(g[g.version == "Vx0"]["gt_score"], g[g.version == "VxA"]["gt_score"])
    gt_ref = dict(n_Vx0=int((g.version == "Vx0").sum()), n_VxA=int((g.version == "VxA").sum()),
                  median_Vx0=g[g.version == "Vx0"]["gt_score"].median(),
                  median_VxA=g[g.version == "VxA"]["gt_score"].median(), U=u, p=p, AUC=auc)

    metrics.round(4).to_csv(OUT / "metrics_macro.csv", index=False)
    pracs.round(4).to_csv(OUT / "metrics_per_practice.csv", index=False)
    scores.round(6).to_csv(OUT / "qm_scores.csv", index=False)
    mwdf.round(6).to_csv(OUT / "mann_whitney.csv", index=False)
    json.dump(gt_ref, open(OUT / "mann_whitney_groundtruth.json", "w"), indent=2, default=float)

    # ---------- markdown + LaTeX tables ----------
    md = []

    def pivot(col):
        return metrics.pivot(index="model", columns="prompt", values=col).reindex(
            [MODELS[k] for k in MODELS])[list(PROMPTS)]

    md.append("## Table I - P1 (baseline), macro metrics\n")
    t1 = metrics[metrics.prompt == "P1"].set_index("model").loc[[MODELS[k] for k in MODELS],
                                                                  ["accuracy", "precision", "recall", "f1"]]
    md.append(t1.round(4).to_markdown() + "\n")

    f1p = pivot("f1")
    for pn in ["P2", "P3", "P4"]:
        t = metrics[metrics.prompt == pn].set_index("model").loc[[MODELS[k] for k in MODELS],
                                                                   ["accuracy", "precision", "recall", "f1"]]
        base = t1.loc[t.index]
        arrow = lambda a, b: "↑" if a > b else ("↓" if a < b else "=")
        out = t.copy().astype(object)
        for c in t.columns:
            out[c] = [f"{v:.4f} {arrow(v, b)}" for v, b in zip(t[c], base[c])]
        md.append(f"## {pn} vs P1 (arrows relative to P1)\n")
        md.append(out.to_markdown() + "\n")

    md.append("## Best prompt per model (Macro F1, gain vs P1)\n")
    best = []
    for mdl in f1p.index:
        s = f1p.loc[mdl]
        bp = s.idxmax()
        best.append(dict(model=mdl, P1=s["P1"], best_prompt=bp, best_F1=s[bp], gain=s[bp] - s["P1"]))
    md.append(pd.DataFrame(best).round(4).to_markdown(index=False) + "\n")

    md.append("## Macro F1 by model and prompt (open-source)\n")
    md.append(f1p.round(4).to_markdown() + "\n")
    md.append("## Macro F1 by model and prompt (proprietary, from the original paper)\n")
    md.append(pd.DataFrame(API_F1).T.to_markdown() + "\n")

    md.append("## Incomplete JSON entries (missing/short results) per model and prompt\n")
    md.append(pivot("incomplete_entries").to_markdown() + "\n")

    md.append("## Mann-Whitney U (two-sided): Vx0 vs VxA QM scores\n")
    md.append(f"Ground-truth scores (reference): {json.dumps(gt_ref, default=float)}\n")
    md.append(mwdf[["model", "prompt", "n_Vx0", "n_VxA", "median_Vx0", "median_VxA", "U", "p", "AUC"]]
              .round(4).to_markdown(index=False) + "\n")
    md.append("## Mann-Whitney U (secondary): non-vulnerable vs vulnerable per vul_functions.json\n")
    md.append(mwdf[["model", "prompt", "n_nonvul", "n_vul", "median_nonvul", "median_vul", "U_all", "p_all", "AUC_all"]]
              .round(4).to_markdown(index=False) + "\n")
    (OUT / "tables.md").write_text("\n".join(md), encoding="utf-8")

    # ---------- figures ----------
    # heatmaps of per-practice macro F1 (one per prompt)
    names = [MODELS[k] for k in MODELS]
    for pn in PROMPTS:
        mat = np.array([[pracs[(pracs.model == mdl) & (pracs.prompt == pn) & (pracs.practice == i)]["f1"].iloc[0]
                         for i in range(1, 17)] for mdl in names])
        fig, ax = plt.subplots(figsize=(9, 3.2))
        im = ax.imshow(mat, vmin=0, vmax=1, cmap="YlGnBu", aspect="auto")
        ax.set_xticks(range(16)); ax.set_xticklabels(range(1, 17))
        ax.set_yticks(range(len(names))); ax.set_yticklabels(names)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                ax.text(j, i, f"{mat[i, j]:.2f}", ha="center", va="center", fontsize=6,
                        color="white" if mat[i, j] > 0.6 else "black")
        ax.set_xlabel("Practice ID"); ax.set_title(f"Macro F1 per practice ({pn})")
        fig.colorbar(im, ax=ax, label="Macro F1")
        fig.tight_layout(); fig.savefig(OUT / f"heatmap_{pn}.png", dpi=200); fig.savefig(OUT / f"heatmap_{pn}.pdf"); plt.close(fig)

    # boxplots of QM scores, Vx0 vs VxA
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.6), sharey=True)
    for ax, pn in zip(axes, PROMPTS):
        for k, mdl in enumerate(names):
            d = scores[(scores.model == mdl) & (scores.prompt == pn)]
            for off, ver, col in [(-0.18, "Vx0", "#4C78A8"), (0.18, "VxA", "#E45756")]:
                v = d[d.version == ver]["score"].values
                bp = ax.boxplot(v, positions=[k + off], widths=0.3, patch_artist=True,
                                medianprops=dict(color="black"), flierprops=dict(markersize=3))
                bp["boxes"][0].set_facecolor(col)
        ax.set_xticks(range(len(names))); ax.set_xticklabels(range(1, len(names) + 1))
        ax.set_title(pn); ax.set_xlabel("Model ID")
    axes[0].set_ylabel("Trustworthiness score (QM)")
    axes[-1].legend(handles=[plt.Rectangle((0, 0), 1, 1, color="#4C78A8"), plt.Rectangle((0, 0), 1, 1, color="#E45756")],
                    labels=["Secure (Vx0)", "Vulnerable (VxA)"], loc="upper right", fontsize=7)
    fig.suptitle("Model IDs: " + "; ".join(f"({i+1}) {n}" for i, n in enumerate(names)), fontsize=7, y=0.02)
    fig.tight_layout(rect=(0, 0.04, 1, 1)); fig.savefig(OUT / "boxplots_scores.png", dpi=200); fig.savefig(OUT / "boxplots_scores.pdf"); plt.close(fig)

    print((OUT / "tables.md").read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
