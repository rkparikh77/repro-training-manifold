"""Draw every figure in REPORT.md from the committed files in results/ (no training needed).

    PYTHONPATH=src python scripts/plot.py
"""
from __future__ import annotations

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from trainmanifold import geometry as g

ROOT = os.environ.get("TM_ROOT", os.path.dirname(os.path.dirname(os.path.abspath(__file__))))  # TM_ROOT: write somewhere else
RES, FIG = f"{ROOT}/results", f"{ROOT}/figures"
COL = {"mlp": "#E69F00", "allcnn": "#0072B2", "resnet": "#009E73", "vit": "#CC79A7"}   # Okabe-Ito, colour-blind safe
NAME = {"mlp": "MLP", "allcnn": "AllCNN", "resnet": "ResNet", "vit": "ViT"}
MARK = {"sgdn": "o", "adam": "^"}
S = json.load(open(f"{RES}/summary.json"))
RA = json.load(open(f"{RES}/reanalysis.json"))            # review re-analysis: intervals within cell, control C-a4
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False, "savefig.dpi": 170})


def save(fig, name, rect=(0, 0, 1, 1)):
    os.makedirs(FIG, exist_ok=True)
    fig.tight_layout(rect=rect)
    fig.savefig(f"{FIG}/{name}.png")
    plt.close(fig)


def fig_embedding():
    """Top row: the pre-registered embedding of all core models (axes cropped to the bulk).
    Bottom row: post hoc, InPCA recomputed without the models farther than 2 from the truth."""
    z = np.load(f"{RES}/embedding_core_train.npz")
    keep = z["d_truth"] <= 2
    m = len(keep)
    D = np.zeros((m, m))
    D[np.triu_indices(m, 1)] = np.load(f"{RES}/distance_core_train.npz")["upper"]
    D += D.T
    e = g.inpca(D[np.ix_(keep, keep)])
    ph = S["posthoc_without_models_farther_than_2_from_truth"]
    panels = [(z["X"], z["lam"], z["X_geodesic"], np.ones(m, bool),
               f"all {m} models (pre-registered): explained stress of top 3 = {S['train']['es_core']['3']:.2f}"),
              (e["X"], e["lam"], g.project(e, z["D_geodesic"][:, keep].astype(float), 3), keep,
               f"post hoc, {int((~keep).sum())} far models dropped: explained stress of top 3 = {ph['es_train']['3']:.2f}")]
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    for row, (X, lam, G, sel, title) in enumerate(panels):
        kind = lambda k: f"PC{k + 1} ({'time' if lam[k] < 0 else 'space'}-like)"
        arch, opt, bulk = z["arch"][sel], z["opt"][sel], keep[sel]
        for col, (i, j) in enumerate(((0, 1), (0, 2))):
            ax = axes[row, col]
            for a in COL:
                for o in MARK:
                    q = (arch == a) & (opt == o)
                    ax.scatter(X[q, i], X[q, j], s=5, c=COL[a], marker=MARK[o], alpha=0.45, linewidths=0)
            lim = [(X[bulk, k].min(), X[bulk, k].max()) for k in (i, j)]       # crop to models within 2 of the truth
            pad = [0.08 * (hi - lo) for lo, hi in lim]
            ax.plot(G[:, i], G[:, j], "k-", lw=1.2)
            ax.plot(G[0, i], G[0, j], "ks", ms=6)
            ax.annotate("ignorance", (G[0, i], G[0, j]), textcoords="offset points", xytext=(6, 6))
            ax.set_xlim(lim[0][0] - pad[0], lim[0][1] + pad[0]); ax.set_ylim(lim[1][0] - pad[1], lim[1][1] + pad[1])
            ax.set_xlabel(kind(i)); ax.set_ylabel(kind(j))
            ax.set_title(title if col == 0 else "black line: geodesic from ignorance to truth", fontsize=8.5)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COL[a], label=NAME[a]) for a in COL]
    handles += [plt.Line2D([], [], marker=MARK[o], ls="", color="0.4", label={"sgdn": "SGD + Nesterov", "adam": "Adam"}[o]) for o in MARK]
    fig.legend(handles=handles, loc="lower center", ncol=6, frameon=False, fontsize=8)
    save(fig, "fig1_embedding", rect=(0, 0.04, 1, 1))


def fig_spectrum():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9, 3.6))
    nul = np.load(f"{RES}/null_spectra.npz")
    lam = np.load(f"{RES}/embedding_core_train.npz")["lam"]
    lam_te = np.load(f"{RES}/embedding_core_test.npz")["lam"]
    k = np.arange(1, 201)
    a.loglog(k, np.abs(lam[:200]), "-", color="0.2", lw=1, label="trained networks, train probe")
    neg = lam[:200] < 0
    a.loglog(k[neg], np.abs(lam[:200])[neg], "o", color="#D55E00", ms=3, label="negative (time-like)")
    labels = {"wrong_classes_permuted": ("wrong classes permuted (C-a2)", "#0072B2"),
              "random_walks": ("independent random walks (C-a3)", "#009E73"),
              "class_permuted": ("all classes permuted (C-a1)", "#CC79A7")}
    for key, (lab, c) in labels.items():
        a.loglog(k[:len(nul[key])], np.abs(nul[key]), "-", color=c, lw=1, label=lab)
    a.set_xlabel("eigenvalue rank"); a.set_ylabel("|eigenvalue| of W"); a.legend(frameon=False, fontsize=7)
    d = np.arange(1, 51)
    b.plot(d, g.explained_stress(lam)[:50], color="0.2", label="trained networks, train probe")
    b.plot(d, g.explained_stress(lam_te)[:50], color="0.2", ls="--", label="trained networks, test probe")
    for key, (lab, c) in labels.items():
        b.plot([1, 2, 3, 5, 10, 25, 50], [S["nulls"][key][str(q)] for q in (1, 2, 3, 5, 10, 25, 50)], "-o", ms=3, color=c, label=lab)
    b.axvline(3, color="0.8", lw=0.8, zorder=0)
    b.set_xscale("log"); b.set_ylim(0, 1); b.set_xlabel("embedding dimensions"); b.set_ylabel("explained stress (Eq. 8)")
    save(fig, "fig2_spectrum")


def fig_controls():
    fig, (a, b) = plt.subplots(1, 2, figsize=(10.5, 5.7), gridspec_kw=dict(width_ratios=[1.5, 1]))
    tr, te, sd, nu = S["train"], S["test"], S["sensitivity_distance"], S["nulls"]
    ph = S["posthoc_without_models_farther_than_2_from_truth"]
    ci = lambda key: RA["intervals"][key]["ci95_runs_within_cell"]
    c4 = RA["variants"]["control_sample_identity_shuffled_per_run"]
    rows = [("paper: CIFAR-10 train, 151,407 models", 0.76, None, "0.75"),
            ("paper: CIFAR-10 test", 0.63, None, "0.75"),
            ("ours: train probe, core grid (95% CI)", tr["es_core"]["3"], ci("train, pre-registered"), "0.2"),
            ("ours: test probe, core grid (95% CI)", te["es_core"]["3"], ci("test, pre-registered"), "0.2"),
            ("ours: train probe, core + variants", tr["es_core_plus_variants"]["3"], None, "0.2"),
            ("train probe, half A", tr["halves"]["es3_a"], None, "0.45"),
            ("train probe, half B", tr["halves"]["es3_b"], None, "0.45"),
            ("shuffled labels, train probe (C-b)", S["shuffled_labels"]["es_train"]["3"], None, "#E69F00"),
            ("independent random walks (C-a3)", nu["random_walks"]["3"], None, "#009E73"),
            ("sample identity shuffled per run (C-a4)", c4["es_all"]["3"], None, "#56B4E9"),
            ("wrong classes permuted (C-a2)", nu["wrong_classes_permuted"]["3"], None, "#0072B2"),
            ("all classes permuted (C-a1)", nu["class_permuted"]["3"], None, "#CC79A7"),
            ("post hoc: train probe, far models dropped (95% CI)", ph["es_train"]["3"], ci("train, post hoc d_truth <= 2"), "0.2"),
            ("post hoc: independent random walks", ph["nulls"]["random_walks"]["3"], None, "#009E73"),
            ("post hoc: sample identity shuffled per run", c4["es_without_d_truth_above_2"]["3"], None, "#56B4E9"),
            ("post hoc: wrong classes permuted", ph["nulls"]["wrong_classes_permuted"]["3"], None, "#0072B2"),
            ("post hoc: all classes permuted", ph["nulls"]["class_permuted"]["3"], None, "#CC79A7"),
            ("distance: symmetrised KL", sd["skl"]["es"]["3"], None, "0.6"),
            ("distance: mean per-sample Hellinger", sd["hellinger_mean"]["es"]["3"], None, "0.6"),
            ("distance: Euclidean on probabilities", sd["euclidean"]["es"]["3"], None, "0.6"),
            ("distance: Hellinger of the joint model", sd["hellinger_joint"]["es"]["3"], None, "0.6")]
    y = np.arange(len(rows))[::-1]
    a.barh(y, [r[1] for r in rows], color=[r[3] for r in rows], height=0.7)
    for yi, r in zip(y, rows):
        if r[2]:
            a.plot(r[2], [yi, yi], color="#D55E00", lw=2)
        a.text(max(r[1], r[2][1] if r[2] else 0) + 0.015, yi, f"{r[1]:.2f}", va="center", fontsize=8)
    a.plot(tr["es3_per_seed"], [y[2] + 0.42] * 6, "|", color="#D55E00", ms=5)
    a.set_yticks(y); a.set_yticklabels([r[0] for r in rows]); a.set_xlim(0, 1.08)
    a.set_xlabel("explained stress of the top 3 InPCA dimensions")
    ns = sorted(S["sensitivity_n"], key=int)
    for n in ns:
        b.plot([int(n)] * 5, S["sensitivity_n"][n], "o", color="0.5", ms=3)
    b.plot([int(n) for n in ns] + [2000], [np.mean(S["sensitivity_n"][n]) for n in ns] + [tr["es_core"]["3"]], "-", color="0.2")
    b.plot(2000, tr["es_core"]["3"], "o", color="0.2", ms=4)
    b.set_xscale("log"); b.set_ylim(0, 1); b.set_xlabel("probe samples N (5 random draws each)")
    b.set_ylabel("explained stress of top 3")
    save(fig, "fig3_controls")


def fig_progress():
    fig, (a, b) = plt.subplots(1, 2, figsize=(9.5, 3.8))
    z = np.load(f"{RES}/embedding_core_train.npz")
    for r in np.unique(z["run"]):
        m = z["run"] == r
        a.plot(z["step"][m] + 1, z["progress"][m], color=COL[z["arch"][m][0]], lw=0.8, alpha=0.7,
               ls="-" if z["opt"][m][0] == "sgdn" else "--")
    a.set_xscale("log"); a.set_xlabel("optimiser step + 1"); a.set_ylabel("progress (Eq. 4), train probe")
    a.legend(handles=[plt.Line2D([], [], color=COL[k], label=NAME[k]) for k in COL]
             + [plt.Line2D([], [], color="0.4", ls="-", label="SGD + Nesterov"), plt.Line2D([], [], color="0.4", ls="--", label="Adam")],
             frameon=False, fontsize=7)
    t = S["trajectory_distance"]
    keys = [("seed", "same config,\nother seed"), ("optimiser", "same arch,\nother optimiser"),
            ("architecture", "other arch,\nsame optimiser"), ("geodesic", "run to\ngeodesic")]
    x = np.arange(len(keys))
    b.bar(x, [t[k]["mean"] for k, _ in keys], color=["0.6", "0.6", "0.6", "0.2"], width=0.6)
    for xi, (k, _) in zip(x, keys):
        b.plot([xi, xi], t[k]["ci95"], color="#D55E00", lw=2)
        b.text(xi, t[k]["ci95"][1], f" {t[k]['mean']:.3f}", ha="center", va="bottom", fontsize=8)
    b.set_xticks(x); b.set_xticklabels([lab for _, lab in keys], fontsize=8)
    b.set_ylabel("mean Bhattacharyya distance\nat equal progress (Eq. 5)")
    save(fig, "fig4_progress_trajectories")


if __name__ == "__main__":
    fig_embedding(); fig_spectrum(); fig_controls(); fig_progress()
    print("wrote", sorted(os.listdir(FIG)))
