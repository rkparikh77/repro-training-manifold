"""Review re-analysis (post hoc, added in an independent review; see the addendum in PREDICTIONS.md).

    PYTHONPATH=src python scripts/reanalyze.py              # committed arrays only, about 30 minutes on one core
    PYTHONPATH=src python scripts/reanalyze.py --sections exclusions,variants   # the parts without a bootstrap: seconds
    PYTHONPATH=src python scripts/reanalyze.py --with-runs  # rebuilds the two derived distance matrices from runs/*.npz

Writes results/reanalysis.json. Needs numpy only (no torch). Parts:
  exclusions   ES3 under every checkpoint-exclusion rule that was tried, all shown
  intervals    bootstrap over runs: within architecture x optimiser cell, unstratified, by seed block;
               and leave-one-run-out
  ordering     seed < optimiser < architecture trajectory distance, with label-permutation tests
  variants     the same numbers for (a) distances in the authors' numeric convention (float32, -log(0) -> 100)
               and (b) control C-a4: sample identity shuffled within class, separately for every run
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np

from trainmanifold import geometry as g

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RES = f"{ROOT}/results"
LR = {"sgdn": "0.1", "adam": "0.001"}
B = 1000


def es3(D):
    """Explained stress (Eq. 8) of the top three InPCA dimensions; same number as geometry.explained_stress."""
    lam2 = np.sort(np.linalg.eigvalsh(-0.5 * (D - D.mean(0) - D.mean(1, keepdims=True) + D.mean())) ** 2)[::-1]
    return float(1 - np.sqrt(lam2[3:].sum() / lam2.sum()))


def square(path):
    z = np.load(path)
    m = int(z["m"])
    D = np.zeros((m, m))
    D[np.triu_indices(m, 1)] = z["upper"]
    return D + D.T


def sub(D, ix):
    return D[np.ix_(ix, ix)]


def exclusion_rules(meta):
    """name -> boolean mask of checkpoints kept. Every rule that was tried is listed here."""
    step, dt, arch = meta["step"], meta["d_truth"], meta["arch"]
    final_err = {r: meta["train_err"][(meta["run"] == r) & (step == step.max())][0] for r in np.unique(meta["run"])}
    err = np.array([final_err[r] for r in meta["run"]])
    rules = {"none (pre-registered)": np.ones(len(step), bool)}
    for t in (5, 3, 2, 1.5):
        rules[f"d_truth <= {t:g}" + (" (the named post hoc rule)" if t == 2 else "")] = dt <= t
    rules["steps 2 to 12 dropped (before the first quarter epoch here)"] = (step < 2) | (step > 12)
    rules["steps 2 to 25 dropped"] = (step < 2) | (step > 25)
    rules["steps 2 to 40 dropped"] = (step < 2) | (step > 40)
    rules["steps 2 to 62 dropped (authors' batch-200 schedule records 0, 1, 63, ...)"] = (step < 2) | (step > 62)
    rules["steps 1 to 62 dropped"] = (step < 1) | (step > 62)
    rules["steps 2 to 100 dropped"] = (step < 2) | (step > 100)
    rules["runs with final train error >= 10% dropped (as in the authors' project(); here exactly the 12 ViT runs)"] = err < 0.10
    rules["no ResNet runs"] = arch != "resnet"
    return rules


def intervals(D, meta, keep, rng):
    """Point estimate and bootstrap intervals for ES3 over the models in `keep`, resampling whole runs."""
    run = meta["run"]
    where = {r: np.nonzero(keep & (run == r))[0] for r in np.unique(run)}
    first = {r: np.nonzero(run == r)[0][0] for r in where}
    cell = {r: (meta["arch"][first[r]], meta["opt"][first[r]]) for r in where}
    seed = {r: int(meta["seed"][first[r]]) for r in where}
    runs = np.array(sorted(where))
    cells = sorted(set(cell.values()))
    val = lambda rs: es3(sub(D, np.concatenate([where[r] for r in rs])))
    pct = lambda v: [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    strat = [val(np.concatenate([rng.choice([r for r in runs if cell[r] == c], 6) for c in cells])) for _ in range(B)]
    plain = [val(rng.choice(runs, len(runs))) for _ in range(B)]
    block = [val(np.concatenate([[r for r in runs if seed[r] == s] for s in rng.choice(6, 6)])) for _ in range(B)]
    loo = [val(runs[runs != r]) for r in runs]
    return dict(es3=es3(sub(D, np.nonzero(keep)[0])), models=int(keep.sum()),
                ci95_runs_within_cell=pct(strat), ci95_runs_unstratified=pct(plain), ci95_seed_blocks=pct(block),
                leave_one_run_out=[float(min(loo)), float(max(loo))])


def ordering(rng, n_perm=10000):
    """Trajectory distance (Eq. 5) by kind of pair, for three sets of core runs, with permutation tests.
    Pairs of runs with the same seed are left out of every group: they share the minibatch order, and
    with the same architecture also the initial weights."""
    t = np.load(f"{RES}/trajectory_distance.npz")
    e = np.load(f"{RES}/embedding_core_train.npz")
    Dt, a, o, s = t["D"][:48, :48], t["arch"][:48], t["opt"][:48], t["seed"][:48]
    final_err = e["train_err"][e["step"] == e["step"].max()]                 # one per core run, in run order
    iu = np.triu(np.ones((48, 48), bool), 1) & (s[:, None] != s[None]) & ~np.isnan(Dt)

    def stats(ix, a, o):
        m = iu & ix[:, None] & ix[None]
        sa, so = a[:, None] == a[None], o[:, None] == o[None]
        return dict(seed=Dt[m & sa & so].mean(), optimiser=Dt[m & sa & ~so].mean(), architecture=Dt[m & ~sa & so].mean())

    def shuffle_within(labels, strata, ix):
        out = labels.copy()
        for v in np.unique(strata):
            j = np.nonzero(ix & (strata == v))[0]
            out[j] = labels[rng.permutation(j)]
        return out

    out = {}
    for name, ix in (("all 48 core runs", np.ones(48, bool)), ("runs ending below 5% train error", final_err < 0.05),
                     ("without ViT", a != "vit")):
        p = stats(ix, a, o)
        d_opt, d_arch = p["optimiser"] - p["seed"], p["architecture"] - p["seed"]
        # H0 optimiser: runs of one architecture are exchangeable; H0 architecture: runs of one optimiser are
        perm_opt = [(lambda q: q["optimiser"] - q["seed"])(stats(ix, a, shuffle_within(o, a, ix))) for _ in range(n_perm)]
        perm_arch = [(lambda q: q["architecture"] - q["seed"])(stats(ix, shuffle_within(a, o, ix), o)) for _ in range(n_perm)]
        boots = []
        for _ in range(B):                                                    # seed-block bootstrap of the two ratios
            w = np.bincount(rng.choice(6, 6), minlength=6)[s]
            ww = (w[:, None] * w[None]) * (iu & ix[:, None] & ix[None])
            sa, so = a[:, None] == a[None], o[:, None] == o[None]
            mean = lambda k: (Dt * ww)[k & (ww > 0)].sum() / ww[k].sum()
            boots.append((mean(sa & ~so) / mean(sa & so), mean(~sa & so) / mean(sa & so)))
        boots = np.array(boots)
        out[name] = dict(
            runs=int(ix.sum()), **{k: float(v) for k, v in p.items()},
            optimiser_over_seed=dict(ratio=float(p["optimiser"] / p["seed"]), ci95_seed_blocks=np.percentile(boots[:, 0], [2.5, 97.5]).tolist(),
                                     permutation_p_one_sided=float((1 + np.sum(np.array(perm_opt) >= d_opt)) / (n_perm + 1))),
            architecture_over_seed=dict(ratio=float(p["architecture"] / p["seed"]), ci95_seed_blocks=np.percentile(boots[:, 1], [2.5, 97.5]).tolist(),
                                        permutation_p_one_sided=float((1 + np.sum(np.array(perm_arch) >= d_arch)) / (n_perm + 1))))
    return out


def load_probabilities(meta, dtype=np.float64):
    """Train-probe probabilities of the 48 core runs from runs/ (not committed), in the order of `meta`."""
    P = []
    for r in np.unique(meta["run"]):
        i = np.nonzero(meta["run"] == r)[0][0]
        name = f"{meta['arch'][i]}_{meta['opt'][i]}_lr{LR[str(meta['opt'][i])]}_wd0_s{meta['seed'][i]}"
        z = np.load(f"{ROOT}/runs/{name}.npz")["logits_train"].astype(dtype)
        z = z - z.max(-1, keepdims=True)
        P.append(np.exp(z - np.log(np.exp(z).sum(-1, keepdims=True))))       # exp(log_softmax), as the authors store it
    return np.concatenate(P)


def authors_convention_distance(P32):
    """dbhat in the authors' utils/distance.py: float32 throughout, -log(0) = inf replaced by 100, negatives by 0."""
    s = np.sqrt(P32)
    D = np.zeros((len(s), len(s)))
    with np.errstate(divide="ignore"):
        for n in range(s.shape[1]):
            w = -np.log(s[:, n] @ s[:, n].T)
            w[np.isinf(w)] = 100
            w[w < 0] = 0
            D += w
    return D / s.shape[1]


def build_from_runs(D, meta, rng):
    """The two distance matrices that need the saved logits; they are then committed in results/."""
    iu = np.triu_indices(len(D), 1)
    Da = authors_convention_distance(load_probabilities(meta, np.float32))
    np.savez_compressed(f"{RES}/distance_core_train_authors_convention.npz", upper=Da[iu].astype(np.float32), m=len(Da))
    # C-a4: one within-class permutation of the probe samples per run, the same for all its checkpoints
    P, y = load_probabilities(meta), np.load(f"{RES}/probe.npz")["y_train"]
    for r in np.unique(meta["run"]):
        perm = np.arange(len(y))
        for c in range(10):
            j = np.nonzero(y == c)[0]
            perm[j] = rng.permutation(j)
        P[meta["run"] == r] = P[meta["run"] == r][:, perm]
    D4 = g.distance(P)
    same_run = meta["run"][:, None] == meta["run"][None]
    assert np.allclose(D4[same_run], D[same_run], atol=1e-4)                  # within-run geometry is untouched
    np.savez_compressed(f"{RES}/distance_core_train_ca4.npz", upper=D4[iu].astype(np.float32), m=len(D4))


def variants(D, meta):
    """Real distances against the authors' numeric convention and against control C-a4, on the same models."""
    near = np.nonzero(meta["d_truth"] <= 2)[0]
    run, step, a, o = meta["run"], meta["step"], meta["arch"], meta["opt"]
    ok = (meta["d_truth"] <= 2)[:, None] & (meta["d_truth"] <= 2)[None] & (run[:, None] != run[None]) & (step[:, None] == step[None])
    same_cfg = ok & (a[:, None] == a[None]) & (o[:, None] == o[None])
    out = {}
    for name, path in (("real", "distance_core_train"), ("authors_numeric_convention", "distance_core_train_authors_convention"),
                       ("control_sample_identity_shuffled_per_run", "distance_core_train_ca4")):
        M = square(f"{RES}/{path}.npz")
        spectrum = lambda ix: {str(d): float(g.explained_stress(g.inpca(sub(M, ix))["lam"])[d - 1]) for d in (1, 3, 5, 10, 25, 50)}
        out[name] = dict(es_all=spectrum(np.arange(len(M))), es_without_d_truth_above_2=spectrum(near), largest_distance=float(M.max()),
                         mean_distance_same_step_other_run=float(M[ok].mean()),
                         mean_distance_same_step_same_config_other_seed=float(M[same_cfg].mean()))
    return out


if __name__ == "__main__":
    out_path = f"{RES}/reanalysis.json"
    S = json.load(open(out_path)) if os.path.exists(out_path) else {}
    meta = dict(np.load(f"{RES}/embedding_core_train.npz"))
    Dtr, Dte = square(f"{RES}/distance_core_train.npz"), square(f"{RES}/distance_core_test.npz")
    if "--with-runs" in sys.argv:
        build_from_runs(Dtr, meta, np.random.default_rng(4))
        sys.exit()
    # --sections a,b recomputes only those; every section has its own generator, so the result is the same either way
    todo = sys.argv[sys.argv.index("--sections") + 1].split(",") if "--sections" in sys.argv else ["exclusions", "intervals", "ordering", "variants"]
    if "exclusions" in todo:
        S["exclusions"] = {k: dict(models=int(v.sum()), es3_train=es3(sub(Dtr, np.nonzero(v)[0])), es3_test=es3(sub(Dte, np.nonzero(v)[0])))
                           for k, v in exclusion_rules(meta).items()}
    if "intervals" in todo:
        rng, everything, near = np.random.default_rng(0), np.ones(len(Dtr), bool), meta["d_truth"] <= 2
        S["intervals"] = {f"{probe}, {name}": intervals(D, meta, keep, rng)
                          for probe, D in (("train", Dtr), ("test", Dte))
                          for name, keep in (("pre-registered", everything), ("post hoc d_truth <= 2", near))}
    if "ordering" in todo:
        S["ordering"] = ordering(np.random.default_rng(1))
    if "variants" in todo:
        S["variants"] = variants(Dtr, meta)
    json.dump(S, open(out_path, "w"), indent=1)
    print(json.dumps({k: S[k] for k in todo}, indent=1))
