"""Embed the saved predictions with InPCA and run every control. Reads runs/*.npz and logs/*.jsonl,
writes results/summary.json and the small arrays that scripts/plot.py draws.

    PYTHONPATH=src python scripts/analyze.py            # about 15 minutes on 4 CPU threads

Hypothesis numbers (H1, C-a1, ...) refer to PREDICTIONS.md.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

import train
from trainmanifold import geometry as g

ROOT = train.ROOT
RES = f"{ROOT}/results"
C = 10
rng = np.random.default_rng(0)
S = {}                                         # everything that goes into summary.json


def load(grid_name, probe):
    """Probabilities (models, N, C) on a probe, and one metadata row per model."""
    P, meta = [], []
    for r, c in enumerate(train.grid(grid_name)):
        name = train.run_name(c)
        z = np.load(f"{ROOT}/runs/{name}.npz")
        logs = [json.loads(line) for line in open(f"{ROOT}/logs/{name}.jsonl")][1:]
        P.append(g.softmax(z[f"logits_{probe}"]))
        variant = "base" if c["wd"] == 0 and c["lr"] == train.BASE_LR[c["opt"]] else "wd" if c["wd"] else "lowlr"
        meta += [dict(run=r, arch=c["arch"], opt=c["opt"], seed=c["seed"], variant=variant, step=int(s),
                      train_err=rec["train_err"], test_err=rec["test_err"]) for s, rec in zip(z["steps"], logs)]
    return np.concatenate(P), {k: np.array([m[k] for m in meta]) for k in meta[0]}


def es(D, dims=(1, 2, 3, 5, 10, 25, 50)):
    """Explained stress at a few dimensions, and the eigenvalues."""
    lam = g.inpca(D)["lam"]
    e = g.explained_stress(lam)
    return {str(d): float(e[d - 1]) for d in dims if d <= len(lam)}, lam


def es3(D):
    lam = np.linalg.eigvalsh(-0.5 * (D - D.mean(0) - D.mean(1, keepdims=True) + D.mean()))
    lam2 = np.sort(lam ** 2)[::-1]
    return float(1 - np.sqrt(lam2[3:].sum() / lam2.sum()))


def bootstrap_runs(D, run, B=200):
    """Percentile interval for ES3, resampling whole runs (all checkpoints of a network together)."""
    ids = np.unique(run)
    where = {r: np.nonzero(run == r)[0] for r in ids}
    vals = []
    for _ in range(B):
        ix = np.concatenate([where[r] for r in rng.choice(ids, len(ids))])
        vals.append(es3(D[np.ix_(ix, ix)]))
    return [float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))]


def sub(D, mask):
    return D[np.ix_(mask, mask)]


def tick(msg, t=[time.time()]):
    print(f"[{time.time() - t[0]:6.0f}s] {msg}", flush=True)


# ---------------------------------------------------------------- training summary
def training_table():
    rows, seconds = {}, 0.0
    for c in train.grid("all"):
        logs = [json.loads(line) for line in open(f"{ROOT}/logs/{train.run_name(c)}.jsonl")]
        seconds += logs[-1]["seconds"]
        if c in train.grid("core"):
            rows.setdefault(f"{c['arch']}/{c['opt']}", []).append((logs[-1]["train_err"], logs[-1]["test_err"]))
    S["training"] = dict(
        total_run_seconds=seconds, runs=len(train.grid("all")),
        final_error_core={k: dict(train_median=float(np.median([a for a, _ in v])), train_max=float(max(a for a, _ in v)),
                                  test_median=float(np.median([b for _, b in v])), test_min=float(min(b for _, b in v)),
                                  test_max=float(max(b for _, b in v))) for k, v in rows.items()})


# ---------------------------------------------------------------- claim 1 and its controls
def embed(probe, y):
    """Core + variant runs on one probe. Returns what later steps reuse."""
    P, meta = load("core", probe)
    Pv, mv = load("variants", probe)
    mv["run"] += 48
    P, meta = np.concatenate([P, Pv]), {k: np.concatenate([meta[k], mv[k]]) for k in meta}
    half = np.arange(P.shape[1]) % 2 == 0                  # two disjoint, class-balanced halves of the probe
    DA, DB = g.distance(P[:, half]), g.distance(P[:, ~half])
    D = (DA + DB) / 2                                      # exactly the distance on the full probe
    core = meta["run"] < 48
    out = S.setdefault(probe, {})
    out["models_core"], out["models_core_plus_variants"] = int(core.sum()), len(D)
    out["es_core"], lam = es(sub(D, core))
    out["es3_core_ci95"] = bootstrap_runs(sub(D, core), meta["run"][core])
    out["top3_eigenvalue_signs"] = np.sign(lam[:3]).tolist()
    out["negative_fraction_of_squared_spectrum"] = float((lam[lam < 0] ** 2).sum() / (lam ** 2).sum())
    out["es_core_plus_variants"], _ = es(D)
    out["es3_per_seed"] = [es3(sub(D, core & (meta["seed"] == s))) for s in range(6)]                  # S-m
    out["es3_per_arch"] = {a: es3(sub(D, core & (meta["arch"] == a))) for a in train.ARCH_NAMES}       # H2c
    out["es3_per_opt"] = {o: es3(sub(D, core & (meta["opt"] == o))) for o in train.OPTS}
    # C-c: a different evaluation subset
    iu = np.triu_indices(int(core.sum()), 1)
    ea, eb = g.inpca(sub(DA, core)), g.inpca(sub(DB, core))
    out["halves"] = dict(es3_a=float(g.explained_stress(ea["lam"])[2]), es3_b=float(g.explained_stress(eb["lam"])[2]),
                         pearson_r_distances=float(np.corrcoef(sub(DA, core)[iu], sub(DB, core)[iu])[0, 1]),
                         abs_corr_top3_coordinates=[abs(float(np.corrcoef(ea["X"][:, k], eb["X"][:, k])[0, 1])) for k in range(3)])
    # H2b: leave one architecture out, project it in with Eq. 9
    Dc, arch = sub(D, core), meta["arch"][core]
    full = g.inpca(Dc)
    out["leave_one_arch_out"] = {}
    for a in train.ARCH_NAMES:
        held = arch == a
        fit = g.inpca(sub(Dc, ~held))
        Xh = g.project(fit, Dc[np.ix_(held, ~held)], 3)
        out["leave_one_arch_out"][a] = dict(
            held_out=float(g.explained_pairwise_distance(sub(Dc, held), Xh, fit["lam"])),
            in_fit=float(g.explained_pairwise_distance(sub(Dc, held), full["X"][held, :3], full["lam"])))
    # ignorance, truth and the geodesic between them, projected into the core embedding
    Pc = P[core]
    P0, Pt = np.full((1, len(y), C), 1 / C), g.one_hot(y, C)[None]
    geo = np.stack([g.geodesic(P0[0], Pt[0], a) for a in np.linspace(0, 1, 21)])
    d0, dt = g.distance(Pc, P0)[:, 0], g.distance(Pc, Pt)[:, 0]
    out["explained_pairwise_distance_core_3d"] = float(g.explained_pairwise_distance(Dc, full["X"][:, :3], full["lam"]))
    np.savez_compressed(f"{RES}/embedding_core_{probe}.npz", X=full["X"][:, :6].astype(np.float32), lam=full["lam"],
                        X_geodesic=g.project(full, g.distance(geo, Pc), 6), D_geodesic=g.distance(geo, Pc).astype(np.float32),
                        d_ignorance=d0, d_truth=dt,
                        progress=g.progress(Pc, y), **{k: v[core] for k, v in meta.items()})
    np.savez_compressed(f"{RES}/distance_core_{probe}.npz", upper=Dc[iu].astype(np.float32), m=len(Dc))
    tick(f"embedded {probe} probe: ES3 core {out['es_core']['3']:.3f}")
    return P, meta, D


def nulls(Pc, y, step, out, spectra_file=None, runs=48):
    """C-a1..3 on the train probe: how low-dimensional is structureless data with the same entropy?
    Pc: models (m, N, C); step: the training step of each model; results are written into `out`."""
    m, N, _ = Pc.shape
    spectra = {}
    # C-a1: permute the class entries of every probability vector independently
    P1 = np.take_along_axis(Pc, rng.random(Pc.shape).argsort(-1), -1)
    out["class_permuted"], spectra["class_permuted"] = es(g.distance(P1))
    del P1
    # C-a2: keep the true-class probability (moved to column 0), permute the nine others
    keys = rng.random(Pc.shape)
    keys[:, np.arange(N), y] = -1
    P2 = np.take_along_axis(Pc, keys.argsort(-1), -1)
    assert np.allclose(P2[..., 0], Pc[:, np.arange(N), y])
    out["wrong_classes_permuted"], spectra["wrong_classes_permuted"] = es(g.distance(P2))
    del P2, keys
    # C-a3: independent random walks in logit space, scaled to the real mean entropy at each checkpoint
    entropy = lambda P: float(-(P * np.log(np.maximum(P, g.TINY))).sum(-1).mean())
    steps = np.unique(step)
    P3 = np.empty((runs, len(steps), N, C))
    walk = np.zeros((runs, N, C))
    for k, s in enumerate(steps):
        walk += rng.standard_normal(walk.shape)
        unit, target = walk / np.sqrt(k + 1), entropy(Pc[step == s])
        lo, hi = 0.0, 1e4
        for _ in range(60):                                 # entropy falls as the logit scale grows
            mid = (lo + hi) / 2
            lo, hi = (mid, hi) if entropy(g.softmax(mid * unit)) > target else (lo, mid)
        P3[:, k] = g.softmax(hi * unit)
    D3 = g.distance(P3.reshape(-1, N, C))
    out["random_walks"], spectra["random_walks"] = es(D3)
    out["random_walk_single_mean_es3"] = float(np.mean([es3(D3[i * len(steps):(i + 1) * len(steps), i * len(steps):(i + 1) * len(steps)])
                                                        for i in range(runs)]))
    if spectra_file:
        np.savez_compressed(spectra_file, **{k: v[:200] for k, v in spectra.items()})
    tick(f"nulls: {[round(out[k]['3'], 3) for k in ('class_permuted', 'wrong_classes_permuted', 'random_walks')]}")


def sensitivity(Pc):
    """S-N (number of probe samples) and S-D (distance definition), core grid, train probe."""
    N = Pc.shape[1]
    S["sensitivity_n"] = {str(n): [es3(g.distance(Pc[:, rng.choice(N, n, replace=False)])) for _ in range(5)]
                          for n in (10, 30, 100, 300, 1000)}
    tick("sensitivity to N done")
    S["sensitivity_distance"] = {}
    for kind in g.KINDS:
        e, lam = es(g.distance(Pc, kind=kind))
        S["sensitivity_distance"][kind] = dict(es=e, negative_eigenvalues_in_top10=int((lam[:10] < 0).sum()))
    tick("sensitivity to distance done")


# ---------------------------------------------------------------- claim 2
def pair_means(Dt, a, o, sd, ix):
    """Mean trajectory distance per kind of pair, for a list of core-run indices (with repeats).
    Dt: (runs + 1, runs + 1), the last row being the geodesic; a, o, sd: arch, optimiser, seed per core run."""
    A, O, I = a[ix], o[ix], np.asarray(ix)
    d = Dt[np.ix_(ix, ix)]
    diff = (I[:, None] != I[None]) & np.triu(np.ones((len(ix), len(ix)), bool), 1)
    same_a, same_o = A[:, None] == A[None], O[:, None] == O[None]
    pick = lambda mask: float(np.nanmean(d[mask & diff]))
    conv = np.isin(A, ("allcnn", "resnet"))
    out = dict(seed=pick(same_a & same_o), optimiser=pick(same_a & ~same_o), architecture=pick(~same_a & same_o),
               vit_vs_conv=pick(same_o & (((A[:, None] == "vit") & conv[None]) | (conv[:, None] & (A[None] == "vit")))),
               geodesic=float(np.nanmean(Dt[ix, -1])))
    out["architecture_over_geodesic"] = out["architecture"] / out["geodesic"]
    out["architecture_over_seed"] = out["architecture"] / out["seed"]
    out["optimiser_over_seed"] = out["optimiser"] / out["seed"]
    return out


def seed_bootstrap(Dt, a, o, sd, keep, B=1000):
    """Point estimates and percentile intervals, resampling seeds (all configurations of a seed together)."""
    point = pair_means(Dt, a, o, sd, np.nonzero(keep)[0])
    boots = [pair_means(Dt, a, o, sd, np.concatenate([np.nonzero(keep & (sd == q))[0] for q in rng.choice(6, 6)])) for _ in range(B)]
    return {k: dict(mean=v, ci95=[float(np.nanpercentile([b[k] for b in boots], 2.5)),
                                  float(np.nanpercentile([b[k] for b in boots], 97.5))]) for k, v in point.items()}


def progress_and_trajectories(P, meta, y):
    """H2a, H3, H4 on the train probe (core + variants). Uses every second probe sample for Eq. 5."""
    s = g.progress(P, y)
    P0, Pt = np.full((1, len(y), C), 1 / C), g.one_hot(y, C)[None]
    d0, dt = g.distance(P, P0)[:, 0], g.distance(P, Pt)[:, 0]
    runs = np.unique(meta["run"])
    core_runs = runs[runs < 48]
    first = np.array([np.nonzero(meta["run"] == r)[0][0] for r in runs])
    last = np.array([np.nonzero(meta["run"] == r)[0][-1] for r in runs])
    mono = []
    for r in core_runs:
        i = np.nonzero((meta["run"] == r) & (meta["step"] >= 10))[0]
        mono.append(np.mean(np.diff(s[i]) >= 0))
    trained = meta["train_err"][last[:48]] < 0.05
    S["progress"] = dict(
        nondecreasing_fraction_after_step10=dict(mean=float(np.mean(mono)), min_run=float(np.min(mono))),
        start_distance_to_ignorance=dict(max=float(d0[first[:48]].max()), median=float(np.median(d0[first[:48]]))),
        ignorance_to_truth=float(np.log(C) / 2),
        final_progress_core=dict(min=float(s[last[:48]].min()), median=float(np.median(s[last[:48]]))),
        runs_below_5pct_train_error=int(trained.sum()),
        final_progress_of_those=dict(min=float(s[last[:48]][trained].min()) if trained.any() else None),
        final_distance_to_truth_core=dict(median=float(np.median(dt[last[:48]])), max=float(dt[last[:48]].max())),
        spearman_progress_vs_error=float(np.corrcoef(np.argsort(np.argsort(s[meta["run"] < 48])),
                                                     np.argsort(np.argsort(-meta["train_err"][meta["run"] < 48])))[0, 1]))
    # Eq. 5: resample every run at equal progress, plus the geodesic itself as one more "run"
    grid = np.linspace(0.05, 0.95, 19)
    h = np.arange(len(y)) % 2 == 0
    R = np.stack([g.resample_by_progress(P[meta["run"] == r][:, h], s[meta["run"] == r], grid) for r in runs]
                 + [np.stack([g.geodesic(P0[0, h], Pt[0, h], a) for a in grid])])
    reach = np.array([[s[first[i]] <= a <= s[meta["run"] == r].max() for a in grid] for i, r in enumerate(runs)]
                     + [[True] * len(grid)])
    Dg = np.stack([g.distance(R[:, k]) for k in range(len(grid))])                     # (G, runs+1, runs+1)
    ok = reach.T[:, :, None] & reach.T[:, None, :]                                     # both runs reached this progress
    Dt = np.where(ok.any(0), (Dg * ok).sum(0) / np.maximum(ok.sum(0), 1), np.nan)
    rm = {k: np.array([meta[k][f] for f in first]) for k in ("arch", "opt", "seed", "variant")}
    np.savez_compressed(f"{RES}/trajectory_distance.npz", D=Dt, grid=grid, reach=reach, **rm)

    nc, geo = 48, len(runs)
    a, o, sd = rm["arch"][:nc], rm["opt"][:nc], rm["seed"][:nc]
    S["trajectory_distance"] = seed_bootstrap(Dt, a, o, sd, np.ones(nc, bool))
    point = {k: v["mean"] for k, v in S["trajectory_distance"].items()}
    S["trajectory_distance"]["pairs_never_at_equal_progress"] = int(np.isnan(Dt[:nc, :nc]).sum() // 2)
    S["trajectory_distance"]["per_arch_to_geodesic"] = {x: float(np.nanmean(Dt[:nc, geo][a == x])) for x in train.ARCH_NAMES}
    S["trajectory_distance"]["arch_by_arch"] = {
        x: {z: float(np.nanmean(Dt[:nc, :nc][np.ix_(a == x, a == z)][~np.eye(12, dtype=bool) if x == z else np.ones((12, 12), bool)]))
            for z in train.ARCH_NAMES} for x in train.ARCH_NAMES}
    # variants (2 seeds each: provisional): distance from a variant run to the base runs of the same arch and optimiser
    var = {}
    for v in ("lowlr", "wd"):
        vals = [np.nanmean(Dt[i, :nc][(a == rm["arch"][i]) & (o == rm["opt"][i])]) for i in range(nc, geo) if rm["variant"][i] == v]
        var[v] = float(np.mean(vals))
    S["trajectory_distance"]["variant_to_base_same_arch_opt"] = var
    tick(f"trajectories: { {k: round(v, 4) for k, v in point.items()} }")


def shuffled(y_shuf, y_test):
    """C-b: networks trained on uniformly random labels."""
    out = S.setdefault("shuffled_labels", {})
    for probe, y in (("train", y_shuf), ("test", y_test)):
        P, meta = load("shuffled", probe)
        out[f"es_{probe}"], _ = es(g.distance(P))
        if probe == "train":
            last = np.array([np.nonzero(meta["run"] == r)[0][-1] for r in np.unique(meta["run"])])
            out["final_train_error_on_random_labels"] = dict(median=float(np.median(meta["train_err"][last])),
                                                             min=float(meta["train_err"][last].min()),
                                                             max=float(meta["train_err"][last].max()))
            out["final_progress_to_random_labels"] = dict(median=float(np.median(g.progress(P[last], y))))
    tick("shuffled-label control done")


def posthoc(y):
    """NOT in PREDICTIONS.md; added after seeing the results. Some early checkpoints (mostly ResNet with SGD)
    have eval-mode losses in the tens or hundreds. The paper calls models with d_B(P, truth) > 2 "away from
    the main manifold" (Fig. 4); here they are dropped and the main numbers and controls are recomputed."""
    out = S.setdefault("posthoc_without_models_farther_than_2_from_truth", {})
    z = np.load(f"{RES}/embedding_core_train.npz")
    keep = z["d_truth"] <= 2
    out["models_kept"], out["models_dropped"] = int(keep.sum()), int((~keep).sum())
    out["dropped_by_config"] = {f"{a}/{o}": int((~keep & (z["arch"] == a) & (z["opt"] == o)).sum())
                                for a in train.ARCH_NAMES for o in train.OPTS}
    out["largest_distance_to_truth"] = float(z["d_truth"].max())
    for probe in ("train", "test"):
        P, meta = load("core", probe)
        D = g.distance(P[keep])
        out[f"es_{probe}"], _ = es(D)
        out[f"es3_{probe}_ci95"] = bootstrap_runs(D, meta["run"][keep])
        out[f"es3_{probe}_per_seed"] = [es3(sub(D, meta["seed"][keep] == q)) for q in range(6)]
        out[f"es3_{probe}_per_arch"] = {a: es3(sub(D, meta["arch"][keep] == a)) for a in train.ARCH_NAMES}
        if probe == "train":
            nulls(P[keep], y, meta["step"][keep], out.setdefault("nulls", {}))
        del P, D
    t = np.load(f"{RES}/trajectory_distance.npz")
    a, o, sd = t["arch"][:48], t["opt"][:48], t["seed"][:48]
    S["posthoc_trajectory_distance_without_resnet"] = seed_bootstrap(t["D"], a, o, sd, a != "resnet")
    tick("post-hoc analysis done")


if __name__ == "__main__":
    import sys
    if "--posthoc-only" in sys.argv:                     # reuse the saved summary; adds the post-hoc section only
        S.update(json.load(open(f"{RES}/summary.json")))
        posthoc(np.load(f"{RES}/probe.npz")["y_train"])
        json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
        sys.exit()
    probe = np.load(f"{RES}/probe.npz")
    training_table()
    P, meta, D = embed("train", probe["y_train"])
    core = meta["run"] < 48
    progress_and_trajectories(P, meta, probe["y_train"])
    Pc, mc = P[core], {k: v[core] for k, v in meta.items()}
    del P, D
    nulls(Pc, probe["y_train"], mc["step"], S.setdefault("nulls", {}), f"{RES}/null_spectra.npz")
    sensitivity(Pc)
    del Pc
    embed("test", probe["y_test"])
    shuffled(probe["y_train_shuffled"], probe["y_test"])
    posthoc(probe["y_train"])
    json.dump(S, open(f"{RES}/summary.json", "w"), indent=1)
    tick("wrote results/summary.json")
