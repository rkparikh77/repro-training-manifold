"""The headline numbers in results/summary.json can be recomputed from the committed distance matrices."""
import json
import os

import numpy as np
import pytest

from trainmanifold import geometry as g

RES = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")


@pytest.mark.parametrize("probe", ["train", "test"])
def test_explained_stress_recomputed_from_committed_distances(probe):
    path = f"{RES}/distance_core_{probe}.npz"
    if not os.path.exists(path):
        pytest.skip("results not generated yet")
    z = np.load(path)
    m = int(z["m"])
    D = np.zeros((m, m))
    D[np.triu_indices(m, 1)] = z["upper"]
    D += D.T
    want = json.load(open(f"{RES}/summary.json"))[probe]["es_core"]
    got = g.explained_stress(g.inpca(D)["lam"])
    for d in ("1", "3", "10"):
        assert got[int(d) - 1] == pytest.approx(want[d], abs=1e-4)   # distances are stored in float32


# ---- review re-analysis (scripts/reanalyze.py, results/reanalysis.json) ----
import sys  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(RES), "scripts"))
import reanalyze as ra  # noqa: E402

RA = json.load(open(f"{RES}/reanalysis.json"))
META = dict(np.load(f"{RES}/embedding_core_train.npz"))
FIX = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "authors_reference.npz"))


def test_es3_shortcut_equals_explained_stress():
    D = ra.square(f"{RES}/distance_core_train.npz")[:300, :300]
    assert ra.es3(D) == pytest.approx(g.explained_stress(g.inpca(D)["lam"])[2], abs=1e-12)


def test_named_post_hoc_rule_is_mechanical_and_drops_only_early_checkpoints():
    keep = ra.exclusion_rules(META)["d_truth <= 2 (the named post hoc rule)"]
    assert (keep == (META["d_truth"] <= 2)).all() and (~keep).sum() == 88
    assert META["step"][~keep].max() == 27 and META["step"][~keep].min() == 1


def test_every_exclusion_row_recomputes():
    Dtr = ra.square(f"{RES}/distance_core_train.npz")
    rules = ra.exclusion_rules(META)
    assert set(rules) == set(RA["exclusions"])                       # no rule tried and left out of the table
    for name, keep in rules.items():
        assert ra.es3(ra.sub(Dtr, np.nonzero(keep)[0])) == pytest.approx(RA["exclusions"][name]["es3_train"], abs=1e-9)


def test_leave_one_run_out_range_recomputes():
    D, run = ra.square(f"{RES}/distance_core_train.npz"), META["run"]
    loo = [ra.es3(ra.sub(D, np.nonzero(run != r)[0])) for r in np.unique(run)]
    assert [min(loo), max(loo)] == pytest.approx(RA["intervals"]["train, pre-registered"]["leave_one_run_out"], abs=1e-9)


def test_authors_convention_distance_equals_authors_dbhat():
    assert ra.authors_convention_distance(FIX["P"]) == pytest.approx(FIX["D"], abs=1e-6)
    assert ra.authors_convention_distance(np.concatenate([FIX["onehot"], FIX["other"]]))[0, 1] == pytest.approx(100 / 3)


def test_sample_shuffle_control_keeps_every_run_intact_and_recomputes():
    D, D4 = ra.square(f"{RES}/distance_core_train.npz"), ra.square(f"{RES}/distance_core_train_ca4.npz")
    same_run = META["run"][:, None] == META["run"][None]
    assert D4[same_run] == pytest.approx(D[same_run], abs=1e-4)
    assert not np.allclose(D4[~same_run], D[~same_run], atol=1e-2)
    near = np.nonzero(META["d_truth"] <= 2)[0]
    want = RA["variants"]["control_sample_identity_shuffled_per_run"]
    assert ra.es3(ra.sub(D4, near)) == pytest.approx(want["es_without_d_truth_above_2"]["3"], abs=1e-9)
    assert ra.es3(D4) == pytest.approx(want["es_all"]["3"], abs=1e-9)


def test_ordering_point_estimates_recompute():
    t = np.load(f"{RES}/trajectory_distance.npz")
    D, a, o, s = t["D"][:48, :48], t["arch"][:48], t["opt"][:48], t["seed"][:48]
    pairs = [(i, j) for i in range(48) for j in range(i + 1, 48) if s[i] != s[j]]
    mean = lambda f: np.mean([D[i, j] for i, j in pairs if f(i, j)])
    want = RA["ordering"]["all 48 core runs"]
    assert mean(lambda i, j: a[i] == a[j] and o[i] == o[j]) == pytest.approx(want["seed"])
    assert mean(lambda i, j: a[i] == a[j] and o[i] != o[j]) == pytest.approx(want["optimiser"])
    assert mean(lambda i, j: a[i] != a[j] and o[i] == o[j]) == pytest.approx(want["architecture"])
