"""Known-answer tests for the distances, InPCA, geodesics and progress.

    python -m pytest -q
"""
import itertools

import numpy as np
import pytest

from trainmanifold import geometry as g

rng = np.random.default_rng(0)


def random_models(m, N, C, scale=2.0):
    return g.softmax(scale * rng.standard_normal((m, N, C)))


def test_bhattacharyya_equals_brute_force_over_all_label_sequences():
    # Eq. 2, first line: -(1/N) log sum over all C^N label sequences of sqrt(P_u(y) P_v(y)).
    P = random_models(2, 3, 3)
    total = sum(np.prod([np.sqrt(P[0, n, y] * P[1, n, y]) for n, y in enumerate(ys)])
                for ys in itertools.product(range(3), repeat=3))
    assert g.distance(P)[0, 1] == pytest.approx(-np.log(total) / 3, rel=1e-12)


def test_bhattacharyya_special_points():
    N, C = 50, 10
    P = random_models(4, N, C)
    y = rng.integers(0, C, N)
    truth, ignorance = g.one_hot(y, C)[None], np.full((1, N, C), 1 / C)
    D = g.distance(P)
    assert np.allclose(np.diag(D), 0, atol=1e-12) and np.allclose(D, D.T)
    cross_entropy = -np.log(P[:, np.arange(N), y]).mean(1)
    assert np.allclose(g.distance(P, truth)[:, 0], cross_entropy / 2)            # d_B(P, truth) = loss / 2
    assert g.distance(ignorance, truth)[0, 0] == pytest.approx(np.log(C) / 2)     # 1.151 for C = 10


@pytest.mark.parametrize("kind", g.KINDS)
def test_every_distance_matches_its_formula(kind):
    N, C = 7, 4
    P = random_models(3, N, C)
    p, q = P[0], P[2]
    bc = np.sqrt(p * q).sum(-1)
    want = dict(bhattacharyya=-np.log(bc).mean(), skl=((p - q) * np.log(p / q)).sum(-1).mean(),
                hellinger_mean=(2 * (1 - bc)).mean(), hellinger_joint=2 * (1 - bc.prod()),
                euclidean=((p - q) ** 2).sum(-1).mean())[kind]
    D = g.distance(P, kind=kind)
    assert D[0, 2] == pytest.approx(want, rel=1e-10)
    assert np.allclose(D, D.T) and np.allclose(np.diag(D), 0, atol=1e-12)


def test_joint_hellinger_saturates_but_bhattacharyya_does_not():
    P = random_models(5, 2000, 10)
    off = ~np.eye(5, dtype=bool)
    assert np.allclose(g.distance(P, kind="hellinger_joint")[off], 2.0)           # every pair looks orthogonal
    assert np.ptp(g.distance(P)[off]) > 1e-4


def test_inpca_recovers_euclidean_configuration():
    Z = rng.standard_normal((30, 3))
    D = ((Z[:, None] - Z[None]) ** 2).sum(-1)
    e = g.inpca(D)
    assert np.all(e["lam"][:3] > 0) and np.allclose(e["lam"][3:], 0, atol=1e-9)
    assert g.explained_stress(e["lam"])[2] == pytest.approx(1.0)
    assert np.allclose(g.minkowski_sqdist(e["X"][:, :3], e["X"][:, :3], e["lam"]), D)
    # classical MDS returns PCA scores: |lam| are the eigenvalues of the centred Gram matrix
    Zc = Z - Z.mean(0)
    assert np.allclose(np.sort(e["lam"][:3]), np.sort(np.linalg.eigvalsh(Zc.T @ Zc)))


def test_inpca_is_isometric_with_a_time_like_coordinate():
    # points in Minkowski space R^{2,1}: squared interval dx^2 + dy^2 - dt^2 (Eq. 7)
    Z = rng.standard_normal((25, 3))
    sig = np.array([1.0, 1.0, -1.0])
    D = (((Z[:, None] - Z[None]) ** 2) * sig).sum(-1)
    e = g.inpca(D)
    assert (e["lam"][:3] > 0).sum() == 2 and (e["lam"][:3] < 0).sum() == 1
    assert np.allclose(e["lam"][3:], 0, atol=1e-9)
    assert np.allclose(g.minkowski_sqdist(e["X"][:, :3], e["X"][:, :3], e["lam"]), D)
    assert g.explained_pairwise_distance(D, e["X"][:, :3], e["lam"]) == pytest.approx(1.0)


def test_equidistant_points_have_no_low_dimensional_embedding():
    # D = d (1 - I): W = (d/2)(I - 11^T/n), so n-1 eigenvalues d/2 and one 0 (docs/DERIVATIONS.md section 4)
    n, d = 12, 0.7
    lam = g.inpca(d * (1 - np.eye(n)))["lam"]
    assert np.allclose(lam[: n - 1], d / 2) and abs(lam[-1]) < 1e-12
    k = np.arange(1, n)
    assert np.allclose(g.explained_stress(lam)[: n - 1], 1 - np.sqrt((n - 1 - k) / (n - 1)))


def test_explained_stress_equals_frobenius_definition():
    P = random_models(20, 40, 5)
    D = g.distance(P)
    e = g.inpca(D)
    L = np.eye(20) - 1 / 20
    W = -L @ D @ L / 2
    for d in (1, 3, 7):
        Wd = (e["U"][:, :d] * e["lam"][:d]) @ e["U"][:, :d].T
        assert g.explained_stress(e["lam"])[d - 1] == pytest.approx(
            1 - np.linalg.norm(W - Wd) / np.linalg.norm(W), rel=1e-9)


def test_project_reproduces_embedded_points_including_time_like_axes():
    Z = rng.standard_normal((15, 5))                # points in R^{3,2}: two time-like axes
    D = (((Z[:, None] - Z[None]) ** 2) * np.array([1, 1, 1, -1, -1.0])).sum(-1)
    e = g.inpca(D)
    k = 5
    assert (e["lam"][:k] < 0).sum() == 2
    assert np.allclose(g.project(e, D, k), e["X"][:, :k])
    # Eq. 9 as printed divides by sqrt|lam| without the sign; that flips the time-like coordinates
    L = np.eye(15) - 1 / 15
    printed = (-L @ D @ L / 2) @ e["U"][:, :k] / np.sqrt(np.abs(e["lam"][:k]))
    assert np.allclose(printed, e["X"][:, :k] * np.sign(e["lam"][:k]))


def test_geodesic_endpoints_midpoint_and_normalisation():
    P, Q = random_models(2, 9, 5)
    assert np.allclose(g.geodesic(P, Q, 0.0), P) and np.allclose(g.geodesic(P, Q, 1.0), Q)
    M = g.geodesic(P, Q, 0.5)
    assert np.allclose(M.sum(-1), 1)
    assert g.geodesic_distance(P, M) == pytest.approx(g.geodesic_distance(P, Q) / 2)
    assert np.allclose(g.geodesic(P, P, 0.3), P)


def test_progress_of_points_on_the_ignorance_truth_geodesic():
    N, C = 40, 10
    y = rng.integers(0, C, N)
    P0, Pt = np.full((N, C), 1 / C), g.one_hot(y, C)
    alphas = np.array([0.0, 0.1, 0.5, 0.9, 1.0])
    s = g.progress(np.stack([g.geodesic(P0, Pt, a) for a in alphas]), y)
    assert np.allclose(s, alphas, atol=1e-4)


def test_progress_of_a_confident_half_wrong_model_is_one():
    # Paper, Appendix D.2: one-hot predictions with error rate below 1 - 1/sqrt(C) have progress 1.
    N, C = 100, 10
    y = np.zeros(N, dtype=int)
    pred = np.where(np.arange(N) < 50, 0, 1)
    assert g.progress(g.one_hot(pred, C)[None], y)[0] == pytest.approx(1.0, abs=1e-4)


def test_trajectories_at_different_speeds_are_at_distance_zero():
    N, C = 30, 10
    y = rng.integers(0, C, N)
    P0, Pt = np.full((N, C), 1 / C), g.one_hot(y, C)
    mid = g.softmax(rng.standard_normal((N, C)) + 3 * g.one_hot(y, C))           # a bend away from the geodesic
    path = lambda ts: np.stack([g.geodesic(P0, mid, 2 * t) if t < 0.5 else g.geodesic(mid, Pt, 2 * t - 1) for t in ts])
    slow, fast = path(np.linspace(0, 1, 41)), path(np.linspace(0, 1, 41) ** 0.5)
    grid = np.linspace(0.1, 0.9, 9)
    R = np.stack([g.resample_by_progress(t, g.progress(t, y), grid) for t in (slow, fast)])
    same = g.trajectory_distance(R)[0, 1]
    naive = g.distance(slow[None, 20], fast[None, 20])[0, 0]                     # same step index, different place
    assert same < 0.02 * naive


def test_resample_hits_the_requested_progress():
    N, C = 20, 10
    y = rng.integers(0, C, N)
    P0, Pt = np.full((N, C), 1 / C), g.one_hot(y, C)
    traj = np.stack([g.geodesic(P0, Pt, a) for a in (0.0, 0.2, 0.7, 1.0)])
    out = g.resample_by_progress(traj, g.progress(traj, y), [0.1, 0.5])
    assert np.allclose(g.progress(out, y), [0.1, 0.5], atol=1e-3)
