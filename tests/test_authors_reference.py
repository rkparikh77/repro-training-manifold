"""This repository's InPCA against (a) a three-point case worked by hand and (b) the outputs of the
authors' own functions (github.com/grasp-lyrl/low-dimensional-deepnets, Apache-2.0, commit 86e1a18)
on a small random input. The fixture holds numbers only; scripts/make_authors_fixture.py made it."""
import os

import numpy as np
import pytest

from trainmanifold import geometry as g

FIX = np.load(os.path.join(os.path.dirname(os.path.abspath(__file__)), "fixtures", "authors_reference.npz"))


def test_inpca_three_points_by_hand():
    # Squared distances 1, 1, 9 (lengths 1, 1, 3 break the triangle inequality, so one axis is time-like).
    # W = -LDL/2 = [[-10, 5, 5], [5, 38, -43], [5, -43, 38]] / 18 has eigenvectors (0, 1, -1), (-2, 1, 1),
    # (1, 1, 1) with eigenvalues 9/2, -5/6, 0.
    D = np.array([[0, 1, 1], [1, 0, 9], [1, 9, 0]], float)
    e = g.inpca(D)
    assert e["lam"] == pytest.approx([4.5, -5 / 6, 0], abs=1e-12)
    assert np.abs(e["U"][:, 0]) == pytest.approx(np.array([0, 1, 1]) / np.sqrt(2), abs=1e-12)
    assert g.explained_stress(e["lam"])[0] == pytest.approx(1 - 5 / np.sqrt(754))
    assert g.minkowski_sqdist(e["X"], e["X"], e["lam"]) == pytest.approx(D, abs=1e-12)


def test_distance_matches_authors_dbhat():
    assert g.distance(FIX["P"].astype(float)) == pytest.approx(FIX["D"], abs=1e-6)      # theirs is float32
    assert g.distance(FIX["Q"].astype(float), FIX["P"].astype(float)) == pytest.approx(FIX["Dq"], abs=1e-6)


def test_inpca_and_explained_stress_match_authors():
    e = g.inpca(FIX["D"])
    assert e["lam"] == pytest.approx(FIX["eigenvalues"], abs=1e-12)
    assert np.abs(e["X"][:, :6]) == pytest.approx(np.abs(FIX["X"][:, :6]), abs=1e-9)    # eigenvector signs are arbitrary
    assert g.explained_stress(e["lam"])[:8] == pytest.approx(FIX["explained_stress"][:8], abs=1e-12)


def test_projection_matches_authors_lazy_embed():
    e = g.inpca(FIX["D"])
    flip = np.sign((e["X"][:, :3] * FIX["X"][:, :3]).sum(0))
    assert g.project(e, FIX["Dq"], 3) * flip == pytest.approx(FIX["Xq"], abs=1e-9)


def test_cap_on_certain_disagreement_differs_from_authors():
    """A documented difference, not an agreement: two certain models that disagree on one of three samples.
    The authors replace -log(0) by 100; here the floor inside the logarithm gives -log(1e-300) = 690.8."""
    assert FIX["capped"][0, 0] == pytest.approx(100 / 3)
    assert g.distance(FIX["onehot"].astype(float), FIX["other"].astype(float))[0, 0] == pytest.approx(-np.log(g.TINY) / 3)
