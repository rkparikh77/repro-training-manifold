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
