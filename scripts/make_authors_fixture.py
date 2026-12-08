"""Run the authors' own functions on a small input and save input and output as a test fixture.

    python -I scripts/make_authors_fixture.py /path/to/low-dimensional-deepnets   # needs torch, tqdm

The authors' repository (https://github.com/grasp-lyrl/low-dimensional-deepnets, Apache-2.0, commit
86e1a18) is not copied here: `dbhat` is imported from its utils/distance.py, and `full_embed`,
`lazy_embed` and `explained_stress` are executed from the source text of its utils/embed.py (that
module cannot be imported without the authors' data stack). tests/test_authors_reference.py then
checks this repository's implementation against the saved outputs.
"""
import ast
import importlib.util
import os
import sys

import numpy as np
import torch as th

repo = sys.argv[1]
spec = importlib.util.spec_from_file_location("authors_distance", f"{repo}/utils/distance.py")
distance = importlib.util.module_from_spec(spec)
spec.loader.exec_module(distance)
src = open(f"{repo}/utils/embed.py").read()
ns = {"np": np, "distance": distance}
for node in ast.parse(src).body:
    if isinstance(node, ast.FunctionDef) and node.name in ("full_embed", "lazy_embed", "explained_stress"):
        exec(compile(ast.Module([node], []), "embed.py", "exec"), ns)

rng = np.random.default_rng(0)
P = rng.dirichlet(np.ones(4), size=(12, 7)).astype(np.float32)          # 12 models, 7 samples, 4 classes
Q = rng.dirichlet(np.ones(4), size=(3, 7)).astype(np.float32)           # 3 models added afterwards
D = distance.dbhat(th.tensor(P), th.tensor(P), reduction="mean", dev="cpu")
D = (D + D.T) / 2
np.fill_diagonal(D, 0)                                                   # float32 rounding leaves 1e-8 on the diagonal
dmean, r = ns["full_embed"](D.copy())
l = np.eye(len(D)) - 1.0 / len(D)
stress = ns["explained_stress"](dict(es=r["e"], fn=np.linalg.norm(-l @ D @ l / 2, "fro")))   # fn as in notebooks/all_plots.ipynb
Dq = distance.dbhat(th.tensor(Q), th.tensor(P), reduction="mean", dev="cpu")
Xq = ns["lazy_embed"](dp=Dq, d_mean=dmean, evals=r["e"][:3], evecs=r["v"][:, :3])
onehot = np.eye(4, dtype=np.float32)[[[0, 1, 2]], :][:, :, :]            # one model, 3 samples, certain
other = np.eye(4, dtype=np.float32)[[[0, 1, 3]], :]                      # disagrees with certainty on the third sample
capped = distance.dbhat(th.tensor(onehot), th.tensor(other), reduction="mean", dev="cpu")
out = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tests", "fixtures", "authors_reference.npz")
np.savez(out, P=P, Q=Q, D=D, eigenvalues=r["e"], X=r["xp"], explained_stress=stress, Dq=Dq, Xq=Xq,
         onehot=onehot, other=other, capped=capped)
print("wrote", out, "ES:", stress[:3], "capped:", capped)
