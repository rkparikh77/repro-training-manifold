"""Distances between probabilistic models, InPCA, geodesics and progress.

A "model" is an array of predicted probabilities of shape (N, C): N samples, C classes.
A stack of m models has shape (m, N, C). Equation numbers refer to Mao et al.,
"The Training Process of Many Deep Networks Explores the Same Low-Dimensional Manifold",
PNAS 121(12), 2024 (arXiv:2305.01604v3). Written from the equations in the paper; the
authors' Apache-2.0 code (github.com/grasp-lyrl/low-dimensional-deepnets, utils/distance.py,
utils/embed.py, reparameterization.py) was read to resolve details and is not copied.
Derivations are in docs/DERIVATIONS.md. Needs numpy and scipy only.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import minimize_scalar

TINY = 1e-300   # floor inside logarithms; the authors cap -log(0) at 100 instead (utils/distance.py)
KINDS = ("bhattacharyya", "skl", "hellinger_mean", "hellinger_joint", "euclidean")


def softmax(z):
    z = np.asarray(z, dtype=np.float64)
    z = z - z.max(-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(-1, keepdims=True)


def one_hot(y, C):
    return np.eye(C)[np.asarray(y)]


def distance(P, Q=None, kind="bhattacharyya"):
    """Pairwise distances between models P (m, N, C) and Q (q, N, C) -> (m, q). Q defaults to P.

    bhattacharyya   -(1/N) sum_n log sum_c sqrt(p q)                      Eq. 2
    skl             (1/N) sum_n sum_c (p - q) log(p / q)                  Eq. 15
    hellinger_mean  (1/N) sum_n 2 (1 - sum_c sqrt(p q))                   per-sample squared Hellinger, averaged
    hellinger_joint 2 (1 - prod_n sum_c sqrt(p q))                        Hellinger of the joint model; saturates
    euclidean       (1/N) sum_n sum_c (p - q)^2                           what ordinary PCA of probabilities preserves
    All are used as *squared* lengths by inpca(), as the paper does with Eq. 2.
    """
    if kind == "hellinger_joint":
        return 2 * (1 - np.exp(-P.shape[1] * distance(P, Q, "bhattacharyya")))
    Q = P if Q is None else Q
    D = np.zeros((len(P), len(Q)))
    if kind == "skl":
        lP, lQ = np.log(np.maximum(P, TINY)), np.log(np.maximum(Q, TINY))
        hP, hQ = (P * lP).sum(-1), (Q * lQ).sum(-1)                       # (m, N)
        for n in range(P.shape[1]):
            D += hP[:, n, None] + hQ[None, :, n] - P[:, n] @ lQ[:, n].T - lP[:, n] @ Q[:, n].T
    elif kind == "euclidean":
        for n in range(P.shape[1]):
            D += (P[:, n] ** 2).sum(-1)[:, None] + (Q[:, n] ** 2).sum(-1)[None] - 2 * P[:, n] @ Q[:, n].T
    else:
        sP, sQ = np.sqrt(P), np.sqrt(Q)
        for n in range(P.shape[1]):                                       # one sample at a time keeps memory at m*q
            bc = np.minimum(sP[:, n] @ sQ[:, n].T, 1.0)                   # Bhattacharyya coefficient, <= 1
            D += -np.log(np.maximum(bc, TINY)) if kind == "bhattacharyya" else 2 * (1 - bc)
    return D / P.shape[1]


def inpca(D):
    """Intensive PCA (Eq. 6): eigen-decompose W = -L D L / 2 and order by |eigenvalue|.

    Returns dict with lam (m,), U (m, m), X = U sqrt|lam| (coordinates; column k is "time-like"
    if lam[k] < 0), and the row mean and grand mean of D needed by project().
    """
    D = np.asarray(D, dtype=np.float64)
    m = len(D)
    L = np.eye(m) - 1.0 / m
    W = -L @ D @ L / 2
    lam, U = np.linalg.eigh((W + W.T) / 2)
    order = np.argsort(-np.abs(lam))
    lam, U = lam[order], U[:, order]
    return dict(lam=lam, U=U, X=U * np.sqrt(np.abs(lam)), row_mean=D.mean(0), mean=D.mean())


def explained_stress(lam):
    """Eq. 8 for every embedding dimension d = 1..m: 1 - sqrt(sum_{k>d} lam_k^2 / sum_k lam_k^2).
    `lam` must be ordered by decreasing magnitude, as returned by inpca()."""
    lam2 = np.asarray(lam, dtype=np.float64) ** 2
    return 1 - np.sqrt(np.maximum(1 - np.cumsum(lam2) / lam2.sum(), 0))


def project(emb, D_new, k=3):
    """Coordinates of new models in an existing embedding (Eq. 9). D_new: (q, m) distances from the
    new models to the m embedded ones. The division is by sign(lam) sqrt|lam|, as in the authors'
    code; see docs/DERIVATIONS.md section 5 for why the sign is needed."""
    Wn = -0.5 * (D_new - D_new.mean(1, keepdims=True) - emb["row_mean"][None] + emb["mean"])
    lam = emb["lam"][:k]
    return Wn @ emb["U"][:, :k] / (np.sign(lam) * np.sqrt(np.abs(lam)))


def minkowski_sqdist(X, Y, lam):
    """Squared interval between coordinate rows of X (a, k) and Y (b, k): sum_k sign(lam_k) (x_k - y_k)^2 (Eq. 7)."""
    return (((X[:, None] - Y[None]) ** 2) * np.sign(lam[: X.shape[1]])).sum(-1)


def explained_pairwise_distance(D, X, lam):
    """Eq. 12: 1 - sum_ij |D_ij - ||X_i - X_j||^2| / sum_ij D_ij for coordinates X (m, k)."""
    return 1 - np.abs(D - minkowski_sqdist(X, X, lam)).sum() / D.sum()


def geodesic(P, Q, alpha):
    """Point at fraction alpha on the Fisher-Rao geodesic from P to Q (Eq. 3): a great-circle
    interpolation of sqrt-probabilities, separately for every sample. P, Q: (..., C)."""
    sP, sQ = np.sqrt(P), np.sqrt(Q)
    d = np.arccos(np.clip((sP * sQ).sum(-1, keepdims=True), 0, 1))
    same = d < 1e-8                                                       # identical distributions: nothing to interpolate
    sd = np.where(same, 1.0, np.sin(d))
    out = (np.sin((1 - alpha) * d) * sP + np.sin(alpha * d) * sQ) / sd
    return np.where(same, sP, out) ** 2


def geodesic_distance(P, Q):
    """d_G below Eq. 4: (1/N) sum_n arccos sum_c sqrt(p q), for two models (N, C)."""
    return np.arccos(np.clip((np.sqrt(P) * np.sqrt(Q)).sum(-1), 0, 1)).mean()


def progress(P, y):
    """Progress s in [0, 1] of each model in P (m, N, C) (Eq. 4): the alpha at which the geodesic
    from ignorance (uniform) to truth (one-hot labels y) is closest to the model in d_G.

    On that geodesic every sample moves through the same angle d = arccos(1/sqrt(C)), so the inner
    product of sqrt(p_w) with the geodesic point is a(alpha) c0 + b(alpha) c1 with
    c0 = sum_c sqrt(p_w(c)) / sqrt(C) and c1 = sqrt(p_w(y)).
    """
    P = np.asarray(P)
    C = P.shape[-1]
    c0 = np.sqrt(P).sum(-1) / np.sqrt(C)                                   # (m, N)
    c1 = np.sqrt(np.take_along_axis(P, np.asarray(y)[None, :, None], -1)[..., 0])
    d = np.arccos(1 / np.sqrt(C))

    def cost(a, i):
        cos = (np.sin((1 - a) * d) * c0[i] + np.sin(a * d) * c1[i]) / np.sin(d)
        return np.arccos(np.clip(cos, 0, 1)).mean()

    # bounded scalar minimisation, as in the authors' reparameterization.py (the paper says bisection)
    return np.array([minimize_scalar(cost, bounds=(0, 1), args=(i,), method="bounded",
                                     options=dict(xatol=1e-6)).x for i in range(len(P))])


def resample_by_progress(traj, s, grid):
    """Re-index one trajectory (T, N, C) with progress values s (T,) onto the progress values in
    `grid`, by geodesic interpolation between the two checkpoints that bracket each value (text
    above Eq. 5). Returns (len(grid), N, C).
    shortcut: progress is made monotone with a running maximum, and grid values outside the range
    the trajectory reached are mapped to its first or last checkpoint; drop such grid values instead
    if trajectories that stop far from the truth are being compared."""
    s = np.maximum.accumulate(s)
    out = []
    for g in grid:
        k = int(np.clip(np.searchsorted(s, g, side="right") - 1, 0, len(s) - 2))
        gap = s[k + 1] - s[k]
        alpha = float(np.clip((g - s[k]) / gap, 0, 1)) if gap > 0 else 0.0
        out.append(geodesic(traj[k], traj[k + 1], alpha))
    return np.stack(out)


def trajectory_distance(R):
    """Eq. 5 on a progress grid: R is (runs, G, N, C), each run resampled at the same G progress
    values. Returns the (runs, runs) matrix of mean Bhattacharyya distance at equal progress."""
    return np.mean([distance(R[:, g]) for g in range(R.shape[1])], axis=0)
