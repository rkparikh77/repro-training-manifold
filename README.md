# repro-training-manifold

A small-scale, independent reproduction of "The Training Process of Many Deep Networks Explores the
Same Low-Dimensional Manifold" (Mao et al., PNAS 2024, [arXiv:2305.01604](https://arxiv.org/abs/2305.01604)),
with additional controls. It trains 96 small networks on CIFAR-10 on a laptop,
embeds their predictions with InPCA, and reports what matched the paper and what did not.

This work is not affiliated with the paper's authors. The full write-up is
[REPORT.md](https://github.com/rkparikh77/repro-training-manifold/blob/main/REPORT.md); the predictions
written before training are in
[PREDICTIONS.md](https://github.com/rkparikh77/repro-training-manifold/blob/main/PREDICTIONS.md).

## Result in one table

Explained stress of the top three InPCA dimensions (the paper's Eq. 8), 1,440 checkpoints from 48
runs (MLP, AllCNN, ResNet, ViT; SGD and Adam; 6 seeds), train probe of 2,000 images. Numbers are
from `results/summary.json` and `results/reanalysis.json`. Intervals are 95% bootstrap intervals
over runs within each architecture x optimiser cell.

| | All 1,440 checkpoints (pre-registered) | Post hoc: without the 88 farther than 2 from the truth |
|---|---|---|
| Paper, CIFAR-10 train, 151,407 models | 0.76 | |
| Trained networks, this study | 0.574 [0.564, 0.684] | 0.851 [0.844, 0.856] |
| Control: 48 independent random walks with matched entropy | 0.357 | 0.389 |
| Control: probe images shuffled within class, separately per run | 0.589 | 0.852 |
| Control: only the true-class probability kept | 0.740 | 0.922 |
| Control: class entries of every prediction randomly permuted | 0.747 | 0.734 |
| Control: one random walk alone | 0.899 | 0.906 |

In words:

- The pre-registered analysis did not reach the paper's value. The shortfall is traced to 88
  checkpoints at optimiser steps 1 to 27, almost all ResNet, whose eval-mode predictions (lagging
  batch-norm running statistics) are far from everything else. This study records eleven
  checkpoints per run at steps 2 to 27 (83 of the 88 are there); the authors' schedule at the same
  batch size records step 1 and then step 63. With those checkpoints excluded by a fixed rule, chosen after seeing the data,
  the value is above the paper's. The two sets are not comparable with the paper's in either
  direction, so the claim is neither refuted nor confirmed at this scale.
- The method does not give a high value for unrelated trajectories (0.36 to 0.39).
- Shuffling, within each class, which images each run finds easy leaves the three-dimensional
  value unchanged but raises the distance between seeds of one configuration from 0.115 to 0.259. At 48 runs the agreement between
  networks shows in the distances and beyond five dimensions, not in the three-dimensional number.
- A new architecture moves a trajectory more than a new seed (0.200 against 0.118 in mean
  Bhattacharyya distance at equal progress; ratio 1.69 [1.62, 1.77], permutation p at most
  0.0001), as the paper reports. A new optimiser moves it slightly more than a new seed (ratio
  1.13), not significantly among the runs that fit the training set (p = 0.07). Learning-rate and
  weight-decay comparisons have 2 seeds and are provisional. The ViT runs are under-trained.

![Controls](https://raw.githubusercontent.com/rkparikh77/repro-training-manifold/main/figures/fig3_controls.png)

## A real example

```
$ PYTHONPATH=src python -c "
import numpy as np; from trainmanifold import geometry as g
z = np.load('results/distance_core_train.npz'); m = int(z['m'])
D = np.zeros((m, m)); D[np.triu_indices(m, 1)] = z['upper']; D += D.T
print(g.explained_stress(g.inpca(D)['lam'])[[0, 2, 9]].round(3))"
[0.212 0.574 0.847]
```

This recomputes the pre-registered headline number from the committed distance matrix in a few
seconds, without training anything.

## Install and run

```
git clone https://github.com/rkparikh77/repro-training-manifold && cd repro-training-manifold
python -m venv .venv && .venv/bin/pip install -e ".[test,train]"
.venv/bin/python -m pytest -q                                   # 40 tests

PYTHONPATH=src python scripts/train.py --grid all               # about 50 to 100 min on an Apple Silicon GPU
PYTHONPATH=src:scripts python scripts/analyze.py                # about 13 min, writes results/summary.json
PYTHONPATH=src python scripts/reanalyze.py                      # about 30 min, committed results/ only: intervals, exclusions, tests
PYTHONPATH=src python scripts/plot.py                           # redraws figures/ from results/
```

`train.py` downloads CIFAR-10 with torchvision into `~/.cache/repro-training-manifold` (set
`TM_DATA` to change it). `--shard 0/2` and `--shard 1/2` split the runs over two processes.
The analysis functions alone need only numpy and scipy (`pip install -e .`).

## How it works

- Each checkpoint is represented by its predicted class probabilities on a fixed set of images.
- The distance between two checkpoints is the Bhattacharyya distance averaged over images (Eq. 2).
- InPCA (Eq. 6) double-centres the distance matrix and eigen-decomposes it, keeping negative
  eigenvalues as "time-like" axes. "Explained stress" (Eq. 8) says how much of the centred matrix
  the top few eigenvalues carry.
- Progress (Eq. 4) projects a checkpoint onto the geodesic from uniform predictions ("ignorance")
  to the one-hot labels ("truth"); trajectories are compared at equal progress (Eq. 5).

| File | What it holds |
|---|---|
| [src/trainmanifold/geometry.py](https://github.com/rkparikh77/repro-training-manifold/blob/main/src/trainmanifold/geometry.py) | distances, InPCA, explained stress, projection, geodesic, progress |
| [src/trainmanifold/models.py](https://github.com/rkparikh77/repro-training-manifold/blob/main/src/trainmanifold/models.py) | MLP, AllCNN, ResNet, ViT |
| [scripts/train.py](https://github.com/rkparikh77/repro-training-manifold/blob/main/scripts/train.py), [analyze.py](https://github.com/rkparikh77/repro-training-manifold/blob/main/scripts/analyze.py), [plot.py](https://github.com/rkparikh77/repro-training-manifold/blob/main/scripts/plot.py) | train and checkpoint; embed and run the controls; draw the figures |
| [docs/DERIVATIONS.md](https://github.com/rkparikh77/repro-training-manifold/blob/main/docs/DERIVATIONS.md) | every formula derived, with the test that checks it |
| [docs/NOTE.md](https://github.com/rkparikh77/repro-training-manifold/blob/main/docs/NOTE.md) | short technical note |
| `results/`, `logs/`, `figures/` | committed numbers, per-run training logs, figures |

## Limitations

- Small scale: 10,000 training images, 30 epochs, networks of 0.12M to 3.8M parameters, 2,880
  checkpoints against the paper's 151,407. The ViT runs are under-trained (12 to 41% train error).
- No augmentation, no ImageNet, no network-size comparison.
- The post hoc analysis was chosen after seeing the data and is labelled as such everywhere. Every
  exclusion rule that was tried is listed in REPORT.md, section 3.2.
- The bootstrap intervals show dependence on which runs are included; their coverage was not checked.
- Learning-rate, weight-decay and shuffled-label results rest on 2 seeds.
- Training on MPS is not bit-reproducible; the analysis is deterministic given saved predictions.

## Related work and credit

- The paper and the authors' code: https://github.com/grasp-lyrl/low-dimensional-deepnets
  (Apache-2.0). It was read to resolve details; no code was copied. Its distance, InPCA, explained
  stress and projection functions were run on a small input to make a test fixture
  (`tests/fixtures/authors_reference.npz`, numbers only), against which this implementation is
  checked. The paper has its own analyses of why the manifold is low-dimensional (random-label
  tasks, synthetic data, several initial points); the shuffled-prediction controls here are an
  addition at small scale, not a replacement for them.
- InPCA: Quinn, Clement, De Bernardis, Niemack, Sethna, "Visualizing probabilistic models and data
  with Intensive Principal Component Analysis", PNAS 2019. A small MNIST reproduction of that
  paper's Figure 3 exists at https://github.com/norahty/inpca-mnist (found by search, not used).
- A GitHub search (`gh search repos`) for "inpca" and for the paper's repository name found no
  other reproduction of the 2024 paper; PyPI has no package named `inpca`.
- The ViT and ResNet classes are adapted from https://github.com/rkparikh77/vit-from-scratch (MIT).
- CIFAR-10: Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009.

## Licence

MIT. See [LICENSE](https://github.com/rkparikh77/repro-training-manifold/blob/main/LICENSE).
