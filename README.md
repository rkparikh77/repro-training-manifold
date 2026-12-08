# repro-training-manifold

A small-scale, independent reproduction of "The Training Process of Many Deep Networks Explores the
Same Low-Dimensional Manifold" (Mao et al., PNAS 2024, [arXiv:2305.01604](https://arxiv.org/abs/2305.01604)),
with the controls a sceptic would ask for. It trains 96 small networks on CIFAR-10 on a laptop,
embeds their predictions with InPCA, and reports what matched the paper and what did not.

This work is not affiliated with the paper's authors. The full write-up is
[REPORT.md](https://github.com/rkparikh77/repro-training-manifold/blob/main/REPORT.md); the predictions
written before training are in
[PREDICTIONS.md](https://github.com/rkparikh77/repro-training-manifold/blob/main/PREDICTIONS.md).

## Result in one table

Explained stress of the top three InPCA dimensions (the paper's measure of low dimensionality),
1,440 checkpoints from 48 runs (MLP, AllCNN, ResNet, ViT; SGD and Adam; 6 seeds), train probe of
2,000 images. Numbers are from `results/summary.json`, produced by `scripts/analyze.py`.

| | All 1,440 checkpoints (pre-registered) | Post hoc: without the 6% farther than 2 from the truth |
|---|---|---|
| Paper, CIFAR-10 train, 151,407 models | 0.76 | |
| Trained networks, this study | 0.574, 95% CI [0.546, 0.715] | 0.851, 95% CI [0.836, 0.867] |
| Control: class entries of every prediction randomly permuted | 0.747 | 0.734 |
| Control: only the true-class probability kept | 0.740 | 0.922 |
| Control: 48 independent random walks with matched entropy | 0.357 | 0.389 |
| Control: one random walk alone | 0.899 | 0.906 |

In words: by the rules written before training, the low-dimensionality number is not reproduced.
It is reproduced after dropping a small set of early checkpoints whose eval-mode batch-norm
predictions explode, and shuffled predictions that share nothing but confidence score about as
high as the trained networks in three dimensions (the trained networks pull ahead only from about
25 dimensions). The orderings the paper reports for trajectories do reproduce: a new seed,
optimiser, learning rate or weight decay moves a trajectory less than a new architecture
(0.118, 0.131, 0.102, 0.105 against 0.200 in mean Bhattacharyya distance at equal progress).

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
.venv/bin/python -m pytest -q                                   # 28 tests

PYTHONPATH=src python scripts/train.py --grid all               # about 50 to 100 min on an Apple Silicon GPU
PYTHONPATH=src:scripts python scripts/analyze.py                # about 13 min, writes results/summary.json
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
- The post hoc analysis was chosen after seeing the data and is labelled as such everywhere.
- Learning-rate, weight-decay and shuffled-label results rest on 2 seeds.
- Training on MPS is not bit-reproducible; the analysis is deterministic given saved predictions.

## Related work and credit

- The paper and the authors' code: https://github.com/grasp-lyrl/low-dimensional-deepnets
  (Apache-2.0). It was read to resolve details; no code was copied. It contains the full pipeline
  and the paper's figures but, as far as I could see, no permuted-prediction controls, which are
  what this repository adds.
- InPCA: Quinn, Clement, De Bernardis, Niemack, Sethna, "Visualizing probabilistic models and data
  with Intensive Principal Component Analysis", PNAS 2019. A small MNIST reproduction of that
  paper's Figure 3 exists at https://github.com/norahty/inpca-mnist (found by search, not used).
- A GitHub search (`gh search repos`) for "inpca" and for the paper's repository name found no
  other reproduction of the 2024 paper; PyPI has no package named `inpca`.
- The ViT and ResNet classes are adapted from https://github.com/rkparikh77/vit-from-scratch (MIT).
- CIFAR-10: Krizhevsky, "Learning Multiple Layers of Features from Tiny Images", 2009.

## Licence

MIT. See [LICENSE](https://github.com/rkparikh77/repro-training-manifold/blob/main/LICENSE).
