# Predictions, written before any network was trained

Date: 2026-12-07. This file is committed before the first training run and is not edited after
results exist; outcomes go in a dated "Outcome" section at the end.

Only two things were run before writing this: the unit tests (synthetic arrays) and a timing
benchmark of 25 optimiser steps per architecture on random tensors (no CIFAR-10 data, nothing saved).

## Paper and claims attempted

Mao, Griniasty, Teoh, Ramesh, Yang, Transtrum, Sethna, Chaudhari, "The Training Process of Many Deep
Networks Explores the Same Low-Dimensional Manifold", PNAS 121(12), 2024, arXiv:2305.01604v3.

- **Claim 1 (low dimensionality).** With each checkpoint represented by its predicted probabilities
  on a fixed set of samples, pairwise Bhattacharyya distances (Eq. 2) embedded with InPCA (Eq. 6) are
  captured by a few dimensions. The paper reports explained stress (Eq. 8) in the top three
  dimensions of 0.76 on CIFAR-10 train data (151,407 models), 0.63 on CIFAR-10 test data and 0.84 on
  ImageNet (792 models).
- **Claim 2 (same manifold).** Trajectories of different architectures, optimisers, regularisation
  and initialisations lie on the same manifold between ignorance (uniform predictions) and truth
  (one-hot labels); progress along it can be parameterised (Eq. 4); architecture is the main thing
  that distinguishes trajectories (Fig. 7).

Not attempted: ImageNet, data augmentation, network size ("larger networks train along the same
manifold, faster"), two-stage training from random-label corners, tangent-vector analysis, the
random-forest variable importance, synthetic-data experiments.

## Setup fixed in advance

- Data: 10,000 CIFAR-10 training images (1,000 per class, fixed), no augmentation. Train probe: 2,000
  of those images. Test probe: 2,000 test images. C = 10.
- Networks: MLP (3.8M parameters), narrow AllCNN (0.12M), narrow ResNet (0.70M), ViT (0.55M).
- Core grid: 4 architectures x {SGD with Nesterov momentum lr 0.1, Adam lr 0.001} x 6 seeds = 48 runs,
  batch 200, cosine schedule, 30 epochs (1,500 steps), 30 checkpoints per run, dense early.
- Variant grid (2 seeds each, so provisional): lr x 0.3, and weight decay (1e-3 SGD, 1e-5 Adam): 32 runs.
- Shuffled-label grid: 4 architectures x 2 optimisers x 2 seeds = 16 runs on uniformly random labels.
- "ES3" below means explained stress of the top three InPCA dimensions, Bhattacharyya distance.
- Intervals: percentile bootstrap over runs (the independent unit), 200 resamples, for the core
  grid; also the six values obtained from one seed at a time. Trajectory-distance comparisons
  resample seeds.

## Hypotheses

| # | Prediction if the claim holds at this scale | Refuted if |
|---|---|---|
| H1 | ES3 of the core grid on the train probe is at least 0.70 (my guess: 0.80 to 0.92, because fewer models give a higher value, as in the paper's ImageNet set) | below 0.50; 0.50 to 0.70 counts as partial |
| H1b | ES3 on the test probe is at least 0.60, and lower than on the train probe | below 0.40; the ordering is a secondary prediction |
| H2a | ViT and convolutional trajectories overlap: the mean trajectory distance (Eq. 5) between runs of different architectures is less than half the mean distance from a run to the ignorance-truth geodesic | between-architecture distance is not smaller than the distance to the geodesic |
| H2b | A 3-dimensional InPCA fitted without one architecture still represents that architecture: explained pairwise distance (Eq. 12) of the held-out models is at least 0.5 and within 0.15 of the value when they are included in the fit | held-out value below 0.3 for any architecture |
| H2c | ES3 of all architectures together is within 0.10 of the mean ES3 of each architecture alone (separate manifolds in different directions would lower the joint value) | joint value more than 0.25 below |
| H3 | Mean trajectory distance is ordered: different seed < different optimiser < different architecture | different-architecture distance is not larger than different-seed distance |
| H4 | Progress (Eq. 4) rises with training: at least 90% of consecutive checkpoint pairs after step 10 have non-decreasing progress; runs that end below 5% train error end with progress above 0.9; every run starts within Bhattacharyya distance 0.2 of ignorance (truth is 1.15 away) | fewer than 70% non-decreasing, or starts farther than 0.5 |

## Controls and what I expect from them

| # | Control | Expectation | Why |
|---|---|---|---|
| C-a1 | Core-grid predictions with the class entries of every probability vector independently permuted (entropy of every vector unchanged) | ES3 below 0.10 | independent vectors give D_uv close to a_u + a_v + const, whose centred matrix is nearly diagonal (full rank) |
| C-a2 | Same, but the probability of the true class is kept and only the nine wrong-class entries are permuted (loss, entropy and progress of every model unchanged) | uncertain; guess 0.3 to 0.7, at least 0.10 below the real value | keeps "how well each sample is learnt", removes agreement on which wrong classes get mass. If it matches the real value, the low dimensionality at this scale needs no more than per-sample learning speed |
| C-a3 | 48 independent random walks in logit space, 30 points each, scaled to the real mean entropy at each checkpoint | ES3 below 0.25 | one random walk alone has ES3 = 0.92 analytically (eigenvalues fall as 1/k^2), so a single smooth trajectory is always "low-dimensional"; independent walks point in different directions |
| C-b | Networks trained on shuffled labels, train probe | ES3 at least 0.60 | the paper (Appendix E.1) reports that training to random labels is also low-dimensional, so this control is not expected to break the result |
| C-c | Two disjoint halves of the train probe | ES3 differs by less than 0.03; Pearson r between the two distance matrices above 0.98 | Appendix D.4 |
| S-N | N = 10, 30, 100, 300, 1000 random probe samples, 5 draws each | ES3 within 0.05 of the N = 2,000 value for N of 300 or more | Appendix D.4, Fig. 6b |
| S-D | Other distances | symmetrised KL within 0.15 of Bhattacharyya (Appendix E.3); Hellinger distance of the joint model below 0.10 (it saturates at 2, main text); Euclidean distance on probabilities at least 0.70 (Fig. S.13) | |
| S-m | One seed at a time (8 runs) | ES3 at least as high as the pooled value | fewer models, fewer directions |

## What counts as failure to reproduce

Claim 1 fails at this scale if H1 is refuted, or if the real ES3 does not exceed the independent
random-walk control (C-a3) by at least 0.30. Claim 2 fails if H2a is refuted. If C-a2 reproduces
the real ES3, claim 1 is reported as reproduced numerically but explained by a simpler mechanism.

## Analysis

`scripts/analyze.py` computes every number above from the saved probe logits and writes
`results/summary.json`; `scripts/plot.py` draws the figures from `results/`. The thresholds above
were chosen before training and are applied as written.
