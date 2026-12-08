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

## Outcome (added 2026-12-07, after training and analysis; nothing above was changed)

Numbers from `results/summary.json`. Train probe unless stated.

| # | Result | Outcome |
|---|---|---|
| H1 | ES3 = 0.574, 95% CI [0.546, 0.715] | **partial** (between 0.50 and 0.70); my guess of 0.80 to 0.92 was wrong |
| H1b | test probe 0.521 [0.508, 0.647]; lower than train | **partial** (below 0.60, above 0.40); ordering correct |
| H2a | between-architecture distance 0.200, distance to geodesic 0.198, ratio 1.01 [0.97, 1.06] | **refuted** |
| H2b | held-out / in-fit: MLP 0.44 / 0.47, AllCNN 0.46 / 0.49, ResNet 0.64 / 0.20, ViT 0.26 / 0.29 | **refuted** by the threshold (ViT below 0.3), although leaving an architecture out costs only about 0.03 |
| H2c | joint 0.574, mean per-architecture 0.765, gap 0.19 | **neither** confirmed (within 0.10) nor refuted (more than 0.25) |
| H3 | seed 0.118 < optimiser 0.131 < architecture 0.200; architecture / seed 1.69 [1.61, 1.76] | **confirmed** |
| H4 | 87.6% non-decreasing (predicted 90%); trained runs end at progress 0.956 or more; start within 0.046 of ignorance | **partial**: monotonicity just missed, the other two parts confirmed |
| C-a1 | 0.747 | expectation (below 0.10) **wrong** |
| C-a2 | 0.740, above the real value | expectation (below the real value) **wrong** |
| C-a3 | 0.357 | expectation (below 0.25) **wrong** |
| C-b | 0.688 | correct |
| C-c | 0.575 and 0.573, r = 0.9995 | correct |
| S-N | N = 300: 0.571 to 0.580; N = 1000: 0.569 to 0.579; full 0.574 | correct |
| S-D | symmetrised KL 0.490 (correct); joint Hellinger 0.137 (predicted below 0.10: wrong); Euclidean 0.786 (correct) | mixed |
| S-m | single seeds 0.678 to 0.740 | correct |

Failure rules as written: the real ES3 exceeds the random-walk control by 0.217, less than the 0.30
required, so by the pre-registered rule **claim 1 is not reproduced at this scale**. H2a is refuted,
so by the pre-registered rule **claim 2 fails in the form I operationalised it**; the parts of
claim 2 tested by H3 and H4 hold. C-a2 matches or exceeds the real ES3, so the note attached to it
applies: the low dimensionality seen here is explained by per-sample learning speed.

Not pre-registered: after seeing these results I looked for the cause of the low ResNet value and
found early checkpoints with eval-mode losses of 20 to 130. Dropping the 88 models farther than 2
from the truth (the paper's own "away from the main manifold" threshold) gives ES3 = 0.851
[0.836, 0.867] on the train probe and 0.737 [0.709, 0.762] on the test probe, with controls
C-a1 0.734, C-a2 0.922, C-a3 0.389. This is reported in `REPORT.md` section 3.2 as post hoc.

Deviation from the setup section: training ran as two parallel processes; wall-clock 49.5 minutes,
97.2 minutes summed over runs.

## Review addendum (2026-12-07, written during an independent review; nothing above was changed)

Written before the control below was computed. Everything in this addendum is post hoc with respect
to training and to the first analysis.

**New control C-a4 (sample identity shuffled within class, separately for every run).** For each
run, one permutation of the probe samples within each class is drawn and applied to all 30
checkpoints of that run. Every run keeps its own trajectory exactly (its loss, entropy, progress
and all within-run distances are unchanged, and every sample still carries a correct label), but
two different runs no longer agree on *which* images are learnt early and which late. The paper's
Discussion proposes exactly this agreement as the mechanism for the low dimensionality ("fit the
same easy images in the dataset first"). C-a1 and C-a2 keep that agreement; C-a4 removes it.

- Prediction on the subset without the models farther than 2 from the truth (real value 0.851):
  ES3 falls by at least 0.10. Refuted if it falls by less than 0.05.
- On all 1,440 models (real value 0.574) I expect little change (within 0.05), because that value
  is set by a few very distant checkpoints and not by agreement between runs.

**Analysis choices fixed in the review, stated here so that they are not chosen by outcome.**
The one named post hoc exclusion stays the rule already used: drop a checkpoint if its Bhattacharyya
distance to the truth on the train probe exceeds 2. Before writing this I had already seen ES3 for
three step-based exclusions (0.775, 0.877, 0.890); all exclusion variants computed are reported in
one table, none is promoted. Bootstrap intervals resample runs within each architecture x optimiser
cell (the design is a fixed 4 x 2 factorial); the unstratified interval and a seed-block interval
are reported beside it.

### Outcome of the review addendum (2026-12-07; `results/reanalysis.json`)

| # | Result | Outcome |
|---|---|---|
| C-a4, subset without models farther than 2 from the truth | 0.852 against 0.851 for the real predictions | prediction of a fall of at least 0.10 **refuted** |
| C-a4, all 1,440 models | 0.589 against 0.574 | within 0.05: correct |

C-a4 does change the distances (same configuration, other seed, same step: 0.115 real, 0.259
shuffled) and the explained stress from five dimensions on (0.935 against 0.896 at ten). The
three-dimensional number does not respond to it. See `REPORT.md`, section 3.3.

Intervals as fixed above: pre-registered ES3 0.574 [0.564, 0.684] within cell, [0.542, 0.732]
unstratified, [0.568, 0.681] by seed block; post hoc 0.851 [0.844, 0.856]. The verdict wording in
`REPORT.md` for claim 1 is "inconclusive at this scale": the first Outcome section above records
the pre-registered rules as written and is not changed.

Correction (2026-12-07, same review): the addendum says three step-based exclusions had been seen
before it was written. Six had: steps 2 to 12, 2 to 25, 2 to 40, 2 to 62, 1 to 62 and 2 to 100
dropped (ES3 0.775, 0.877, 0.883, 0.890, 0.912, 0.894). All six are in the table of `REPORT.md`,
section 3.2. The addendum text above is left as written.
