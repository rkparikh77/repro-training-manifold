# Technical note: a small-scale look at explained stress and the shared training manifold

2026-12-07. Short version of `REPORT.md`; numbers come from `results/summary.json` and `results/reanalysis.json`.

## Question

Mao et al. (PNAS 2024) represent every checkpoint of a network by its predicted probabilities on a
fixed set of samples, measure Bhattacharyya distances between checkpoints, embed them with InPCA and
find that three dimensions explain 0.76 of the "stress" for 151,407 checkpoints of very different
networks on CIFAR-10. They conclude that training explores the same low-dimensional manifold.
Two questions at laptop scale: does the number reproduce, and which kinds of structure does it
respond to?

## Method

- 48 core runs: MLP, AllCNN, ResNet, ViT; SGD with Nesterov momentum and Adam; 6 seeds; 10,000
  CIFAR-10 training images, 30 epochs, 30 checkpoints per run, dense early. Plus 32 runs with a
  lower learning rate or weight decay and 16 runs on shuffled labels (2 seeds each).
- Probabilities on 2,000 training images and 2,000 test images.
- With $p^n_u(c)$ the probability model $u$ gives class $c$ of sample $n$:
  $d_B(u,v)=-\frac1N\sum_n\log\sum_c\sqrt{p^n_u(c)p^n_v(c)}$, $W=-\tfrac12LDL$, eigenvalues
  $\Lambda$ ordered by magnitude, explained stress in $d$ dimensions
  $1-\sqrt{\sum_{k>d}\Lambda_k^2/\sum_k\Lambda_k^2}$. Derivations and tests: `docs/DERIVATIONS.md`.
- Controls built from the same 1,440 core checkpoints: (a1) permute the class entries of every
  probability vector independently; (a2) keep the true-class probability and permute the other
  nine; (a3) replace the runs by 48 independent random walks in logit space with the same mean
  entropy at every checkpoint; (a4, added in review) shuffle the probe images within each
  class, with one shuffle per run applied to all its checkpoints.
- Hypotheses and thresholds were committed before training (`PREDICTIONS.md`).
- Intervals: percentile bootstrap over runs within architecture x optimiser cell for explained
  stress, over seed blocks for trajectory distances (1,000 resamples each); permutation tests for
  the ordering of trajectory distances.

## Results

Explained stress of the top three dimensions (ES3), train probe. Intervals: bootstrap over runs
within architecture x optimiser cell, 1,000 resamples (`results/reanalysis.json`).

| Data | ES3 |
|---|---|
| Trained networks, all 1,440 checkpoints (pre-registered) | 0.574 [0.564, 0.684] |
| Trained networks without the 88 checkpoints farther than 2 from the truth (post hoc) | 0.851 [0.844, 0.856] |
| a3, independent random walks | 0.357 (0.389 on the post hoc subset) |
| a4, probe images shuffled within class per run (added in review) | 0.589 (0.852) |
| a2, true-class probability kept | 0.740 (0.922) |
| a1, all classes permuted | 0.747 (0.734) |
| one random walk | 0.899 (theory 0.917) |
| shuffled-label networks (2 seeds) | 0.688 |
| test probe | 0.521 [0.514, 0.630]; post hoc 0.737 [0.720, 0.742] |

1. The pre-registered value is below the paper's 0.76. The cause is 88 checkpoints (6%) at
   optimiser steps 1 to 27, almost all ResNet, whose eval-mode predictions are confidently wrong
   (loss up to 186 in the diagnostic run) because batch-norm running statistics lag; train-mode
   predictions at the same steps are normal (`logs/diagnose_batchnorm.txt`, one run). The
   Bhattacharyya distance is unbounded and these points dominate. This study records eleven
   checkpoints per run at steps 2 to 27 (83 of the 88 are there; 5 are at step 1); the authors'
   released schedule at batch size 200 records step 1 and then step 63. Every exclusion rule tried
   that removes these checkpoints (four thresholds, six step ranges, listed in `REPORT.md`) gives
   0.78 to 0.91; the named rule gives 0.85. The authors' numeric
   convention (float32, `-log(0)` set to 100) gives 0.567 instead of 0.574, so it is not the cause.
2. The method does not manufacture a high value: 48 unrelated random walks give 0.36 to 0.39,
   although each walk alone gives 0.90.
3. Controls a1 and a2 keep each model's confidence on each image, which is the structure the
   paper's Discussion proposes as the cause (the same easy images are fitted first). Their high
   values are what that explanation predicts; my predictions for them were wrong.
4. Control a4 removes that structure within classes (each run keeps its own trajectory, but runs
   no longer agree on which images of a class are easy; one shuffle draw). ES3 does not move (0.852 against 0.851; I had predicted a fall of at
   least 0.10). The distances do: seeds of one configuration are 0.115 apart at the same step and
   0.259 apart under a4, and from five dimensions on the trained networks are explained better
   (0.935 against 0.896 at ten). So at 48 runs the agreement between networks is real but ES3 is
   not the quantity that shows it; ES3 is accounted for by a common start, a common end,
   similar distributions of per-image confidence and whatever ordering exists between classes.
5. The result does not depend on the probe: two disjoint halves give 0.575 and 0.573, and 300
   samples are enough.
6. Trajectories at equal progress (pairs with the same seed left out): a new seed moves a
   trajectory by 0.118, a new optimiser by 0.134, a new architecture by 0.200; the ignorance to
   truth distance is 1.151. Architecture over seed is 1.69 [1.62, 1.77] (permutation p at most
   0.0001; 1.49 among the 30 runs that fit the training set). Optimiser over seed is
   1.13 [1.09, 1.16], and not significant among the runs that fit (p = 0.07). A run is also 0.198
   from the geodesic, the same as from a run of another architecture, which my prediction (less
   than half) did not expect; the paper also reports that the geodesic is far from all trajectories.

## Limitations

- One dataset, small networks, 30 epochs, no augmentation; ViTs end at 12 to 41% train error, so
  nothing here speaks about ViTs that fit the data.
- The exclusion in result 1 was chosen after seeing the data. The threshold (2) is the paper's own
  description of models away from the main manifold, but the paper keeps those models in its 0.76.
- Neither of our two numbers is like for like with the paper's: one contains a kind of checkpoint
  most of the paper's runs do not record, the other has 100 times fewer models and no distant ones.
- Bootstrap intervals show dependence on the set of runs; coverage was not verified. Six seeds per
  cell; learning-rate, weight-decay and shuffled-label results use 2 seeds.
- The batch-norm diagnostic is one run.

## What a reader should not conclude

- That the paper is wrong: its regime (full training, 151,407 models) is not tested here.
- That the paper is confirmed: the pre-registered number missed.
- That InPCA or explained stress is at fault: InPCA is an exact embedding (tested, also against
  the authors' functions), and unrelated trajectories score low.
- That the networks do not share structure: they do, measurably, in the distances.

## Reproduce

```
python -m pytest -q
PYTHONPATH=src python scripts/train.py --grid all
PYTHONPATH=src:scripts python scripts/analyze.py
PYTHONPATH=src python scripts/reanalyze.py
PYTHONPATH=src python scripts/plot.py
```
