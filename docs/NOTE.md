# Technical note: does a high explained stress show a shared training manifold?

2026-12-07. Short version of `REPORT.md`; all numbers come from `results/summary.json`.

## Question

Mao et al. (PNAS 2024) represent every checkpoint of a network by its predicted probabilities on a
fixed set of samples, measure Bhattacharyya distances between checkpoints, embed them with InPCA and
find that three dimensions explain 0.76 of the "stress" for 151,407 checkpoints of very different
networks on CIFAR-10. They conclude that training explores the same low-dimensional manifold.
Two questions at laptop scale: does the number reproduce, and how high is it for data with no
shared structure?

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
  entropy at every checkpoint.
- Hypotheses and thresholds were committed before training (`PREDICTIONS.md`).
- Intervals: percentile bootstrap over runs (200 resamples) for explained stress, over seeds (1,000
  resamples) for trajectory distances.

## Results

Explained stress of the top three dimensions (ES3), train probe:

| Data | ES3 |
|---|---|
| Trained networks, all 1,440 checkpoints (pre-registered) | 0.574 [0.546, 0.715] |
| Trained networks without the 88 checkpoints farther than 2 from the truth (post hoc) | 0.851 [0.836, 0.867] |
| a1, all classes permuted | 0.747 (0.734 on the post hoc subset) |
| a2, true-class probability kept | 0.740 (0.922) |
| a3, independent random walks | 0.357 (0.389) |
| one random walk | 0.899 (theory 0.917) |
| shuffled-label networks | 0.688 |
| test probe | 0.521 [0.508, 0.647]; post hoc 0.737 [0.709, 0.762] |

1. The pre-registered value is below the paper's 0.76 even though the set is 100 times smaller.
   The cause is 6% of checkpoints, mostly ResNets in the first 20 SGD steps, whose eval-mode
   predictions are confidently wrong (loss up to 130) because batch-norm running statistics lag;
   train-mode predictions at the same steps are normal (`logs/diagnose_batchnorm.txt`). The
   Bhattacharyya distance is unbounded and these points dominate. Without them the value is 0.85.
2. The measure is high for structureless data. Independent permutation of class entries gives 0.75;
   keeping only the true-class probability gives 0.92 on the cleaned set, more than the trained
   networks. A set of models that differ mainly in how confident they are on each sample is already
   "low-dimensional" by this measure. This holds at three and at ten dimensions; at 25 and 50
   dimensions the trained networks of the cleaned set are explained better (0.974 and 0.984) than
   a1 (0.768, 0.798) and a2 (0.946, 0.950).
3. Independent trajectories are different: 48 unrelated random walks give 0.36 to 0.39, although
   each walk alone gives 0.90. So the trained networks do share something that unrelated smooth
   trajectories do not, and control a2 says that what they share can be as simple as the order in
   which samples are learnt.
4. The result does not depend on the probe: two disjoint halves give 0.575 and 0.573, and 300
   samples are enough.
5. Trajectories at equal progress: a new seed moves a trajectory by 0.118 [0.111, 0.126], a new
   optimiser by 0.131 [0.117, 0.143], a new architecture by 0.200 [0.186, 0.216]; the ignorance to
   truth distance is 1.151. This ordering matches the paper. But a run is also 0.198 [0.191, 0.204]
   from the geodesic, the same as from a run of another architecture, which my prediction (less
   than half) did not expect.

## Limitations

- One dataset, small networks, 30 epochs, no augmentation; ViTs end at 12 to 41% train error.
- The exclusion in result 1 was chosen after seeing the data. The threshold (2) is the paper's own
  definition of "away from the main manifold", but the decision to apply it is post hoc.
- The bootstrap interval for the pre-registered value is biased upward (the point estimate is near
  its lower end), because resampling runs can leave out the few runs that carry the outliers.
- Why control a1 scores high is explained only by an argument, not by a derivation.
- Learning-rate and weight-decay comparisons use 2 seeds.

## What a reader should not conclude

- That the paper is wrong: its regime (full training, 151,407 models) is not tested here.
- That the paper is confirmed: the pre-registered number missed.
- That InPCA is at fault: InPCA is an exact embedding (tested). The open question is what the
  three-dimensional explained stress is evidence for, and that needs a null model next to it.

## Reproduce

```
python -m pytest -q
PYTHONPATH=src python scripts/train.py --grid all
PYTHONPATH=src:scripts python scripts/analyze.py
PYTHONPATH=src python scripts/plot.py
```
