# Reproducibility report: "The Training Process of Many Deep Networks Explores the Same Low-Dimensional Manifold"

Paper: Mao, Griniasty, Teoh, Ramesh, Yang, Transtrum, Sethna, Chaudhari. PNAS 121(12), 2024.
arXiv:2305.01604v3. Authors' code: https://github.com/grasp-lyrl/low-dimensional-deepnets (Apache-2.0).

This is an independent, small-scale study on one laptop. It has no connection to the authors. Every
number below was produced by `scripts/train.py` and `scripts/analyze.py` and is stored in
`results/summary.json`. A small-scale result supports or fails to support a claim at this scale only.

## Reproducibility summary

**Scope.** Two claims: (1) checkpoints of networks, represented by their predicted probabilities on
a fixed sample set, have pairwise Bhattacharyya distances that an InPCA embedding captures in a few
dimensions; (2) trajectories of different architectures, optimisers, regularisation and seeds lie
on the same manifold between ignorance and truth, and progress along it can be parameterised.

**Methodology.** InPCA, the distances, the geodesic, progress and the trajectory distance were
re-implemented from the paper's equations (the authors' code was read, not copied) and tested on
cases with known answers. 96 networks (MLP, AllCNN, ResNet, ViT; SGD with Nesterov momentum and
Adam; 6 seeds; lower learning rate, weight decay and shuffled-label variants) were trained for 30
epochs on 10,000 CIFAR-10 images, with 30 checkpoints each. Predictions were written down before
training (`PREDICTIONS.md`). Training took 49.5 minutes of wall-clock time on an Apple Silicon
laptop GPU.

**Results.** As pre-registered, the top three InPCA dimensions explain 0.57 of the stress on the
train probe (paper: 0.76 with 151,407 models) and 0.52 on the test probe (paper: 0.63). Six percent
of the checkpoints, almost all early ResNet checkpoints with exploded eval-mode predictions, are
responsible: without them (a post hoc analysis) the values are 0.85 and 0.74. Two controls matter
for how to read these numbers. Predictions whose class entries are randomly permuted, which share
nothing but confidence, score 0.75. Predictions that keep only the probability of the true class
score 0.74 (0.92 post hoc), higher than the real networks. So a high explained stress in three
dimensions is produced by structure much simpler than a shared manifold, and at this scale the
three-dimensional number is not, on its own, evidence for one (from about 25 dimensions on, the
real networks are better explained than both controls in the post hoc set). For claim 2: trajectories start at ignorance and the trained ones end at the truth;
changing the seed, optimiser, learning rate or weight decay moves a trajectory less than changing
the architecture, as the paper reports; but trajectories of different architectures are as far
from each other as they are from the straight geodesic, which contradicts my own prediction.

**What was easy.** The method section is complete enough to implement from; the released code
resolves the remaining details. All formulas could be tested against closed-form cases.

**What was hard.** Deciding what the explained-stress number means without a null model; the paper
does not provide one at the level of permuted predictions. Outlier checkpoints with very large loss
dominate the Bhattacharyya distance matrix and the paper does not say how sensitive its numbers are
to them.

**Communication with the authors.** None.

## 1. Claims attempted

| # | Claim in the paper | Where |
|---|---|---|
| 1 | The training process explores an effectively low-dimensional manifold in prediction space: explained stress of the top three InPCA dimensions is 0.76 (CIFAR-10 train), 0.63 (CIFAR-10 test) | Fig. 2, Fig. 5 |
| 2a | Networks with different architectures, optimisers, regularisation and initialisations lie on the same manifold, starting near ignorance and ending near truth; progress along it is given by Eq. 4 | Fig. 2, Fig. 3, Methods |
| 2b | Architecture is the main factor that distinguishes trajectories; optimiser, learning rate and weight decay matter less; seeds least | Fig. 7 |

Not attempted: ImageNet; data augmentation; network size; two-stage training from random-label
corners; tangent analysis; random-forest variable importance; synthetic-data experiments.

## 2. Methodology

### 2.1 Analysis code

`src/trainmanifold/geometry.py` (numpy and scipy only) implements Eq. 2 (Bhattacharyya distance),
Eq. 3 (geodesic), Eq. 4 (progress), Eq. 5 (trajectory distance), Eq. 6 (InPCA), Eq. 8 (explained
stress), Eq. 9 (adding points), Eq. 12 (explained pairwise distance) and Eq. 15 (symmetrised KL).
Derivations are in `docs/DERIVATIONS.md`. Known-answer tests (`tests/test_geometry.py`): brute-force
sum over all label sequences for Eq. 2; distance to truth equals half the cross-entropy; InPCA
recovers a Euclidean point set and a Minkowski point set with one time-like axis exactly;
equidistant points give the closed-form flat spectrum; Eq. 8 equals the Frobenius-norm definition;
projected points land on their embedded coordinates; points on the geodesic have the progress they
were placed at; the paper's Appendix D.2 example (confident, half wrong) has progress 1.

The authors' repository was cloned and read (commit `86e1a18`). Its licence is Apache-2.0. No code
was copied; three details were taken from it and are marked in the source: the sign in the
projection formula, the use of a bounded scalar minimiser for progress, and the existence of a cap
on `-log(0)`.

### 2.2 Data and probes

CIFAR-10, downloaded by torchvision from https://www.cs.toronto.edu/~kriz/cifar-10-python.tar.gz.
A fixed class-balanced subset of 10,000 training images is used for training, with channel-wise
normalisation and no augmentation. The train probe is 2,000 of those images (200 per class); the
test probe is 2,000 test images (200 per class). Indices are in `results/probe.npz`.

### 2.3 Networks and training

| Architecture | Parameters | Source |
|---|---|---|
| MLP, hidden sizes 1024, 512, 256, 128, batch norm | 3,840,906 | paper's Appendix C description |
| AllCNN, 5 conv layers with 48, 48, 48, 72, 72 channels, batch norm | 121,834 | paper's description at half width |
| ResNet, 8 residual blocks, width 16 to 128, batch norm | 701,466 | adapted from github.com/rkparikh77/vit-from-scratch |
| ViT, patch 4, width 128, depth 4, 4 heads, layer norm | 546,186 | adapted from github.com/rkparikh77/vit-from-scratch |

Batch size 200, 30 epochs (1,500 steps), cosine learning-rate schedule, no dropout. Optimisers as
in the paper for batch size 200: SGD with Nesterov momentum 0.9 at learning rate 0.1, and Adam at
0.001. Batch-norm running statistics are set from five batches before step 0, as the paper's
appendix describes, so that untrained networks predict close to uniform. Predictions are computed
in eval mode at 30 steps: 0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 17, ..., 1185, 1500.

| Grid | Runs | Varies |
|---|---|---|
| core | 48 | 4 architectures x 2 optimisers x 6 seeds (seeds 0 to 5) |
| variants | 32 | learning rate x 0.3; weight decay 1e-3 (SGD) or 1e-5 (Adam); 2 seeds each, so provisional |
| shuffled | 16 | labels replaced by uniformly random labels; 4 architectures x 2 optimisers x 2 seeds |

Final errors of the core grid (median over 6 seeds, probes of 2,000 images):

| Architecture / optimiser | Train error | Test error |
|---|---|---|
| MLP / SGD | 0.0% | 51.3% |
| MLP / Adam | 0.0% | 51.0% |
| AllCNN / SGD | 0.03% | 31.7% |
| AllCNN / Adam | 8.4% | 30.1% |
| ResNet / SGD | 0.0% | 35.3% |
| ResNet / Adam | 0.0% | 39.7% |
| ViT / SGD | 38.9% | 47.9% |
| ViT / Adam | 14.8% | 48.7% |

30 of the 48 core runs end below 5% train error. The ViT runs do not fit the training set in 30
epochs. The paper chose configurations that reach zero train error "for most training methods".

### 2.4 Statistics

The independent unit is a run. Intervals for explained stress are percentile bootstrap intervals
over the 48 core runs (200 resamples, all checkpoints of a run kept together). Resampling with
replacement repeats some runs and omits others, and here the point estimate sits near the lower
end of its interval, so the interval is biased upward; the six single-seed values are given next
to it as a second view. Trajectory-distance intervals resample the six seeds (1,000 resamples).
Variant-grid results rest on 2 seeds and are provisional. About fifteen predictions are checked;
no correction for multiple comparisons is applied. One comparison is marginal and should be read
with that in mind: "a new optimiser moves a trajectory more than a new seed" rests on a ratio
interval of [1.02, 1.14].

## 3. Results

"ES3" is the explained stress (Eq. 8) of the top three InPCA dimensions of the Bhattacharyya
distance matrix.

### 3.1 Claim 1, as pre-registered

| Quantity | Paper | This study |
|---|---|---|
| ES3, train data | 0.76 (151,407 models) | 0.574, 95% CI [0.546, 0.715] (1,440 models, train probe) |
| ES3, test data | 0.63 | 0.521, 95% CI [0.508, 0.647] (test probe) |
| Explained stress in 10 / 50 dimensions, train | 0.86 / 0.98 | 0.847 / 0.979 |
| Sign of the top three eigenvalues, train | +, -, + (PC2 time-like) | +, -, + |
| ES3, core + variants (2,400 models), train / test | | 0.620 / 0.550 |
| ES3, one seed at a time (8 runs each), train | | 0.678 to 0.740 |
| ES3, one architecture at a time, train | | MLP 0.858, AllCNN 0.854, ResNet 0.497, ViT 0.853 |

The value is below the pre-registered expectation of at least 0.70 and above the refutation
threshold of 0.50: by the rule in `PREDICTIONS.md`, H1 is partial. The second pre-registered
failure rule (the real value must exceed the independent-random-walk control by 0.30) is met:
0.574 - 0.357 = 0.217. As pre-registered, claim 1 is therefore not reproduced at the paper's level.

The high-dimensional tail of the spectrum does match the paper closely (0.85 in 10 dimensions and
0.98 in 50), and so does the Minkowski signature of the top three axes.

### 3.2 Why: a few exploded checkpoints (post hoc)

This subsection was not planned. Looking for the cause of the low ResNet value showed that early
ResNet checkpoints trained with SGD have eval-mode cross-entropy losses of 20 to 130 on the train
probe at steps 4 to 21 (see `logs/resnet_sgdn_lr0.1_wd0_s0.jsonl`); the largest Bhattacharyya
distance to the truth is 270.8, where ignorance is 1.15 from the truth. The Bhattacharyya distance
is unbounded, so these points dominate the distance matrix. The paper also has such models and
calls models with a distance to the truth above 2 "away from the main manifold" (Fig. 4), but keeps
them. Using that same threshold, 88 of 1,440 core models (6.1%) are dropped: 66 ResNet/SGD,
18 ResNet/Adam, 3 AllCNN/SGD, 1 MLP/SGD.

The cause was checked with `scripts/diagnose_batchnorm.py` (output in `logs/diagnose_batchnorm.txt`),
which repeats the first 27 steps of one ResNet/SGD run. In eval mode, with batch-norm running
statistics, the probe loss climbs to 186 at step 12; in train mode, with the statistics of the
probe batch, it stays between 1.8 and 2.7 over the same steps. So the weights are fine and the
exploded predictions come from running statistics (momentum 0.1) that lag behind fast-changing
activations at learning rate 0.1. The authors' `runner.py` also records predictions after
`m.eval()`, with PyTorch's default batch-norm momentum, so the convention is the same; what differs
is that their analysis caps a per-sample distance at 100, while the floor of 1e-300 used here
allows values up to about 690 (the largest observed per-model mean is 270.8). Outliers therefore
weigh at least as much here as under the authors' convention, and possibly more.

| Quantity (post hoc, 1,352 models) | Value |
|---|---|
| ES3, train probe | 0.851, 95% CI [0.836, 0.867]; single seeds 0.836 to 0.850 |
| ES3, test probe (same models dropped) | 0.737, 95% CI [0.709, 0.762]; single seeds 0.688 to 0.726 |
| ES3, one architecture at a time, train | MLP 0.860, AllCNN 0.858, ResNet 0.892, ViT 0.853 |

After this exclusion the top three eigenvalues are all positive (in the pre-registered embedding
the second is negative, as in the paper's Fig. 2c). The numbers are above the paper's, as expected
for a set with 100 times fewer models, and the joint value (0.851) is close to the mean per-architecture value (0.866), which is
what a shared manifold predicts (H2c). Because the exclusion was chosen after seeing the data, this
is an explanation of the pre-registered result and not a replacement for it.

Figure 1 shows both embeddings; Figure 2 the spectra.

![Figure 1](figures/fig1_embedding.png)

![Figure 2](figures/fig2_spectrum.png)

### 3.3 Controls: how much low dimensionality does the method produce on its own?

All on the core grid, train probe.

![Figure 3](figures/fig3_controls.png)

| Control | ES3, all models | ES3, post hoc subset | Predicted |
|---|---|---|---|
| Trained networks | 0.574 | 0.851 | at least 0.70 |
| C-a1: class entries of every probability vector permuted independently (entropy unchanged) | 0.747 | 0.734 | below 0.10: **wrong** |
| C-a2: true-class probability kept, the nine other entries permuted (loss and progress unchanged) | 0.740 | 0.922 | 0.3 to 0.7 and below the real value: **wrong** |
| C-a3: 48 independent random walks in logit space with the real entropy schedule | 0.357 | 0.389 | below 0.25: **wrong** |
| One such random walk alone (mean of 48) | 0.899 | 0.906 | 0.917 analytically |
| C-b: networks trained on shuffled labels, train / test probe | 0.688 / 0.698 | | at least 0.60: correct |

The same comparison at more dimensions (explained stress in d dimensions, train probe):

| | d = 3 | d = 10 | d = 25 | d = 50 |
|---|---|---|---|---|
| Trained networks, all models | 0.574 | 0.847 | 0.944 | 0.979 |
| C-a1, all models | 0.747 | 0.853 | 0.910 | 0.923 |
| C-a2, all models | 0.740 | 0.878 | 0.949 | 0.974 |
| Trained networks, post hoc subset | 0.851 | 0.935 | 0.974 | 0.984 |
| C-a1, post hoc subset | 0.734 | 0.746 | 0.768 | 0.798 |
| C-a2, post hoc subset | 0.922 | 0.941 | 0.946 | 0.950 |

So the statement "the controls score as high as the trained networks" holds for the three-dimensional
number the paper headlines, and up to about ten dimensions. At 25 and 50 dimensions the trained
networks in the post hoc subset are explained better than either control: C-a1 is one dominant axis
followed by a flat spectrum, and C-a2 saturates near 0.95. The spectra are in Figure 2.

Reading:

- A single smooth trajectory in a high-dimensional space has ES3 near 0.9 whatever it is doing
  (`docs/DERIVATIONS.md`, section 4; the simulated value 0.9166 comes from the command in section 6
  below). Low dimensionality of one trajectory carries no information.
- Many independent trajectories embedded together fall to 0.36 to 0.39. The trained networks are
  well above this only in the post hoc analysis (by 0.46).
- Permuted predictions are not "high-dimensional" under this measure. With the class entries
  shuffled, the distance between two models is, to a good approximation, a function of how
  confident each one is, and a set of points described by one or two scalars embeds in few
  dimensions. My prediction for C-a1 assumed the distance would be additive in the two models; it
  is not, because the logarithm in Eq. 2 couples them. (This explanation was not tested further.)
- The control that keeps only the probability assigned to the true label (C-a2) reaches 0.92 on
  the post hoc subset, above the real networks at 0.85. The information it keeps is how well each
  sample has been learnt by each model. So the explained stress observed here does not need
  agreement between networks about which wrong classes get probability, and the three-dimensional
  number does not by itself show more than "different networks learn the same samples at similar relative speed". That
  statement is itself non-trivial and is part of what the paper describes, but it is a weaker
  statement than the phrase "same manifold" may suggest.
- Shuffled labels do not remove the effect, as the paper also reports (Appendix E.1). In this
  control the networks only partly fit the random labels (median final train error 21.7%).

### 3.4 Other sceptic's checks

| Check | Result | Predicted |
|---|---|---|
| C-c: two disjoint halves of the train probe | ES3 0.575 and 0.573; Pearson r between the distance matrices 0.9995; top three coordinates correlate at 0.9998, 0.9998, 0.9967 | difference below 0.03, r above 0.98: correct |
| S-N: N random probe samples, 5 draws each | N=10: 0.540 to 0.642; N=30: 0.555 to 0.606; N=100: 0.563 to 0.592; N=300: 0.571 to 0.580; N=1000: 0.569 to 0.579; N=2000: 0.574 | within 0.05 for N of 300 or more: correct |
| S-D: symmetrised KL (Eq. 15) | 0.490 | within 0.15 of Bhattacharyya: correct |
| S-D: mean per-sample squared Hellinger | 0.759 | no prediction |
| S-D: Euclidean distance on probabilities (ordinary PCA) | 0.786 | at least 0.70: correct |
| S-D: Hellinger distance of the joint model | 0.137 | below 0.10: wrong by 0.04; it does saturate |
| S-m: fewer models | single seeds 0.68 to 0.74, pooled 0.574 | single seed at least as high: correct |

The result is stable with respect to which and how many samples are used; a few hundred samples are
enough. It does depend on the distance: bounded distances (Hellinger per sample, Euclidean) give
higher values than the unbounded ones (Bhattacharyya, KL), which is consistent with the exploded
checkpoints dominating the unbounded ones.

### 3.5 Claim 2: one manifold from ignorance to truth, and what distinguishes trajectories

Train probe. Trajectory distance is Eq. 5: mean Bhattacharyya distance at equal progress, on 19
progress values from 0.05 to 0.95. For scale, ignorance and truth are 1.151 apart.

| Quantity | Value |
|---|---|
| Distance from the step-0 model to ignorance, 48 core runs | median 0.009, max 0.046 |
| Final progress of the 30 runs that end below 5% train error | at least 0.956 |
| Final distance to truth, 48 core runs | median 0.009, max 0.558 (a ViT/SGD run) |
| Consecutive checkpoints after step 10 with non-decreasing progress | 87.6% (worst run 71.4%) |
| Spearman correlation of progress with train accuracy over all core checkpoints | 0.968 |
| Trajectory distance, same configuration, different seed | 0.118 [0.111, 0.126] |
| Same architecture, different optimiser | 0.131 [0.117, 0.143] |
| Different architecture, same optimiser | 0.200 [0.186, 0.216] |
| ViT against the two convolutional networks | 0.182 [0.162, 0.201] |
| Run against the ignorance-truth geodesic | 0.198 [0.191, 0.204] |
| Ratio different architecture / different seed | 1.69 [1.61, 1.76] |
| Ratio different optimiser / different seed | 1.11 [1.02, 1.14] |
| Ratio different architecture / geodesic | 1.01 [0.97, 1.06] |
| Variant to base runs of the same architecture and optimiser (2 seeds, provisional) | lower learning rate 0.102; weight decay 0.105 |

![Figure 4](figures/fig4_progress_trajectories.png)

- Trajectories start at ignorance and, when the network fits the data, end at the truth; progress
  rises with training and tracks accuracy. Supported. Progress is not strictly monotone early in
  training (H4 predicted 90% non-decreasing steps and got 88%).
- The ordering seed < optimiser < architecture holds (H3), and a lower learning rate or weight
  decay moves a trajectory no more than a new seed does. This agrees with the paper's Fig. 7.
- H2a is refuted: I predicted that trajectories of different architectures would be less than half
  as far from each other as from the geodesic. They are equally far (ratio 1.01). Without the
  ResNet runs (post hoc) the ratio is 0.98 [0.95, 1.02], so the exploded checkpoints are not the
  reason. The paper gives a typical distance between configurations (about 0.15) and plots the
  distance to the geodesic against progress (Fig. S.7), but I found no number for the latter in the
  text, so this is a failure of my operationalisation of "same manifold", not a contradiction of a
  number in the paper. It does mean
  that, at this scale, the shared manifold is not tight compared with the most obvious reference
  curve.
- Different seeds of the same configuration are 0.12 apart at equal progress, a tenth of the
  ignorance-truth distance. Trajectories are similar, not identical.
- H2b (leave one architecture out, Eq. 12 in three dimensions): held-out against in-fit values are
  MLP 0.44 / 0.47, AllCNN 0.46 / 0.49, ViT 0.26 / 0.29, ResNet 0.64 / 0.20. The pre-registered
  threshold (at least 0.5, none below 0.3) is failed. Leaving an architecture out costs only about
  0.03, which favours a shared embedding, but three dimensions reproduce only 26% of the pairwise
  distances by Eq. 12 overall, and the ResNet row is distorted by its outliers. Inconclusive.

## 4. Claim / result / verdict

| Claim | Our result | Verdict |
|---|---|---|
| 1. Top three InPCA dimensions explain most of the stress on train data (paper 0.76) | 0.574 [0.546, 0.715] as pre-registered; 0.851 [0.836, 0.867] post hoc without the 6% of checkpoints farther than 2 from the truth | not reproduced as pre-registered (H1 in its partial band, margin rule failed); post hoc: reproduced |
| 1. Same on test data, lower than train (paper 0.63) | 0.521 [0.508, 0.647]; post hoc 0.737 [0.709, 0.762]; lower than train in both | not reproduced as pre-registered (partial band); post hoc: reproduced |
| 1. The low dimensionality is evidence of structure shared by the networks | entropy-matched permuted predictions score 0.75; keeping only the true-class probability scores 0.74 (0.92 post hoc), above the real networks; the real networks are ahead only from about 25 dimensions, post hoc | not reproduced for the three-dimensional number |
| 1. Many independent trajectories would not look like this | independent random walks: 0.36 to 0.39; real minus walks 0.22 (pre-registered rule needed 0.30), 0.46 post hoc | not reproduced as pre-registered; post hoc: reproduced |
| 1. Robust to the sample subset and its size (Appendix D.4) | halves agree to 0.002; stable from N = 300 | reproduced |
| 1. Holds for symmetrised KL (Appendix E.3) | 0.49 against 0.57 | reproduced (same level, both below the paper) |
| 1. Training on random labels is also low-dimensional (Appendix E.1) | 0.69 train probe, 0.70 test probe | reproduced |
| 2a. Trajectories start at ignorance, end at truth, progress parameterises them | start within 0.046; trained runs end with progress above 0.956; Spearman 0.97 with accuracy; 88% of steps non-decreasing | reproduced, with early non-monotonicity |
| 2a. Different architectures (including ViT and CNNs) lie on the same manifold | joint ES3 equals per-architecture ES3 only post hoc; between-architecture distance equals the distance to the geodesic (my H2a refuted); leave-one-out below threshold | not reproduced as pre-registered (H2a, H2b refuted; H2c undecided); post hoc: H2c holds |
| 2b. Architecture distinguishes trajectories more than optimiser, learning rate, weight decay or seed | 0.200 against 0.131, 0.102, 0.105, 0.118 | reproduced (learning rate and weight decay provisional, 2 seeds) |
| ImageNet, augmentation, network size, two-stage training, tangents | | not attempted |

## 5. Differences from the original setup

| Paper | Here |
|---|---|
| 2,296 configurations, 151,407 models, about 60,000 GPU hours | 96 runs, 2,880 models, 49.5 minutes on a laptop |
| Full CIFAR-10 training set, 200 to 300 epochs, zero train error for most | 10,000 training images, 30 epochs; ViT runs stop at 12 to 41% train error |
| Predictions on all 50,000 train and 10,000 test images | 2,000 train and 2,000 test images |
| Six architectures up to 43.9M parameters, including ConvMixer and wide ResNets | four architectures, 0.12M to 3.8M parameters; AllCNN at half width; ViT with 4 blocks and width 128 instead of 6 and 512 |
| SGD, SGD with Nesterov, Adam; batch sizes 200, 500, 1000 | SGD with Nesterov, Adam; batch size 200; learning rate x 0.3 as the variation |
| With and without augmentation | no augmentation |
| 10 seeds | 6 seeds (core), 2 (variants, shuffled) |
| About 70 checkpoints per run | 30 |
| `-log(0)` capped at 100 in the authors' code | floor of 1e-300 inside the logarithm (per-sample values up to about 690); float64 probabilities |
| Predictions in eval mode (`m.eval()` in `runner.py`) | same |
| Runs that stayed at 90% error removed | nothing removed in the pre-registered analysis |

## 6. Compute and commands

| Step | Command | Cost on this machine |
|---|---|---|
| Tests | `python -m pytest -q` | 28 passed, 6 s |
| Training | `PYTHONPATH=src python scripts/train.py --grid all --shard 0/2` and `--shard 1/2` in parallel | 49.5 min wall-clock; 97.2 min summed over runs (MPS, two processes sharing the GPU) |
| Analysis | `PYTHONPATH=src:scripts python scripts/analyze.py` | 12 to 14 min on 4 CPU threads |
| Figures | `PYTHONPATH=src python scripts/plot.py` | seconds; needs only the committed `results/` |
| Batch-norm diagnostic (post hoc) | `PYTHONPATH=src:scripts python scripts/diagnose_batchnorm.py` | seconds |

Apple Silicon laptop, PyTorch 2.15.0 with MPS, torchvision 0.29.2, numpy 2.4.6, scipy 1.17.1.
MPS training is not bit-reproducible, so a re-run of training gives slightly different numbers;
the analysis is deterministic given the saved logits (two runs gave identical numbers).
Per-run training logs are in `logs/`. Saved logits (`runs/`, 440 MB) are not committed; the two
core distance matrices are (`results/distance_core_*.npz`), and `tests/test_results.py` recomputes
the headline numbers from them.

The single-random-walk value quoted in section 3.3 and in the derivations:

```
PYTHONPATH=src python -c "
import numpy as np; from trainmanifold import geometry as g
w = np.cumsum(np.random.default_rng(0).standard_normal((200, 20000)), 0)
print(g.explained_stress(g.inpca(((w[:, None] - w[None]) ** 2).sum(-1))['lam'])[2])"
```

prints 0.9165548520856516.

## 7. What a reader should not conclude

- Not that the paper's result is wrong. The paper has 100 times more models, full training to
  interpolation, and larger networks; nothing here tests that regime.
- Not that the paper's result is confirmed. The pre-registered number missed, and the number that
  matches was obtained after an exclusion chosen with the data in view.
- Not that explained stress is useless. It is stable and reproducible; what this study adds is
  that it needs a null model, and that the natural null models already score 0.7 to 0.9.
- The ViT results describe under-trained ViTs.

## 8. Notes for the authors

Neutral observations from reading the paper and code, in case they are useful.

1. The formula printed under Eq. 9, `X_w = sum_u W_wu U_u |Lambda_uu|^(-1/2)`, gives time-like
   coordinates of the opposite sign to those of the embedded points. `lazy_embed` in
   `utils/embed.py` divides by `sign(e) sqrt(|e|)`, which is consistent with `X = U sqrt(|Lambda|)`.
   The same expression is in the arXiv TeX source (`methods.tex`). A short derivation and a test
   are in `docs/DERIVATIONS.md`, section 5.
2. The text says progress (Eq. 4) is found by bisection; `reparameterization.py` uses
   `scipy.optimize.minimize_scalar(method='bounded')`. Both find the same point when the cost is
   unimodal; I did not check whether it always is.
3. `dbhat` in `utils/distance.py` replaces infinite per-sample distances by 100 and negative ones
   by 0. I did not find this in the paper. With one-hot truth and float32 probabilities the cap can
   be reached, and it sets the scale of the largest distances.
4. `runner.py` records predictions after `m.eval()`, so with running batch-norm statistics; the
   paper's text does not say so as far as I could find. Here, eval-mode predictions of ResNets in
   the first 20 steps at learning rate 0.1 are extremely confident and wrong while train-mode
   predictions are not, and 6% of checkpoints change the explained stress from 0.85 to 0.57. It would help to know how sensitive the 0.76 is to the models that
   Fig. 4 counts as away from the manifold.
5. A control that keeps, for every model and sample, only the probability of the true label (the
   other entries permuted) gave a higher explained stress than the real predictions in this small
   study. A statement of what the explained stress of such a control is at full scale would make
   clear how much of the 0.76 is specific to shared structure beyond per-sample learning speed.
6. For trajectories that do not reach a given progress value, Eq. 5 needs a convention; I averaged
   over the progress values both runs reached.
7. The data on S3 mentioned in the README were not downloaded or checked here.
