# Reproducibility report: "The Training Process of Many Deep Networks Explores the Same Low-Dimensional Manifold"

Paper: Jialin Mao, Itay Griniasty, Han Kheng Teoh, Rahul Ramesh, Rubing Yang, Mark K. Transtrum,
James P. Sethna, Pratik Chaudhari. PNAS 121(12), 2024. arXiv:2305.01604v3.
Authors' code: https://github.com/grasp-lyrl/low-dimensional-deepnets (Apache-2.0), read at commit `86e1a18`.

This is an independent, small-scale study on one laptop. It has no connection to the authors and
nobody was contacted. Every number below comes from `scripts/train.py`, `scripts/analyze.py`
(`results/summary.json`) or `scripts/reanalyze.py` (`results/reanalysis.json`). A small-scale result
supports or fails to support a claim at this scale only. Equation and figure numbers are those of
the arXiv v3 PDF.

## Reproducibility summary

**Scope.** Two claims: (1) checkpoints of networks, represented by their predicted probabilities on
a fixed sample set, have pairwise Bhattacharyya distances that an InPCA embedding captures in a few
dimensions; (2) trajectories of different architectures, optimisers, regularisation and seeds lie
on the same manifold between ignorance and truth, and progress along it can be parameterised.

**Methodology.** InPCA, the distances, the geodesic, progress and the trajectory distance were
re-implemented from the paper's equations and tested on cases with known answers, including a
three-point case worked by hand and the outputs of the authors' own functions on a small input.
96 networks (MLP, AllCNN, ResNet, ViT; SGD with Nesterov momentum and Adam; 6 seeds; lower
learning rate, weight decay and shuffled-label variants) were trained for 30 epochs on 10,000
CIFAR-10 images, with 30 checkpoints each. Predictions were written down before training
(`PREDICTIONS.md`). Training took 49.5 minutes of wall-clock time on an Apple Silicon laptop GPU.

**Results.** Our pre-registered analysis did not reach the paper's value: the top three InPCA
dimensions explain 0.574 of the stress on the train probe (paper: 0.76 with 151,407 models) and
0.521 on the test probe (paper: 0.63). The shortfall is traced to one feature of our setup: 88 of
1,440 checkpoints, all at optimiser steps 1 to 27 and almost all ResNet, whose eval-mode
predictions (batch-norm running statistics that lag behind the weights) are very far from every
other model. 83 of the 88 are at steps 2 to 27, where our schedule takes eleven checkpoints per run
and the authors' schedule at the same batch size takes none (it records steps 0 and 1 and then
step 63); the other 5 are at step 1, which both record. With those checkpoints
excluded by a fixed rule (post hoc) the values are 0.851 and 0.737, above the paper's. The two
numbers are not like for like in either direction, so **we cannot call claim 1 refuted or
confirmed at this scale**. Controls: 48 unrelated random walks score 0.36 to 0.39, so the method
does not produce a high value from unrelated trajectories. Shuffling, within each class, which images each run finds
easy (a control added in review, with a prediction that turned out wrong) leaves the
three-dimensional value unchanged (0.852) while raising the distance between seeds of one
configuration from 0.115 to 0.259, so at this
scale the three-dimensional number is not what carries the evidence that networks learn the same
images in the same order; the distances themselves are. For claim 2: trajectories start at
ignorance and the trained ones end at the truth; a new architecture moves a trajectory more than a
new seed (ratio 1.69, permutation p at most 0.0001), as the paper reports; a new optimiser moves it
slightly more than a new seed (ratio 1.13), which is not significant among the runs that fit the
training set (p = 0.07).

**What was easy.** The method section is complete enough to implement from; the released code
resolves the remaining details. All formulas could be tested against closed-form cases.

**What was hard.** Choosing checkpoints: with an unbounded distance, a few checkpoints taken in the
first 30 optimiser steps decide the headline number. Deciding what a given explained stress is
evidence for at 48 runs: the paper's own analyses of this (random-label tasks, synthetic data,
several initial points, the four-point embedding) are at a scale this study does not reach.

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

Two further checks (`tests/test_authors_reference.py`):

- A three-point case by hand: squared distances 1, 1, 9 give eigenvalues 9/2, -5/6, 0 and an
  explained stress in one dimension of 1 - 5/sqrt(754).
- The authors' own functions. `scripts/make_authors_fixture.py` runs `dbhat` (utils/distance.py),
  `full_embed`, `explained_stress` and `lazy_embed` (utils/embed.py) from their repository on 12
  random models and saves the outputs. This repository's distance agrees to 2e-7 (theirs is
  float32), and the eigenvalues, coordinates, explained stress and projected points agree to 1e-9
  or better. Only numbers are stored; no code from their repository is included here.

Three details were taken from their code and are marked in the source: the sign in the projection
formula, the use of a bounded scalar minimiser for progress, and the existence of a cap on `-log(0)`.

### 2.1b Is the metric the same quantity as the paper's 0.76?

Yes. The paper defines it in Eq. 8: for a d-dimensional embedding, "the fraction of the centered
pairwise distance matrix W that is preserved" is

    1 - sqrt( sum_{k>d} Lambda_kk^2 / sum_i Lambda_ii^2 ),

with W = -LDL/2 (Eq. 6), D the matrix of Bhattacharyya distances (Eq. 2) and eigenvalues ordered by
magnitude. Their code computes the same expression from the largest-magnitude eigenvalues and the
Frobenius norm of W. The 0.76 (Fig. 2b) and our numbers are the same quantity on different sets of
models. Step by step:

| Step | Paper and authors' code | Here | Could it explain the gap? |
|---|---|---|---|
| Model | product over samples of per-sample class probabilities (Eq. 1) | same | no |
| Distance | Eq. 2: mean over samples of -log sum_c sqrt(p q) | same; equals `dbhat` on a test input | no |
| Numerics | float32; `-log(0)` replaced by 100, negatives by 0 | float64; floor of 1e-300 inside the logarithm | tested: no. Their convention gives 0.567 instead of 0.574, and the same 0.851 post hoc |
| InPCA | Eq. 6, order by magnitude, X = U sqrt(abs(Lambda)) | same; equals `full_embed` on a test input | no |
| Explained stress | Eq. 8 | same; equals `explained_stress` on a test input | no |
| Which models | raw checkpoints (no interpolation); 151,407 models; models with 90% error and models farther than 2 from the truth are kept (Figs. 3, 4) | raw checkpoints; all 1,440 kept | see next rows |
| When checkpoints are taken | `runner.py`: step 0, then 4 per epoch for 5 epochs, every epoch to 25, then sparser. At batch 200 (250 steps per epoch): steps 0, 1, 63, 125, ... At batch 1,000: 0, 1, 13, 25, ... | geometric in steps: 0, 1, 2, 3, 4, 5, 7, 8, 11, 13, 17, 21, 27, 34, ..., 1500 | **yes**: 11 of our 30 checkpoints lie in steps 2 to 27, which their batch-200 schedule does not record; 83 of our 88 distant checkpoints are there |
| Batch norm at evaluation | `m.eval()`, running statistics, PyTorch default momentum | same | the convention is shared; its effect depends on the row above |
| Batch norm details | FC and wide ResNet use `affine=False`; pre-activation wide ResNet; no warm-up of running statistics found in the CIFAR code (the paper describes one as a fix it did not have for ImageNet) | affine batch norm; post-activation ResNet; running statistics set from 5 batches before step 0 | unknown |
| Filtering | networks that failed numerically removed; `project()` in utils/embed.py keeps configurations with final train error below 0.1, and I could not determine whether Fig. 2 used it | none; dropping the 12 ViT runs (the only ones above 10%) gives 0.567 | no |
| Samples | all 50,000 train images, 10,000 test images | 2,000 of each | no (Appendix D.4; halves agree to 0.002 here) |
| Eq. 5 | only networks trained to zero error, averaged over initialisations | all 48 runs, run by run; redone for the 30 runs below 5% train error in section 3.5 | affects claim 2b only |
| Scale | 2,296 configurations, 200 to 300 epochs, full data, larger networks | section 5 | unknown; the paper reports higher values for fewer models (0.84 for 792 ImageNet models) |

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
0.001. Batch-norm running statistics are set from five batches before step 0 (the fix the
paper's Appendix C describes for networks that do not start near ignorance), so that untrained
networks predict close to uniform. Predictions are computed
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

The independent unit is a training run; all 30 checkpoints of a run are always kept together.
Seeds are fixed (0 to 5) and reported. The design is a fixed 4 x 2 factorial with 6 seeds per cell.

- **Explained stress.** The main interval is a percentile bootstrap (1,000 resamples) that resamples
  the 6 runs inside each architecture x optimiser cell, so every resample has the same design as
  the study. Two others are given beside it: an unstratified bootstrap over the 48 runs (the one
  written in `PREDICTIONS.md`; it lets the number of ResNet runs vary, which widens it), and a
  bootstrap over the 6 seed blocks (runs with the same seed share the minibatch order). The
  leave-one-run-out range is a fourth view. Explained stress of a pooled set is not a mean, a
  resample contains duplicated runs, and for the pre-registered value the point estimate sits at
  the lower end of every interval. These intervals therefore describe how much the number depends
  on which runs are in the set. I did not verify their coverage and make no coverage claim.
- **Trajectory distances.** Intervals resample the 6 seed blocks (1,000 resamples), which is coarse.
  The ordering claims are also tested by permutation (10,000 permutations, one-sided): optimiser
  labels are shuffled among the runs of one architecture, or architecture labels among the runs of
  one optimiser, with whole runs kept intact. Pairs of runs with the same seed are left out of
  these tests because they share the minibatch order and, within an architecture, the initial
  weights.
- Variant-grid results (learning rate, weight decay) and the shuffled-label control rest on 2 seeds
  and are provisional.
- About twenty predictions and six permutation tests are reported; no correction for multiple
  comparisons is applied, and single results near a threshold should be read with that in mind.

## 3. Results

"ES3" is the explained stress (Eq. 8) of the top three InPCA dimensions of the Bhattacharyya
distance matrix. Intervals are 95% bootstrap intervals over runs within cell (section 2.4).

### 3.1 Claim 1, as pre-registered

| Quantity | Paper | This study |
|---|---|---|
| ES3, train data | 0.76 (151,407 models) | 0.574 [0.564, 0.684] (1,440 models, train probe) |
| ES3, test data | 0.63 | 0.521 [0.514, 0.630] (test probe) |
| Same, other views of the train value | | unstratified bootstrap [0.542, 0.732]; seed blocks [0.568, 0.681]; leave one run out 0.570 to 0.633 |
| Explained stress in 10 / 50 dimensions, train | 0.86 / 0.98 | 0.847 / 0.979 |
| Sign of the top three eigenvalues, train | +, -, + (PC2 time-like) | +, -, + |
| ES3, core + variants (2,400 models), train / test | | 0.620 / 0.550 |
| ES3, one seed at a time (8 runs each), train | | 0.678 to 0.740 |
| ES3, one architecture at a time, train | | MLP 0.858, AllCNN 0.854, ResNet 0.497, ViT 0.853 |

The value is below the pre-registered expectation of at least 0.70 and above the refutation
threshold of 0.50: by the rule in `PREDICTIONS.md`, H1 is partial. The second pre-registered
failure rule (the real value must exceed the independent-random-walk control by 0.30) is met:
0.574 - 0.357 = 0.217. By the pre-registered rules, claim 1 is therefore not reproduced at the
paper's level, and this stays the headline of the reproduction protocol. (The interval printed in
the first version of this report, [0.546, 0.715], was the unstratified bootstrap with 200
resamples.)

The 10- and 50-dimensional values match the paper closely, and so does the Minkowski signature of
the top three axes. Neither had a pre-registered threshold.

### 3.2 Where the shortfall comes from (post hoc)

This subsection was not planned. Everything in it was chosen after seeing the result of 3.1.

**Observation.** 88 of the 1,440 core checkpoints are farther than 2 from the truth in
Bhattacharyya distance on the train probe (ignorance is 1.15 from the truth; the largest value is
270.8). All 88 are at optimiser steps 1 to 27: 66 ResNet/SGD, 18 ResNet/Adam, 3 AllCNN/SGD,
1 MLP/SGD. The Bhattacharyya distance is unbounded, so these points dominate the distance matrix.

**Cause.** `scripts/diagnose_batchnorm.py` (output in `logs/diagnose_batchnorm.txt`) repeats the
first 27 steps of one ResNet/SGD run (seed 0; one run only). In eval mode, with batch-norm running
statistics, the probe loss climbs to 186 at step 12 and is back near 3 by step 25; in train mode,
with the statistics of the probe batch, it stays between 1.8 and 2.7. So at these steps the weights
are ordinary and the extreme predictions come from running statistics (momentum 0.1) that lag
behind fast-changing activations. It is a property of how an early checkpoint is evaluated, not
of the training trajectory in weight space.

**Is this specific to our setup?** Partly.
- The evaluation convention is the authors': `runner.py` records predictions after `m.eval()`.
- The sampling is ours. Eleven of our 30 checkpoints lie in steps 2 to 27, and 83 of the 88 distant
  checkpoints are among them. The authors' schedule at batch size 200 records step 1 and then
  step 63 (section 2.1b), so their batch-200 runs are not sampled in this window. The remaining 5
  distant checkpoints are ResNet/SGD at step 1, which their schedule records at every batch size. Their batch-1,000 runs are (steps 13, 25, 37), at a larger learning
  rate, and the paper reports that its early models with distance above 2 from the truth come from
  SGD with batch sizes above 500 (Fig. 4b and the text around it). That would be consistent with
  the same effect, but I did not check it.
- The paper's Appendix C expects running estimates to settle within 5 to 10 minibatch updates. In
  our narrow ResNet at learning rate 0.1 it takes about 25.
- The cap in the authors' distance code is not the reason: with their numeric convention our
  value is 0.567 (largest pairwise distance 73.5 against 68.6 here).

**The named post hoc rule.** Drop every checkpoint whose Bhattacharyya distance to the truth on
the train probe exceeds 2, and recompute everything on the remaining 1,352 models (the same models
for the test probe). The threshold is the one the paper uses to describe models "away from the
main manifold" (Fig. 4). The paper keeps such models in its 0.76; it removes them only for the
four-point embedding of its Discussion.

| Quantity (post hoc, 1,352 models) | Value |
|---|---|
| ES3, train probe | 0.851 [0.844, 0.856]; unstratified [0.835, 0.865]; leave one run out 0.849 to 0.854 |
| ES3, test probe | 0.737 [0.720, 0.742]; unstratified [0.710, 0.763] |
| ES3, one architecture at a time, train | MLP 0.860, AllCNN 0.858, ResNet 0.892, ViT 0.853 |
| Sign of the top three eigenvalues | +, +, + |

**Every exclusion that was tried**, so that the reader can see how much the choice matters
(`results/reanalysis.json`, section `exclusions`):

| Rule | Models kept | ES3 train | ES3 test |
|---|---|---|---|
| none (pre-registered) | 1,440 | 0.574 | 0.521 |
| distance to truth at most 5 | 1,393 | 0.819 | 0.717 |
| distance to truth at most 3 | 1,376 | 0.846 | 0.739 |
| **distance to truth at most 2 (the named rule)** | 1,352 | 0.851 | 0.737 |
| distance to truth at most 1.5 | 1,247 | 0.877 | 0.774 |
| steps 2 to 12 dropped for all runs | 1,104 | 0.775 | 0.643 |
| steps 2 to 25 dropped for all runs | 960 | 0.877 | 0.762 |
| steps 2 to 40 dropped for all runs | 864 | 0.883 | 0.766 |
| steps 2 to 62 dropped for all runs (what the authors' batch-200 schedule would not record) | 768 | 0.890 | 0.775 |
| steps 1 to 62 dropped for all runs | 720 | 0.912 | 0.778 |
| steps 2 to 100 dropped for all runs | 672 | 0.894 | 0.783 |
| ViT runs dropped (the runs above 10% final train error) | 1,080 | 0.567 | 0.516 |
| ResNet runs dropped | 1,080 | 0.822 | 0.717 |

Any rule that removes the early eval-mode checkpoints moves the train value from 0.57 to between
0.78 and 0.91; removing the under-trained ViT runs does not move it.

**What this does and does not establish.** Our pre-registered analysis did not reach the paper's
value. The shortfall is traced to early checkpoints evaluated with lagging batch-norm statistics,
which our schedule samples densely. With them excluded the value is above the paper's. Neither
comparison is like for like: the pre-registered set contains a kind of checkpoint that most of the
paper's runs do not record, and the post hoc set has 100 times fewer models than the paper's and
none of its distant ones (the paper reports 0.84 for its 792 ImageNet models, and notes that the
top three eigenvalues are all positive when few models are embedded, as here). We therefore cannot
call the 0.76 refuted or confirmed at this scale.

Figure 1 shows both embeddings; Figure 2 the spectra.

![Figure 1](figures/fig1_embedding.png)

![Figure 2](figures/fig2_spectrum.png)

### 3.3 Controls: what is a given explained stress evidence for?

These controls are additions of this study, not claims of the paper. All use the core grid and the
train probe; each is computed on the same models as the value it is compared with.

![Figure 3](figures/fig3_controls.png)

| Control | What it keeps | What it removes | ES3, all models | ES3, post hoc subset | Predicted |
|---|---|---|---|---|---|
| Trained networks | | | 0.574 | 0.851 | at least 0.70 |
| C-a3: 48 independent random walks in logit space with the real mean entropy at each checkpoint | a smooth trajectory per run, the entropy schedule | everything shared between runs, including a common end point | 0.357 | 0.389 | below 0.25: **wrong** |
| C-a4 (added in review): probe images shuffled within class, one shuffle per run | every run's own trajectory exactly; common start and end; correct labels | agreement between runs on which images are learnt early | 0.589 | 0.852 | a fall of at least 0.10 on the subset: **wrong** |
| C-a2: true-class probability kept, the nine other entries permuted | loss and progress of every model; how well each image is learnt by each model | agreement on which wrong classes get probability | 0.740 | 0.922 | 0.3 to 0.7 and below the real value: **wrong** |
| C-a1: class entries of every probability vector permuted independently | the sorted probabilities (confidence) of every model on every image | which class is predicted | 0.747 | 0.734 | below 0.10: **wrong** |
| One random walk alone (mean of 48) | | | 0.899 | 0.906 | 0.917 analytically |
| C-b: networks trained on shuffled labels, train / test probe (2 seeds) | | learnable labels | 0.688 / 0.698 | | at least 0.60: correct |

Explained stress at more dimensions (train probe):

| | d = 3 | d = 5 | d = 10 | d = 25 | d = 50 |
|---|---|---|---|---|---|
| Trained networks, all models | 0.574 | 0.728 | 0.847 | 0.944 | 0.979 |
| C-a4, all models | 0.589 | 0.743 | 0.863 | 0.941 | 0.965 |
| C-a1, all models | 0.747 | 0.797 | 0.853 | 0.910 | 0.923 |
| C-a2, all models | 0.740 | 0.812 | 0.878 | 0.949 | 0.974 |
| Trained networks, post hoc subset | 0.851 | 0.892 | 0.935 | 0.974 | 0.984 |
| C-a4, post hoc subset | 0.852 | 0.871 | 0.896 | 0.931 | 0.961 |
| C-a1, post hoc subset | 0.734 | 0.738 | 0.746 | 0.768 | 0.798 |
| C-a2, post hoc subset | 0.922 | 0.932 | 0.941 | 0.946 | 0.950 |

Mean Bhattacharyya distance between checkpoints of different runs at the same optimiser step
(post hoc subset):

| | Trained networks | C-a4 |
|---|---|---|
| Same architecture and optimiser, other seed | 0.115 | 0.259 |
| Any other run | 0.211 | 0.307 |

What the controls show:

- **The method does not produce a high value by itself.** Unrelated trajectories embedded together
  score 0.36 to 0.39 (C-a3), although each one alone scores 0.90
  (`docs/DERIVATIONS.md`, section 4), and equidistant points score about d/2m. The paper's own
  comparisons point the same way: with synthetic data, trajectories started from more initial
  points have a lower explained stress, and the models at those initial points are not
  low-dimensional (Appendix F, Figs. S.17 and S.18). The trained networks exceed C-a3 by 0.22 in
  the pre-registered set (the pre-registered margin was 0.30) and by 0.46 post hoc.
- **C-a1 and C-a2 keep the structure the paper proposes as the cause.** The paper's Discussion
  suggests that the manifolds are low-dimensional because different networks fit the same easy
  images first and the same hard images last. C-a2 keeps, for every model and
  image, the probability of the true class, and C-a1 keeps every model's confidence on every
  image. Their high values are what that explanation predicts. They show that the value seen
  here does not need agreement about wrong classes; they do not show that it arises without shared
  structure. My predictions for both were wrong because I had assumed these controls destroy the
  shared structure.
- **C-a4 removes the agreement within classes and the three-dimensional value does not move**
  (0.852 against 0.851; prediction refuted; one shuffle draw, and a second draw during development
  agreed to 0.001). Agreement about which classes are easy survives this control, because images
  are shuffled only within their class. The distances do move: two seeds of one configuration are
  0.115 apart at the same step and would be 0.259 apart if they did not agree on which images of a
  class are easy (any two runs: 0.211 and 0.307), and from five dimensions on the trained networks
  are explained better than C-a4. So in this study
  the agreement between networks is real and clearly visible in the distances and in the spectrum
  beyond the first few dimensions, but ES3 is not sensitive to it. At 48 runs, ES3 is accounted for
  by what C-a4 keeps: every run starts at ignorance, ends at the truth, and passes through a
  similar distribution of per-image confidence on the way, with any ordering of difficulty between
  classes intact. That is in line with the second cause
  the paper names (training starts near one point of prediction space), and with its remark that
  the geodesic is also captured by the top dimensions.
- **Shuffled labels do not remove the effect** (C-b), as the paper reports for its random-label
  tasks (Appendix E.1). Here the networks only partly fit the random labels (median final train
  error 21.7%), the design differs from the paper's two-stage experiment, and there are 2 seeds.

What the controls do not show: anything about the paper's regime. With 2,296 configurations and
151,407 models the first three dimensions may respond to shared structure in a way they do not for
48 runs; that was not tested. Nothing here is evidence of a flaw in the paper's analysis.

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
higher values than the unbounded ones (Bhattacharyya, KL), which is consistent with the early eval-mode
checkpoints of section 3.2 dominating the unbounded ones.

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
- The pre-registered ordering seed < optimiser < architecture holds (H3). Architecture against seed
  is clear; optimiser against seed is small and depends on the subset (table at the end of this
  section). A lower learning rate or weight decay moved a trajectory no more than a new seed did,
  but that rests on 2 seeds. The direction agrees with the paper's Fig. 7 and its statement that
  within an architecture the differences between configurations are marginal.
- The ViT runs end at 12 to 41% train error, so every comparison that involves ViT describes
  under-trained ViTs and cannot be set against the paper's ViTs, most of which fit the data.
- H2a is refuted: I predicted that trajectories of different architectures would be less than half
  as far from each other as from the geodesic. They are equally far (ratio 1.01). Without the
  ResNet runs (post hoc) the ratio is 0.98 [0.95, 1.02], so the early eval-mode checkpoints are not the
  reason. The paper gives a typical distance between configurations (about 0.15) and plots the
  distance to the geodesic against progress (Fig. S.7), but I found no number for the latter in the
  text, and the paper itself states that the geodesic is far from all trajectories. So H2a was my own
  criterion for "same manifold", it failed, and it has no counterpart in the paper that it could
  contradict.
- Different seeds of the same configuration are 0.12 apart at equal progress, a tenth of the
  ignorance-truth distance. Trajectories are similar, not identical.
- H2b (leave one architecture out, Eq. 12 in three dimensions): held-out against in-fit values are
  MLP 0.44 / 0.47, AllCNN 0.46 / 0.49, ViT 0.26 / 0.29, ResNet 0.64 / 0.20. The pre-registered
  threshold (at least 0.5, none below 0.3) is failed. Leaving an architecture out costs only about
  0.03, which favours a shared embedding, but three dimensions reproduce only 26% of the pairwise
  distances by Eq. 12 overall, and the ResNet row is distorted by its outliers. Inconclusive.

**Ordering re-analysis (added in review; `results/reanalysis.json`, section `ordering`).** Pairs of
runs with the same seed are left out; intervals resample the 6 seed blocks; p-values are one-sided
permutation tests (section 2.4; the smallest possible value with 10,000 permutations is 0.0001).

| Runs | Other seed | Other optimiser | Other architecture | Optimiser / seed | Architecture / seed |
|---|---|---|---|---|---|
| all 48 | 0.118 | 0.134 | 0.200 | 1.13 [1.09, 1.16], p = 0.0003 | 1.69 [1.62, 1.77], p = 0.0001 |
| the 30 below 5% train error (MLP, ResNet, AllCNN/SGD) | 0.154 | 0.173 | 0.229 | 1.12 [1.08, 1.16], p = 0.07 | 1.49 [1.42, 1.55], p = 0.0001 |
| the 36 that are not ViT | 0.137 | 0.157 | 0.214 | 1.14 [1.10, 1.18], p = 0.0001 | 1.55 [1.48, 1.62], p = 0.0001 |

Architecture against seed is robust to the subset. Optimiser against seed is a small effect; it is
not significant among the runs that fit the training set, where only MLP and ResNet have both
optimisers (AllCNN with Adam ends at 8% train error, and its difference from AllCNN with SGD may
be a difference in how far training got). The paper computes Eq. 5 only for networks trained to
zero error, so the second row is the closest to its protocol.

## 4. Claim / paper / ours / verdict

Verdict words: *reproduced* (a pre-registered criterion was met), *consistent* (agrees, no
pre-registered criterion), *inconclusive at this scale*, *not attempted*. Limits are stated in the
row they apply to.

| Claim | Paper | Ours | Verdict |
|---|---|---|---|
| 1. Top three InPCA dimensions explain most of the stress, train data | 0.76, 151,407 models | pre-registered 0.574 [0.564, 0.684]; post hoc without checkpoints farther than 2 from the truth 0.851 [0.844, 0.856] | **inconclusive at this scale.** The pre-registered analysis did not reach the paper's value (H1 in its partial band; margin over random walks 0.22, below the required 0.30). The shortfall is traced to early eval-mode batch-norm checkpoints that our schedule samples and most of the paper's runs do not; with them excluded the value is above the paper's. Neither refuted nor confirmed |
| 1. Same on test data, lower than on train data | 0.63 | pre-registered 0.521 [0.514, 0.630]; post hoc 0.737 [0.720, 0.742]; lower than train in both | level: inconclusive at this scale, for the same reason. Ordering test below train: reproduced |
| 1. Explained stress in 10 and 50 dimensions; PC2 time-like | 0.86, 0.98; +, -, + | 0.847, 0.979; +, -, + (pre-registered set). Post hoc: 0.935, 0.984; +, +, + | consistent in the pre-registered set; no criterion was pre-registered |
| 1. Robust to the sample subset and its size (Appendix D.4) | qualitative | halves agree to 0.002; stable from N = 300 | reproduced |
| 1. Holds for symmetrised KL (Appendix E.3) | qualitative | 0.49 against 0.57 for Bhattacharyya | reproduced by the pre-registered criterion (within 0.15); both carry the early-checkpoint effect |
| 1. Training on random labels is also low-dimensional (Appendix E.1) | qualitative; two-stage design | 0.69 train probe, 0.70 test probe; one-stage design, 2 seeds, labels only partly fitted | consistent; provisional |
| 2a. Trajectories start near ignorance and end near truth; progress parameterises them | Figs. 2, 8 | start within 0.046; the 30 runs that fit the data end with progress above 0.956; Spearman 0.97 with accuracy; 88% of steps non-decreasing (predicted 90%) | reproduced for MLP, AllCNN, ResNet, with early non-monotonicity; ViT inconclusive (12 to 41% train error) |
| 2a. Different architectures, including ViT and CNNs, lie on the same manifold | Figs. 2, 7; typical distance between configurations about 0.15 | between-architecture distance 0.200, equal to the distance to the geodesic (my criterion H2a refuted); leave-one-architecture-out below my threshold (H2b); joint ES3 within 0.10 of per-architecture ES3 only post hoc (H2c) | **inconclusive at this scale.** By the pre-registered rule this claim fails in the form I operationalised it; H2a has no counterpart in the paper, four small architectures stand in for six, and the ViTs are under-trained |
| 2b. Architecture distinguishes trajectories more than seed | Fig. 7 | ratio 1.69 [1.62, 1.77]; 1.49 [1.42, 1.55] among runs that fit the data; permutation p at most 0.0001 | reproduced |
| 2b. Optimiser matters little within an architecture | Fig. 7 and its discussion | optimiser / seed 1.13 [1.09, 1.16]; among runs that fit the data 1.12, p = 0.07 | consistent |
| 2b. Learning rate and weight decay matter little | Fig. 7 | 0.102 and 0.105 against 0.118 for a new seed | inconclusive at this scale (2 seeds) |
| 2b. Batch size, augmentation, SGD without momentum | Fig. 7 | | not attempted |
| ImageNet; network size; two-stage training from random-label corners; tangents; random-forest variable importance; synthetic data | | | not attempted |

Controls added by this study (section 3.3) are not verdicts on the paper: unrelated random walks
score 0.36 to 0.39; shuffling image identity within class per run leaves ES3 unchanged and raises the
distance between seeds of one configuration from 0.115 to 0.259.

## 5. Differences from the original setup

| Paper | Here |
|---|---|
| 2,296 configurations, 151,407 models, about 60,000 GPU hours | 96 runs, 2,880 models, 49.5 minutes on a laptop |
| Full CIFAR-10 training set, 200 to 300 epochs, zero train error for most | 10,000 training images, 30 epochs; ViT runs stop at 12 to 41% train error |
| Predictions on all 50,000 train and 10,000 test images | 2,000 train and 2,000 test images |
| Six architectures up to 43.9M parameters, including ConvMixer and pre-activation wide ResNets | four architectures, 0.12M to 3.8M parameters; AllCNN at half width; ViT with 4 blocks and width 128 instead of 6 and 512 |
| SGD, SGD with Nesterov, Adam; batch sizes 200, 500, 1000 | SGD with Nesterov, Adam; batch size 200; learning rate x 0.3 as the variation |
| With and without augmentation | no augmentation |
| 10 seeds | 6 seeds (core), 2 (variants, shuffled) |
| About 70 checkpoints per run; at batch 200 the first two after initialisation are at steps 1 and 63 | 30, eleven of them in steps 2 to 27 |
| Eq. 5 for networks trained to zero error, averaged over initialisations | all 48 runs, run by run; also the 30 runs below 5% train error |
| `-log(0)` capped at 100 in the authors' code | floor of 1e-300 inside the logarithm (per-sample values up to about 690); float64 probabilities. Tested: no material effect (section 2.1b) |
| Predictions in eval mode (`m.eval()` in `runner.py`) | same |
| Runs that stayed at 90% error removed | nothing removed in the pre-registered analysis |

## 6. Compute and commands

| Step | Command | Cost on this machine |
|---|---|---|
| Tests | `python -m pytest -q` | 40 passed, 6 s |
| Training | `PYTHONPATH=src python scripts/train.py --grid all --shard 0/2` and `--shard 1/2` in parallel | 49.5 min wall-clock; 97.2 min summed over runs (MPS, two processes sharing the GPU) |
| Analysis | `PYTHONPATH=src:scripts python scripts/analyze.py` | 12 to 14 min on 4 CPU threads; needs `runs/` |
| Review re-analysis | `PYTHONPATH=src python scripts/reanalyze.py` | about 30 min on one core (bootstraps); needs only the committed `results/` |
| Derived distance matrices | `PYTHONPATH=src python scripts/reanalyze.py --with-runs` | 30 s; needs `runs/` |
| Figures | `PYTHONPATH=src python scripts/plot.py` | seconds; needs only the committed `results/` |
| Batch-norm diagnostic (post hoc) | `PYTHONPATH=src:scripts python scripts/diagnose_batchnorm.py` | seconds |
| Authors' reference fixture | `python -I scripts/make_authors_fixture.py <clone of the authors' repository>` | seconds; needs torch |

Apple Silicon laptop, PyTorch 2.15.0 with MPS, torchvision 0.29.2, numpy 2.4.6, scipy 1.17.1.
MPS training is not bit-reproducible, so a re-run of training gives slightly different numbers;
the analysis is deterministic given the saved logits: during the review `analyze.py` was run again
into an empty directory and all 399 numbers in `summary.json` came out identical.

What can be recomputed from the committed files alone: every explained-stress value of the trained
networks, every exclusion row, all intervals, the ordering tests, control C-a4 and the
authors'-convention check (their distance matrices are committed), and all figures. What needs the
saved logits (`runs/`, 440 MB, not committed; regenerate with `train.py`): controls C-a1, C-a2,
C-a3, C-b, the sensitivity to N and to the distance, and progress. `tests/test_results.py`
recomputes the headline numbers, every exclusion row, C-a4 and the ordering point estimates.

The single-random-walk value quoted in section 3.3 and in the derivations:

```
PYTHONPATH=src python -c "
import numpy as np; from trainmanifold import geometry as g
w = np.cumsum(np.random.default_rng(0).standard_normal((200, 20000)), 0)
G = w @ w.T; d = np.diag(G)
print(g.explained_stress(g.inpca(d[:, None] + d[None] - 2 * G)['lam'])[2])"
```

prints 0.9165548520856502.

## 7. What a reader should not conclude

- Not that the paper's result is wrong. The paper has 100 times more models, full training to
  interpolation, larger networks and a checkpoint schedule that mostly avoids the window in which
  our outliers occur; nothing here tests that regime.
- Not that the paper's result is confirmed. The pre-registered number missed, and the number that
  exceeds the paper's was obtained after an exclusion chosen with the data in view, on a set that
  is not comparable with the paper's.
- Not that InPCA or explained stress produce low dimensionality by themselves. Unrelated
  trajectories score 0.36 to 0.39.
- Not that networks here fail to share structure. Seeds of one configuration are less than half as
  far apart as they would be without agreement on which images are easy. What this study adds is
  narrower: with 48 runs, the three-dimensional explained stress does not register that agreement,
  and it is sensitive to a few early checkpoints.
- Nothing about ViTs that fit their training data: the ViT results describe under-trained ViTs.
- Nothing about augmentation, batch size, network size or ImageNet.

## 8. Notes for the authors

Observations from reading the paper and code, offered in case they are useful. They were not sent
to anyone.

1. The formula printed under Eq. 9, `X_w = sum_u W_wu U_u |Lambda_uu|^(-1/2)`, gives time-like
   coordinates of the opposite sign to those of the embedded points. `lazy_embed` in
   `utils/embed.py` divides by `sign(e) sqrt(|e|)`, which is consistent with `X = U sqrt(|Lambda|)`.
   A short derivation and a test are in `docs/DERIVATIONS.md`, section 5.
2. The text says progress (Eq. 4) is found by bisection; `reparameterization.py` uses
   `scipy.optimize.minimize_scalar(method='bounded')`. Both find the same point when the cost is
   unimodal; I did not check whether it always is.
3. `dbhat` in `utils/distance.py` replaces infinite per-sample distances by 100 and negative ones
   by 0. I did not find this in the paper. In this study it changed ES3 by less than 0.01.
4. `runner.py` records predictions after `m.eval()`, so with running batch-norm statistics; I did
   not find this stated in the paper. Here, eval-mode predictions of a narrow ResNet in roughly the
   first 25 steps at learning rate 0.1 are extremely confident and wrong while train-mode
   predictions are not, and such checkpoints (6% of the set) change ES3 from 0.85 to 0.57. The
   released schedule records batch-200 runs at steps 1 and 63, so it largely avoids this window,
   but batch-1,000 runs are recorded at steps 13 and 25. A reader would benefit from knowing how
   much the 0.76 changes when the models that Fig. 4 counts as away from the manifold are left out.
5. A control that shuffles the probe images within each class, independently for every run, left
   the three-dimensional explained stress unchanged in this small study while raising the
   distance between seeds of one configuration from 0.115 to 0.259. Its value at full scale would say how much of the 0.76 reflects
   agreement on which images are learnt first, as opposed to a common start and end point.
6. For trajectories that do not reach a given progress value, Eq. 5 needs a convention; I averaged
   over the progress values both runs reached.
7. The data on S3 mentioned in the README were not downloaded or checked here.
