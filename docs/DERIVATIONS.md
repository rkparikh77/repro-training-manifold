# Derivations

Every formula the code relies on, with the test that checks it numerically
(`tests/test_geometry.py`). Equation numbers in square brackets are those of Mao et al. (2024),
arXiv:2305.01604v3. Notation: $N$ samples, $C$ classes, a model $u$ assigns
$p^n_u(c)$ to class $c$ of sample $n$, and the joint model is
$P_u(\vec y)=\prod_n p^n_u(y_n)$ [1].

Assumptions used throughout: predictions on different samples are independent given the weights
(the product form [1]); all probabilities are finite and sum to one per sample.

## 1. Bhattacharyya distance of the joint model is a per-sample average [2]

The Bhattacharyya coefficient of two joint models is

$$\mathrm{BC}(P_u,P_v)=\sum_{\vec y}\sqrt{P_u(\vec y)P_v(\vec y)}
=\sum_{y_1}\cdots\sum_{y_N}\prod_{n}\sqrt{p^n_u(y_n)p^n_v(y_n)}
=\prod_n\sum_c\sqrt{p^n_u(c)p^n_v(c)} .$$

The last step is the distributive law: a sum over all $C^N$ sequences of a product of factors that
each depend on one coordinate equals the product of the per-coordinate sums. Hence

$$d_B(P_u,P_v)=-\frac1N\log \mathrm{BC}=-\frac1N\sum_n\log\sum_c\sqrt{p^n_u(c)p^n_v(c)} .$$

Test: `test_bhattacharyya_equals_brute_force_over_all_label_sequences` sums over all 27 label
sequences for $N=3$, $C=3$.

Consequences, checked in `test_bhattacharyya_special_points`:

- Truth $P_*$ is one-hot at $y^*_n$, so $\sum_c\sqrt{p^n_u(c)p^n_*(c)}=\sqrt{p^n_u(y^*_n)}$ and
  $d_B(P_u,P_*)=-\frac{1}{2N}\sum_n\log p^n_u(y^*_n)$, half the cross-entropy loss.
- Ignorance $P_0$ is uniform, so $d_B(P_0,P_*)=-\log\sqrt{1/C}=\tfrac12\log C$, which is 1.151 for
  $C=10$. This is the length scale against which distances in the report are read.

Why not the Hellinger distance of the joint model: $d_H=2(1-\mathrm{BC})=2(1-e^{-N d_B})$, which
is within $10^{-9}$ of 2 as soon as $N d_B>21$. With $N=2000$ every pair of distinguishable models
is at distance 2 (`test_joint_hellinger_saturates_but_bhattacharyya_does_not`).

## 2. InPCA is an isometric embedding into a Minkowski space [6, 7]

Let $D\in\mathbb R^{m\times m}$ be symmetric with zero diagonal, $L=I-\tfrac1m\mathbf 1\mathbf 1^\top$
and $W=-\tfrac12LDL$. Write $W=U\Lambda U^\top$ and $X=U\sqrt{|\Lambda|}$, so that
$W_{uv}=\sum_k \mathrm{sign}(\Lambda_{kk})X_{uk}X_{vk}$. Then

$$\sum_k\mathrm{sign}(\Lambda_{kk})(X_{uk}-X_{vk})^2=W_{uu}+W_{vv}-2W_{uv}.$$

Expanding $W=-\tfrac12(D-\mathbf 1 r^\top-r\mathbf 1^\top+\bar d\,\mathbf 1\mathbf 1^\top)$ with
row means $r_u=\tfrac1m\sum_{v}D_{uv}$ and grand mean $\bar d$:

$$W_{uu}+W_{vv}-2W_{uv}=-\tfrac12\left(D_{uu}+D_{vv}-2D_{uv}\right)=D_{uv},$$

because the $r$ and $\bar d$ terms cancel and $D_{uu}=D_{vv}=0$. So the full embedding reproduces
every entry of $D$ exactly, whatever the signs of the eigenvalues; negative eigenvalues give
"time-like" coordinates that subtract. If $D$ holds squared Euclidean distances, $W$ is the centred
Gram matrix, all eigenvalues are non-negative and this is classical MDS, equal to PCA.

Tests: `test_inpca_recovers_euclidean_configuration` (points in $\mathbb R^3$, eigenvalues equal
those of the covariance) and `test_inpca_is_isometric_with_a_time_like_coordinate` (points in
$\mathbb R^{2,1}$: two positive and one negative eigenvalue recovered, all intervals reproduced).

## 3. Explained stress [8]

Keeping the $d$ eigenvalues of largest magnitude gives $W_d=U_d\Lambda_dU_d^\top$. Since the columns
of $U$ are orthonormal, $\lVert W-W_d\rVert_F^2=\sum_{k>d}\Lambda_{kk}^2$ and
$\lVert W\rVert_F^2=\sum_k\Lambda_{kk}^2$, so

$$\text{explained stress}(d)=1-\frac{\lVert W-W_d\rVert_F}{\lVert W\rVert_F}
=1-\sqrt{\frac{\sum_{k>d}\Lambda_{kk}^2}{\sum_k\Lambda_{kk}^2}} .$$

Note that this is computed on squared eigenvalues and then square-rooted, so it is not the
"fraction of variance" of PCA, which would be $\sum_{k\le d}\Lambda_{kk}/\sum_k\Lambda_{kk}$ for a
positive spectrum. Test: `test_explained_stress_equals_frobenius_definition`.

## 4. Two reference spectra with known answers

**Equidistant points have no low-dimensional structure.** If $D=\delta(\mathbf 1\mathbf 1^\top-I)$
then $LDL=-\delta L$ (because $L\mathbf 1=0$ and $L^2=L$), so $W=\tfrac{\delta}{2}L$: $m-1$
eigenvalues equal to $\delta/2$ and one zero. Explained stress in $d$ dimensions is
$1-\sqrt{(m-1-d)/(m-1)}$, about $d/(2m)$. This is the answer the method gives for mutually
equidistant models. (Before training I expected control C-a1 to behave like this; it did not,
because that control keeps every model's confidence on every image. See `REPORT.md`, section 3.3.) Test: `test_equidistant_points_have_no_low_dimensional_embedding`.

**A single random walk looks low-dimensional.** For a random walk with $T$ steps in a space of
dimension much larger than $T$, the centred Gram matrix has eigenvalues proportional to
$1/k^2$, $k=1,2,\dots$ (Antognini and Sohl-Dickstein, 2018, cited by the paper as ref. 43). With
$\sum_k k^{-4}=\pi^4/90$,

$$\text{explained stress}(3)=1-\sqrt{1-\frac{1+2^{-4}+3^{-4}}{\pi^4/90}}=0.917 .$$

A simulated 200-step walk in 20,000 dimensions gave 0.9166 (command recorded in `REPORT.md`,
section 6). So any one smooth trajectory scores high on its own; the informative question is
what happens when many trajectories are embedded together (control C-a3).

## 5. Adding a point to an existing embedding [9], and a sign

For a new model $w$ with distances $D_{wu}$ to the $m$ embedded models, define, as in [9],

$$W_{wu}=-\tfrac12\Big(D_{wu}-\tfrac1m\sum_{u'}D_{wu'}-r_u+\bar d\Big).$$

If $w$ coincides with embedded point $v$ then $W_{w\cdot}$ is row $v$ of $W$, and
$\sum_uW_{vu}U_{uk}=\Lambda_{kk}U_{vk}$. To recover $X_{vk}=U_{vk}\sqrt{|\Lambda_{kk}|}$ one must
divide by $\mathrm{sign}(\Lambda_{kk})\sqrt{|\Lambda_{kk}|}$:

$$X_{wk}=\frac{\sum_uW_{wu}U_{uk}}{\mathrm{sign}(\Lambda_{kk})\sqrt{|\Lambda_{kk}|}} .$$

The formula printed below [9] has $|\Lambda_{uu}|^{-1/2}$ without the sign, which would flip every
time-like coordinate of the added point relative to the embedded ones. The authors' code
(`utils/embed.py`, `lazy_embed`) includes the sign, and so does `geometry.project`.
Test: `test_project_reproduces_embedded_points_including_time_like_axes` checks both statements.

## 6. Geodesic and progress [3, 4]

For one sample, $c\mapsto\sqrt{p(c)}$ is a point on the unit sphere in $\mathbb R^C$, and the
Fisher-Rao geodesic between $p_u$ and $p_v$ is the great circle through them. With
$d=\arccos\sum_c\sqrt{p_u(c)p_v(c)}$, spherical linear interpolation gives [3]:

$$\sqrt{p^{\alpha}}=\frac{\sin((1-\alpha)d)}{\sin d}\sqrt{p_u}+\frac{\sin(\alpha d)}{\sin d}\sqrt{p_v}.$$

It has unit norm and lies at angle $\alpha d$ from $\sqrt{p_u}$
(`test_geodesic_endpoints_midpoint_and_normalisation`).

On the geodesic from ignorance to truth, $\sqrt{p_0}=C^{-1/2}\mathbf 1$ and $\sqrt{p_*}=e_{y^*}$, so
$d=\arccos C^{-1/2}$ for every sample. The cosine of the angle between a model $w$ and the geodesic
point at $\alpha$ is therefore

$$\cos\theta_n(\alpha)=\frac{\sin((1-\alpha)d)}{\sin d}\underbrace{\frac{\sum_c\sqrt{p^n_w(c)}}{\sqrt C}}_{c_0}
+\frac{\sin(\alpha d)}{\sin d}\underbrace{\sqrt{p^n_w(y^*_n)}}_{c_1},$$

and progress is $s_w=\arg\min_{\alpha\in[0,1]}\frac1N\sum_n\arccos\cos\theta_n(\alpha)$ [4].
`geometry.progress` minimises this with a bounded scalar search (the paper says bisection; the
authors' code uses `scipy.optimize.minimize_scalar`, as here).

Tests: points placed on the geodesic at $\alpha$ return $\alpha$; a model with one-hot predictions
that is wrong on half the samples returns 1, the case worked out in the paper's Appendix D.2
(progress is 1 whenever the error rate is below $1-C^{-1/2}$). Progress is therefore not a
substitute for accuracy.

## 7. Distance between trajectories [5]

Each trajectory is re-indexed by progress: for a target $s$ between the progress of consecutive
checkpoints $k$ and $k+1$, the model is the geodesic interpolant [3] between them at
$\alpha=(s-s_k)/(s_{k+1}-s_k)$. The distance is the mean of $d_B$ at equal $s$ over a grid of 19
values from 0.05 to 0.95 (a Riemann sum for [5]).

Two choices in this repository that the paper does not specify: progress is made monotone with a
running maximum before interpolating, and a grid value contributes to a pair of runs only if both
runs reached it (otherwise the pair's mean is taken over the remaining grid values).
Test: `test_trajectories_at_different_speeds_are_at_distance_zero`.
