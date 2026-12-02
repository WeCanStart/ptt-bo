# Function-space uncertainty in TR-PTT

TT cores can be changed as (G_k\mapsto G_kS) and
(G_{k+1}\mapsto S^{-1}G_{k+1}) at any bond with an invertible matrix (S).
This preserves the function. Applying the same numeric diagonal prior to the
new coordinates can change the induced prior on functions.

Work in the coefficient space of product Fourier features weighted by the
square roots of the original per-axis spectral prior weights. At a TT of
full prescribed bond ranks, put independent isotropic Gaussian coordinates on
an orthonormal basis for its tangent space in that metric. The induced kernel
is the inner product of projected feature vectors. It depends on the tangent
subspace, so changing the factorization while preserving that subspace
preserves the kernel. A left QR sweep and a right QR sweep construct
orthonormal prefix and suffix frames. At each site before the last, choose
the left-orthogonal complement of the prefix frame extended by that site.
The last site's variation is unrestricted. These mutually orthogonal blocks
span the tangent space. The implementation is checked against a dense
ambient-space SVD. Rank-deficient trains and ill-conditioned gauge changes
are outside this experiment's numerical checks.

Keep the fitted MAP mean, beta and Gaussian conditioning. Normalize prior
variance to average one in standardized outcome units on 64 fixed local
Sobol probes, then use EI with the new predictive variance. Thus the
comparison changes the geometry and scale of the covariance model, while
using the same MAP objective and beta schedule. It does not isolate a causal
effect of invariance alone. We do not change the default production model.

1. **Replay.** Use the 30 histories and 64 held-out candidates per history
   from the episode study. Refit the ordinary TT sequentially to 20
   observations using the saved boxes. Compare the next choice of full
   Laplace EI, tangent EI, greedy on the shared mean, and a local GP with EI.
   The primary measurement is the loss of the selected point minus the
   smallest held-out loss in the pool. At the replay fit, verify that two
   predetermined, moderately conditioned gauges preserve the tangent
   prediction and EI choice. Also measure the sensitivity obtained by
   reapplying the original numerical core prior in the new gauge.
2. **Pendulum.** 24 fresh splits 6400–6423, one optimizer seed per split.
   Compare standard dual Laplace EI, tangent EI and greedy TT. Use the same
   trust region, candidate count and refinement, beta grid and CV schedule,
   eight common initial points and 40 evaluations total. Each evaluation
   uses six mirrored episodes. Estimate the loss of the controller selected
   by the training objective on 24 new held-out episodes per split.
3. **Levy-10.** 12 fresh starts 6500–6511, same 40-evaluation budget. Compare
   standard dual Laplace EI and tangent EI on final best objective. This
   checks transfer to a cheap synthetic problem. Parallel elapsed durations
   are descriptive only.

Report the paired mean differences and ordinary descriptive 95% t intervals,
with no correction for multiple comparisons. The split or start is the unit
of aggregation. The study is exploratory, builds on prior inspected tasks,
and does not test noninferiority. Use `experiments/run_tt_tangent.py` with
stages `check`, `replay`, `pendulum`, and `levy`.
