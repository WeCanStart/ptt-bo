# Structure and fitting cost in TR-PTT

The earlier Pendulum result motivated these exploratory studies. Their protocols
and split identifiers are fixed before inspecting the new results.

1. **Reflection (6100–6129).** Four arms combine TT or ARD Matérn GP with
   an ordinary six-dimensional box or a reflection quotient. For the latter,
   a controller with a negative coefficient on cos(angle) is reflected by
   changing the signs of its coefficients on cos(angle), sin(angle)×velocity
   and the constant. The remaining half-interval is rescaled to [0,1].
   The transformation is valid for the balanced objective. Each evaluation
   uses six episodes (three independent initial states and their mirrors).
   Test loss uses another 24 episodes (12 independent draws and their mirrors)
   for the controller selected on the training objective. All arms use the
   same eight initial physical evaluations, 40 total evaluations, and the same
   trust-region rules, candidate count and EI refinement. The GP comparator is
   a GP in this loop, with EI, rather than TuRBO. Folding changes coordinates
   and the geometry of trust regions as well as ruling out redundant orbits.
   The primary quantity is the paired interaction, the change in loss due to
   folding for TT minus that change for GP. Report both component effects and
   TT minus GP before and after folding, with descriptive paired t intervals.
2. **Decision replay (6100–6119).** Freeze the first 20 evaluations of the
   ordinary TT arm and its search boxes. Keep one common fresh Sobol pool
   of 128 candidates per split. Compare ordinary TT, TT with a fixed feature
   permutation (bias, velocity, cosine, sine×velocity, sine, cosine×velocity),
   TT with a zero prior, and GP. Reconstruct the successive fits up to the
   frozen state; record actual loss of the best EI choice, its gap to the pool
   oracle and whether it improves the incumbent. This compares one decision
   on TT-generated histories and the training objective, with no test set used
   to tune anything. It cannot establish the effect in a full BO run.
3. **Beta (Pendulum 6200–6219 and Levy-10 6300–6307).** Keep the same TT,
   EI loop and beta grid. At each scheduled reconsideration, fit one pilot at
   the previous beta and linearize at its weights. Score all beta values by
   the Gaussian marginal likelihood of the frozen linear model under the TT
   parameter prior. Then refit at the selected beta as usual. Compare with
   the original CV, also using dual Laplace. Record held-out Pendulum loss,
   final Levy objective, beta choices and time by phase. Run Levy sequentially
   on one thread without concurrent studies. Treat parallel Pendulum times as
   descriptive; no speed conclusion for Pendulum is planned from them alone.
   No equivalence or noninferiority claim is planned.

The independent unit is the split (one optimizer seed each). The two episodes
in a mirror pair count as two simulator calls, not as two independent draws.
The tests use the same simulator and class of controllers as the earlier work,
but a balanced, previously unused objective. Report ordinary 95% paired t
intervals with no multiple-comparison adjustment, as exploratory uncertainty
summaries. The vectorized simulator is checked against the installed Gymnasium
with the same initial states and controller features before each study.

`python experiments/run_pendulum_structure.py --help` gives the entry point.
The output contains the manifest, individual records, and a summary. Run
`symmetry` before `decisions` and pass its output directory as `--upstream`.
