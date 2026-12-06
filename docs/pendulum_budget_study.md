# Pendulum recommendation, controller class, and evaluation cost

The three questions use separate comparisons. Lower loss is better. Report
paired differences across state sets and ordinary descriptive, unadjusted
95% t intervals. These are exploratory experiments. Reuse earlier candidate
trajectories only for the first question.

1. **Finalist confirmation.** Replay all 30 ordinary TT and GP trajectories
   from the symmetry study and 24 further ordinary TT trajectories from the
   tangent study. The full baseline recommends the best of 40 candidates
   using three independent mirrored state pairs per candidate. The primary
   alternative truncates each trajectory to 36 candidates and then runs
   two new mirrored pairs on each of its six finalists. Re-rank them using
   the mean of all five pairs. Both arms spend 120 pairs or 240 rollouts.
   The 34/6/3 and 32/8/3 schedules are sensitivity checks with the same
   budget. New states for confirmation are sampled once per split and shared
   across finalists, and all methods face the same 24 fresh held-out pairs.
   Report effects separately by source cohort and optimizer. The archived
   prefix is valid because the extra evaluations happen after the search.
2. **Controller headroom.** On 12 new sets, use identical train and held-out
   states for both controller classes. Optimize the original six coefficient
   tanh controller and a separate energy-shaping/saturated PD controller
   (five tunable parameters, fixed switching rule) with nested Sobol prefixes
   of 40, 256, 1024, 4096 configurations. Each training evaluation uses eight
   mirrored pairs, so this is deliberately more than the old benchmark.
   Test the winner at each prefix on 32 different mirrored pairs. Also score
   one fixed reference setting for the two-mode controller. This estimates
   practical attainable performance under the given search, not an optimum
   bound or a diagnosis of the particular component that yields a difference.
3. **Episode and time budgets.** On eight new state sets, run dual TR-PTT,
   global ARD GP-EI, sequential Sobol and batched Sobol (16 points). Use the
   same eight-point initial Sobol batch, and three mirrored pairs for every
   objective evaluation. The two Sobol controls follow the same design
   after initialization. Run the methods in a fixed random order per split,
   sequentially in one process with one BLAS thread, after imports and a
   simulator warmup. Record completion wall time of each measured evaluation.
   A method continues until both 40 configurations and five seconds have
   elapsed, or until its common cap of 2048 configurations. The fit for the
   next point may start before a cap is detected, but a completed result is
   counted at the actual recorded completion time. Choose the recommended
   controller at 8, 20, and 40 evaluations and at 0.25, 1, 3, and 5 seconds,
   then score those choices on 24 common held-out mirrored pairs outside
   the clock. Batched results become available together. The 40-evaluation
   and five-second comparisons are primary; all other checkpoints describe
   behavior along the budget. The time result is specific to the machine
   and the local vectorized simulator and counts simulator wall time.

Use `experiments/run_pendulum_decisions.py`, with stages `finalists`,
`headroom`, and `timing`. Run the timing stage on its own, after the two
parallel experiments complete. The altered swing-up policy is checked
against the installed Gymnasium dynamics before the headroom study.

Two descriptive diagnostics supplement the main comparisons. Evaluate the
best of each truncated prefix on the same held-out states, to separate the
effect of using fewer candidates from the effect of retesting finalists.
For timing, replay completion stamps with an added 5, 20, or 100 ms per
rollout, credited serially and without changing any optimization decisions.
Batch outcomes still become available together. These are arithmetic
counterfactuals for the five-second horizon, not wall-clock measurements
of a delayed or physical simulator. Run `diagnose_pendulum_budgets.py`.

The large headroom difference motivated a follow-up after the primary
controller comparison. Re-evaluate the selected 4096-prefix controllers
and the fixed two-mode reference on the same held-out initial states,
without retuning, under gravity 7 or 13 instead of 10, applied torque capped
at 1.5 instead of 2, and the joint gravity-13/torque-1.5 shift. Also remove
either mode from the selected two-mode controller on the nominal simulator,
keeping its parameters fixed. This is a fixed-parameter ablation, not a
comparison against separately optimized one-mode controllers.
Run `check_pendulum_controller_transfer.py` after the timing stage.

Loss increased when gravity was raised with the nominal energy target.
As a follow-up, hold all controller gains fixed and recompute only the
potential-energy term from the simulator's true gravity. This explicitly
supplies physics information absent from the black-box baselines.
