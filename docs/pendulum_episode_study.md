# Episode-level surrogate replay

The decision remains one fixed six-parameter controller. The target is its
expected Pendulum loss over uniform initial angle and velocity. Study whether
preserving each rollout's loss and initial state helps rank new controllers
under a fixed training budget.

Use the first 20 controllers evaluated by the ordinary TT arm on splits
6100–6129 from the structure-study archive. Recompute the six original
rollout losses per controller and verify their mean against the archive.
TT and ARD Matérn GP each receive either the 20 controller means or all 120
losses with the two recorded context coordinates. Both forms use the same
controller box. TT uses MAP, rank 4, five Fourier frequencies and fixed
beta=100, corresponding to the pre-CV stage of the old search. This comparison
uses the predictive mean. It makes no claim about EI or about calibrated
posterior uncertainty. GP hyperparameters are learned separately in each
form. The context inputs are angle and velocity scaled to the unit cube.

Integrate the episode-level prediction over known independent uniform context
coordinates with the same 12×12 Gauss–Legendre product rule for both models.
For TT, contract with averaged basis features along the final two modes.
Verify that this agrees with direct prediction averaged over the full grid.
For each history choose from a fresh fixed pool of 64 Sobol controllers in the
saved trust region. Freeze their predictions before evaluating the pool on
48 held-out episodes (24 distinct initial states and their mirrors) per
controller. These episodes are shared by all methods within a split and were
not used in the earlier study or to fit a surrogate.

The primary measurement is the loss of the controller with the smallest
predicted mean, relative to the minimum evaluated loss in that split's pool.
Report the paired episode-minus-average difference separately for TT and GP,
the difference of these two effects, and TT minus GP among both context-aware
models. Rank, Spearman correlation and selection in the top seven of 64 are
secondary. Pair at the split level, with descriptive unadjusted 95% t
intervals. Candidate pools and histories are not independent within a split,
and come from one simulator and TT-generated search histories.

Treat this as a feasibility screen. A reliable TT gain on the primary
measurement would justify an online experiment that chooses which scenario
to run. If that gain is absent, report the observed effect and keep active
scenario selection an open question. This replay holds the training
allocation fixed and evaluates a single recommendation from a common pool.
