# Controlled coupling in TT and GP optimization

The target is a nonnegative sum of squared nonlinear one-dimensional
responses, plus the squared differences of those responses along graph
edges. The unique optimum is the vector of their zeros. Each response is
a strictly increasing smooth transform of displacement from a sampled
interior optimum. It has a random positive axis scale. Both the scales
and optimum are the same across the five conditions within a split.

The five conditions are additive, disjoint pairs and a chain, with
coefficients .25 and 2 for the two coupled graph types. The natural order
places neighboring coordinates next to one another. The blocked order
places all even indices first and all odd indices last. Both TT arms use
identical physical coordinates, objective, candidate generation, trust
region, initial designs and random stream. The order changes only the
input to the surrogate. The two GP models are ordinary ARD Matérn and
first-order additive Matérn. Sobol serves as a no-surrogate reference.

Across each graph cut the scalar-function separation rank is 2 plus the
rank of the cross adjacency matrix. The two additive terms have
independent squared univariate features on their respective sides.
Each cross interaction is a product of first-order features, so the
cross block has a rank independent of the two squared terms. This is
a rank property of the specified target. It is not the rank of the
fitted Fourier-basis model. The same target can have different ranks
when cut according to a different variable order.

16 paired draws of optimum and axis scales, 8 shared Sobol starts, 40
evaluations per method. TT uses nominal rank 4 and fixed beta 100.
All EI arms use 512 candidates per step and common local refinement
and trust-region rules. The primary metric is log10 final regret
and the primary contrasts are blocked minus ordered TT for strong
pairs and strong chains. Also report the contrast of these order
effects with the respective weak cases and the additive placebo.
Report TT minus both GP variants by condition. Paired t intervals are
descriptive and unadjusted. The seed draw is the unit of aggregation.
This tests selected designed families; it does not estimate an effect
over an independent sample of black-box problems.

## Transfer to residual control

Run a separate experiment on 16 newly drawn simulator plants with hidden
gravity, viscous and dry friction, actuator lag and a torque cap. Use two
64-step open-loop probes per plant. Estimate gravity, viscous damping and
input gain from angle, velocity and command, excluding clipped velocities.
The estimated gravity enters the energy target and estimated damping
enters a feedforward term. The simplified identification model leaves
dry friction and lag unmodeled. All tuning methods receive the same fit.

Tune six bounded additive correction coefficients to the fixed baseline,
three applied in swing-up and three in stabilization. The ordered TT
keeps regime coefficients together. The blocked TT interleaves them.
Both TT variants, both GPs and Sobol optimize on three mirrored pairs
and use 40 shared-budget controller evaluations. The all-zero correction
is the first point for every method. Score the training winner on 24
fresh mirrored pairs per plant. Compare with the identified controller
before correction, with a fixed nominal controller, and descriptively with
true gravity and viscous damping plugged into the fixed controller.
The true-parameter control receives information unavailable to the optimizers.

The primary transfer comparisons are TT versus ARD GP and versus the
identified controller without tuning. Also report additive GP, Sobol,
and TT order sensitivity. Compare paired outcomes within each plant.
The test uses unseen initial states on the same tuned plant. Effects across
the 16 plants reflect a range of simulator parameters, not direct transfer
of a controller to an unseen plant without adaptation.

## Quadratic controls

The target looks locally close to a quadratic. After the primary series,
run additional controls on the same starts. Include greedy TT with the same
MAP fit, a diagonal quadratic, a full ridge-regularized quadratic, and
a quadratic that is given the true interaction graph. The last is a
privileged structure check. All three quadratic methods choose greedily,
with the same region and candidate budget. Compare final log regret with
ordered TT EI. Reuse the same 16 draws by condition, so these controls do
not form an independent replication. The runner is
`experiments/run_coupling_controls.py`.
