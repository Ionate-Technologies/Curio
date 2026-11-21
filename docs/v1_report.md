# Curio v1: does choosing experiments help a learned world model infer hidden physical properties?

Technical report, version 1, November 2026. Ionate Technologies.

Every measured number below is read from `apps/web/src/data/results.json`, which
`scripts/export_site_data.py` generates from the run output under `results/`. Numbers are rounded
from the stored values; the run each comes from is named next to it. Intervals are 95% intervals
(mean ± 1.96 standard errors over units). Mass error is the mean relative error of the estimated
mass over the objects in a scene, given in percent; a paired difference in mass error is given in
percentage points (pp).

## 1. Summary

**Claim under test.** An agent that chooses its own experiments works out hidden physical
properties (mass, friction, elasticity) faster, and predicts held-out experiments better, than one
that experiments at random.

**Verdict.** Partly supported, for mass only.

- Choosing beats random. In the full-size comparison (run5, 2500 paired units per setting), every
  choosing strategy has lower mass error than random after 4 pushes, in all five settings.
- The margin of the learned strategies over a simple cover-everything rule ("push the least-tested
  object") was small, and absent or reversed in two of the five settings.
- That comparison ran on models whose mass readout could not extrapolate. With the readout fixed,
  one push per object settles mass, and every strategy that covers each object ties on mass from
  push 4 on. This was shown in a small rerun (run7, 120 units per setting), not at full size.
- Friction and elasticity have not been tested as targets of experiment choice.

**The three most important numbers.**

1. After 4 pushes on the training distribution, the hand-written heuristic has mass error
   3.66% ± 0.07 against random's 10.69% ± 0.51 (run5_train). Choosing helps, and most of the help
   comes from pushing every object.
2. After 10 pushes on the training distribution, information gain with the learned uncertainty
   beats the heuristic by 0.75 pp [0.68, 0.82] of mass error (2.55% against 3.30%, run5_train).
   The difference is real but small.
3. On objects heavier than any seen in training (masses 3 to 5; training 0.5 to 2), fixing the
   mass readout cut the mass error after 10 heuristic pushes from 38.73% to 1.44%
   (`mass_diagnosis`, 120 scenes). After the fix, from push 4 on, both kinds of information gain differ
   from the heuristic by at most 0.13 pp (run7). Mass became too easy a target to separate
   the strategies.

## 2. Setup

### Environment

The world is a 2D rigid-body scene simulated with Pymunk (pinned at 7.3.1): a closed 800 x 600 px
box with floor, two walls and ceiling, up to two ramps, and 2 to 4 circles or square boxes in the
training distribution. Physics runs at 1/120 s and every second step is recorded, so 100 frames
at 60 Hz per experiment. The same scene seed and action give bit-identical trajectories on the
same platform.

### What is hidden

Each object has a mass, a friction coefficient and an elasticity. They are stored in a separate
`hidden` array that only scoring code reads. They never enter an observation or any model input.
The training loaders drop that array, along with the engine's contact flags. Static segments have
friction and elasticity 1.0, and Pymunk multiplies coefficients, so an object's hidden value is
its effective coefficient against the world.

### Observations

Each object gives 8 numbers per frame: position, velocity, angle, angular velocity, shape type
and size. Each static segment gives its kind and end points. The action is also observed: which
object, which direction, how hard. All inputs are state vectors, not pixels.

### Experiments as pushes

One experiment is one impulse (magnitude 100 to 800, any direction) on one object's centre of
mass at t = 0. Frame 0 is recorded just after the impulse. Several experiments on one scene all
start from the same initial state, so they are independent. Carrying state from one experiment to
the next is left for later work. An impulse J changes the pushed object's velocity by J/m, so a
single push carries the object's mass directly. Friction shows only in sliding contact and
elasticity only in impacts.

### Presets and shifts

Each out-of-distribution (OOD) preset moves exactly one generator range outside the training one,
so a failure points at one cause.

| Axis | Training range | OOD preset | OOD range |
|---|---|---|---|
| mass | 0.5 to 2.0 | `ood_mass` | 3.0 to 5.0 |
| friction | 0.1 to 0.6 | `ood_friction` | 0.8 to 1.0 |
| elasticity | 0.1 to 0.7 | `ood_elasticity` | 0.8 to 0.95 |
| objects per scene | 2 to 4 | `ood_objects` | 5 to 6 |

The models are trained on the training preset only.

## 3. Model

The world model is mostly learned. Two pieces are built in: the impulse relation (a push changes
velocity by J/m; the mass is what the model has to supply), and the form of each prediction, a
learned correction to constant velocity. Each ensemble member is trained in four stages
(`scripts/train_ensemble_member.py`), each with its own seed and the same step budget, and no
member starts from another's weights.

1. **Graph dynamics** (`configs/graph.yaml`). A message-passing network. Objects are nodes, with
   radius edges between nearby objects, and static segments send one-way messages to nearby
   objects. It uses relative geometry only and sum aggregation, so it has no notion of object
   count. It is trained with input noise and a multi-step loss. It beats an MLP baseline on
   rollout error on every test split, including the split with more objects.
2. **Context encoder** (`configs/context.yaml`). It reads a scene's past experiments and produces
   a latent vector z per object. Per object and experiment, a temporal convolution reads
   velocities, velocity changes and contact geometry, plus the impulse. A DeepSets round runs over
   the other objects, and the result is pooled over experiments separately for pushed and
   unpushed ones. With no context, z equals a learned prior. The graph model is conditioned on z.
3. **Impulse-response head** (`configs/context_impulse.yaml`). A readout of inverse mass from z,
   trained without labels to predict the pushed object's observed launch velocity. The velocity
   before the push is taken from frame 0 of an experiment on the same scene in which that object
   was not pushed (a "reference"). The head was added because the next-state loss alone gave the
   encoder almost no reason to represent mass: frame 0 is recorded after the push.
4. **Log-mass variance head** (`configs/context_var.yaml`). Trained on the frozen result of
   stage 3. It outputs a Gaussian over each object's log mass (mean and variance) from z, the
   object's push count, a has-reference flag and, in the retrained version, observed proximity
   features.

**Milestone 4 gate.** This check used the first single model (seed 0), not the ensemble members.
With 10 random past experiments on `multi_test_id`, a linear probe from z to mass gives held-out
R² 0.927 [0.913, 0.940] against the target 0.8 (`m4.impulse_head`). On the 46 never-pushed
objects the probe's R² is -0.167, so an object that has not been pushed stays unidentified. The
same probe gives R² 0.836 [0.819, 0.852] for elasticity and 0.018 [-0.002, 0.035] for friction.

**Ensemble and belief.** Five members (seeds 11 to 15) form a `LatentEnsembleEngine`. The belief
after k experiments is each member's z for each object, inferred from those experiments. The mass
estimate is the ensemble mean. The engine never sees hidden labels or the simulator; the
simulator runs only the experiment a strategy picks.

**Mass evidence path** (`LatentDynamics(mass_evidence=True)`, flag `--mass-evidence`; members
`runs/ens_skip/s11..s15`). Four parameter-free columns are appended to z:

- the log of the pooled formula value (velocity change along the push divided by the impulse,
  which is 1/m);
- a has-evidence flag;
- a has-reference flag;
- log(1 + push count).

They are computed only from frame-0 velocities, the actions and the object mask. A linear map of
them is added to the mass readout. Its gain was **started at 1**, which is already the physical
relation. Stages 1 and 2 of these members are copies of the earlier members; stages 3 and 4 were
retrained. Section 6.2 gives the details.

## 4. Strategies

Each round, a strategy picks one action from 64 random candidates. The strategy sees only
observations, past experiments and the engine's belief.

| Strategy | Rule |
|---|---|
| `random` | A uniformly random candidate (the control). |
| `heuristic` | No model. Among candidates on a least-tested object, prefer the one aimed most directly at the nearest other object or surface, with a small bonus for larger impulses. |
| `disagreement` | Push the object whose log mass is most uncertain, plus a small bonus for early outcome disagreement. A never-pushed object gets the prior variance of log mass over the generator's training mass range; a pushed one gets the across-member variance, with a floor. |
| `info_gain` | Imagine each candidate's outcome, feed it back to the encoders as one more experiment, and prefer the candidate expected to shrink the summed per-object log-mass variance the most. Same prior and floor as `disagreement`. |
| `disagreement_learned`, `info_gain_learned` | The same two scores, built only on each member's learned log-mass Gaussian. Total variance is the mean of member variances plus the variance of member means. No prior range is given. |
| `*_naive` (earlier runs only) | The original scores, which use member spread alone. |

The naive scores lost to random (run1, run3_ind). Members are point estimates: on a never-pushed
object every member falls back on the same population-average mass, so their spread is near zero
exactly where the error is largest. The corrected scores were designed to fix that. Their prior
term means they push every object once first, so they largely reproduce the heuristic. Note that
the prior variance is knowledge of the training mass range handed to the agent.

## 5. Evaluation protocol

- **Unit.** One (scene, seed) pair. Every strategy runs on the same units, so comparisons are
  paired. Seeds vary the scenes and the loop's random choices, not the models.
- **Budget.** 10 pushes, scored after each round 0 to 10.
- **Metrics.**
  - Mass error: mean relative error of the ensemble-mean mass over the scene's objects.
  - Held-out error: mean position error in px at frames 10 and 50 when the ensemble predicts 6
    held-out experiments on the same scene from the state before the push (`heldout@10`,
    `heldout@50`).
- **Paired differences.** The per-unit difference (strategy minus reference), averaged, with a
  95% interval of 1.96 x sd/√n. A difference is called clear when its interval excludes zero.
- **Sizes.**
  - run5: 500 scenes x 5 seeds = 2500 units per preset, on five presets.
  - run7: 60 scenes x 2 seeds = 120 units per preset, on two presets.
  - Diagnosis: 120 scenes with 10 heuristic pushes each.
- **Uncertainty check** (`scripts/check_logmass_var.py`). 500 `multi_val` scenes at context
  budgets 0, 1, 2, 3, 5 and 10. Eleven pass criteria were written in the script's docstring
  before the first run.

## 6. Results

### 6.1 Full-size comparison on the earlier members (run5)

Members: `runs/ens_ind/s11..s15/ctx_var/last.pt`, without the evidence path. These variance heads
are the first version, now kept in `ctx_var_v1`.

**Mass error after 10 pushes (%, mean ± 95% interval).**

| Strategy | train | ood_mass | ood_friction | ood_elasticity | ood_objects |
|---|---|---|---|---|---|
| random | 3.60 ± 0.17 | 41.26 ± 0.19 | 3.68 ± 0.18 | 6.48 ± 0.21 | 8.10 ± 0.32 |
| heuristic | 3.30 ± 0.06 | **39.30 ± 0.18** | 3.45 ± 0.06 | **5.20 ± 0.11** | 3.69 ± 0.05 |
| disagreement | 3.30 ± 0.06 | 42.75 ± 0.18 | 3.36 ± 0.07 | 6.84 ± 0.15 | 3.45 ± 0.05 |
| info_gain | 2.61 ± 0.05 | 41.58 ± 0.18 | 2.71 ± 0.05 | 5.25 ± 0.12 | 3.06 ± 0.04 |
| disagreement_learned | 3.17 ± 0.06 | 42.66 ± 0.18 | 3.30 ± 0.06 | 6.78 ± 0.15 | 3.42 ± 0.04 |
| info_gain_learned | **2.55 ± 0.05** | 41.83 ± 0.18 | **2.62 ± 0.05** | 5.36 ± 0.12 | **2.97 ± 0.04** |

**Choosing against random.** After 4 pushes, every choosing strategy is clearly better than random
in all five presets. For the heuristic, the paired difference at push 4 is:

| Preset | Paired difference at push 4 |
|---|---|
| train | -7.04 pp [-7.55, -6.53] |
| ood_mass | -5.72 pp [-5.91, -5.53] |
| ood_friction | -7.28 pp [-7.81, -6.75] |
| ood_elasticity | -7.20 pp [-7.69, -6.71] |
| ood_objects | -6.15 pp [-6.67, -5.62] |

By push 10 random catches up in most presets, because it has usually pushed every object by then.
The gap stays largest with more objects per scene (heuristic -4.41 pp [-4.73, -4.09]). On
`ood_mass`, all four model-based scores end worse than random at push 10:

| Strategy | Paired difference against random at push 10 |
|---|---|
| info_gain | +0.33 pp [+0.24, +0.41] |
| info_gain_learned | +0.58 pp [+0.49, +0.66] |
| disagreement | +1.49 pp [+1.40, +1.58] |
| disagreement_learned | +1.40 pp [+1.31, +1.49] |

**Against the heuristic** (paired, strategy minus heuristic, push 10):

| Preset | info_gain, mass | info_gain_learned, mass | info_gain, heldout@50 | info_gain_learned, heldout@50 |
|---|---|---|---|---|
| train | -0.69 pp [-0.75, -0.62] | -0.75 pp [-0.82, -0.68] | -0.31 px [-0.40, -0.23] | -0.32 px [-0.40, -0.24] |
| ood_mass | +2.28 pp [+2.24, +2.33] | +2.53 pp [+2.49, +2.57] | +1.34 px [+1.29, +1.40] | +1.49 px [+1.43, +1.54] |
| ood_friction | -0.74 pp [-0.81, -0.67] | -0.83 pp [-0.90, -0.76] | -0.31 px [-0.40, -0.22] | -0.37 px [-0.45, -0.28] |
| ood_elasticity | +0.06 pp [-0.07, +0.18] | +0.16 pp [+0.04, +0.28] | +0.26 px [+0.13, +0.39] | +0.37 px [+0.25, +0.50] |
| ood_objects | -0.63 pp [-0.69, -0.57] | -0.72 pp [-0.78, -0.66] | -0.16 px [-0.21, -0.12] | -0.20 px [-0.24, -0.15] |

Information gain beats the rule by under one percentage point on train, higher friction and more
objects. On bouncier objects it ties the rule (with the prior) or is slightly behind it (with the
learned uncertainty). On heavier objects the rule wins. Disagreement is weaker. With the prior
it ties the rule on train and higher friction, and the learned version is slightly ahead there.
Both versions are slightly ahead with more objects, and both are behind the rule on bouncier and
heavier objects.

**The learned uncertainty against the hand-given prior.** At push 10 the learned versions end
within a fraction of a percentage point of the prior versions. The differences go both ways:

| Preset | info_gain_learned minus info_gain | disagreement_learned minus disagreement |
|---|---|---|
| train | -0.07 pp [-0.11, -0.02] | -0.13 pp [-0.17, -0.09] |
| ood_mass | +0.25 pp [+0.22, +0.28] | -0.09 pp [-0.12, -0.06] |
| ood_friction | -0.09 pp [-0.14, -0.04] | -0.06 pp [-0.11, -0.02] |
| ood_elasticity | +0.10 pp [+0.01, +0.20] | -0.05 pp [-0.13, +0.03] |
| ood_objects | -0.09 pp [-0.13, -0.05] | -0.03 pp [-0.07, +0.01] |

The learned versions picked a least-pushed object even more often than the prior versions. On
train, the share of picks that went to a least-pushed object was:

| Strategy | Share of picks on a least-pushed object (train) |
|---|---|
| heuristic | 1.0 (by construction) |
| info_gain_learned | 0.920 |
| info_gain | 0.679 |
| disagreement_learned | 0.656 |
| random | 0.554 |
| disagreement | 0.497 |

**Held-out prediction.** By push 10 the strategies end close together on the 50-frame held-out
error. On train it is 19.27 ± 0.41 px for random, 19.35 ± 0.40 px for the heuristic and
19.03 ± 0.41 px for `info_gain_learned`. On bouncier objects it is about 38.5 to 39.3 px for
every strategy.

**Ensemble calibration of predicted positions.** On train, the ensemble's Gaussian 90% intervals
cover 0.541 of held-out outcomes before any push and 0.708 after 10. A perfectly calibrated
5-member ensemble would cover 0.75. On `ood_mass` the coverage after 10 pushes is 0.55. The
ensemble is over-confident.

### 6.2 The heavier-mass failure, its diagnosis and the fix

**Failure.** In run5 every strategy plateaus far from the true masses on `ood_mass` (the lowest is
39.30%, the heuristic).

**Diagnosis** (`scripts/diagnose_ood_mass.py`; `mass_diagnosis.before`, run5 members). The
heuristic ran for 10 pushes on 120 scenes per preset, and every object got pushed. On the same
pushes, a hand formula (velocity change along the push divided by the impulse) gives 1/m with
mean relative error about 1e-8 in every preset. On `ood_mass`, the model's masses stayed between
2.02 and 2.65 while the true masses ran from 3.00 to 4.97. A fit of the model's log mass on the
true log mass has slope 0.164. The pushes carried the answer, but the readout reached it only
through bounded layers fitted on training masses, so it could not extrapolate. The variance heads
of these members also failed here: their 90% intervals covered 0.0029 of the true log masses on
`ood_mass`.

**Fix.** The evidence path described in Section 3. Learned weights in the five new members
(`mass_evidence`):

| Member | gain (started at 1) | has_ev | has_ref | log1p n |
|---|---|---|---|---|
| s11 | 0.9953 | 0.2023 | 0.0682 | 0.0039 |
| s12 | 0.9951 | 0.2431 | 0.0543 | 0.0023 |
| s13 | 0.9927 | 0.1679 | 0.0819 | 0.0047 |
| s14 | 1.0012 | 0.1819 | 0.0730 | 0.0004 |
| s15 | 0.9972 | 0.2397 | 0.0585 | 0.0033 |

A pilot whose gain was started at 0 ended at 0.268 (`runs/ens_skip_pilot/g0`). So the unit slope
was **given and kept, not discovered**: training on the training mass range does not find the
relation on its own.

**Effect** (same 120 scenes and the same heuristic pushes per preset; `mass_diagnosis`):

| Measure | Preset | Before (run5 members) | After (evidence path) |
|---|---|---|---|
| Mass error | ood_mass | 38.73% | 1.44% |
| Mass error | train | 3.30% | 1.35% |
| Mass error | sweep (masses 0.3 to 6) | 29.20% | 1.43% |
| Slope of log model mass on log true mass | ood_mass | 0.164 | 1.010 |
| Range of model masses (true 3.00 to 4.97) | ood_mass | 2.02 to 2.65 | 2.91 to 5.07 |
| heldout@10 | ood_mass | 4.43 px | 0.28 px |
| heldout@50 | ood_mass | 23.72 px | 12.56 px |
| heldout@50, same members given the true masses | ood_mass | 12.75 px | 12.57 px |
| heldout@50 | train | 19.20 px | 18.90 px |
| Linear probe z to log mass, R² (fit and scored on train) | train | 0.991 | 0.180 |

Three caveats:

- On pushed objects, the formula alone (error about 1e-8) is far more accurate than the trained
  readout (1.35% on train, 1.44% on `ood_mass`). The roughly 1.4% floor reached by every covering
  strategy below is noise added by the readout, not a limit of the experiments.
- The variance head's mean, which also reads the evidence columns, has mean absolute log-mass
  error 0.00047 (train) and 0.00068 (`ood_mass`).
- The encoder's z no longer carries mass. Mass now comes almost entirely through the evidence
  path.

### 6.3 What the fix did to the strategy comparison (run7, small)

Members: `runs/ens_skip/s11..s15`. Size: 60 scenes x 2 seeds = 120 units per preset. Presets:
train and `ood_mass`. Strategies: random, heuristic, `info_gain` and `info_gain_learned`.

**Mass error (%).**

| Strategy | train, push 4 | train, push 10 | ood_mass, push 4 | ood_mass, push 10 |
|---|---|---|---|---|
| random | 9.78 ± 2.73 | 2.29 ± 0.82 | 11.72 ± 2.16 | 2.27 ± 0.64 |
| heuristic | 1.33 ± 0.09 | 1.33 ± 0.08 | 1.45 ± 0.10 | 1.47 ± 0.10 |
| info_gain | 1.38 ± 0.09 | 1.33 ± 0.09 | 1.58 ± 0.29 | 1.47 ± 0.10 |
| info_gain_learned | 1.38 ± 0.09 | 1.37 ± 0.09 | 1.41 ± 0.10 | 1.47 ± 0.10 |

From push 4 on, no paired difference between a covering strategy and the heuristic exceeds 0.13 pp
in either preset. A few of these tiny differences have intervals that exclude zero: on train,
`info_gain_learned` is behind by 0.05 to 0.06 pp at pushes 6 to 9, and on `ood_mass` it is ahead
at push 4 by -0.04 pp [-0.07, -0.00]. The Results page counts a
difference within 0.2 pp as a tie. That tolerance was chosen when the page was written, not
before the run. Held-out errors tie on the interval alone from push 4 on. Random is still clearly
behind at push 10 on train (+0.96 pp [+0.16, +1.77] against the heuristic), because it does not
always push every object.

The only remaining differences come in the first pushes. On train, `info_gain_learned` predicts
held-out pushes better than the heuristic at 50 frames: -1.95 px [-3.68, -0.22] after push 1 and
-1.55 px [-2.62, -0.48] after push 2 and -0.72 px [-1.39, -0.05] after push 3 (and at 10 frames,
-0.85 px [-1.68, -0.02] after push 1). From push 4 to push 10 the 50-frame held-out error of the
three covering strategies is flat, at 18.70 to 19.01 px on train and 11.78 to 11.91 px on
`ood_mass`. These are close to the true-mass figures in the diagnosis (18.73 and 12.57 px), which
used a different set of scenes. So the remaining prediction error is not mass.

### 6.4 Uncertainty calibration: every check and every failure

Three versions of the log-mass variance head were checked on the same 500 `multi_val` scenes. In
the criteria, c is the number of times the queried object was pushed in the context:

- c0: never pushed;
- c1p: pushed at least once;
- c1_nu0 and c1_nu1: pushed once, without or with a reference experiment.

| Criterion | First heads (used by run5) | Retrained heads, old members | Heads on evidence-path members |
|---|---|---|---|
| c0 std in [0.30, 0.45] | 0.388 pass | 0.382 pass | 0.419 pass |
| c0 std/RMSE in [0.8, 1.25] | 0.972 pass | 0.959 pass | 1.058 pass |
| c0 cov90 in [0.85, 0.95] | 0.896 pass | 0.892 pass | 0.921 pass |
| c0 std / c1p std >= 4 | 6.28 pass | 6.32 pass | 15.58 pass |
| c1p std/RMSE in [0.7, 1.4] | 1.154 pass | 1.157 pass | **0.560 fail** |
| c1p cov90 >= 0.8 | 0.975 pass | 0.977 pass | 0.977 pass |
| std(c1_nu0) > std(c1_nu1) | 0.1230 vs 0.0653 pass | 0.1244 vs 0.0622 pass | 0.1234 vs 0.0107 pass |
| moved from init std 0.141 both ways | pass | pass | pass |
| val NLL <= count-lookup NLL + 0.02 | **-0.7890 vs -0.8398 fail** | -0.8310 vs -0.8125 pass | **-1.6608 vs -2.4691 fail** |
| mass estimate identical to stage 3 | pass | pass | pass |
| c0 std/RMSE in [0.85, 1.15] at every budget | pass | pass | **fail (b0 1.27)** |
| Result | failed 1 of 11 | passed 11 of 11 | failed 3 of 11 |

Sources: `logmass_check_first` (copied from the site data at commit de09548, because
`logmass_check.json` was later overwritten), `logmass_check` and `logmass_check_new`.

**The changed lookup comparison.** The first heads failed the lookup criterion: a table indexed
only by push count and reference flag scored a better negative log-likelihood. The heads were then
retrained with observed proximity features. **After that failure**, the criterion itself was
changed. Originally one table was fitted to the residuals of the ensemble's mixture mean. Now each
member's own table goes through the same aggregation as the heads (mean of variances plus spread
of means). The retrained heads pass only under the revised rule:

| Comparison (retrained heads, old members) | NLL |
|---|---|
| Ensemble of heads | -0.8310 |
| Per-member tables, same aggregation (revised rule) | -0.8125 |
| One table on the mixture mean (original rule) | -0.8891 |

Per member, every retrained head beats its own table by 0.005 to 0.031 (s15 by 0.005, s14 by
0.031). As a test of whether a head knows more than counts, the revised rule is fair: both sides
carry the same member-spread term. Three points cut against it. It was introduced after the head
had failed. The deployed `info_gain_learned` aggregates the members the way the original rule
scores them. And on objects pushed once with a reference, the deployed width is too wide: std
0.0622 against RMSE 0.0373, a ratio of 1.67. **A push-count table still beats the uncertainty as
the strategy actually uses it.** No active-loop run used the retrained heads.

On the evidence-path members the head loses under both rules: -1.661 against -2.469 (revised)
and -2.851 (original). Every member loses to its own table, by 0.52 to 0.97. The reason is that
mass became too easy. After a push with a reference, the real log-mass error is 0.00055 (RMSE in
c1_nu1), but the head cannot report a std below its floor of about 0.01 (predicted 0.0107). With
no context at all, its std is too wide (0.500 against an RMSE of 0.394).

## 7. What the evidence supports and what it does not

**Supported.**

- **Choosing beats random on mass.** This holds at full size (2500 paired units per setting), on
  the training distribution and on all four shifts, early in the budget. The advantage comes
  mainly from pushing every object sooner. Random catches up by push 10, except with more objects
  per scene.

**Supported, but small and conditional.**

- **Learned scores beat a simple cover-everything rule.** On the earlier members, information gain
  beat the heuristic by under 1 pp of mass error on three of five settings. It tied or lost
  slightly on bouncier objects, and lost on heavier objects. With the readout fixed, the margin
  on mass disappears from push 4 on (small run). Only an early held-out-prediction advantage of
  `info_gain_learned` remains, in the first three pushes, on train.

**Not supported.**

- **The advantage comes from the model learning where it is unsure.** Replacing the hand-given
  prior with the learned uncertainty changed results by fractions of a percentage point in both
  directions. A push-count table matches or beats the learned uncertainty as it is deployed.
- **"The model learned the physics relation."** The unit gain was given at initialisation and
  kept. Started at 0, training reached 0.268.

**Not yet tested.**

- **Friction and elasticity as targets of experiment choice.** The model gives no separate
  friction or elasticity estimate, and run5 and run7 score only mass and prediction.
- **Whether the result depends on the training run.** Each member was trained once, and the
  ensemble as a whole was trained once. Seeds vary scenes and loop choices, not models.
- **The post-fix comparison at full size.** It was run on 120 units per preset, on two presets
  and with four strategies.

**Main finding.** Mass, the property scored since the start, is determined by one push per object
once the readout is right. So it cannot show what choosing experiments is worth beyond covering
every object.

## 8. Limitations

- **One simulator and one world.** 2D, state-based, at most 6 objects, and one impulse per
  experiment with the scene reset between experiments.
- **The prior.** The corrected non-learned scores are given the training mass range. On
  `ood_mass` that prior is wrong for every object.
- **The readout.** The trained readout is less accurate than the formula it is handed. The 1.4%
  floor is the readout's, not the experiments'.
- **Imagined pushes.** When `info_gain_learned` imagines a push with the evidence-path members,
  the imagined frame 0 contains the imagining member's predicted mass. Every member then reads
  that prediction back almost exactly through the evidence path. Any full-size info-gain run on
  these members should take this into account.
- **Calibration.** The ensemble's predictive position intervals are over-confident (Section 6.1).
  The learned log-mass variance is no better than counting pushes.
- **Uncommitted export.** The site data was last exported from a working tree with uncommitted
  changes (`provenance.git_dirty` is true). It should be regenerated from a clean commit.
- **Still open from earlier milestones.** The fitted-engine baseline is used in the active loop
  (`results/active/run2`, 48 scenes, one seed) but is not yet scored in the single-experiment
  prediction tables. The fitted-engine run is small.

## 9. Related work

Choosing experiments to identify a system's parameters is established as active system
identification and optimal experiment design in robotics and control. Curio aims to be a small,
reproducible comparison of selection strategies when the inferring model is learned. The closest
work, each checked against its arXiv page:

- Battaglia et al., *Interaction Networks for Learning about Objects, Relations and Physics*,
  NIPS 2016 ([arXiv:1612.00222](https://arxiv.org/abs/1612.00222)). Object- and relation-based
  learned physics; the basis of Curio's graph dynamics model.
- Sanchez-Gonzalez et al., *Learning to Simulate Complex Physics with Graph Networks*, ICML 2020
  ([arXiv:2002.09405](https://arxiv.org/abs/2002.09405)). Learned graph-network simulators;
  source of the input-noise and multi-step training choices.
- Kipf, van der Pol, Welling, *Contrastive Learning of Structured World Models*, ICLR 2020
  ([arXiv:1911.12247](https://arxiv.org/abs/1911.12247)). Object-based world models learned from
  images.
- Bakhtin et al., *PHYRE: A New Benchmark for Physical Reasoning*, NeurIPS 2019
  ([arXiv:1908.05656](https://arxiv.org/abs/1908.05656)). 2D physics puzzles for testing physical
  reasoning.
- Pathak et al., *Curiosity-driven Exploration by Self-supervised Prediction*, ICML 2017
  ([arXiv:1705.05363](https://arxiv.org/abs/1705.05363)). Prediction error as a curiosity reward.
- Pathak, Gandhi, Gupta, *Self-Supervised Exploration via Disagreement*, ICML 2019
  ([arXiv:1906.04161](https://arxiv.org/abs/1906.04161)). Ensemble disagreement as an exploration
  reward; the idea behind Curio's disagreement strategy.
- Sekar et al., *Planning to Explore via Self-Supervised World Models*, ICML 2020
  ([arXiv:2005.05960](https://arxiv.org/abs/2005.05960)). Planning toward states where an
  ensemble of world models disagrees.
- Lakshminarayanan, Pritzel, Blundell, *Simple and Scalable Predictive Uncertainty Estimation
  using Deep Ensembles*, NIPS 2017 ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)).
  Independently trained ensembles as an uncertainty estimate; the reason Curio's members are
  trained independently.

Curio's negative results relate directly to the disagreement line of work. Member spread is not a
posterior: point-estimate members agree on objects none of them has evidence about.

## 10. Next steps

1. **Make friction and elasticity scorable.** Probe z for them, or add readouts, so that
   experiment choice can be evaluated on properties that one push does not settle.
2. **Look for settings where covering every object is not enough.** For example, properties that
   only show in certain contacts, pushes with a cost, or experiments that carry state forward.
3. **Run the post-fix comparison at full size** (500 scenes x 5 seeds, five presets). Before that,
   handle the imagined-push issue in `info_gain_learned`.
4. **Train the ensemble more than once**, to measure how much results depend on the training run.
5. **Rework the variance head for the new members.** Either a lower floor, or score it against
   the formula's own error.
6. **Score the fitted engine in the prediction tables.** Then release the weights and data
   (Milestone 6).

## 11. Reproduction

Requires [uv](https://docs.astral.sh/uv/). Run everything from the repo root. Training the
ensemble and running the full-size comparisons are CPU-heavy and best run on a many-core machine.
The worker count does not change results.

```bash
uv sync
uv run pytest -q && uv run ruff check .

# Data: single-experiment splits and the multi-experiment test bed
uv run python scripts/generate_data.py --n 50000 --workers 8
uv run python scripts/generate_data.py --split multi_all --workers 8

# Earlier members (stages 1-4), seeds 11-15
for s in 11 12 13 14 15; do
  uv run python scripts/train_ensemble_member.py --seed $s --out runs/ens_ind/s$s --threads 5
done
OLD=runs/ens_ind/s11/ctx_var/last.pt,runs/ens_ind/s12/ctx_var/last.pt,runs/ens_ind/s13/ctx_var/last.pt,runs/ens_ind/s14/ctx_var/last.pt,runs/ens_ind/s15/ctx_var/last.pt

# Uncertainty check and the full-size comparison (run5)
uv run python scripts/check_logmass_var.py --members $OLD --split multi_val --scenes 500 \
  --json results/active_learned/logmass_check.json
for p in train ood_mass ood_friction ood_elasticity ood_objects; do
  uv run python scripts/run_active_learned.py --members $OLD --preset $p --scenes 500 \
    --budget 10 --seeds 0,1,2,3,4 \
    --strategies random,heuristic,disagreement,info_gain,disagreement_learned,info_gain_learned \
    --workers 54 --out results/active_learned/run5_$p
done

# Diagnosis on the earlier members
uv run python scripts/diagnose_ood_mass.py --members $OLD --scenes 120 --workers 18 \
  --out results/active_learned/ood_mass_diagnosis.json

# Evidence-path members (stages 1-2 copied from runs/ens_ind, 3-4 retrained)
for s in 11 12 13 14 15; do
  uv run python scripts/train_ensemble_member.py --seed $s --out runs/ens_skip/s$s --threads 4 \
    --mass-evidence
done
NEW=runs/ens_skip/s11/ctx_var/last.pt,runs/ens_skip/s12/ctx_var/last.pt,runs/ens_skip/s13/ctx_var/last.pt,runs/ens_skip/s14/ctx_var/last.pt,runs/ens_skip/s15/ctx_var/last.pt
uv run python scripts/diagnose_ood_mass.py --members $NEW --scenes 120 --workers 18 \
  --out results/active_learned/ood_mass_diagnosis_skip.json
uv run python scripts/check_logmass_var.py --members $NEW \
  --json results/active_learned/logmass_check_skip.json
for p in train ood_mass; do
  uv run python scripts/run_active_learned.py --members $NEW --preset $p --scenes 60 --seeds 0,1 \
    --budget 10 --strategies random,heuristic,info_gain,info_gain_learned --workers 9 \
    --out results/active_learned/run7_smoke_$p --json
done

# Site data (every number in this report)
uv run python scripts/export_site_data.py --only results --active-learned results/active_learned/run3_ind
```

The first variance heads, which run5 used, are kept in `runs/ens_ind/s*/ctx_var_v1`. Their check
survives only in the site data at commit de09548; the exporter copies it into
`logmass_check_first`. The milestone-by-milestone commands for the baselines, the graph model and
the Milestone 4 gate are in `README.md`, and the development log is in
`apps/web/src/content/log/`.
