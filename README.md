# Curio

Curio is a world model that learns 2D rigid-body physics by running its own experiments. It
watches circles and boxes slide, bounce and collide in a small simulated room, and it can push
any object to see what happens. Some properties of each object (mass, friction, bounciness) are
hidden and have to be worked out from how it moves. The question Curio asks is simple: **does an
agent that chooses its own experiments work out those hidden properties faster, and predict new
scenes better, than one that experiments at random?** Everything is 2D, state-based (no pixels)
and small enough to run on a laptop CPU. Curio is an open research project by
[Ionate Technologies](https://ionatetechnologies.com).

**Status:** Milestones 1-4 are implemented and Milestone 5 has a partial result.
The playground, datasets (single- and multi-experiment) and baselines (constant velocity,
oracle, fitted engine, MLP) are in; the graph dynamics model beats the MLP on every split,
including the more-objects split; the context encoder plus impulse-response head passes the
Milestone 4 gate at a budget of 10 experiments (see "Milestone 4 gate"). For Milestone 5, the
first comparison with the learned ensemble (65 scenes, one seed, members sharing a warm start)
was a negative result, traced to how ensemble disagreement was read on never-pushed objects.
With corrected scores and independently trained members (200 scenes x 3 seeds, train preset),
disagreement and information gain beat random on mass error and held-out rollout error over
most budgets, but they largely reproduce the hand-written "push each object once" heuristic,
and the original scores are still worse than random (see "Milestone 5: active-loop results").
The same comparison on the four OOD presets (same members and scale) shows choosing experiments
beating random on mass error early on every preset; against the heuristic, the corrected scores
win by a small margin on higher friction and more objects, tie or lose on bouncier objects, and
lose on heavier objects, where the model does not extrapolate and every strategy stays far from
the true masses. So choosing experiments beats random choice; learned curiosity beating a simple
rule is not shown. The full 5 seeds x 500 scenes comparison has not been run. The website
(`apps/web`) is built but not deployed; the Milestone 6 write-up is not started.

## Quickstart

Requires [uv](https://docs.astral.sh/uv/). Run everything from the repo root.

```bash
uv sync                    # Python 3.11 venv with the workspace package (CPU-only torch)
uv run pytest              # test suite
uv run ruff check .        # lint

# Dataset: 2000 train + 200 per other split (~15 s), written to data/<split>/shard_*.npz
uv run python scripts/generate_data.py
# Full size: 50000 train + 5000 per other split (~3 min with 8 workers; same output for any count)
uv run python scripts/generate_data.py --n 50000 --workers 8

# Baseline tables (default split test_id; --split all adds the four OOD splits)
uv run python scripts/eval.py
uv run python scripts/eval.py --split all --json results/baselines.json --markdown

# Train the MLP baseline on the full dataset (CPU, <= 8 threads, ~20 min cap in the config),
# then add its row to every table (--checkpoint is repeatable)
uv run python scripts/train.py --config configs/mlp.yaml --out runs/mlp --seed 0
uv run python scripts/eval.py --split all --checkpoint runs/mlp/best.pt
# Graph dynamics model (Milestone 3; ~25 min cap), scored next to the MLP
uv run python scripts/train.py --config configs/graph.yaml --out runs/graph --seed 0
uv run python scripts/eval.py --split all --checkpoint runs/mlp/best.pt --checkpoint runs/graph/best.pt
# Milestone 4: context encoder + z-conditioned graph model, warm-started from runs/graph, and
# its no-z ablation (same architecture, data and steps, z fixed to the learned prior)
uv run python scripts/train_context.py --config configs/context.yaml --out runs/ctx --seed 0
uv run python scripts/train_context.py --config configs/context.yaml --out runs/ctx_abl --seed 0 \
    --set context.ablate_context=true
uv run python scripts/eval_context.py --checkpoint runs/ctx/best.pt --ablation runs/ctx_abl/best.pt \
    --baseline runs/graph/best.pt --json results/m4_eval.json
# ... plus the impulse-response head (inverse mass from z, trained on observed launch velocities),
# continued from the runs above for the same extra steps, scored against the first run
# (last.pt for both: best.pt is picked on rollout error alone and can predate the head's training)
uv run python scripts/train_context.py --config configs/context_impulse.yaml --out runs/ctx_imp \
    --seed 0
uv run python scripts/train_context.py --config configs/context_impulse.yaml \
    --out runs/ctx_imp_abl --seed 0 --set context.ablate_context=true \
    --set context.warm_start=runs/ctx_abl/best.pt
uv run python scripts/eval_context.py --checkpoint runs/ctx_imp/last.pt \
    --ablation runs/ctx_imp_abl/last.pt --baseline runs/graph/best.pt \
    --compare results/m4_eval.json --json results/m4_impulse_eval.json

# Look at a scene
uv run python scripts/view_scene.py --seed 3
uv run python scripts/view_scene.py --seed 3 --overlay pred.npz
uv run python scripts/view_scene.py --seed 3 --screenshot out.png --frame 30   # headless

# Replay JSON for the website (schema: packages/curio/curio/data/replay.py)
uv run python scripts/export_replay_json.py --seed 3 --out apps/web/public/replays/3.json
```

Viewer keys: Left/Right step one frame, Up/Down step 10 frames, Space play/pause, Home or R
reset, H show hidden properties (ground truth, debugging only), Esc or Q quit. `--overlay`
takes an `.npz` whose key `obs` holds predicted states `[T, 6, >=2]` (or `[K, T, 6, >=2]` for an
ensemble); they are drawn as ghosts over the true motion. `--seed` in the viewer and exporter is
a scene seed under `--preset` (default `train`), not a dataset row index.

`scripts/eval.py` flags: `--data` (dataset root, default `data`), `--split` (default `test_id`,
or `all`), `--max-n` (first N rows only), `--json PATH`, `--markdown`, `--wandb`,
`--checkpoint PATH` (repeatable), `--threads` (torch threads, default 8). `scripts/train.py`
flags: `--config`, `--out`, `--seed`, `--max-steps`, `--max-minutes`, `--data`,
`--set section.key=value` (any config value), `--wandb`.

## What the model sees, and what is hidden

| | Per object | Notes |
|---|---|---|
| **Observed** (`obs`, 8 features) | `x, y, vx, vy, angle, angular_velocity, shape_type, size` | shape 0 circle, 1 box; size = radius, or half-side of a square box |
| **Observed** (`statics`, 5 per segment) | `kind, x1, y1, x2, y2` | kind 0 floor, 1 wall, 2 ramp, 3 ceiling |
| **Observed** (`action`) | `object_id, angle, magnitude` | one impulse at one object's centre of mass at t = 0 |
| **Hidden** (`hidden`) | `mass, friction, elasticity` | labels for evaluation only |

The rule: hidden properties never enter an observation or any model input. They are stored in a
separate `hidden` array so probes and metrics can score inferences against the truth, and the
viewer only shows them on request. Static segments have friction and elasticity 1.0, and Pymunk
multiplies coefficients, so an object's hidden friction/elasticity is exactly its effective
coefficient against the world.

## Environment and dataset

| | |
|---|---|
| Engine | Pymunk, pinned `==7.3.1`; 20 solver iterations; gravity (0, -900) px/s^2, y up |
| Time | physics step 1/120 s; every 2nd step recorded (60 Hz); T = 100 frames per experiment |
| World | 800 x 600 px closed box (see below); up to 2 ramps |
| Objects | 2-4 circles/boxes (train), padded to 6 slots with a mask; size 15-40 px |
| Experiment | one impulse, magnitude 100-800, any direction, on one object; frame 0 is post-impulse |

Scene ranges per preset (inclusive). Each OOD split shifts exactly one axis, so a failure can be
attributed to it. Source of truth: `curio/env/generator.py` (`RANGES`), mirrored in
`configs/ood_splits.yaml` (a test checks they agree).

| Axis | train / val / test_id | OOD split | OOD range |
|---|---|---|---|
| mass | 0.5-2.0 | `test_ood_mass` | 3.0-5.0 |
| friction | 0.1-0.6 | `test_ood_friction` | 0.8-1.0 |
| elasticity | 0.1-0.7 | `test_ood_elasticity` | 0.8-0.95 |
| objects | 2-4 | `test_ood_objects` | 5-6 |
| ramps, ramp angle | 0-2, 10-35 deg | (not shifted) | |

Splits: `train`, `val`, `test_id` share the train ranges but never a scene (the split name is the
seed namespace); plus the four OOD test splits. With `--split all`, `--n` is the train size and
every other split gets `round(0.1 * n)` (`configs/data_default.yaml`).

Shard schema, `data/<split>/shard_NNNNN.npz` (N experiments per shard, default up to 1000):

| key | dtype, shape | |
|---|---|---|
| `obs` | float32 `[N, 100, 6, 8]` | observations, zeros in padded slots |
| `mask` | bool `[N, 6]` | real objects |
| `contacts` | bool `[N, 100, 6]` | engine flag: a collision began before frame t |
| `action` | float32 `[N, 3]` | object_id, angle, magnitude (exactly the impulse simulated) |
| `hidden` | float32 `[N, 6, 3]` | mass, friction, elasticity (labels only) |
| `scene_seed` | int64 `[N]` | regenerates the scene |
| `statics`, `static_mask` | float32 `[N, 6, 5]`, bool `[N, 6]` | static segments |
| `preset`, `split`, `base_seed` | 0-d | provenance |
| `kind`, `n_total` | 0-d | `"single"`; rows in the whole split (absent in older shards) |

The loaders reject a split whose rows do not add up to `n_total`, so an interrupted generation
run or a lost shard fails loudly instead of loading short. Shards without `n_total` (written
before it existed) still load.

**Multi-experiment ("scene-set") splits** (`curio/data/multi.py`) hold several experiments on
the SAME scene, for the fitted engine, the context encoder and the active-learning test bed.
Every experiment starts from the same initial scene state with a different impulse (the scene
is reset between experiments, so experiments are independent and each re-simulates exactly from
`scene_seed`, preset and action; carrying state across experiments is v2). Splits `multi_train`,
`multi_val`, `multi_test_id`, `multi_test_ood_{mass,friction,elasticity,objects}` use the same
presets as their single twins but their own seed namespaces, so no multi scene appears in any
single split. Actions come from a per-scene stream drawn in order, so the first k experiments
of a row equal a k-experiment row. Shards: `obs` float32 `[N, E, 100, 6, 8]`, `action`
`[N, E, 3]`, `contacts` `[N, E, 100, 6]`, per-scene `mask`, `hidden`, `scene_seed`, `statics`,
`static_mask`, plus `kind="multi"`, `n_experiments`, `n_total` (scenes). Load with
`load_multi_split`; `experiment_view(data, i)` gives scene i's experiments without labels, and
`flatten_experiments(data, experiments=None)` gives the single-experiment layout that
`curio.eval.runner.evaluate_predictor` and trainers accept.

```bash
# Active-learning test bed: 500 fresh scenes x 16 experiments (10 budget + 6 held-out) for
# multi_test_id and the four multi_test_ood_* splits (~50 s with 8 workers, ~157 MB)
uv run python scripts/generate_data.py --split multi_test --workers 8
# Every multi split (multi_train 5000 scenes, others 500; configs/data_multi.yaml)
uv run python scripts/generate_data.py --split multi_all --workers 8
```

**Closed box.** Every scene has a floor, two walls and a ceiling, so no push can launch an
object out of view. The ceiling is exported as a static segment like the others, so no geometry
the objects can hit is hidden from the model.

## Baselines

Regenerate the numbers rather than copying them from anywhere:

```bash
uv run python scripts/generate_data.py
uv run python scripts/eval.py --split all --markdown
# with the learned MLP row (train it first, see Quickstart)
uv run python scripts/eval.py --split all --markdown --checkpoint runs/mlp/best.pt
```

Reported per split: one-step position/velocity MAE and RMSE, rollout position error at
1/5/10/50 steps, and contact-event F1. `constant_velocity` is the floor (no physics at all).
`oracle` re-simulates with the true hidden properties; its error should be about 0 (float32
storage rounding). That is the check that the dataset and the engine agree: a non-trivial oracle
error means the data is stale or mislabelled. `fitted_engine` (Pymunk with properties fitted
from experiments, the strong baseline) is Milestone 2 work. `mlp` is the learned baseline: one
flat vector of all padded object and static features, predicting residuals over constant
velocity. It is not permutation-equivariant and its slots 5-6 are never trained (train scenes
have 2-4 objects), so `test_ood_objects` is where the graph model is expected to beat it.
`graph` (Milestone 3) is a message-passing network over objects with radius edges between
objects and from static segments, using relative geometry only (no absolute position), sum
aggregation and the same features, normaliser, noise and multi-step loss as the MLP; it is
permutation-equivariant and has no notion of object count (design notes in its module docstring).

## Milestone 4 gate

The gate asks two things of the latent z: a linear probe from z to the true properties gives
held-out R^2 clearly above zero for mass (aim >= 0.8), and conditioning on z lowers rollout
error against a no-z model trained just as long on the same data. Regenerate every number with
the three Milestone 4 commands in the Quickstart; `scripts/eval_context.py` prints the tables
and writes them with `--json`. What it reports, per test split (`multi_test_id` and the four
`multi_test_ood_*`) and per context budget B in {0, 1, 2, 3, 5, 10}:

- z is inferred from the first B experiments of each scene (the stored random actions, i.e. the
  "random strategy"); experiments 10-15 are held-out targets rolled out 50 steps from frame 0.
- Rollout position error @1/5/10/50 (mean, and median @50) for the z-model at each B, the no-z
  ablation (`runs/ctx_abl`) and the original Milestone 3 graph model (`runs/graph`).
- Linear probes (`curio.eval.probes`) for mass, log-mass, friction and elasticity, fitted on z of
  `multi_val` scenes at the same B and scored on the test scenes: held-out R^2, scene-bootstrap
  95% CI and a shuffled-label control; plus mass R^2 on objects pushed at least once in the
  context vs never pushed (an unpushed object reveals its mass only through collisions).

The z-model is `ContextEncoder` (per object and experiment: a temporal conv over every 4th
frame of its velocity, velocity change and contact geometry, plus its impulse and an explicit
inverse-mass estimate from the frame-0 velocity jump; a DeepSets round over the other objects;
count-aware mean pooling over experiments, split by pushed / not pushed; exactly the learned
prior with no context) feeding `GraphDynamics(z_dim=8)`, trained only on the next-state
multi-step loss with k ~ U{0..10} context experiments and different target experiments of the
same scene. Hidden labels are read only by the probe.

Frame 0 of every experiment is recorded after the impulse, so the next-state loss alone never
needs a mass. The active loop does: it must predict a candidate action's outcome from the
scene's pre-impulse state, where an impulse J changes the pushed object's velocity by J / m.
`configs/context_impulse.yaml` adds an impulse-response head (`LatentDynamics.inv_mass`,
`apply_impulse`, `predict_experiment`, `mass_estimate`) trained on the target experiment's
observed launch velocity (the pre-impulse velocity is the same object's frame-0 velocity in an
experiment where it was not pushed; no labels). For such checkpoints `scripts/eval_context.py`
also reports the launch-velocity error, the head's mass estimate against the true mass (scoring
only) split by whether the object was pushed in the context, and the rollout error when starting
from the predicted post-impulse frame 0; `--compare` puts an earlier run's numbers alongside.

## Milestone 5: active-loop results

The loop (`curio/active/loop.py`) talks to an inference engine (`curio/active/engines.py`) that
never sees hidden labels or the simulator; Pymunk runs only the chosen experiment. Two engines
exist: the fitted engine, and a learned ensemble of `LatentDynamics` members
(`curio/active/learned.py`).

```bash
# Fitted engine as the model: random vs heuristic vs expected-information
uv run python scripts/run_active.py --scenes 48 --budget 10   --strategies random,heuristic,expected_info --workers 8 --max-sims 600 --out results/active/run
uv run python scripts/plot_active.py --run results/active/run --out results/active/run/headline.png

# Learned ensemble as the model: random, heuristic, disagreement, information gain
uv run python scripts/run_active_learned.py --help
```

Every table is written to `summary.txt` / `summary.json` in the run directory; no numbers are
typed here.

### First learned-ensemble run (`results/active_learned/run1`)

What the first learned-ensemble run showed, recorded as it came out:

- Disagreement and information gain were both worse than random on mass error and held-out
  rollout error, and information gain was the worst. The heuristic beat random at small budgets.
- The ensemble is badly over-confident (its 90% intervals cover well under half of held-out
  outcomes), so the strategies chase small differences between members and keep re-pushing the
  same objects while others are never pushed. Members shared one warm start and four of the five
  were trained for about half the steps, which is the suspected cause and is untested.
- Scale: 65 scenes, one seed, budget 10. The planned comparison is 5 seeds x 500 scenes.

### Diagnosis and corrected scores

The over-confidence was not the main problem. Each member is a point estimate: for an object it
has never seen pushed, it falls back on the population-average mass, and so does every other
member. Their spread of log-mass is therefore near zero exactly where the error is largest. The
original scores read that agreement as certainty: disagreement steered towards objects that had
already been pushed, and information gain scored the first push of an object as negative
information. The corrected `disagreement` and `info_gain` (`curio/active/learned_strategies.py`)
give a never-pushed object the prior variance of log-mass under the generator's training mass
range and use the member spread only for pushed objects. The original scores are kept as
`disagreement_naive` and `info_gain_naive`. The run's summary ends with a log-mass diagnostic
(member spread vs actual error, pushed vs never-pushed objects, on the random runs) that shows
the effect directly.

### Rerun with independently trained members (`results/active_learned/run3_ind`)

Each member repeats the whole lineage (graph dynamics, then context encoder, then
impulse-response head) from scratch with its own seed and equal step budgets, with no shared
checkpoint (`scripts/train_ensemble_member.py`). The comparison then runs all six strategies on
the same units. Both steps were run on a 56-vCPU cloud VM: training the five members in parallel
took about 30 minutes there, and the comparison about 25 minutes.

```bash
# Five independent members (seeds 11-15); run them in parallel if the machine has the cores
for s in 11 12 13 14 15; do
  uv run python scripts/train_ensemble_member.py --seed $s --out runs/ens_ind/s$s --threads 5
done

# The comparison (writes summary.txt, summary.json, rows.json)
uv run python scripts/run_active_learned.py \
  --members runs/ens_ind/s11/ctx_imp/last.pt,runs/ens_ind/s12/ctx_imp/last.pt,runs/ens_ind/s13/ctx_imp/last.pt,runs/ens_ind/s14/ctx_imp/last.pt,runs/ens_ind/s15/ctx_imp/last.pt \
  --scenes 200 --budget 10 --seeds 0,1,2 \
  --strategies random,heuristic,disagreement,info_gain,disagreement_naive,info_gain_naive \
  --workers 54 --out results/active_learned/run3_ind

# Site data from this run (also the exporter's default for --active-learned)
uv run python scripts/export_site_data.py --only results --active-learned results/active_learned/run3_ind
```

What it shows, and its limits:

- The spread-only scores are still clearly worse than random, so independent training did not
  fix them; the log-mass diagnostic shows near-zero member spread with large error on
  never-pushed objects for these members too.
- The corrected `disagreement` and `info_gain` beat random on mass error and held-out rollout
  error over most budgets (paired 95% intervals excluding zero); `info_gain` ends with the lowest
  mass error and is still ahead of random at budget 10.
- They mostly reproduce the hand-written heuristic "push each object once": their curves track
  it closely, because the prior term decides which object they push, and `info_gain`'s margin
  over the heuristic is small. The site data adds a paired comparison against the heuristic,
  computed from `rows.json` by the exporter.
- The prior variance is knowledge of the training mass range handed to the agent.
- By budget 10 the strategies other than the spread-only ones end close together on the 50-step
  held-out error.
- One preset (train), 200 scenes x 3 seeds, not the planned 5 seeds x 500 scenes (the OOD presets
  follow below).
- The ensemble is still over-confident: compare the t-interval coverage with its nominal level,
  and the Gaussian coverage with the "perfectly calibrated K=5" reference, in `summary.txt`.
- So this is evidence that choosing experiments beats random choice when mass is the hidden
  quantity, not yet evidence that learned curiosity beats a simple rule.

### Out of distribution (`results/active_learned/run4_ood_*`)

The same members, strategies and scale (200 scenes x 3 seeds), once per OOD preset
(`ood_mass`, `ood_friction`, `ood_elasticity`, `ood_objects`; each moves one generator range
outside the training one, see `curio/env/generator.py`). The members were trained on the train
preset only. Each run took about 25 to 27 minutes of wall time with 54 workers.

```bash
for p in mass friction elasticity objects; do
  uv run python scripts/run_active_learned.py \
    --members runs/ens_ind/s11/ctx_imp/last.pt,runs/ens_ind/s12/ctx_imp/last.pt,runs/ens_ind/s13/ctx_imp/last.pt,runs/ens_ind/s14/ctx_imp/last.pt,runs/ens_ind/s15/ctx_imp/last.pt \
    --preset ood_$p --scenes 200 --budget 10 --seeds 0,1,2 \
    --strategies random,heuristic,disagreement,info_gain,disagreement_naive,info_gain_naive \
    --workers 54 --out results/active_learned/run4_ood_$p
done

# Site data (these four directories are the exporter's default for --active-learned-ood)
uv run python scripts/export_site_data.py --only results
```

What they show, and their limits (the site pairs every strategy with random and with the
heuristic, from `rows.json`):

- On every preset the heuristic and both corrected scores beat random on mass error after a few
  experiments; the spread-only scores end worse than random on every preset.
- Against the heuristic on mass error: on `ood_friction`, `info_gain` is better from budget 4 and
  `disagreement` ties it; on `ood_objects`, both corrected scores are better from budget 6; on
  `ood_elasticity`, `info_gain` is never clearly different and `disagreement` is worse at almost
  every budget (and ends no better than random); on `ood_mass`, both are worse at almost every
  budget. Every margin in the corrected scores' favour is small.
- On `ood_mass` every strategy plateaus far from the true masses: the model was trained on
  lighter objects and does not extrapolate (as in Milestone 4), and the corrected scores' prior
  is the training mass range, which no true mass in this preset falls inside. `info_gain` beats
  random only up to budget 8 and ends slightly worse; `disagreement` is worse from budget 7. The
  ensemble's predictive intervals are also least well calibrated on this preset.
- With more objects per scene, random needs more pushes to touch every object, so the gap to
  random lasts to budget 10; on friction and elasticity the picture is close to the train preset.
- One run per preset, not the planned 5 seeds x 500 scenes. In every preset, pushing each object
  once is still a good plan, so these runs do not test the setting where learned curiosity would
  have to beat it.

The fitted-engine result (`results/active/run2`) stands as it was: the heuristic beats random,
and expected information roughly ties random.

## Repository map

```text
packages/curio/curio/        the Python package (uv workspace member)
  env/                       scene generation, Pymunk simulation, actions, Pygame viewer
  data/                      splits, .npz shard writer/reader, replay JSON
  models/                    shared dynamics contract (base.py), baselines, MLP, graph
                             dynamics, context encoder + latent dynamics, fitted engine, ensemble
  active/                    candidates, strategies, active loop, fitted and learned engines
  train/                     features, normalisation, trainers (dynamics and context)
  eval/                      metrics, eval runner, probes, calibration, failure gallery
  utils/                     seeding, normalisation, config loading
packages/curio/tests/        pytest suite
configs/                     dataset defaults and documented split ranges
scripts/                     generate_data, eval, view_scene, export_replay_json; Pyodide check
notebooks/                   figures only (no logic lives in notebooks)
apps/web/                    Astro site for curio.ionatetechnologies.com (built, not deployed)
```

## Milestones

1. **Playground** (done). Deterministic environment, dataset with OOD splits, viewer, replay
   export, floor/ceiling baselines and metrics.
2. **Baselines + MLP.** Done when the fitted-engine baseline and an MLP on concatenated padded
   states are scored on every split, with a failure gallery.
3. **Graph dynamics.** Done when a message-passing model (objects and statics as nodes, radius
   edges, input noise, multi-step loss) beats the MLP on rollout error, including
   `test_ood_objects`.
4. **Hidden properties.** Done when a context encoder infers a per-object latent z from past
   experiments and conditions the graph model. **Gate:** a linear probe from z to the true
   properties must give R^2 clearly above zero for mass (aim >= 0.8), and z must improve rollout
   error. If it fails, stop and diagnose before going on.
5. **Ensemble + active loop.** Done when random, heuristic, ensemble-disagreement and
   information-gain strategies are compared on fresh scenes (budget 1-10): property-recovery
   error and held-out rollout error vs budget, mean +- 95% interval over 5 seeds x 500 scenes,
   with calibration checks.
6. **Write-up + site.** Done when the report, released weights and data, and the website are
   public, with every number generated from eval output.

## Positioning and related work

Choosing experiments to identify a system's parameters is not new: active system identification
and optimal experiment design are established in robotics and control. Curio's contribution is
meant to be a small, clean, reproducible comparison of experiment-selection strategies when the
model doing the inferring is learned, with a strong engine-based baseline and an explicit check
that the learned latent encodes the real properties.

Closest work (each checked against its arXiv page):

- Battaglia et al., *Interaction Networks for Learning about Objects, Relations and Physics*,
  NIPS 2016 ([arXiv:1612.00222](https://arxiv.org/abs/1612.00222)). A network that learns to
  predict how objects move by reasoning about the objects and the relations between them.
- Sanchez-Gonzalez et al., *Learning to Simulate Complex Physics with Graph Networks*, ICML 2020
  ([arXiv:2002.09405](https://arxiv.org/abs/2002.09405)). A learned particle simulator for
  fluids, rigid solids and deformable materials.
- Kipf, van der Pol, Welling, *Contrastive Learning of Structured World Models*, ICLR 2020
  ([arXiv:1911.12247](https://arxiv.org/abs/1911.12247)). Learns object-based world models from
  images with a contrastive loss instead of reconstructing pixels.
- Bakhtin et al., *PHYRE: A New Benchmark for Physical Reasoning*, NeurIPS 2019
  ([arXiv:1908.05656](https://arxiv.org/abs/1908.05656)). A benchmark of 2D physics puzzles for
  testing physical reasoning.
- Pathak et al., *Curiosity-driven Exploration by Self-supervised Prediction*, ICML 2017
  ([arXiv:1705.05363](https://arxiv.org/abs/1705.05363)). Uses the error of a learned prediction
  model as a curiosity reward for exploration.
- Pathak, Gandhi, Gupta, *Self-Supervised Exploration via Disagreement*, ICML 2019
  ([arXiv:1906.04161](https://arxiv.org/abs/1906.04161)). Uses disagreement among an ensemble of
  prediction models as the exploration reward.
- Sekar et al., *Planning to Explore via Self-Supervised World Models*, ICML 2020
  ([arXiv:2005.05960](https://arxiv.org/abs/2005.05960)). Learns a world model without task
  rewards and plans toward states where an ensemble of models disagrees.
- Lakshminarayanan, Pritzel, Blundell, *Simple and Scalable Predictive Uncertainty Estimation
  using Deep Ensembles*, NIPS 2017 ([arXiv:1612.01474](https://arxiv.org/abs/1612.01474)). Trains
  several networks independently and uses their spread as an estimate of uncertainty.

## Determinism

The same scene seed and action give bit-identical trajectories on the same platform with the
pinned `pymunk==7.3.1`; dataset rows are a pure function of (split, n, base seed), independent of
shard size and worker count. Across platforms (and in Pyodide in the browser) trajectories can
differ in the last bits (about 1e-12 px observed), because math libraries differ in `sin`/`cos`
rounding; see `scripts/check_pyodide.md`. Published numbers therefore come from desktop eval
runs, never from browser simulation.

## License

Apache-2.0, see [LICENSE](LICENSE). Copyright 2026 Ionate Technologies.
