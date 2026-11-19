# src/data: generated eval data

Everything in this folder is **generated**. Do not edit it by hand. Regenerate it from the repo
root with:

```bash
uv run python scripts/export_site_data.py                 # replays, predictions, guess items, results.json
uv run python scripts/export_site_data.py --only results  # only results.json (after a new eval run)
```

`results.json` is assembled from the eval JSON files under `results/` (gitignored local outputs)
by copying values, never by re-typing them. When a new active-loop run lands, pass its directory:

```bash
uv run python scripts/export_site_data.py --only results \
    --active-learned results/active_learned/run2 --active-fitted results/active/run3
```

Other inputs can be swapped the same way: `--baselines-json` (repeatable), `--m4-json`
(repeatable), `--m4-first-json`, `--fit-engine-json` (repeatable). Run with `--help` for all flags.

## Conventions

- Numbers are copied at full precision; round them in the component that displays them.
- `null` means "not available" (the source had NaN, the metric does not exist for that row, or
  the source file did not record it). JSON has no NaN, so the exporter maps NaN and infinity to
  `null`. A page must show `null` as a dash or "n/a", never as 0.
- Budgets (`budget`) are integers. Curves are arrays sorted by `budget`.
- Positions are in px (world 800 x 600), velocities in px/s; see `baselines.units`.
- Path strings use forward slashes and are relative to the repo root.
- Every section names its `source` file(s). Show them in the page footnote together with
  `provenance.git_commit` and `provenance.generated_at`.

## Top level

| key | type | meaning |
|---|---|---|
| `version` | int | 1. Bump on a breaking change to this shape. |
| `provenance` | object | see below |
| `baselines` | object | single-experiment eval tables per split (Milestones 1 to 3) |
| `m4` | object | Milestone 4: context model, probes, z vs no-z, OOD mass |
| `active_fitted` | object | active loop with the fitted engine as the model |
| `active_learned` | object | active loop with the learned ensemble as the model |
| `fit_engine` | object, optional | present only if `--fit-engine-json` files were given (currently absent) |

## `provenance`

| key | type | meaning |
|---|---|---|
| `git_commit` | string or null | `git rev-parse HEAD` when the export ran |
| `git_dirty` | bool or null | the working tree had uncommitted changes at export time |
| `generated_at` | string | UTC ISO 8601 time of the export |
| `generator` | string | `scripts/export_site_data.py` |
| `sections.<name>.source` | string[] | source files of that section |
| `sections.baselines.n_experiments_per_split` | {split: int} | rows scored per split |
| `sections.baselines.training_seeds` | {model: int or null} | `train.seed` of each checkpoint's run config, if the config file exists |
| `sections.baselines.data_base_seed` | {model: int or null} | dataset base seed the checkpoint was trained on |
| `sections.m4.n_scenes_per_split` | {split: int} | test scenes per split |
| `sections.m4.training_seed` | int or null | training seed of the context model |
| `sections.m4.probe_split` | string | split the linear probes were fitted on |
| `sections.active_fitted` / `sections.active_learned` | `{source, n_scenes, seeds: int[], n_units}` | scenes per seed, seed list and units (scene x seed) of the run |
| `omitted` | {section: string} | sections that could not be sourced, with the reason |

The models were trained once each (one training seed). The active-loop runs so far use one seed
(`seeds: [0]`); the planned comparison is 5 seeds x 500 scenes. Say this next to the numbers.

## `baselines`

Source: `results/m3_eval.json`, then `results/mlp_eval.json` (output of `scripts/eval.py --json`).
When two files report the same model on the same split, the first file wins; each row records
its own `source`.

| key | type | meaning |
|---|---|---|
| `source` | string[] | source files in priority order |
| `units` | object | `{position: "px", velocity: "px/s", world: [800, 600]}` |
| `protocol` | object | `one_step_starts` int[], `rollout_starts` int[], `horizons` int[], `contact_tolerance_frames` int |
| `checkpoints.<model>` | object | `path`, `step`, `model_class`, `train_data` (split, preset, base_seed, n), `training_seed`, `source` |
| `split_order` | string[] | `test_id`, `test_ood_mass`, `test_ood_friction`, `test_ood_elasticity`, `test_ood_objects` |
| `splits.<split>.preset` | string | scene preset of the split |
| `splits.<split>.n` | int | experiments scored |
| `splits.<split>.models` | array | rows in display order: constant_velocity, mlp, graph, oracle, then others |

Each row of `models`:

| key | type | meaning |
|---|---|---|
| `name` | string | `constant_velocity`, `mlp`, `graph`, `oracle`, `fitted_engine` |
| `label` | string | display name |
| `metrics` | object or null | null when the model was not evaluated in that file (see `note`) |
| `note` | string or null | e.g. `fitted_engine`: "not implemented (Milestone 2)" in these files. Hide such rows or show the note; never show zeros |
| `source` | string | file the row came from |

`metrics` keys (as written by `curio.eval.runner.evaluate_predictor`):
`pos_mae`, `pos_rmse` (one-step position error, px), `vel_mae`, `vel_rmse` (one-step velocity
error, px/s), `rollout@1`, `rollout@5`, `rollout@10`, `rollout@50` (mean position error h steps
into a rollout, px, averaged over rollout starts 0, 25, 49), `contact_precision`,
`contact_recall`, `contact_f1`. The "1-step" column of the site is `pos_mae`.
`oracle` errors are around 1e-5 px (float32 storage rounding); print them in scientific notation.

## `m4`

| key | type | meaning |
|---|---|---|
| `gate.mass_r2_target` | number | the Milestone 4 gate (from `curio.eval.probes.MASS_R2_TARGET`) |
| `impulse_head` | run | the context model with the impulse-response head (`runs/ctx_imp`), from `results/m4_impulse_eval_a.json` + `_b.json`. This is the model the "Guess the hidden mass" page uses |
| `first_run` | run | the first context model without the head (`runs/ctx`), from `results/m4_eval.json`. Its mass probe failed the gate; keep it for the history |
| `ood_mass` | object | convenience view of the OOD-mass failure (copied from `impulse_head`) |

A **run** object:

| key | type | meaning |
|---|---|---|
| `source` | string[] | eval files the run was assembled from |
| `checkpoint`, `ablation`, `baseline` | string | z-model, no-z ablation (same architecture and training, z fixed to the learned prior), Milestone 3 graph model |
| `probe_split` | string | probes are fitted on this split's z and scored on the test split |
| `training_seed` | int or null | |
| `split_order` | string[] | `multi_test_id` and the four `multi_test_ood_*` splits |
| `splits.<split>` | object | see below |

`splits.<split>`:

| key | type | meaning |
|---|---|---|
| `source` | string | the eval file this split came from |
| `n_scenes` | int | test scenes (500) |
| `baseline_graph` | rollout | Milestone 3 graph model, no context |
| `ablation` | rollout | no-z ablation |
| `ablation_impulse` | impulse or null | the ablation's impulse metrics (only `impulse_head`) |
| `by_budget` | array | one entry per context budget B in 0, 1, 2, 3, 5, 10 |

A **rollout** object: `roll@1`, `roll@5`, `roll@10`, `roll@50` (mean position error, px, on the
held-out experiments 10 to 15, rolled out from the true frame 0) and `median@50`.

`by_budget[]`:

| key | type | meaning |
|---|---|---|
| `budget` | int | B: z inferred from the first B stored (random) experiments of each scene |
| `rollout` | rollout | z-model at this budget; compare with `ablation` for "z vs no z" |
| `frac_pushed` | number | fraction of real objects pushed at least once in the B context experiments |
| `probe` | object or null | null at B = 0 (no context, no probe) |
| `probe.targets.<t>` | object | t in `mass`, `log_mass`, `friction`, `elasticity`: `r2` (held-out R^2), `ci95` [lo, hi] (scene bootstrap), `r2_shuffled` (shuffled-label control), `r2_train` |
| `probe.by_group.pushed` / `.never` | object | probe R^2 per target on objects pushed in the context / never pushed, plus `n` objects |
| `probe.passes_mass_gate` | bool | |
| `impulse` | impulse or null | null in `first_run` (no head) |

An **impulse** object (copied as written by `scripts/eval_context.py`):

- `launch.{all,pushed,not}`: `n`, `abs_mean` (px/s), `rel_median`: launch velocity of the pushed
  object predicted from the pre-impulse state, split by whether that object was pushed in the
  context.
- `mass.{all,pushed,not}`: `n`, `rel_median`, `rel_mean`, `r2`, `r2_log`: the head's mass estimate
  (1 / inv_mass) against the true mass. Objects never pushed reveal mass only through collisions;
  their R^2 is negative (no better than the population mean).
- `roll_from_pre`: rollout object for rollouts that start from the model's own predicted
  post-impulse frame 0 (the active loop's protocol).

`ood_mass`:

| key | type | meaning |
|---|---|---|
| `split`, `reference_split` | string | `multi_test_ood_mass`, `multi_test_id` |
| `train_mass_range`, `ood_mass_range` | [lo, hi] | from `curio.env.generator.RANGES` |
| `by_budget[]` / `reference_by_budget[]` | array | `budget`, `probe_mass_r2`, `probe_mass_ci95`, `head_mass_rel_median`, `head_mass_r2`, `roll@50` |

The probe and the head were trained on masses 0.5 to 2.0, so on OOD masses (3 to 5) both fail
(large negative R^2) even though rollout error stays similar. Present it as a failure.

## `active_fitted` and `active_learned`

Same shape for both. Written generically over whatever strategies and metrics the run's
`summary.json` contains, so new strategies (for example `disagreement_naive`,
`info_gain_naive`) appear without code changes. Do not hard-code the strategy list in the page;
iterate over `strategies`.

| key | type | meaning |
|---|---|---|
| `source` | string | the run's `summary.json` |
| `engine` | string | `fitted_engine` or `learned_ensemble` |
| `preset` | string | scene preset (`train`) |
| `n_scenes` | int | scenes per seed |
| `seeds` | int[] | seeds of the run |
| `n_units` | int | scene x seed units; every strategy is scored on the same units (paired) |
| `budget` | int | maximum budget; curves run from 0 to this |
| `settings` | object | the run's arguments that affect results (candidates, held-out count, horizons, ...) |
| `members` | string[] or null | ensemble member checkpoints (learned engine only) |
| `seconds_per_run` | {strategy: number} | wall time per loop run |
| `strategies` | string[] | strategy names in the run's order |
| `metrics` | string[] | metric names, union over strategies |
| `paired_reference` | string or null | `random` when present: `diff` is strategy minus random |
| `curves.<strategy>.<metric>` | array | one cell per budget, sorted |
| `calibration` | object, learned only | see below |
| `logmass_diagnostic_random` | any, optional | copied as-is if the run wrote it (newer runs) |

A curve cell: `budget` (int), `mean`, `ci` (95% CI half-width), `n` (units), and when present
`diff`, `diff_ci` (paired strategy minus random; negative is better for error metrics) and,
for `info_gain` only, `diff_dis`, `diff_dis_ci` (info_gain minus disagreement). Budget 0 is the
prior before any experiment, identical for all strategies.

Metrics:
- fitted engine: `mass_ae`, `friction_ae`, `elasticity_ae` (absolute error of the fitted
  property), `mass_rel` (relative mass error), `heldout@10`, `heldout@50` (px, held-out rollout
  error 10 / 50 frames in).
- learned ensemble: `mass_rel`, `heldout@10`, `heldout@50` (from the model's own predicted
  frame 0), `mass_spread` (across-member std of mass). No friction or elasticity: the learned
  model has no explicit estimate of them.

`calibration` (learned only), parsed from the text report the run stores:

| key | type | meaning |
|---|---|---|
| `rounds` | int[] | budgets the calibration was measured at (0 and the final budget), on the `random` runs |
| `by_round.<round>.n_points` | int | object-steps scored |
| `by_round.<round>.coverage[]` | array | `{method: "gaussian" or "t_predictive", level, coverage}`; newer reports add `reference` (coverage a perfectly calibrated K-member ensemble would give) and `reference_k` |
| `by_round.<round>.per_dim_90` | {dim: number} | 90% coverage per state dimension (x, y, vx, vy) |
| `by_round.<round>.reliability[]` | array | `{level, coverage}` |
| `by_round.<round>.nll`, `nll_std_floor` | number | |
| `by_round.<round>.spearman` | `{rho, n}` | rank correlation of member spread and error |
| `by_round.<round>.bins[]` | array | `{std_lo, std_hi, mean_std, mean_error, count}` |
| `by_round.<round>.text` | string | the report as written, for reference |

These numbers have only the precision the text report prints (3 decimals or 3 significant
digits). A calibrated ensemble has coverage equal to the level; the current one is far below
(over-confident).

### Caveats the Results page must carry

- `active_learned` currently comes from `results/active_learned/run1`: 65 scenes, one seed, and
  ensemble members that shared one warm start. It is a negative result for ensemble
  disagreement and information gain. That run predates the change that gave those strategies a
  prior over never-pushed objects, so its `disagreement` and `info_gain` rows are the spread-only
  scores that newer runs call `disagreement_naive` and `info_gain_naive`. Label them that way,
  or say so in the caption, until the run is replaced.
- `active_fitted` is 48 scenes, one seed.
- Fitted-engine identifiability numbers are not in any results file yet, so there is no
  `fit_engine` section (see `provenance.omitted`).

## Files outside this folder (also generated)

- `public/replays/index.json`: `{version, replays: [{id, seed, preset, file, n_objects,
  n_ramps, pushed_object, contact_onsets, object_collisions}], selection, generator}`. Each
  `file` is replay JSON v1 (see apps/web/README.md) without `hidden` and with `velocities`.
- `public/predictions/<id>.json`: `{version, replay, history, models: [{name, label, members,
  mean_error_px}], checkpoints}`. `members` holds one member (the models are deterministic), each
  `[T][n][x, y, angle]`; frames `0..history-1` are the truth, later frames the model's rollout,
  angle carried from frame `history-1`. `mean_error_px[t]` is the mean position error over
  objects at frame t against the unrounded truth (0 for the copied frames).
  `checkpoints.<name>` = `{path, step, model_class}`.
- `public/guess/index.json`: `{version, items: [{id, file}], split, model, model_step, budgets,
  selection, estimate, generator}`. Each item: `{version, replay (v1, with hidden and action),
  pushed_object, truth: [{mass, friction, elasticity}], curio: [{budget, mass: [..],
  pushed: [..]}], model, split, scene_index, shown_experiment, mass_range}`. The shown
  experiment is experiment 0 of the scene, which is also Curio's first context experiment, so at
  B = 1 the visitor and Curio have seen the same evidence. Curio estimates only mass.
