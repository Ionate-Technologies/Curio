# src/data: generated eval data

Everything in this folder is **generated**. Do not edit it by hand. Regenerate it from the repo
root with:

```bash
uv run python scripts/export_site_data.py                 # replays, predictions, guess items, results.json
uv run python scripts/export_site_data.py --only results  # only results.json (after a new eval run)
```

`results.json` is assembled from the eval JSON files under `results/` (gitignored local outputs)
by copying values, never by re-typing them. The one computed addition is `paired_against` in the
active-loop sections (see below). The current inputs are the defaults: `results/active/run2` for
the fitted engine, `results/active_learned/run3_ind` for the learned ensemble,
`results/active_learned/run4_ood_*` for its OOD runs, `results/active_learned/run5_{train,ood_*}`
for the full-size comparison and `results/active_learned/logmass_check.json` for the variance-head
check, `results/active_learned/ood_mass_diagnosis{,_skip}.json` for the heavier-mass diagnosis,
`results/active_learned/logmass_check_skip.json` and `run7_smoke_{train,ood_mass}` for the members
with the direct mass-evidence path, so the command that produced the current file is

```bash
uv run python scripts/export_site_data.py --only results --active-learned results/active_learned/run3_ind
```

When a new active-loop run lands, pass its directory the same way (`--active-learned`,
`--active-fitted`). The full-size runs default to `results/active_learned/run5_train` and
`run5_ood_{mass,friction,elasticity,objects}`; pass `--active-learned-full <dir>` (repeatable, a
train-preset run required) to replace that list, and `--logmass-check <file>` for another check
output. The out-of-distribution runs of the learned loop default to
`results/active_learned/run4_ood_{mass,friction,elasticity,objects}`; pass
`--active-learned-ood <dir>` (repeatable) to replace that list. A missing directory fails the
export.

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
| `active_learned_ood` | object | the same loop on the OOD presets, one run per preset |
| `active_learned_full` | object | the full-size comparison (500 scenes x 5 seeds), train preset plus the OOD presets, members with the learned variance head |
| `logmass_check` | object | acceptance check of the learned log-mass variance head |
| `logmass_check_first` | object | the same check of the FIRST variance heads (the ones the full-size runs used), copied from an older results.json through git |
| `mass_diagnosis` | object | heavier-mass diagnosis before and after the direct mass-evidence path |
| `mass_evidence` | object | learned weights of the direct mass-evidence path, read from the member checkpoints |
| `logmass_check_new` | object | the variance-head check on the members with the mass-evidence path |
| `active_learned_evidence` | object | small comparison (60 scenes x 2 seeds per preset) with the mass-evidence members |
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
| `sections.active_fitted` / `sections.active_learned` | `{source, n_scenes, seeds: int[], n_units}` | scenes per seed, seed list and units (scene x seed) of the run; `source` lists `summary.json` and, when `paired_against` was computed, `rows.json` |
| `sections.active_learned_ood` / `sections.active_learned_full` | `{source, runs: {preset: {source, n_scenes, seeds, n_units}}}` | `source` lists every run's files; `runs` has the same counts as above, per preset |
| `sections.logmass_check` / `sections.logmass_check_new` | `{source, n_scenes, split}` | the check's file, scenes and split |
| `sections.logmass_check_first` | `{source, n_scenes, split}` | `source` is `git:<commit>:apps/web/src/data/results.json` |
| `sections.mass_diagnosis` | `{source, n_scenes_per_preset, seed}` | both diagnosis files |
| `sections.mass_evidence` | `{source}` | the checkpoints the weights were read from |
| `sections.active_learned_evidence` | as `active_learned_full` | |
| `omitted` | {section: string} | sections that could not be sourced, with the reason |

The models were trained once each (one training seed). The fitted-engine active-loop run uses one
seed; the older learned-ensemble runs use three (`seeds: [0, 1, 2]`, 200 scenes); the full-size
runs (`active_learned_full`) use the planned 5 seeds x 500 scenes. Seeds vary scenes and loop
choices, not the models. Say this next to the numbers.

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
| `logmass_diagnostic_random` | array, optional | learned only, newer runs; see below |
| `least_pushed_share` | {strategy: number}, optional | share of picks (budget >= 1) that pushed a least-pushed object (copied from `summary.json`; the heuristic is 1 by construction) |
| `logmass_calibration` | object, optional | full-size runs: per strategy and round, calibration of the learned log-mass Gaussian on pushed and never-pushed objects (copied from `summary.json`) |
| `paired_against` | object, optional | paired comparison with non-random references, computed from the run's `rows.json`; see below |

A curve cell: `budget` (int), `mean`, `ci` (95% CI half-width), `n` (units), and when present
`diff`, `diff_ci` (paired strategy minus random; negative is better for error metrics) and,
for `info_gain` only, `diff_dis`, `diff_dis_ci` (info_gain minus disagreement). Budget 0 is the
prior before any experiment, identical for all strategies.

Metrics:
- fitted engine: `mass_ae`, `friction_ae`, `elasticity_ae` (absolute error of the fitted
  property), `mass_rel` (relative mass error), `heldout@10`, `heldout@50` (px, held-out rollout
  error 10 / 50 frames in).
- learned ensemble: `mass_rel`, `heldout@10`, `heldout@50` (from the model's own predicted
  frame 0), `mass_spread` (across-member std of mass), and in the full-size runs
  `mass_rel_learned` (relative error of exp of the mixture mean of log mass under the learned
  variance). No friction or elasticity: the learned
  model has no explicit estimate of them.

`logmass_diagnostic_random` (learned only, copied from the run's `summary.json`): one entry per
budget on the `random` runs, splitting objects by whether they had been pushed at least once by
that budget.

| key | type | meaning |
|---|---|---|
| `round` | int | budget (experiments run so far) |
| `std_pushed`, `std_unpushed` | number or null | mean across-member std of log mass, pushed / never-pushed objects |
| `err_pushed`, `err_unpushed` | number or null | mean absolute error of the ensemble's log mass, same split |
| `n_pushed`, `n_unpushed` | number | objects in each group (stored as floats); a group with 0 objects has `null` std and error |

This is the evidence for why the spread-only scores fail: on never-pushed objects the spread
stays near zero while the error stays large.

`paired_against` (computed by the exporter, not copied): `{source, <reference>: {<strategy>:
{<metric>: [{budget, diff, diff_ci, n}]}}}`. `diff` is the mean over units of strategy minus
reference and `diff_ci` is 1.96 x the sample std of the per-unit differences / sqrt(n), the same
statistic the run uses for its paired-with-random columns. The reference list is
`PAIRED_REFERENCES` in the exporter (currently `heuristic`); a reference absent from the run is
skipped, and the key is omitted when the run directory has no `rows.json`. In
`active_learned_full` it also holds the pairs in `PAIRED_PAIRS`: `info_gain.info_gain_learned`
and `disagreement.disagreement_learned` (learned variance minus hand-given prior).

## `active_learned_full`

Same shape as `active_learned_ood` (`presets`, `runs.<preset>` with `shift`), except that the
train preset is included (with `shift: []`) and required. Default runs:
`results/active_learned/run5_train`, then `run5_ood_{mass,friction,elasticity,objects}`.

## `logmass_check`

Copied from `scripts/check_logmass_var.py --json` (ensemble numbers only; per-member tables are
left out).

| key | type | meaning |
|---|---|---|
| `source`, `members`, `split`, `n_scenes`, `budgets` | | the check's file and settings |
| `accepted` | bool | every criterion passed |
| `criteria[]` | array | `{name, pass, value}` as written by the check; a failed criterion is kept |
| `strata.<c>` | object | `{n, std, rmse, ratio, z2, cov50, cov90, nll, ...}` per push-count stratum: `c0` never pushed, `c0_b0` no context, `c1_nu0`, `c1_nu1`, `c2`, `c3p`, `c1p` pushed at least once, `all` |
| `c0_by_budget` | object | never-pushed std vs RMSE per context budget |
| `nll_head`, `nll_lookup` | number | mean Gaussian NLL of the ensemble and of the push-count lookup table on the same rows; the lookup goes through the same ensemble rule as the heads (each member's own table, then mean of variances plus spread of means) |
| `nll_lookup_mixture_mean` | number | the original lookup rule: one table fitted on the ensemble mean's own residuals. The deployed `info_gain_learned` aggregates the heads the way this rule scores them. The criterion was switched to `nll_lookup` after the heads had failed it; publish both |
| `per_member_nll[]` | array | `{member, nll_head, nll_lookup}`: each member's head against its own lookup table |

`logmass_check_first` has the same shape as the first version of this section (no
`nll_lookup_mixture_mean`, no `per_member_nll`) plus `copied_from`. It is the check of the first
heads (push counts only), which the full-size runs used. Those heads were later retrained in place
(the old checkpoints are now under `ctx_var_v1`) and their check file was overwritten, so the
numbers are copied from the results.json committed at `LOGMASS_CHECK_FIRST_COMMIT` in the
exporter. `logmass_check_new` has the current shape, for the members with the mass-evidence path.

## `mass_diagnosis`

`{before, after}`, each copied from a `scripts/diagnose_ood_mass.py` output (wall time dropped):
`before` with the old members (`runs/ens_ind`), `after` with the members that have the direct
mass-evidence path (`runs/ens_skip`). Both run the heuristic for 10 pushes on the same 120 scenes
per preset.

| key | type | meaning |
|---|---|---|
| `source` | string | the diagnosis file |
| `meta` | object | `members`, `presets` (`{preset: {mass: [lo, hi]}}`; `sweep` spans 0.3 to 6), `scenes_per_preset`, `seed`, `budget`, `strategy` |
| `per_preset.<p>.model_rel_err` | number | mean relative mass error of the ensemble after the pushes (the headline number) |
| `per_preset.<p>.direct_rel_err` | number | the same for the hand formula (velocity change along the push / impulse); about 1e-8 |
| `per_preset.<p>.fit_log_model_on_log_true` | object | `{slope, intercept, r2, n}` of log model mass on log true mass; slope 1 is a correct readout |
| `per_preset.<p>.heldout_final_round.{model,direct,oracle}` | object | held-out rollout error `err@10`, `err@50` (px) after the last push, with the model's mass, the formula's mass and the true mass |
| `per_preset.<p>.bins[]` | array | the same per true-mass bin |
| `per_preset.<p>.learned_cov90`, `learned_logm_std_mean`, `learned_logm_abs_err_mean` | number | the variance head on these objects |
| `probe.<fit>.fit_of_pred_on_true_logm` | object | linear probe from the encoder's z to log mass; `train_fit_on_train` is fitted and scored on the train preset |

## `mass_evidence`

| key | type | meaning |
|---|---|---|
| `features` | string[] | `gain` (weight on log of the measured inverse mass), `has_ev`, `has_ref`, `log1p_n` |
| `members[]` | array | `{checkpoint, step, gain_init, weights: {feature: number}}`; `gain_init` from the run's config.yaml |
| `pilot_zero_init` | object or null | the same for the pilot trained with the gain started at 0 (member s11's seed and data) |

## `active_learned_evidence`

Same shape as `active_learned_full`. Default runs: `results/active_learned/run7_smoke_train` and
`run7_smoke_ood_mass` (60 scenes x 2 seeds, budget 10, strategies random, heuristic, info_gain,
info_gain_learned). The page must label it a small run on different members from
`active_learned_full`.

## `active_learned_ood`

| key | type | meaning |
|---|---|---|
| `presets` | string[] | presets in the order the runs were given (default: `ood_mass`, `ood_friction`, `ood_elasticity`, `ood_objects`) |
| `runs.<preset>` | object | an `active_learned`-shaped section for that run (curves, `paired_against`, `calibration`, ...), plus `shift` |
| `runs.<preset>.shift[]` | array | `{property, train: [lo, hi], preset: [lo, hi]}` for each scene-generator range the preset changes (copied from `curio.env.generator.RANGES`; `property` is a field name such as `mass` or `n_objects`) |

Each run's `preset` must be a non-train preset and appear once; the exporter fails otherwise.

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
digits). Compare the Student t predictive interval with its nominal level, and the Gaussian
interval with `reference` (what a perfectly calibrated ensemble of `reference_k` members would
give), not with the level. Coverage below either target means over-confidence.

### Caveats the Results page must carry

- `active_learned` currently comes from `results/active_learned/run3_ind`: independently
  trained members, train preset only. Its `disagreement` and `info_gain` rows are the corrected
  scores (prior variance for never-pushed objects); `disagreement_naive` and `info_gain_naive`
  are the original spread-only scores. The page must say that the corrected scores largely
  reproduce the heuristic, and that the prior variance is knowledge of the training mass range given
  to the agent. The first run
  (`results/active_learned/run1`: members sharing a warm start, pre-fix scores under the names
  `disagreement` and `info_gain`) is still recognised and relabelled by the page if it is
  exported again.
- `active_learned_ood` uses the same members and scale as `active_learned`, one run per preset.
  The page must say that the members were trained on the train preset only, that the corrected
  scores' prior is still the training mass range (wrong for every object on `ood_mass`), and
  compare against the heuristic, not only against random.
- `active_learned_full` is the headline active-learning result: 500 scenes x 5 seeds per
  preset. The page must compare against the heuristic as well as random, say that the margin
  over the heuristic is small and that the heuristic wins on `ood_mass`, show the
  learned-variance vs prior pairs, and show `logmass_check_first` (the heads these runs used)
  with its failed criterion, next to `logmass_check` (the retrained heads) with both lookup
  numbers. The older `active_learned` and `active_learned_ood` sections are kept on the page as
  superseded.
- `mass_diagnosis`, `mass_evidence`, `logmass_check_new` and `active_learned_evidence` describe the
  heavier-mass fix. The page must say the active-loop part is a small run (120 units per preset)
  on new members, keep `active_learned_full` visible as the comparison on the earlier members,
  say the evidence gain was started at the physical value 1 (not discovered), and that the
  hand formula alone is more accurate than the trained readout on pushed objects.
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
