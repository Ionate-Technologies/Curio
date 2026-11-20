/**
 * One display name per experiment-choosing strategy, used on every page (How it works, Watch
 * Curio experiment, Results). Keys are the strategy names in the exported data.
 *
 * A new strategy needs an entry in STRATEGY_NAME and STRATEGY_DESCRIPTION (and, optionally, a
 * fixed line style in STRATEGY_STYLE). Pages that iterate over a run's strategies, such as
 * Results, then show it in their charts and tables with no other change.
 */
export const STRATEGY_NAME: Readonly<Record<string, string>> = {
  random: "Random",
  heuristic: "Simple rule (heuristic)",
  disagreement: "Ensemble disagreement",
  info_gain: "Information gain",
  disagreement_naive: "Ensemble disagreement, original (spread only)",
  info_gain_naive: "Information gain, original (spread only)",
  disagreement_learned: "Ensemble disagreement, learned variance",
  info_gain_learned: "Information gain, learned variance",
  expected_info: "Expected information (fitted engine)",
};

/** One sentence (after the name and a colon) on what each strategy does. */
export const STRATEGY_DESCRIPTION: Readonly<Record<string, string>> = {
  random: "picks one of the candidate pushes uniformly at random. This is the control.",
  heuristic:
    "a hand-written rule with no model: push the least-tested object towards its nearest neighbour or a surface.",
  expected_info:
    "imagines each candidate's outcome under the current fitted properties and prefers pushes that exercise the least-identified object properties.",
  disagreement:
    "prefers pushing the object whose mass is most uncertain, counting a never-pushed object as having the full prior uncertainty.",
  info_gain:
    "prefers the push whose imagined outcome is expected to shrink the summed mass uncertainty the most, with never-pushed objects at the prior uncertainty.",
  disagreement_naive:
    "the original disagreement score: the spread of the members' predicted positions, with no prior for never-pushed objects.",
  info_gain_naive:
    "the original information-gain score: the expected shrinkage of the spread of the members' mass estimates, with no prior for never-pushed objects.",
  disagreement_learned:
    "like ensemble disagreement, but each object's mass uncertainty is the ensemble's own learned variance, with no hand-given prior for never-pushed objects.",
  info_gain_learned:
    "like information gain, but the mass uncertainty it expects to shrink is the ensemble's own learned variance, with no hand-given prior for never-pushed objects.",
};

/**
 * Line style index per strategy in charts, so a strategy looks the same in every chart. A
 * strategy without an entry gets the next free style after these.
 */
export const STRATEGY_STYLE: Readonly<Record<string, number>> = {
  random: 0,
  heuristic: 1,
  expected_info: 2,
  disagreement: 3,
  info_gain: 4,
  disagreement_naive: 5,
  info_gain_naive: 6,
  disagreement_learned: 7,
  // Shares a style with expected_info, which only appears in fitted-engine charts: the palette has
  // eight styles, and the two never share a chart.
  info_gain_learned: 2,
};

/** The original, spread-only scores, kept as baselines (drawn muted). */
export function isOriginalScore(key: string): boolean {
  return key.endsWith("_naive");
}

/** The display name for a strategy key, or the key with underscores as spaces. */
export function strategyName(key: string): string {
  return STRATEGY_NAME[key] ?? key.replace(/_/g, " ");
}
