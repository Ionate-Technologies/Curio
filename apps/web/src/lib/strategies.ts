/**
 * One display name per experiment-choosing strategy, used on every page (How it works, Watch
 * Curio experiment, Results). Keys are the strategy names in the exported data.
 */
export const STRATEGY_NAME: Readonly<Record<string, string>> = {
  random: "Random",
  heuristic: "Simple rule (heuristic)",
  disagreement: "Ensemble disagreement",
  info_gain: "Information gain",
  disagreement_naive: "Ensemble disagreement, original (spread only)",
  info_gain_naive: "Information gain, original (spread only)",
  expected_info: "Expected information (fitted engine)",
};

/** The display name for a strategy key, or the key with underscores as spaces. */
export function strategyName(key: string): string {
  return STRATEGY_NAME[key] ?? key.replace(/_/g, " ");
}
