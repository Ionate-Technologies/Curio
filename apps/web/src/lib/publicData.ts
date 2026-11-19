/**
 * Build-time read of a generated JSON file under public/ (e.g. "replays/index.json"), for pages
 * that render lists or numbers from the same file their client script fetches. Pair with the
 * file's validator (parseReplayIndex, parseExperimentIndex), so a stale export fails the build.
 *
 * Use only in .astro frontmatter, never in client scripts. Paths resolve against the directory
 * the build runs in (apps/web), which is where pnpm runs astro.
 */
import { readFileSync } from "node:fs";
import { join } from "node:path";

export function readPublicJson(path: string): unknown {
  const file = join(process.cwd(), "public", path);
  let text: string;
  try {
    text = readFileSync(file, "utf-8");
  } catch {
    throw new Error(
      `public/${path} does not exist (looked in ${file}). Generate it with the data export before building.`,
    );
  }
  return JSON.parse(text) as unknown;
}
