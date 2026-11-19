import { defineCollection } from "astro:content";
import { glob } from "astro/loaders";
import { z } from "astro/zod";

/**
 * Research log: dated Markdown posts in src/content/log/ (one file per post).
 * Frontmatter: title, date (YYYY-MM-DD), summary (one or two sentences for the index).
 * Numbers in posts must come from components that read generated JSON (see Metric.astro).
 */
const log = defineCollection({
  loader: glob({ pattern: "**/*.{md,mdx}", base: "./src/content/log" }),
  schema: z.object({
    title: z.string().min(1),
    date: z.coerce.date(),
    summary: z.string().min(1),
  }),
});

export const collections = { log };
