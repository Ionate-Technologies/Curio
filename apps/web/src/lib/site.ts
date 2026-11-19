/** Site-wide constants and helpers used by the layout and pages. */

export const SITE_NAME = "Curio";
export const SITE_DESCRIPTION =
  "Curio is an open research project: a world model that learns 2D rigid-body physics by running its own experiments.";
export const ORG_NAME = "Ionate Technologies";
export const ORG_URL = "https://ionatetechnologies.com";
export const REPO_URL = "https://github.com/DevaanshPathak/Curio";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = `${REPO_URL}/blob/main/LICENSE`;

export interface NavItem {
  href: string;
  label: string;
}

/** Header navigation; hrefs are site-relative and resolved with `href()`. */
export const NAV: readonly NavItem[] = [
  { href: "/", label: "Home" },
  { href: "/playground/", label: "Playground" },
  { href: "/what-if/", label: "What if" },
  { href: "/truth-vs-curio/", label: "Truth vs Curio" },
  { href: "/guess/", label: "Guess the mass" },
  { href: "/experiment/", label: "Watch Curio experiment" },
  { href: "/gallery/", label: "Gallery" },
  { href: "/results/", label: "Results" },
  { href: "/log/", label: "Research log" },
];

/**
 * Link to a page on this site, honouring Astro's base URL (for use in .astro frontmatter and
 * client scripts alike). href("/results/") -> "/results/" or "/sub/results/".
 */
export function href(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, "");
  return `${base}/${path.replace(/^\/+/, "")}`;
}
