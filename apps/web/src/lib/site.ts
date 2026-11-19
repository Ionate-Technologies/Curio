/** Site-wide constants and helpers used by the layout and pages. */

export const SITE_NAME = "Curio";
export const SITE_DESCRIPTION =
  "Curio is an open research project: a learned model of simple 2D physics that works out hidden properties of objects, such as mass, by choosing which experiments to run.";
export const ORG_NAME = "Ionate Technologies";
export const ORG_URL = "https://ionatetechnologies.com";
export const REPO_URL = "https://github.com/DevaanshPathak/Curio";
export const LICENSE_NAME = "Apache-2.0";
export const LICENSE_URL = `${REPO_URL}/blob/main/LICENSE`;

export interface NavItem {
  href: string;
  label: string;
}

export interface TourStop extends NavItem {
  /** Page title as shown in "Next" links and the home page's reading path. */
  title: string;
  /** One line for the home page's reading path. */
  blurb: string;
  /**
   * One or two plain sentences shown near the top of the page (WhyHere.astro): what the page
   * shows and why it matters to the question Curio tests.
   */
  why: string;
}

/**
 * The reading path through the site, in order. Defined once here: the header navigation, the
 * home page's "Start here" list, each page's "Step n of N" line and the "Next" link at the
 * bottom of every page are all rendered from it. Research log posts are read between "Research
 * log" and "Glossary" (each post links to the next one).
 */
export const TOUR: readonly TourStop[] = [
  {
    href: "/",
    label: "Home",
    title: "Home",
    blurb: "What Curio is, the question it tests and the current answer.",
    why: "",
  },
  {
    href: "/how-it-works/",
    label: "How it works",
    title: "How Curio works",
    blurb: "The whole idea in ten short sections, from what a world model is to what was found.",
    why: "Start here. Each section answers one question in plain words, with links to the pages that let you try it.",
  },
  {
    href: "/what-if/",
    label: "What if",
    title: "What if",
    blurb: "The same push in two worlds that differ in one hidden property: why experiments are needed.",
    why: "This page shows why Curio has to experiment at all: two scenes that look identical can behave differently, and only a push reveals the difference.",
  },
  {
    href: "/playground/",
    label: "Playground",
    title: "Playground",
    blurb: "Be the experimenter: push objects in the true simulator.",
    why: "Here you do Curio's job by hand. Each push is one experiment of the kind Curio runs; try to tell which object is heaviest from how they move.",
  },
  {
    href: "/gallery/",
    label: "Gallery",
    title: "Gallery",
    blurb: "Every recorded scene, including the unusual ones used to test the model.",
    why: "Browse the kinds of scenes Curio deals with: the ordinary ones it was trained on, and the sets changed on purpose (heavier, bouncier, more objects) to see whether it copes with something new.",
  },
  {
    href: "/truth-vs-curio/",
    label: "Truth vs Curio",
    title: "Truth vs Curio",
    blurb: "Can a learned model predict motion? Its predictions drawn over the real thing.",
    why: "A world model's first job is to predict motion. This page compares predictions with what really happened, which matters because choosing an experiment means imagining its outcome first.",
  },
  {
    href: "/guess/",
    label: "Guess the mass",
    title: "Guess the hidden mass",
    blurb: "Guess masses from one experiment, then compare with the truth and with Curio.",
    why: "Can mass be read from motion? You see one experiment; Curio's estimates are shown after that same first experiment and after more, so you can see what one push reveals and what more pushes add.",
  },
  {
    href: "/experiment/",
    label: "Watch Curio experiment",
    title: "Watch Curio experiment",
    blurb: "Round by round: which push each strategy chose, and how the mass estimates moved.",
    why: "This is the question itself, one scene at a time: does choosing which push to run next find the masses faster than pushing at random?",
  },
  {
    href: "/results/",
    label: "Results",
    title: "Results",
    blurb: "Every number from the evaluation runs, with its settings and caveats.",
    why: "The evidence: every measured number behind the claim, over hundreds of scenes, including the results that went against it.",
  },
  {
    href: "/log/",
    label: "Research log",
    title: "Research log",
    blurb: "What was tried, what failed and why, in the order it happened.",
    why: "The story behind the numbers: a few short posts, read in order, including the first attempt that did worse than random and how the cause was found.",
  },
  {
    href: "/glossary/",
    label: "Glossary",
    title: "Glossary",
    blurb: "Every technical term on the site, in one or two plain sentences.",
    why: "A reference for the technical words used across the site. Terms underlined with dots on other pages link here.",
  },
];

/** Header navigation (the reading path without Home, which the site title links to). */
export const NAV: readonly NavItem[] = TOUR.filter((s) => s.href !== "/").map(({ href, label }) => ({ href, label }));

function samePath(a: string, b: string): boolean {
  const norm = (p: string) => p.replace(/\/+$/, "") || "/";
  return norm(a) === norm(b);
}

/** Position of a site-relative path in TOUR, or -1. */
export function tourIndex(path: string): number {
  return TOUR.findIndex((s) => samePath(s.href, path));
}

/** The stop with this site-relative path; throws if it is not on the reading path. */
export function tourStop(path: string): TourStop {
  const stop = TOUR[tourIndex(path)];
  if (!stop) throw new Error(`site.ts: "${path}" is not in TOUR`);
  return stop;
}

/** Strip Astro's base URL from a pathname ("/sub/results/" -> "/results/"). */
export function sitePath(pathname: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, "");
  const rest = base && pathname.startsWith(base) ? pathname.slice(base.length) : pathname;
  return rest.startsWith("/") ? rest : `/${rest}`;
}

/**
 * Link to a page on this site, honouring Astro's base URL (for use in .astro frontmatter and
 * client scripts alike). href("/results/") -> "/results/" or "/sub/results/".
 */
export function href(path: string): string {
  const base = import.meta.env.BASE_URL.replace(/\/+$/, "");
  return `${base}/${path.replace(/^\/+/, "")}`;
}
