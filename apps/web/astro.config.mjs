// @ts-check
import { defineConfig } from "astro/config";

// Static output only: every page is prebuilt, no server is needed to host the site.
export default defineConfig({
  site: "https://curio.ionatetechnologies.com",
  output: "static",
  // Keep source whitespace: compression drops the space between a word and a following
  // element (e.g. "the<a href>") on line breaks, which ran words together in the text.
  compressHTML: false,
  trailingSlash: "ignore",
  build: {
    format: "directory",
  },
});
