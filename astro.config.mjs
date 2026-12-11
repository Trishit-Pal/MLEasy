import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';
import { offline } from './src/offline/integration.ts';

const rawSite =
  process.env.SITE_URL ??
  (process.env.VERCEL_PROJECT_PRODUCTION_URL ? `https://${process.env.VERCEL_PROJECT_PRODUCTION_URL}` : undefined);
const site = rawSite ? rawSite.replace(/\/+$/, '') : undefined;

export default defineConfig({
  ...(site ? { site } : {}),
  trailingSlash: 'always',
  integrations: [mdx(), react(), offline()],
  security: {
    // Every built page carries this policy in a <meta> tag, so it holds on any host and when the site is saved offline.
    // Scripts: only the site's own files, plus the small scripts inside the pages, which Astro lists by their hash.
    // Styles: the math (KaTeX), the code colours and the 3D graphs set styles inside the page, so those must be allowed.
    csp: {
      directives: [
        "default-src 'self'",
        "connect-src 'self'",
        "worker-src 'self'",
        "manifest-src 'self'",
        "img-src 'self' data: blob:",
        "font-src 'self' data:",
        "media-src 'none'",
        "object-src 'none'",
        "frame-src 'none'",
        "base-uri 'self'",
        "form-action 'none'",
      ],
      styleDirective: { resources: ["'self'", "'unsafe-inline'"] },
    },
  },
  vite: {
    // The 3D graph library is one big file (about 1.7 MB) that only loads when a 3D graph is scrolled to.
    build: { chunkSizeWarningLimit: 1800 },
  },
  markdown: {
    // Astro 7's default processor does not run remark/rehype plugins; KaTeX needs unified.
    processor: unified({
      remarkPlugins: [remarkMath],
      rehypePlugins: [rehypeKatex],
    }),
  },
});
