import { defineConfig } from 'astro/config';
import mdx from '@astrojs/mdx';
import react from '@astrojs/react';
import { unified } from '@astrojs/markdown-remark';
import remarkMath from 'remark-math';
import rehypeKatex from 'rehype-katex';

export default defineConfig({
  integrations: [mdx(), react()],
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
