import { defineConfig } from '@playwright/test';

const PORT = Number(process.env.PLAYWRIGHT_PREVIEW_PORT) || 4321;

// Browser walk-through of the built site. Run `npm run build` first; the tests use the preview server.
export default defineConfig({
  testDir: 'tests/e2e',
  fullyParallel: true,
  reporter: 'list',
  // Service workers are off, so each test does not save the whole site (~3.1 MB Brotli / ~15 MB raw); offline.spec.ts switches them on.
  use: { baseURL: `http://localhost:${PORT}`, viewport: { width: 1280, height: 900 }, serviceWorkers: 'block' },
  projects: [{ name: 'chromium', use: { browserName: 'chromium' } }],
  webServer: {
    command: `npx astro preview --force --port ${PORT}`,
    url: `http://localhost:${PORT}`,
    reuseExistingServer: true,
  },
});
