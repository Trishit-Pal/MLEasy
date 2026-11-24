import { defineConfig } from 'vitest/config';

export default defineConfig({
  // heavy training tests (t-SNE, networks) can pass 5 seconds on a busy machine although they pass alone
  test: { include: ['tests/**/*.test.ts'], testTimeout: 20000 },
});
