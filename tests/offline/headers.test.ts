import { readFileSync } from 'node:fs';
import { expect, test } from 'vitest';

// A host must never answer /sw.js from its own cache, or learners would keep an old worker (and an old site).
test('public/_headers tells the host not to cache /sw.js', () => {
  const text = readFileSync('public/_headers', 'utf8').replace(/\r\n/g, '\n');
  expect(text).toMatch(/^\/sw\.js\n[ \t]+Cache-Control: no-cache$/m);
});

test('vercel.json tells Vercel not to cache /sw.js', () => {
  const config = JSON.parse(readFileSync('vercel.json', 'utf8')) as { headers: { source: string; headers: { key: string; value: string }[] }[] };
  const entry = config.headers.find((h) => h.source === '/sw.js');
  expect(entry?.headers).toContainEqual({ key: 'Cache-Control', value: 'no-cache' });
});
