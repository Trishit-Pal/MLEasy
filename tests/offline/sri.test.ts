import { createHash } from 'node:crypto';
import { mkdtempSync, mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { describe, expect, it } from 'vitest';
import { injectSubresourceIntegrity } from '../../src/offline/integration';

describe('injectSubresourceIntegrity', () => {
  it('stamps exact SHA-384 integrity on /_astro/ scripts and stylesheets, skips icons/external tags, and is idempotent', () => {
    const dir = mkdtempSync(join(tmpdir(), 'mleasy-sri-'));
    try {
      const astroDir = join(dir, '_astro');
      mkdirSync(astroDir, { recursive: true });
      const jsBytes = Buffer.from('console.log("ok");\n');
      const cssBytes = Buffer.from('body{color:#111}\n');
      writeFileSync(join(astroDir, 'app.abc123.js'), jsBytes);
      writeFileSync(join(astroDir, 'main.def456.css'), cssBytes);

      const expectedJs = `sha384-${createHash('sha384').update(jsBytes).digest('base64')}`;
      const expectedCss = `sha384-${createHash('sha384').update(cssBytes).digest('base64')}`;

      const htmlPath = join(dir, 'index.html');
      writeFileSync(
        htmlPath,
        [
          '<!doctype html><html><head>',
          '<link rel="icon" href="/favicon.svg">',
          '<link rel="stylesheet" href="/_astro/main.def456.css">',
          '<link rel="preload" as="style" href="/_astro/main.def456.css">',
          '<script type="module" src="/_astro/app.abc123.js"></script>',
          '<script src="/sw.js"></script>',
          '</head><body></body></html>',
        ].join('\n'),
      );

      const firstCount = injectSubresourceIntegrity(dir);
      expect(firstCount).toBe(2);

      const stampedHtml = readFileSync(htmlPath, 'utf8');
      expect(stampedHtml).toContain(`href="/_astro/main.def456.css" integrity="${expectedCss}"`);
      expect(stampedHtml).toContain(`src="/_astro/app.abc123.js" integrity="${expectedJs}"`);
      expect(stampedHtml).toContain('<link rel="preload" as="style" href="/_astro/main.def456.css">');
      expect(stampedHtml).toContain('<script src="/sw.js"></script>');

      // Re-running must be a no-op (no duplicate integrity attributes).
      const secondCount = injectSubresourceIntegrity(dir);
      expect(secondCount).toBe(0);
      expect(readFileSync(htmlPath, 'utf8')).toBe(stampedHtml);
    } finally {
      rmSync(dir, { recursive: true, force: true });
    }
  });
});
