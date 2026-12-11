import { createHash } from 'node:crypto';
import { existsSync, readdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { AstroIntegration } from 'astro';
import { urlsOf, versionOf } from './fileList';
import { removalWorkerSource, serviceWorkerSource } from './serviceWorkerSource';

/**
 * Drops legacy KaTeX .woff / .ttf fallback fonts whenever a smaller format (.woff2, or .woff if no .woff2 exists)
 * is present, and removes their matching @font-face url() clauses from built CSS files.
 */
export function pruneLegacyKatexFonts(root: string): number {
  const astroDir = join(root, '_astro');
  if (!existsSync(astroDir)) return 0;

  const entries = readdirSync(astroDir);
  const woff2Families = new Set<string>();
  const woffFamilies = new Set<string>();

  for (const name of entries) {
    const match = name.match(/^(KaTeX_[^.]+)\.[^.]+\.(woff2|woff)$/);
    if (!match) continue;
    if (match[2] === 'woff2') woff2Families.add(match[1]);
    else woffFamilies.add(match[1]);
  }

  const removedFiles = new Set<string>();
  for (const name of entries) {
    const match = name.match(/^(KaTeX_[^.]+)\.[^.]+\.(woff|ttf)$/);
    if (!match) continue;
    const [, family, ext] = match;
    const redundant = ext === 'woff' ? woff2Families.has(family) : woff2Families.has(family) || woffFamilies.has(family);
    if (!redundant) continue;
    rmSync(join(astroDir, name), { force: true });
    removedFiles.add(name);
  }

  if (removedFiles.size === 0) return 0;

  for (const name of entries) {
    if (!name.endsWith('.css')) continue;
    const cssPath = join(astroDir, name);
    let css = readFileSync(cssPath, 'utf8');
    let changed = false;
    for (const fontFile of removedFiles) {
      const escaped = fontFile.replace(/[.*+?^${}()|[\]\\]/g, '\\$&');
      const pattern = new RegExp(`,?\\s*url\\([^)]*${escaped}\\)\\s*format\\(["'](?:woff|truetype)["']\\)`, 'gi');
      const next = css.replace(pattern, '');
      if (next !== css) {
        css = next;
        changed = true;
      }
    }
    if (changed) {
      css = css.replace(/src:\s*,/g, 'src:');
      writeFileSync(cssPath, css);
    }
  }

  return removedFiles.size;
}

/**
 * Computes SHA-384 Subresource Integrity hashes for every built `/_astro/*.js` and `/_astro/*.css` file
 * and stamps `integrity="sha384-..."` onto matching `<script>` and `<link>` tags in all built HTML files.
 */
export function injectSubresourceIntegrity(root: string): number {
  const astroDir = join(root, '_astro');
  if (!existsSync(astroDir)) return 0;

  const hashes = new Map<string, string>();
  for (const name of readdirSync(astroDir)) {
    if (!name.endsWith('.js') && !name.endsWith('.css')) continue;
    const digest = createHash('sha384').update(readFileSync(join(astroDir, name))).digest('base64');
    hashes.set(`/_astro/${name}`, `sha384-${digest}`);
  }
  if (hashes.size === 0) return 0;

  let stamped = 0;
  const htmlFiles = readdirSync(root, { recursive: true, withFileTypes: true })
    .filter((entry) => entry.isFile() && entry.name.endsWith('.html'))
    .map((entry) => join(entry.parentPath, entry.name));

  for (const htmlPath of htmlFiles) {
    const original = readFileSync(htmlPath, 'utf8');
    let changed = false;
    const updated = original.replace(
      /<(script|link)\b([^>]*?)\b(src|href)=["'](\/_astro\/[^"']+)["']([^>]*)>/gi,
      (full, tag: string, before: string, attr: string, assetPath: string, after: string) => {
        if (/\bintegrity\s*=/i.test(full)) return full;
        const hash = hashes.get(assetPath);
        if (!hash) return full;
        if (tag.toLowerCase() === 'link' && !/\brel\s*=\s*["']?(?:stylesheet|modulepreload)\b/i.test(full)) {
          return full;
        }
        changed = true;
        stamped += 1;
        return `<${tag}${before}${attr}="${assetPath}" integrity="${hash}"${after}>`;
      },
    );
    if (changed) writeFileSync(htmlPath, updated);
  }

  return stamped;
}

/** Writes robots.txt and (when a canonical site URL is configured) sitemap.xml into the build folder. */
export function writeCrawlerFiles(root: string, urls: string[], site?: string): void {
  const cleanSite = site?.replace(/\/+$/, '');
  const robotsLines = ['User-agent: *', 'Allow: /'];
  if (cleanSite) {
    robotsLines.push(`Sitemap: ${cleanSite}/sitemap.xml`);
    const pageUrls = urls.filter((url) => url.endsWith('/'));
    const items = pageUrls
      .map((path) => `  <url><loc>${cleanSite}${path}</loc></url>`)
      .join('\n');
    writeFileSync(
      join(root, 'sitemap.xml'),
      `<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9">\n${items}\n</urlset>\n`,
    );
  }
  writeFileSync(join(root, 'robots.txt'), robotsLines.join('\n') + '\n');
}

/**
 * After each build, trims redundant legacy KaTeX fonts, hides dist/_headers on Vercel builds,
 * writes crawler metadata (robots.txt / sitemap.xml) and writes `sw.js` with the list of every offline file.
 * On the developer server, `/sw.js` is a worker that removes the one a preview of a build may have left behind.
 */
export function offline(): AstroIntegration {
  let configuredSite: string | undefined;
  return {
    name: 'mleasy-offline',
    hooks: {
      'astro:config:done': ({ config }) => {
        configuredSite = config.site;
      },
      'astro:server:setup': ({ server }) => {
        server.middlewares.use((request, response, next) => {
          if (request.method !== 'GET' || request.url?.split('?')[0] !== '/sw.js') return next();
          response.setHeader('Content-Type', 'text/javascript');
          response.setHeader('Cache-Control', 'no-cache');
          response.end(removalWorkerSource());
        });
      },
      'astro:build:done': ({ dir, logger }) => {
        const root = fileURLToPath(dir);
        const pruned = pruneLegacyKatexFonts(root);
        if (pruned > 0) logger.info(`pruned ${pruned} legacy KaTeX fallback font files`);

        const sriCount = injectSubresourceIntegrity(root);
        if (sriCount > 0) logger.info(`stamped SHA-384 integrity on ${sriCount} asset tags`);

        // Vercel reads vercel.json and ignores _headers, so removing dist/_headers avoids exposing it at HTTP 200.
        if (process.env.VERCEL === '1') {
          rmSync(join(root, '_headers'), { force: true });
        }

        const files = readdirSync(root, { recursive: true, withFileTypes: true })
          .filter((entry) => entry.isFile())
          .map((entry) => {
            const path = join(entry.parentPath, entry.name);
            return { path: relative(root, path).replaceAll('\\', '/'), bytes: readFileSync(path) };
          })
          .filter((file) => file.path !== 'sw.js'); // the worker of an earlier build, not a file of the site
        const version = versionOf(files);
        const urls = urlsOf(files.map((file) => file.path));
        writeCrawlerFiles(root, urls, configuredSite);
        writeFileSync(join(root, 'sw.js'), serviceWorkerSource(version, urls));
        logger.info(`sw.js: ${urls.length} addresses saved for offline use, version ${version}`);
      },
    },
  };
}
