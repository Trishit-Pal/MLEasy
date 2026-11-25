import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { AstroIntegration } from 'astro';
import { urlsOf, versionOf } from './fileList';
import { removalWorkerSource, serviceWorkerSource } from './serviceWorkerSource';

/**
 * After each build, writes `sw.js` into the build folder, with the list of every file of the site.
 * On the developer server, `/sw.js` is a worker that removes the one a preview of a build may have left behind.
 */
export function offline(): AstroIntegration {
  return {
    name: 'mleasy-offline',
    hooks: {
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
        const files = readdirSync(root, { recursive: true, withFileTypes: true })
          .filter((entry) => entry.isFile())
          .map((entry) => {
            const path = join(entry.parentPath, entry.name);
            return { path: relative(root, path).replaceAll('\\', '/'), bytes: readFileSync(path) };
          })
          .filter((file) => file.path !== 'sw.js'); // the worker of an earlier build, not a file of the site
        const version = versionOf(files);
        const urls = urlsOf(files.map((file) => file.path));
        writeFileSync(join(root, 'sw.js'), serviceWorkerSource(version, urls));
        logger.info(`sw.js: ${urls.length} addresses saved for offline use, version ${version}`);
      },
    },
  };
}
