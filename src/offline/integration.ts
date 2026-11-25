import { readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import type { AstroIntegration } from 'astro';
import { urlsOf, versionOf } from './fileList';
import { serviceWorkerSource } from './serviceWorkerSource';

/** After each build, writes `sw.js` into the build folder, with the list of every file of the site. */
export function offline(): AstroIntegration {
  return {
    name: 'mleasy-offline',
    hooks: {
      'astro:build:done': ({ dir, logger }) => {
        const root = fileURLToPath(dir);
        const files = readdirSync(root, { recursive: true, withFileTypes: true })
          .filter((entry) => entry.isFile() && !(entry.parentPath === root && entry.name === 'sw.js'))
          .map((entry) => {
            const path = join(entry.parentPath, entry.name);
            return { path: relative(root, path).replaceAll('\\', '/'), bytes: readFileSync(path) };
          });
        const version = versionOf(files);
        const urls = urlsOf(files.map((file) => file.path));
        writeFileSync(join(root, 'sw.js'), serviceWorkerSource(version, urls));
        logger.info(`sw.js: ${urls.length} addresses saved for offline use, version ${version}`);
      },
    },
  };
}
