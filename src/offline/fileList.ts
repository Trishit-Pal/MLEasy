import { createHash } from 'node:crypto';

// Files of the build that should not be precached: the worker itself, host header rules, crawler files, and the 404 page
// (hosts may answer /404.html with status 404, which would reject cache.addAll; offline misses use OFFLINE_PAGE).
const NOT_SAVED = new Set(['sw.js', '_headers', '404.html', 'robots.txt', 'sitemap.xml', '.well-known/security.txt']);

/** Build-relative file paths → the site addresses to save, sorted. `a/index.html` becomes `/a/`. */
export function urlsOf(files: string[]): string[] {
  return files
    .map((file) => file.replaceAll('\\', '/'))
    .filter((file) => !NOT_SAVED.has(file))
    .map((file) => {
      // the browser would ask for another address, so saving would fail on every visit: stop the build instead
      if (/[#?%]/.test(file)) throw new Error(`The file "${file}" cannot be saved for offline use: its name contains #, ? or %. Rename it.`);
      return file;
    })
    .map((file) => '/' + file.replace(/(^|\/)index\.html$/, '$1'))
    .sort();
}

/** First 12 hex characters of a SHA-256 over every path and its bytes, in path order. */
export function versionOf(files: { path: string; bytes: Uint8Array }[]): string {
  const hash = createHash('sha256');
  for (const file of [...files].sort((a, b) => (a.path < b.path ? -1 : a.path > b.path ? 1 : 0))) {
    // the path and the length go first, so no two different sets of files can give the same stream of bytes
    hash.update(`${file.path}\0${file.bytes.length}\0`);
    hash.update(file.bytes);
  }
  return hash.digest('hex').slice(0, 12);
}
