// Fails if any built page or stylesheet loads a file from another server.
// Plain <a href> links are allowed; anything the browser fetches by itself is not.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { join } from 'node:path';

const DIST = 'dist';
const EXTERNAL = /^(https?:)?\/\//i;
const problems = [];

function walk(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (/\.(html|css)$/.test(name)) check(path);
  }
}

function check(path) {
  const text = readFileSync(path, 'utf8');
  const found = [];
  if (path.endsWith('.html')) {
    // every tag except <a>: src / href / srcset / poster / data attributes
    for (const tag of text.matchAll(/<(?!a[\s>])[a-z][^>]*>/gi)) {
      for (const attr of tag[0].matchAll(/\s(?:src|href|srcset|poster|data)\s*=\s*["']?([^"'\s>]+)/gi)) {
        if (EXTERNAL.test(attr[1])) found.push(attr[1]);
      }
    }
  }
  for (const m of text.matchAll(/url\(\s*["']?([^"')\s]+)/gi)) if (EXTERNAL.test(m[1])) found.push(m[1]);
  for (const m of text.matchAll(/@import\s+["']([^"']+)/gi)) if (EXTERNAL.test(m[1])) found.push(m[1]);
  for (const url of found) problems.push(`${path}: ${url}`);
}

walk(DIST);
if (problems.length) {
  console.error('Files loaded from another server:\n' + problems.join('\n'));
  process.exit(1);
}
console.log('OK');
