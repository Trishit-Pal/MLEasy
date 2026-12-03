// Fails if any built page, stylesheet or app script loads a file from another server.
// Plain <a href> links and <link rel="canonical"> metadata are allowed; anything the browser fetches by itself is not.
import { readdirSync, readFileSync, statSync } from 'node:fs';
import { basename, join } from 'node:path';

const DIST = 'dist';
const EXTERNAL = /^(https?:)?\/\//i;
const EXTERNAL_JS_CALL = /\b(?:fetch|WebSocket|EventSource)\s*\(\s*['"`]((?:https?|wss?):\/\/|\/\/)[^'"`]+['"`]/gi;
const VENDOR_JS_SKIP = /^plotly-gl3d\.min\./;
const problems = [];

function walk(dir) {
  for (const name of readdirSync(dir)) {
    const path = join(dir, name);
    if (statSync(path).isDirectory()) walk(path);
    else if (/\.(html|css|js)$/.test(name)) check(path);
  }
}

function check(path) {
  const name = basename(path);
  if (name === 'sw.js' || VENDOR_JS_SKIP.test(name)) return;
  const text = readFileSync(path, 'utf8');
  const found = [];

  if (path.endsWith('.html')) {
    // every tag except <a> and <link rel="canonical">: src / href / srcset / poster / data attributes
    for (const tag of text.matchAll(/<(?!a[\s>])[a-z][^>]*>/gi)) {
      if (/^<link\b[^>]*\brel\s*=\s*["']?canonical["']?/i.test(tag[0])) continue;
      for (const attr of tag[0].matchAll(/\s(?:src|href|srcset|poster|data)\s*=\s*["']?([^"'\s>]+)/gi)) {
        if (EXTERNAL.test(attr[1])) found.push(attr[1]);
      }
    }
  } else if (path.endsWith('.js')) {
    for (const m of text.matchAll(EXTERNAL_JS_CALL)) found.push(m[0]);
  }

  if (path.endsWith('.html') || path.endsWith('.css')) {
    for (const m of text.matchAll(/url\(\s*["']?([^"')\s]+)/gi)) if (EXTERNAL.test(m[1])) found.push(m[1]);
    for (const m of text.matchAll(/@import\s+["']([^"']+)/gi)) if (EXTERNAL.test(m[1])) found.push(m[1]);
  }

  for (const url of found) problems.push(`${path}: ${url}`);
}

walk(DIST);
if (problems.length) {
  console.error('Files loaded from another server:\n' + problems.join('\n'));
  process.exit(1);
}
console.log('OK');
