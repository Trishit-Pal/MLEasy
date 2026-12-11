import { execFileSync } from 'node:child_process';

const USAGE = `Usage: node scripts/check-live-headers.mjs <base-url> [--protected]

Audits security headers, CDN Cache-Control headers, /sw.js freshness, /_headers 404 pruning,
custom 404 noindex markup, /robots.txt, and /sitemap.xml against a deployed host.

Options:
  --protected   Use \`vc curl\` for Vercel Deployment Protection previews or production.
  -h, --help    Show this help text.
`;

const EXPECTED_SECURITY_HEADERS = [
  ['x-frame-options', 'deny'],
  ['content-security-policy', "frame-ancestors 'none'"],
  ['x-content-type-options', 'nosniff'],
  ['referrer-policy', 'no-referrer'],
  ['permissions-policy', 'camera=()'],
  ['strict-transport-security', 'max-age=31536000; includesubdomains'],
  ['cross-origin-opener-policy', 'same-origin'],
  ['cross-origin-resource-policy', 'same-origin'],
];

function parseRawHttpResponse(raw) {
  const normalized = raw.replace(/\r\n/g, '\n');
  const splitIdx = normalized.indexOf('\n\n');
  const head = splitIdx >= 0 ? normalized.slice(0, splitIdx) : normalized;
  const body = splitIdx >= 0 ? normalized.slice(splitIdx + 2) : '';
  const lines = head.split('\n');
  const statusLine = lines[0] ?? '';
  const statusMatch = statusLine.match(/^HTTP\/[\d.]+\s+(\d{3})/);
  const status = statusMatch ? Number(statusMatch[1]) : 0;
  const headers = new Map();
  for (const line of lines.slice(1)) {
    const idx = line.indexOf(':');
    if (idx <= 0) continue;
    const key = line.slice(0, idx).trim().toLowerCase();
    const val = line.slice(idx + 1).trim();
    const existing = headers.get(key);
    headers.set(key, existing ? `${existing}, ${val}` : val);
  }
  return { status, headers, body };
}

async function requestUrl(url, protectedMode) {
  if (protectedMode) {
    const raw = execFileSync('vc', ['curl', url, '--', '-sS', '-i', '--max-redirs', '0'], {
      encoding: 'utf8',
      timeout: 20000,
    });
    return parseRawHttpResponse(raw);
  }
  const response = await fetch(url, { redirect: 'manual' });
  const headers = new Map();
  for (const [k, v] of response.headers.entries()) {
    headers.set(k.toLowerCase(), v);
  }
  const body = await response.text();
  return { status: response.status, headers, body };
}

async function main() {
  const args = process.argv.slice(2);
  if (args.length === 0 || args.includes('-h') || args.includes('--help')) {
    process.stdout.write(USAGE);
    process.exit(0);
  }

  const protectedMode = args.includes('--protected');
  const rawBase = args.find((a) => !a.startsWith('-'));
  if (!rawBase || !/^https?:\/\//i.test(rawBase)) {
    console.error('Error: provide a valid http:// or https:// base URL.\n');
    process.stderr.write(USAGE);
    process.exit(1);
  }
  const base = rawBase.replace(/\/+$/, '');
  const failures = [];

  const check = (label, ok, detail) => {
    const tag = ok ? 'PASS' : 'FAIL';
    console.log(`${tag} ${label}${detail ? ` — ${detail}` : ''}`);
    if (!ok) failures.push(`${label}: ${detail}`);
  };

  for (const path of ['/', '/topics/advanced/information-theory/', '/formulas/', '/review/', '/checklist/', '/sources/']) {
    const res = await requestUrl(`${base}${path}`, protectedMode);
    const cacheState = res.headers.get('x-vercel-cache') ?? 'n/a';
    check(`GET ${path}`, res.status === 200, `status=${res.status}, x-vercel-cache=${cacheState}`);
    for (const [key, expectedSubstr] of EXPECTED_SECURITY_HEADERS) {
      const actual = (res.headers.get(key) ?? '').toLowerCase();
      check(`  header ${key} on ${path}`, actual.includes(expectedSubstr), actual || '(missing)');
    }
  }

  const sw = await requestUrl(`${base}/sw.js`, protectedMode);
  check(
    'GET /sw.js',
    sw.status === 200 &&
      (sw.headers.get('cache-control') ?? '').toLowerCase().includes('no-cache') &&
      (sw.headers.get('content-type') ?? '').toLowerCase().includes('javascript'),
    `status=${sw.status}, cache-control=${sw.headers.get('cache-control')}, content-type=${sw.headers.get('content-type')}`,
  );

  const cachedAssets = [
    ['/search-index.json', 's-maxage=3600'],
    ['/downloads/customers.csv', 'max-age=86400'],
    ['/robots.txt', 'max-age=3600'],
    ['/.well-known/security.txt', 'max-age=3600'],
  ];
  let robotsBody = '';
  for (const [path, expectedCc] of cachedAssets) {
    const res = await requestUrl(`${base}${path}`, protectedMode);
    if (path === '/robots.txt') robotsBody = res.body;
    const cc = res.headers.get('cache-control') ?? '';
    check(
      `GET ${path}`,
      res.status === 200 && cc.toLowerCase().includes(expectedCc),
      `status=${res.status}, cache-control=${cc}, x-vercel-cache=${res.headers.get('x-vercel-cache') ?? 'n/a'}`,
    );
  }
  if (/^Sitemap:/im.test(robotsBody)) {
    const res = await requestUrl(`${base}/sitemap.xml`, protectedMode);
    const cc = res.headers.get('cache-control') ?? '';
    check(
      'GET /sitemap.xml',
      res.status === 200 && cc.toLowerCase().includes('max-age=3600'),
      `status=${res.status}, cache-control=${cc}, x-vercel-cache=${res.headers.get('x-vercel-cache') ?? 'n/a'}`,
    );
  } else {
    console.log('INFO /sitemap.xml skipped — /robots.txt has no Sitemap: line (SITE_URL not set at build time)');
  }

  const rawHeadersFile = await requestUrl(`${base}/_headers`, protectedMode);
  check('GET /_headers pruned', rawHeadersFile.status === 404, `status=${rawHeadersFile.status}`);

  const missing = await requestUrl(`${base}/does-not-exist/`, protectedMode);
  check(
    'GET /does-not-exist/ custom 404',
    missing.status === 404 && missing.body.includes('<meta name="robots" content="noindex"'),
    `status=${missing.status}`,
  );

  if (failures.length > 0) {
    console.error(`\n${failures.length} check(s) failed.`);
    process.exit(1);
  }
  console.log('\nAll live header, CDN cache, offline SW, and 404 checks passed.');
}

main().catch((err) => {
  console.error(err instanceof Error ? err.message : String(err));
  process.exit(1);
});
