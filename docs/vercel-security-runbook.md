# Vercel Security, CDN Caching & Deployment Protection Runbook

MLEasy is a 100% static, offline-first Astro site with zero backend APIs and zero application user authentication (`PRODUCT.md`). All platform-level security, caching, and access controls live in `vercel.json`, `public/_headers`, Astro's build-time `<meta>` CSP, and the Vercel dashboard/CLI.

## 1. Client-Side Security Headers

- **Astro `<meta>` CSP (`astro.config.mjs`):** Emits per-page SHA-256 hashes for Astro's inline scripts alongside `default-src 'self'`, `img-src 'self' data: blob:`, `font-src 'self' data:`, `object-src 'none'`, `base-uri 'self'`, and `form-action 'none'`.
- **HTTP headers (`vercel.json` & `public/_headers`):**
  - `Content-Security-Policy: frame-ancestors 'none'` (kept free of `script-src` so Astro's per-page hashed `<meta>` CSP remains enforced without collisions)
  - `X-Frame-Options: DENY`
  - `X-Content-Type-Options: nosniff`
  - `Referrer-Policy: no-referrer`
  - `Permissions-Policy: camera=(), microphone=(), geolocation=(), payment=(), usb=()`
  - `Strict-Transport-Security: max-age=31536000; includeSubDomains`
  - `Cross-Origin-Opener-Policy: same-origin`
  - `Cross-Origin-Resource-Policy: same-origin`

## 2. CDN Caching Strategy

- `/_astro/*`: `public, max-age=31536000, immutable` — content-hashed JS, CSS, and pruned WOFF2 KaTeX fonts.
- `/downloads/*`: `public, max-age=86400, stale-while-revalidate=604800` — static CSV downloads.
- `/search-index.json`: `public, max-age=0, s-maxage=3600, stale-while-revalidate=86400` — edge-cached while browsers and the service worker revalidate on deploy.
- `/robots.txt` & `/sitemap.xml`: `public, max-age=3600, stale-while-revalidate=86400`.
- `/sw.js`: `no-cache` with explicit `Content-Type: application/javascript; charset=utf-8` so offline updates reach clients promptly.

Inspect live cache behavior using `x-vercel-cache` (`HIT`, `STALE`, `MISS`) or Vercel CLI metrics (`vercel metrics vercel.request.count -S <team> -p mleasy --environment production --group-by cache_result --since 24h`).

## 3. Vercel Firewall / WAF (Post-Import)

Automatic L3/L4/L7 DDoS mitigation is enabled by default on all Vercel plans, including Hobby. Do **not** add a `routes` block to `vercel.json` (it conflicts with `headers` and `trailingSlash`). Instead, stage WAF rules via the Vercel CLI after linking the project (`vercel link`):

```bash
# 1. Stage a static-site rule logging (then denying) non-GET/HEAD methods
vercel firewall rules add "Block non-read methods" \
  --condition '{"type":"method","op":"ninc","value":["GET","HEAD"]}' \
  --action log --yes

# 2. Stage Bot Protection in log mode first
vercel firewall managed-rulesets update bot-protection --action log --yes

# 3. Review staged changes before publishing
vercel firewall diff
vercel firewall publish
```

After reviewing logs with zero false positives, tighten `"Block non-read methods"` to `--action deny` and `bot-protection` to `--action challenge`.

## 4. Deployment Protection & Live Verification

Keep previews and staging protected with Vercel Authentication (no app login or backend needed).

```bash
# Public production audit
node scripts/check-live-headers.mjs https://<your-host>

# Protected preview/production audit (uses your authenticated Vercel CLI via `vc curl`)
node scripts/check-live-headers.mjs https://<your-host> --protected
```

For automated browser checks against a protected Production deployment, attach the short-lived `VERCEL_OIDC_TOKEN` via the `x-vercel-trusted-oidc-idp-token` request header and allow `development -> production` under **Settings -> Deployment Protection -> Trusted Sources**.
