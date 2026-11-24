# MLEasy Milestone 7 (part 1): offline saving — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** After one visit with internet, the whole site works with no internet, and the page says when it is safe to disconnect and when a newer version is available.

**Architecture:** A build step (an Astro integration with an `astro:build:done` hook, so `npm run build` and `astro build` both produce it) walks the build output and writes `dist/sw.js`: a hand-written service worker of about 40 lines with the list of every file of the site and a version made from the files' contents. A small script in the page layout registers it (production builds only) and shows two messages. Part 2 of Milestone 7 (host choice, publishing, full read-through) waits for the user.

**Tech Stack:** unchanged (Astro 7, TypeScript, Vitest, Playwright). No new dependency: Node's `fs`, `path` and `crypto` only.

**Spec:** `docs/superpowers/specs/2026-11-17-mleasy-design.md` (section "Offline", and "How to check it works": "Offline (M7): load once, turn the network off in the browser, reload and visit every topic").

## Global Constraints

- All Global Constraints of the Milestone 1 to 6 plans apply (simple English, nothing from another server, keyboard reachable, no layout jump, no sideways scroll on a phone).
- Spec, verbatim: "A small hand-written service worker (about 40 lines, file list generated from the build output) saves the whole site on first visit. Chosen over the PWA plugin, which was rewritten weeks ago and has open offline bugs."
- Spec, verbatim: "The page shows "Saved for offline" once everything is stored, so the teacher knows when it is safe to disconnect, and "New version available, reload" after the site is updated, so learners do not stay on an old copy."
- Spec: published at the root of its own address, so the service worker lives at `/sw.js` with scope `/`.
- The whole site is about 12 MB in 207 files (the 3D library alone is about 1.7 MB); every file is saved, including `/_astro/*`, `/fallback/*.png` and `/downloads/customers.csv`.
- Never install anything. No PWA plugin, no Workbox.

## Review Focus

1. One file of the list fails to download during saving (network drops halfway): the page must NOT say "Saved for offline"; the next visit tries again.
2. The developer server (`astro dev`): no service worker is registered (it would keep serving old files while editing).
3. A browser without service workers, or with storage blocked (private window, some school laptops): the site works as before, no message, no console error.
4. An address typed offline that is not a page of the site (or without the trailing slash): a plain page that says so and links to the home page, never the browser's own error.
5. The 358 existing browser tests must not slow down or change: each test has a fresh browser, and saving 12 MB in every one would make the suite many times slower.

Each line has its test in the task that owns the code.

---

## Task 1: The service worker and its file list

**Files:**
- Create: `src/offline/fileList.ts` (pure, no file system), `src/offline/serviceWorkerSource.ts` (returns the text of sw.js), `src/offline/integration.ts` (the Astro integration: reads `dist`, calls the two, writes `dist/sw.js`)
- Modify: `astro.config.mjs` (add the integration)
- Test: `tests/offline/fileList.test.ts`, `tests/offline/serviceWorkerSource.test.ts`

**Interfaces:**
- Produces: `urlsOf(files: string[]): string[]` — build-relative paths with `/` separators (`index.html`, `topics/neural/perceptron/index.html`, `_astro/x.js`) → site URLs (`/`, `/topics/neural/perceptron/`, `/_astro/x.js`), sorted, without `sw.js` itself.
- Produces: `versionOf(files: {path: string; bytes: Uint8Array}[]): string` — first 12 hex characters of a SHA-256 over every path and its bytes in sorted path order (same files → same version; any changed byte → another version).
- Produces: `serviceWorkerSource(version: string, urls: string[]): string`.
- Produces: the cache name `mleasy-<version>`; the page script (Task 2) relies on the worker answering the message `{type: 'skip-waiting'}`.

- [ ] **Step 1: Write the failing tests**
  - `urlsOf`: `['index.html','topics/a/b/index.html','_astro/x.js','downloads/customers.csv','sw.js']` → `['/','/_astro/x.js','/downloads/customers.csv','/topics/a/b/']`; Windows separators (`topics\\a\\index.html`) give the same URL as `/`.
  - `versionOf`: same input twice → same string of 12 hex characters; order of the input does not matter; one changed byte → a different version; a renamed file → a different version.
  - `serviceWorkerSource('abc123', ['/','/x.js'])`: the text contains `mleasy-abc123` and both URLs as a JSON array; it parses as JavaScript (`new Function(text)` does not throw); it contains no `importScripts` and no `http` address.
  - Behaviour of the worker, run in Vitest with tiny fakes of `caches`, `self` and `fetch` (evaluate the source with `new Function('self','caches','fetch', text)`):
    - install calls `cache.addAll` with exactly the URL list; when `addAll` rejects, install rejects (Review Focus 1);
    - activate deletes every cache whose name starts with `mleasy-` except the current one, and leaves other caches alone;
    - fetch of a saved GET URL answers from the cache; a page address without the trailing slash (`/topics/a/b`) answers with the saved `/topics/a/b/`; a URL that is not saved goes to the network; a navigation that is not saved and whose network request fails answers with a small HTML page (status 404) containing "You are offline, and this page is not saved." and a link to `/` (Review Focus 4); a POST or another origin is not touched;
    - the message `{type: 'skip-waiting'}` calls `self.skipWaiting()`.
- [ ] **Step 2: Run them, watch them fail** — `npx vitest run tests/offline` → FAIL (modules missing).
- [ ] **Step 3: Implement** the three files. The worker: `install` → `caches.open(name).then(c => c.addAll(URLS))` inside `event.waitUntil` (no `skipWaiting` on install, so an update waits for the learner's click); `activate` → delete old `mleasy-*` caches, then `self.clients.claim()`; `fetch` as tested; `message` as tested. The integration's `astro:build:done` hook gets the output folder from its `dir` argument (a URL; use `fileURLToPath`).
- [ ] **Step 4: Run them, watch them pass**; then `npm run build` and check `dist/sw.js` exists, lists 200+ URLs including `/_astro/plotly-gl3d…js`, `/downloads/customers.csv` and `/topics/wrap-up/full-project/`, and that a second build without changes gives the same version.
- [ ] **Step 5: Commit** — `feat: service worker with the file list of the build`.

## Task 2: Register it, the two messages, and the offline browser test

**Files:**
- Create: `src/components/OfflineStatus.astro` (the message area and its script), `tests/e2e/offline.spec.ts`
- Modify: `src/layouts/Base.astro` (include `OfflineStatus` once, in the footer or under the header), `src/styles/global.css` (message style), `playwright.config.ts`

**Interfaces:**
- Consumes: `/sw.js`, the cache name `mleasy-<version>`, the message `{type: 'skip-waiting'}` (Task 1).
- Produces: an element `.offline-status` with `role="status"` (empty and taking no space until it has a message).

- [ ] **Step 1: Make the existing suite ignore service workers** — in `playwright.config.ts` set `use.serviceWorkers: 'block'` for the existing project (Review Focus 5); `offline.spec.ts` turns them on with `test.use({ serviceWorkers: 'allow' })`.
- [ ] **Step 2: Write the failing browser tests** (`tests/e2e/offline.spec.ts`):
  - `the site says "Saved for offline", then every lesson opens with no internet`: open `/`; expect `.offline-status` to contain `Saved for offline` (timeout 60 s); `context.setOffline(true)`; for each of the 42 lesson URLs (read them from `src/data/sections.ts` the way the home-page test counts them, or import the list), the glossary, `/compare/` and one `/compare/<section>/`: `page.goto` succeeds, the `h1` is visible, no console error; on `/topics/regression/linear-regression/` the 3D graph still loads after its "load 3D" tap (the 1.7 MB library comes from the saved files); `/downloads/customers.csv` answers with status 200.
  - `an address that is not saved shows a plain offline page`: offline, `page.goto('/topics/no-such-lesson/')` → text `You are offline, and this page is not saved.` and a link to the home page.
  - `when a file cannot be saved, the page does not claim it`: before the first visit, `page.route('**/fallback/tree-stairs.png', r => r.abort())`; open `/`, wait 5 s; expect `.offline-status` not to contain `Saved for offline` (Review Focus 1).
  - `a newer version shows "New version available, reload"`: open `/`, wait for `Saved for offline`; then `page.route('**/sw.js', …)` to answer the real file with its version string changed (fetch it with `route.fetch()`, replace `mleasy-<old>` by `mleasy-test2`); call `navigator.serviceWorker.getRegistration().then(r => r.update())` in the page; expect the text `New version available` and a button `Reload`; click it; after the reload the page is controlled by the new worker (`navigator.serviceWorker.controller.scriptURL` ends with `/sw.js` and `caches.keys()` contains `mleasy-test2` but not the old name).
  - `without service workers the page shows no message and no error` (Review Focus 3): a test in the blocked project (default config): open `/`, expect `.offline-status` to be empty and no console error.
- [ ] **Step 3: Run them, watch them fail** — `npm run build && npx playwright test tests/e2e/offline.spec.ts` → FAIL (no message element).
- [ ] **Step 4: Implement `OfflineStatus.astro`.** Its script runs only when `import.meta.env.PROD` and `'serviceWorker' in navigator` (Review Focus 2 and 3); every call is wrapped so a refusal (storage blocked) leaves the message empty and logs nothing as an error. Exact texts:
  - after the worker is ready and the page is controlled, and the current `mleasy-*` cache holds every URL: `Saved for offline. This site now works without internet on this device.`
  - when a new worker is waiting while an old one controls the page: `New version available.` and a button `Reload`, which posts `{type: 'skip-waiting'}` to the waiting worker and reloads the page once on `controllerchange`.
  - First visit: the page is not yet controlled, so it waits for `controllerchange` (the worker claims the page) before showing the saved message.
  The message area reserves no height until it has text, and sits where it does not push a playground (footer, or a slim bar under the header).
- [ ] **Step 5: Run them, watch them pass**; run the whole browser suite and compare its time with the last run (about 1.5 minutes, 358 tests): it must stay about the same.
- [ ] **Step 6: Look at it** at phone width and 1024 × 768 classroom mode, light and dark: the two messages are readable and nothing scrolls sideways.
- [ ] **Step 7: Commit** — `feat: offline saving with "Saved for offline" and "New version available" messages`.

## Task 3: Finish

- Run all six checks (`npx vitest run`, `npx astro check`, `npm run build`, `npx playwright test`, `npm run -s check:offline`, `npm run -s snippets:check`).
- Follow the spec's check by hand once: load the site, turn the network off in the browser, reload and visit a few topics.
- Whole-branch review by a fresh reviewer with this plan's Review Focus; one fix pass, each fix RED→GREEN; report every `Ruling:` and deferred minor.
- Note for the host choice (part 2): `sw.js` must be served with a short cache time (for example `Cache-Control: no-cache`), or learners can stay on an old version for up to a day.
- Notes for publishing (part 2), from the security review of 2026-11-24:
  - Security headers are set at the host: a Content-Security-Policy (`default-src 'self'`; the small theme script in `Base.astro` is inline, so it needs a hash or a move to a file; Plotly needs `style-src 'unsafe-inline'` and `img-src data: blob:`, to be measured), `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, and a `Permissions-Policy` that switches off camera, microphone and location.
  - Every commit carries the owner's personal email address as author, and line 5 of the design document holds a Windows user path. Both become public with a public repository. Decide with the owner before the first push (GitHub's no-reply address needs a history rewrite).
  - `gitleaks` is not installed on this machine; the history was searched for secrets by pattern only (nothing found). Run a real scan before the first push if the owner installs it.
