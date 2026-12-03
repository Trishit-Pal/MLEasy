// The page a learner sees when they open, offline, an address that was never saved.
// Plain HTML only: no script and no style, so the site's content security policy has nothing to allow.
const OFFLINE_PAGE =
  '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
  '<meta name="color-scheme" content="light dark">' +
  '<title>Not saved</title><h1>Not saved</h1><p>You are offline, and this page is not saved.</p>' +
  '<p><a href="/">Go to the home page</a></p></html>';

/** The text of `sw.js`: a small service worker that saves every address in `urls` and answers from that copy. */
export function serviceWorkerSource(version: string, urls: string[]): string {
  return `// MLEasy service worker. It saves the whole site in the browser, so it also works with no internet.
// This file is made by the build (src/offline/), with the list of every file of the site.
const CACHE = 'mleasy-${version}';
const URLS = ${JSON.stringify(urls, null, 2)};
const OFFLINE_PAGE = ${JSON.stringify(OFFLINE_PAGE)};

// Save every file. If one file fails, the whole saving fails, and the browser tries again on the next visit.
// The new copy waits until the page asks it to take over (the message below).
// "no-cache": the server is asked about every file, so no old copy is saved; a file that did not change costs only a
// short "not modified" answer. "low": saving does not slow down the page the learner is reading.
// "redirect: 'error'": a captive portal or redirecting host fails saving instead of caching the wrong page.
const SAVE = { cache: 'no-cache', priority: 'low', redirect: 'error' };
self.addEventListener('install', (event) => {
  event.waitUntil(caches.open(CACHE).then((cache) => cache.addAll(URLS.map((url) => new Request(url, SAVE)))));
});

// Delete the copies of older versions, then take care of the open pages.
self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((names) => Promise.all(names.filter((name) => name.startsWith('mleasy-') && name !== CACHE).map((name) => caches.delete(name))))
      .then(() => self.clients.claim()),
  );
});

// Answer from the saved copy when we can. Leave other servers, non-HTTP(S) schemes (such as blob:) and other methods alone.
self.addEventListener('fetch', (event) => {
  if (event.request.method !== 'GET') return;
  let url;
  try {
    url = new URL(event.request.url);
  } catch {
    return;
  }
  if (url.origin !== self.location.origin) return;
  if (self.location.protocol && url.protocol !== self.location.protocol) return;
  event.respondWith(answer(event.request, url));
});

async function answer(request, url) {
  const path = url.pathname; // the query string is ignored
  try {
    if (await caches.has(CACHE)) {
      const cache = await caches.open(CACHE);
      const saved = await cache.match(path);
      if (saved) return saved;
      // "/topics/a/b" is the page "/topics/a/b/": send the browser there, so the links inside the page work
      if (request.mode === 'navigate' && !path.endsWith('/') && (await cache.match(path + '/'))) {
        return Response.redirect(url.origin + path + '/' + url.search, 302);
      }
    }
  } catch {
    // the saved copy cannot be read (storage blocked or damaged): the network still works
  }
  try {
    return await fetch(request);
  } catch (error) {
    if (request.mode !== 'navigate') throw error;
    return new Response(OFFLINE_PAGE, { status: 404, headers: { 'Content-Type': 'text/html; charset=utf-8' } });
  }
}

// "skip-waiting": the learner clicked "Reload" on "New version available".
// "saved?": the page asks whether every file is saved; the answer (true or false) goes back on the port it sent.
self.addEventListener('message', (event) => {
  if (event.origin && event.origin !== self.location.origin) return;
  const type = event.data && event.data.type;
  if (type === 'skip-waiting') {
    if (typeof event.waitUntil === 'function') event.waitUntil(self.skipWaiting());
    else self.skipWaiting();
  }
  const port = event.ports && event.ports[0];
  if (type === 'saved?' && port) event.waitUntil(isSaved().then((saved) => port.postMessage(saved)));
});

async function isSaved() {
  try {
    if (!(await caches.has(CACHE))) return false; // caches.open would make an empty one
    const keys = await (await caches.open(CACHE)).keys();
    const saved = new Set(keys.map((request) => new URL(request.url).pathname));
    return URLS.every((url) => saved.has(new URL(url, self.location.origin).pathname));
  } catch {
    return false; // the storage is blocked or damaged
  }
}
`;
}

/**
 * The text of the `sw.js` that the developer server (`astro dev`) answers. The preview of a build may have left the
 * real worker in the browser at the same address; it would keep answering with the old build. This one takes over at
 * once, deletes the saved copies, removes itself and reloads the open pages, which then come from the developer server.
 */
export function removalWorkerSource(): string {
  return `// MLEasy developer server: removes the service worker of a build, so the pages being edited are shown.
self.addEventListener('install', (event) => event.waitUntil(self.skipWaiting()));

self.addEventListener('activate', (event) => {
  event.waitUntil(
    caches
      .keys()
      .then((names) => Promise.all(names.filter((name) => name.startsWith('mleasy-')).map((name) => caches.delete(name))))
      .then(() => self.registration.unregister())
      .then(() => self.clients.matchAll({ type: 'window' }))
      .then((windows) => Promise.all(windows.map((client) => client.navigate(client.url)))),
  );
});
`;
}
