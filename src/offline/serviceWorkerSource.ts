// The page a learner sees when they open, offline, an address that was never saved.
// Plain HTML only: no script and no style, so the site's content security policy has nothing to allow.
const OFFLINE_PAGE =
  '<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">' +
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
self.addEventListener('install', (event) => {
  event.waitUntil(
    caches.open(CACHE).then((cache) => cache.addAll(URLS.map((url) => new Request(url, { cache: 'reload' })))),
  );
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

// Answer from the saved copy when we can. Leave other servers and other kinds of request alone.
self.addEventListener('fetch', (event) => {
  const url = new URL(event.request.url);
  if (event.request.method !== 'GET' || url.origin !== self.location.origin) return;
  event.respondWith(answer(event.request, url.pathname));
});

async function answer(request, path) {
  const cache = await caches.open(CACHE);
  // "/topics/a/b" is the same page as "/topics/a/b/"
  const saved = (await cache.match(path)) || (path.endsWith('/') ? undefined : await cache.match(path + '/'));
  if (saved) return saved;
  try {
    return await fetch(request);
  } catch (error) {
    if (request.mode !== 'navigate') throw error;
    return new Response(OFFLINE_PAGE, { status: 404, headers: { 'Content-Type': 'text/html; charset=utf-8' } });
  }
}

// The page sends this when the learner clicks "reload" on "New version available".
self.addEventListener('message', (event) => {
  if (event.data && event.data.type === 'skip-waiting') self.skipWaiting();
});
`;
}
