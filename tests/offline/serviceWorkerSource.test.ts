import { describe, expect, test, vi } from 'vitest';
import { serviceWorkerSource } from '../../src/offline/serviceWorkerSource';

const ORIGIN = 'https://mleasy.test';
const URLS = ['/', '/topics/a/b/', '/x.js'];

describe('the text of the service worker', () => {
  const text = serviceWorkerSource('abc123', ['/', '/x.js']);

  test('names its cache after the version and lists every address as JSON', () => {
    expect(text).toContain("'mleasy-abc123'");
    expect(text).toContain(JSON.stringify(['/', '/x.js'], null, 2));
  });

  test('is valid JavaScript that loads nothing from another server', () => {
    expect(() => new Function(text)).not.toThrow();
    expect(text).not.toContain('importScripts');
    expect(text).not.toMatch(/https?:/);
  });
});

// Tiny stand-ins for what a browser gives a service worker: `self`, `caches`, `fetch` and `Request`.
class FakeRequest {
  constructor(
    readonly url: string,
    readonly init: { cache?: string; priority?: string; redirect?: string } = {},
  ) {}
}

type Listener = (event: Record<string, unknown>) => void;

function startWorker({
  cacheNames = [] as string[],
  addAllFails = false,
  redirectedUrl = '',
  storageFails = '' as '' | 'open' | 'match' | 'has' | 'keys',
  network = vi.fn(async () => new Response('from the network')),
} = {}) {
  const listeners = new Map<string, Listener>();
  const stores = new Map<string, Map<string, Response>>(cacheNames.map((name) => [name, new Map()]));
  const added: FakeRequest[][] = [];
  const cachesWhenClaimed: string[][] = [];
  const self = {
    location: { origin: ORIGIN, protocol: 'https:' },
    addEventListener: (type: string, listener: Listener) => listeners.set(type, listener),
    skipWaiting: vi.fn(() => Promise.resolve()),
    clients: { claim: vi.fn(async () => void cachesWhenClaimed.push([...stores.keys()])) },
  };
  const open = async (name: string) => {
    if (storageFails === 'open') throw new DOMException('storage is blocked', 'SecurityError');
    const store = stores.get(name) ?? new Map<string, Response>();
    stores.set(name, store);
    return {
      addAll: async (requests: FakeRequest[]) => {
        added.push(requests);
        if (addAllFails) throw new TypeError('one file failed to download');
        if (redirectedUrl && requests.some((r) => r.url === redirectedUrl && r.init.redirect === 'error')) {
          throw new TypeError(`redirected response for ${redirectedUrl}`);
        }
        for (const r of requests) store.set(r.url, new Response(`saved ${r.url}`));
      },
      match: async (url: string) => {
        if (storageFails === 'match') throw new DOMException('the cache is damaged', 'UnknownError');
        return store.get(url)?.clone();
      },
      keys: async () => {
        if (storageFails === 'keys') throw new DOMException('the cache is damaged', 'UnknownError');
        return [...store.keys()].map((url) => ({ url: new URL(url, ORIGIN).href }));
      },
      delete: async (url: string) => store.delete(url),
    };
  };
  const caches = {
    open,
    has: async (name: string) => {
      if (storageFails === 'has') throw new DOMException('storage is blocked', 'SecurityError');
      return stores.has(name);
    },
    keys: async () => [...stores.keys()],
    delete: async (name: string) => stores.delete(name),
  };
  new Function('self', 'caches', 'fetch', 'Request', serviceWorkerSource('v2', URLS))(self, caches, network, FakeRequest);

  const install = async () => {
    let work: Promise<unknown> = Promise.resolve();
    listeners.get('install')!({ waitUntil: (p: Promise<unknown>) => (work = p) });
    await work;
  };
  const activate = async () => {
    let work: Promise<unknown> = Promise.resolve();
    listeners.get('activate')!({ waitUntil: (p: Promise<unknown>) => (work = p) });
    await work;
  };
  const request = (path: string, { method = 'GET', mode = 'no-cors', origin = ORIGIN } = {}) => {
    let answer: Promise<Response> | undefined;
    const url = path.startsWith('blob:') ? path : origin + path;
    listeners.get('fetch')!({ request: { url, method, mode }, respondWith: (p: Promise<Response>) => (answer = p) });
    return answer;
  };
  const message = (data: unknown, { origin = ORIGIN, waitUntil }: { origin?: string; waitUntil?: (p: Promise<unknown>) => void } = {}) =>
    listeners.get('message')!({ data, origin, waitUntil });
  /** Sends a message with a reply port, as a page does through a MessageChannel, and returns what the worker answered. */
  const ask = async (data: unknown, withPort = true) => {
    const answers: unknown[] = [];
    let work: Promise<unknown> = Promise.resolve();
    listeners.get('message')!({ data, ports: withPort ? [{ postMessage: (value: unknown) => answers.push(value) }] : [], waitUntil: (p: Promise<unknown>) => (work = p) });
    await work;
    return answers;
  };
  return { self, stores, added, network, install, activate, request, message, ask, open, cachesWhenClaimed };
}

describe('the service worker at work', () => {
  test('install saves exactly the list of addresses, asking the server for fresh copies at low priority, and does not take over by itself', async () => {
    const worker = startWorker();
    await worker.install();
    expect(worker.added).toHaveLength(1);
    expect(worker.added[0].map((r) => r.url)).toEqual(URLS);
    // no-cache: the server is asked about every file, but an unchanged file costs only a short "not modified" answer
    expect(worker.added[0].every((r) => r.init.cache === 'no-cache')).toBe(true);
    // low: saving the site does not slow down the page the learner is reading
    expect(worker.added[0].every((r) => r.init.priority === 'low')).toBe(true);
    // redirect: error stops a captive portal or proxy redirect from poisoning the offline cache
    expect(worker.added[0].every((r) => r.init.redirect === 'error')).toBe(true);
    expect([...worker.stores.keys()]).toEqual(['mleasy-v2']);
    expect(worker.self.skipWaiting).not.toHaveBeenCalled();
  });

  test('install fails when one file fails to download, so the site is not called saved', async () => {
    const worker = startWorker({ addAllFails: true });
    await expect(worker.install()).rejects.toThrow('one file failed to download');
  });

  test('install rejects when a precached URL redirects (e.g. a captive portal), leaving no saved cache', async () => {
    const worker = startWorker({ redirectedUrl: '/x.js' });
    await expect(worker.install()).rejects.toThrow('redirected response for /x.js');
    expect(worker.stores.get('mleasy-v2')?.size ?? 0).toBe(0);
  });

  test('activate deletes the older mleasy caches, keeps the current one and other caches, and claims the pages', async () => {
    const worker = startWorker({ cacheNames: ['mleasy-v1', 'mleasy-v0', 'mleasy-v2', 'someone-else'] });
    await worker.activate();
    expect([...worker.stores.keys()].sort()).toEqual(['mleasy-v2', 'someone-else']);
    expect(worker.self.clients.claim).toHaveBeenCalledOnce();
    expect(worker.cachesWhenClaimed[0].sort()).toEqual(['mleasy-v2', 'someone-else']); // deleted before the claim
  });

  test('a saved address is answered from the cache, without the network', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await (await worker.request('/x.js'))!.text()).toBe('saved /x.js');
    expect(worker.network).not.toHaveBeenCalled();
  });

  test('a page address without its trailing slash is sent on to the address with the slash, so relative links work', async () => {
    const worker = startWorker();
    await worker.install();
    const answer = (await worker.request('/topics/a/b', { mode: 'navigate' }))!;
    expect([301, 302, 307, 308]).toContain(answer.status);
    expect(answer.headers.get('Location')).toBe(ORIGIN + '/topics/a/b/');
    expect(worker.network).not.toHaveBeenCalled();
  });

  test('a request that is not a navigation, for a page address without its slash, is not redirected', async () => {
    const worker = startWorker();
    await worker.install();
    const answer = (await worker.request('/topics/a/b'))!;
    expect(answer.status).toBe(200);
    expect(await answer.text()).toBe('from the network');
  });

  test('a query string is ignored: the saved page is the answer', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await (await worker.request('/topics/a/b/?x=1', { mode: 'navigate' }))!.text()).toBe('saved /topics/a/b/');
  });

  test('/index.html is not a saved address, so it goes to the network', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await (await worker.request('/index.html', { mode: 'navigate' }))!.text()).toBe('from the network');
  });

  test.each(['open', 'match'] as const)('when the saved copy cannot be read (%s fails), the request goes to the network', async (storageFails) => {
    const worker = startWorker({ storageFails });
    const answer = (await worker.request('/x.js'))!;
    expect(await answer.text()).toBe('from the network');
    expect(worker.network).toHaveBeenCalledOnce();
  });

  test('an address that is not saved goes to the network', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await (await worker.request('/not-saved.js'))!.text()).toBe('from the network');
    expect(worker.network).toHaveBeenCalledOnce();
  });

  test('a page that is not saved, while offline, gets a small page that says so and links home', async () => {
    const worker = startWorker({ network: vi.fn(async () => Promise.reject(new TypeError('offline'))) });
    await worker.install();
    const answer = (await worker.request('/topics/nowhere/', { mode: 'navigate' }))!;
    expect(answer.status).toBe(404);
    expect(answer.headers.get('Content-Type')).toContain('text/html');
    const html = await answer.text();
    expect(html).toContain('You are offline, and this page is not saved.');
    expect(html).toContain('<a href="/">');
    expect(html).not.toMatch(/<script|style=|<style/);
    expect(html).toContain('<meta name="color-scheme" content="light dark">'); // follows dark mode
  });

  test('a file that is not saved, while offline, fails as it would without the worker', async () => {
    const worker = startWorker({ network: vi.fn(async () => Promise.reject(new TypeError('offline'))) });
    await worker.install();
    await expect(worker.request('/not-saved.js')).rejects.toThrow('offline');
  });

  test('a POST or a HEAD, a blob: URL, or a request to another server, is not touched', async () => {
    const worker = startWorker();
    await worker.install();
    expect(worker.request('/x.js', { method: 'POST' })).toBeUndefined();
    expect(worker.request('/x.js', { origin: 'https://other.test' })).toBeUndefined();
    expect(worker.request('/x.js', { method: 'HEAD' })).toBeUndefined();
    expect(worker.request(`blob:${ORIGIN}/1234-5678`)).toBeUndefined();
  });

  test('when the cache was evicted, answer() does not recreate an empty cache and falls back to the network', async () => {
    const worker = startWorker({ cacheNames: ['mleasy-v1'] });
    const answer = (await worker.request('/x.js'))!;
    expect(await answer.text()).toBe('from the network');
    expect([...worker.stores.keys()]).toEqual(['mleasy-v1']);
  });

  test('the message skip-waiting uses waitUntil and ignores cross-origin or unknown messages', () => {
    const worker = startWorker();
    const waitUntil = vi.fn();
    worker.message({ type: 'something-else' }, { waitUntil });
    worker.message(null, { waitUntil });
    worker.message({ type: 'skip-waiting' }, { origin: 'https://evil.test', waitUntil });
    expect(worker.self.skipWaiting).not.toHaveBeenCalled();
    expect(waitUntil).not.toHaveBeenCalled();

    worker.message({ type: 'skip-waiting' }, { waitUntil });
    expect(worker.self.skipWaiting).toHaveBeenCalledOnce();
    expect(waitUntil).toHaveBeenCalledOnce();
  });
});

describe('the service worker answers the page: is everything saved?', () => {
  test('when its cache holds every address of its list, the answer is true', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await worker.ask({ type: 'saved?' })).toEqual([true]);
  });

  test('when one address is missing from its cache, the answer is false', async () => {
    const worker = startWorker();
    await worker.install();
    await (await worker.open('mleasy-v2')).delete('/x.js');
    expect(await worker.ask({ type: 'saved?' })).toEqual([false]);
  });

  test('when its cache does not exist, the answer is false and no cache is made', async () => {
    const worker = startWorker({ cacheNames: ['mleasy-v1'] });
    expect(await worker.ask({ type: 'saved?' })).toEqual([false]);
    expect([...worker.stores.keys()]).toEqual(['mleasy-v1']);
  });

  test.each(['has', 'keys', 'open'] as const)('when the storage fails (%s), the answer is false', async (storageFails) => {
    const worker = startWorker({ cacheNames: ['mleasy-v2'], storageFails });
    expect(await worker.ask({ type: 'saved?' })).toEqual([false]);
  });

  test('a question without a reply port is ignored, with no error; skip-waiting still works', async () => {
    const worker = startWorker();
    await worker.install();
    expect(() => worker.message({ type: 'saved?' })).not.toThrow(); // no ports at all
    expect(await worker.ask({ type: 'saved?' }, false)).toEqual([]); // an empty list of ports
    worker.message({ type: 'skip-waiting' });
    expect(worker.self.skipWaiting).toHaveBeenCalledOnce();
  });
});
