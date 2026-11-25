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
    readonly init: { cache?: string } = {},
  ) {}
}

type Listener = (event: Record<string, unknown>) => void;

function startWorker({ cacheNames = [] as string[], addAllFails = false, network = vi.fn(async () => new Response('from the network')) } = {}) {
  const listeners = new Map<string, Listener>();
  const stores = new Map<string, Map<string, Response>>(cacheNames.map((name) => [name, new Map()]));
  const added: FakeRequest[][] = [];
  const self = {
    location: { origin: ORIGIN },
    addEventListener: (type: string, listener: Listener) => listeners.set(type, listener),
    skipWaiting: vi.fn(),
    clients: { claim: vi.fn(async () => undefined) },
  };
  const open = async (name: string) => {
    const store = stores.get(name) ?? new Map<string, Response>();
    stores.set(name, store);
    return {
      addAll: async (requests: FakeRequest[]) => {
        added.push(requests);
        if (addAllFails) throw new TypeError('one file failed to download');
        for (const r of requests) store.set(r.url, new Response(`saved ${r.url}`));
      },
      match: async (url: string) => store.get(url)?.clone(),
    };
  };
  const caches = {
    open,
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
    listeners.get('fetch')!({ request: { url: origin + path, method, mode }, respondWith: (p: Promise<Response>) => (answer = p) });
    return answer;
  };
  const message = (data: unknown) => listeners.get('message')!({ data });
  return { self, stores, added, network, install, activate, request, message };
}

describe('the service worker at work', () => {
  test('install saves exactly the list of addresses, asking the server for fresh copies, and does not take over by itself', async () => {
    const worker = startWorker();
    await worker.install();
    expect(worker.added).toHaveLength(1);
    expect(worker.added[0].map((r) => r.url)).toEqual(URLS);
    expect(worker.added[0].every((r) => r.init.cache === 'reload')).toBe(true);
    expect([...worker.stores.keys()]).toEqual(['mleasy-v2']);
    expect(worker.self.skipWaiting).not.toHaveBeenCalled();
  });

  test('install fails when one file fails to download, so the site is not called saved', async () => {
    const worker = startWorker({ addAllFails: true });
    await expect(worker.install()).rejects.toThrow('one file failed to download');
  });

  test('activate deletes the older mleasy caches, keeps the current one and other caches, and claims the pages', async () => {
    const worker = startWorker({ cacheNames: ['mleasy-v1', 'mleasy-v0', 'mleasy-v2', 'someone-else'] });
    await worker.activate();
    expect([...worker.stores.keys()].sort()).toEqual(['mleasy-v2', 'someone-else']);
    expect(worker.self.clients.claim).toHaveBeenCalledOnce();
  });

  test('a saved address is answered from the cache, without the network', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await (await worker.request('/x.js'))!.text()).toBe('saved /x.js');
    expect(worker.network).not.toHaveBeenCalled();
  });

  test('a page address without its trailing slash is answered with the saved page', async () => {
    const worker = startWorker();
    await worker.install();
    expect(await (await worker.request('/topics/a/b', { mode: 'navigate' }))!.text()).toBe('saved /topics/a/b/');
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
  });

  test('a file that is not saved, while offline, fails as it would without the worker', async () => {
    const worker = startWorker({ network: vi.fn(async () => Promise.reject(new TypeError('offline'))) });
    await worker.install();
    await expect(worker.request('/not-saved.js')).rejects.toThrow('offline');
  });

  test('a POST, or a request to another server, is not touched', async () => {
    const worker = startWorker();
    await worker.install();
    expect(worker.request('/x.js', { method: 'POST' })).toBeUndefined();
    expect(worker.request('/x.js', { origin: 'https://other.test' })).toBeUndefined();
  });

  test('the message skip-waiting makes the new worker take over; other messages do nothing', () => {
    const worker = startWorker();
    worker.message({ type: 'something-else' });
    worker.message(null);
    expect(worker.self.skipWaiting).not.toHaveBeenCalled();
    worker.message({ type: 'skip-waiting' });
    expect(worker.self.skipWaiting).toHaveBeenCalledOnce();
  });
});
