import { describe, expect, test, vi } from 'vitest';
import { offline } from '../../src/offline/integration';
import { removalWorkerSource } from '../../src/offline/serviceWorkerSource';

type Listener = (event: Record<string, unknown>) => void;

/** Runs the removal worker against tiny fakes and writes every step into `steps`, in order. */
function startRemovalWorker(cacheNames: string[]) {
  const steps: string[] = [];
  const listeners = new Map<string, Listener>();
  const names = new Set(cacheNames);
  const windows = ['https://mleasy.test/', 'https://mleasy.test/topics/a/b/'].map((url) => ({
    url,
    navigate: vi.fn(async (to: string) => void steps.push(`navigate ${url} -> ${to}`)),
  }));
  const self = {
    addEventListener: (type: string, listener: Listener) => listeners.set(type, listener),
    skipWaiting: vi.fn(async () => void steps.push('skipWaiting')),
    registration: { unregister: vi.fn(async () => (steps.push('unregister'), true)) },
    clients: {
      matchAll: vi.fn(async (options: unknown) => (steps.push(`matchAll ${JSON.stringify(options)}`), windows)),
    },
  };
  const caches = {
    keys: async () => [...names],
    delete: async (name: string) => (steps.push(`delete ${name}`), names.delete(name)),
    open: vi.fn(),
    has: vi.fn(),
  };
  new Function('self', 'caches', removalWorkerSource())(self, caches);
  const run = async (type: string) => {
    let work: Promise<unknown> = Promise.resolve();
    listeners.get(type)!({ waitUntil: (p: Promise<unknown>) => (work = p) });
    await work;
  };
  return { steps, listeners, names, self, caches, run };
}

describe('the removal worker served by the developer server at /sw.js', () => {
  const text = removalWorkerSource();

  test('is valid JavaScript that loads nothing from another server', () => {
    expect(() => new Function(text)).not.toThrow();
    expect(text).not.toContain('importScripts');
    expect(text).not.toMatch(/https?:/);
  });

  test('has no fetch listener, so it never answers a request from an old copy', () => {
    const worker = startRemovalWorker([]);
    expect([...worker.listeners.keys()].sort()).toEqual(['activate', 'install']);
  });

  test('takes over at once when it is installed', async () => {
    const worker = startRemovalWorker([]);
    await worker.run('install');
    expect(worker.self.skipWaiting).toHaveBeenCalledOnce();
  });

  test('on activate it deletes only the mleasy caches, unregisters, then sends each open page to its own address', async () => {
    const worker = startRemovalWorker(['mleasy-abc', 'mleasy-old', 'someone-else']);
    await worker.run('activate');
    expect([...worker.names]).toEqual(['someone-else']);
    expect(worker.steps.slice(2)).toEqual([
      'unregister',
      'matchAll {"type":"window"}',
      'navigate https://mleasy.test/ -> https://mleasy.test/',
      'navigate https://mleasy.test/topics/a/b/ -> https://mleasy.test/topics/a/b/',
    ]);
    expect(worker.steps.slice(0, 2).sort()).toEqual(['delete mleasy-abc', 'delete mleasy-old']);
    expect(worker.caches.open).not.toHaveBeenCalled();
  });
});

describe('the developer server answers /sw.js with the removal worker', () => {
  type Middleware = (req: { method?: string; url?: string }, res: FakeResponse, next: () => void) => void;
  type FakeResponse = { setHeader: (name: string, value: string) => void; end: (body: string) => void };

  function middleware(): Middleware {
    let added: Middleware | undefined;
    const hook = offline().hooks['astro:server:setup'] as unknown as (options: { server: unknown }) => void;
    hook({ server: { middlewares: { use: (m: Middleware) => (added = m) } } });
    return added!;
  }

  function call(req: { method?: string; url?: string }) {
    const headers: Record<string, string> = {};
    let body: string | undefined;
    const next = vi.fn();
    middleware()(req, { setHeader: (name, value) => (headers[name.toLowerCase()] = value), end: (b) => (body = b) }, next);
    return { headers, body, next };
  }

  test('GET /sw.js (with or without a query) gets the removal worker, as JavaScript that is not kept in a cache', () => {
    for (const url of ['/sw.js', '/sw.js?x=1']) {
      const answer = call({ method: 'GET', url });
      expect(answer.body).toBe(removalWorkerSource());
      expect(answer.headers['content-type']).toBe('text/javascript');
      expect(answer.headers['cache-control']).toBe('no-cache');
      expect(answer.next).not.toHaveBeenCalled();
    }
  });

  test('every other request goes on to the developer server', () => {
    for (const req of [{ method: 'GET', url: '/' }, { method: 'GET', url: '/sw.json' }, { method: 'POST', url: '/sw.js' }]) {
      const answer = call(req);
      expect(answer.body).toBeUndefined();
      expect(answer.next).toHaveBeenCalledOnce();
    }
  });
});
