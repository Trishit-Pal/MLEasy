// Watches a service worker registration for an updated worker that is waiting to take over.
// Covers workers that are already waiting, already installing when register() resolves, or discovered later.

export interface MinimalWorker {
  readonly state: string;
  addEventListener(type: string, listener: () => void): void;
}

export interface MinimalRegistration<W extends MinimalWorker = MinimalWorker> {
  readonly waiting: W | null;
  readonly installing: W | null;
  addEventListener(type: string, listener: () => void): void;
}

/** Calls onWaiting once when an updated worker finishes installing while an older worker controls the page. */
export function watchForUpdate<W extends MinimalWorker>(
  registration: MinimalRegistration<W>,
  hasController: () => boolean,
  onWaiting: (worker: W) => void,
): void {
  const seen = new WeakSet<W>();
  const watched = new WeakSet<W>();

  function notifyIfReady(worker: W | null) {
    if (!worker || seen.has(worker) || !hasController()) return;
    seen.add(worker);
    onWaiting(worker);
  }

  function watchInstalling(worker: W | null) {
    if (!worker || watched.has(worker)) return;
    watched.add(worker);
    const check = () => {
      if (worker.state === 'installed') notifyIfReady(worker);
    };
    worker.addEventListener('statechange', check);
    check();
  }

  if (registration.waiting) notifyIfReady(registration.waiting);
  watchInstalling(registration.installing);
  registration.addEventListener('updatefound', () => watchInstalling(registration.installing));
}
