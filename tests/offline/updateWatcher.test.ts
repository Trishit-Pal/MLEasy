import { describe, expect, test, vi } from 'vitest';
import { watchForUpdate, type MinimalRegistration, type MinimalWorker } from '../../src/offline/updateWatcher';

function makeWorker(initialState: string = 'installing') {
  const listeners: (() => void)[] = [];
  let state = initialState;
  const worker: MinimalWorker & { emit(nextState: string): void } = {
    get state() {
      return state;
    },
    addEventListener(type: string, listener: () => void) {
      if (type === 'statechange') listeners.push(listener);
    },
    emit(nextState: string) {
      state = nextState;
      for (const fn of [...listeners]) fn();
    },
  };
  return worker;
}

function makeRegistration(initial: { waiting?: MinimalWorker | null; installing?: MinimalWorker | null } = {}) {
  const updateListeners: (() => void)[] = [];
  let installing = initial.installing ?? null;
  const reg: MinimalRegistration & { triggerUpdate(worker: MinimalWorker): void } = {
    waiting: initial.waiting ?? null,
    get installing() {
      return installing;
    },
    addEventListener(type: string, listener: () => void) {
      if (type === 'updatefound') updateListeners.push(listener);
    },
    triggerUpdate(worker: MinimalWorker) {
      installing = worker;
      for (const fn of [...updateListeners]) fn();
    },
  };
  return reg;
}

describe('watchForUpdate removes service worker update notification races', () => {
  test('notifies immediately when registration.waiting already exists and a controller is active', () => {
    const waiting = makeWorker('installed');
    const reg = makeRegistration({ waiting });
    const onWaiting = vi.fn();

    watchForUpdate(reg, () => true, onWaiting);
    expect(onWaiting).toHaveBeenCalledTimes(1);
    expect(onWaiting).toHaveBeenCalledWith(waiting);
  });

  test('catches a worker already in registration.installing when register() resolves', () => {
    const installing = makeWorker('installing');
    const reg = makeRegistration({ installing });
    const onWaiting = vi.fn();

    watchForUpdate(reg, () => true, onWaiting);
    expect(onWaiting).not.toHaveBeenCalled();

    installing.emit('installed');
    expect(onWaiting).toHaveBeenCalledTimes(1);
    expect(onWaiting).toHaveBeenCalledWith(installing);
  });

  test('catches a worker that is already installed synchronously before statechange attaches', () => {
    const installing = makeWorker('installed');
    const reg = makeRegistration({ installing });
    const onWaiting = vi.fn();

    watchForUpdate(reg, () => true, onWaiting);
    expect(onWaiting).toHaveBeenCalledTimes(1);
    expect(onWaiting).toHaveBeenCalledWith(installing);
  });

  test('watches future updatefound events and notifies once installed', () => {
    const reg = makeRegistration();
    const onWaiting = vi.fn();
    watchForUpdate(reg, () => true, onWaiting);

    const next = makeWorker('installing');
    reg.triggerUpdate(next);
    expect(onWaiting).not.toHaveBeenCalled();

    next.emit('installed');
    expect(onWaiting).toHaveBeenCalledTimes(1);
    expect(onWaiting).toHaveBeenCalledWith(next);
  });

  test('does not notify on a first visit when there is no active controller yet', () => {
    const installing = makeWorker('installing');
    const reg = makeRegistration({ installing });
    const onWaiting = vi.fn();

    watchForUpdate(reg, () => false, onWaiting);
    installing.emit('installed');
    expect(onWaiting).not.toHaveBeenCalled();
  });

  test('notifies at most once for the same worker even if seen via both waiting and installing', () => {
    const worker = makeWorker('installed');
    const reg = makeRegistration({ waiting: worker, installing: worker });
    const onWaiting = vi.fn();

    watchForUpdate(reg, () => true, onWaiting);
    worker.emit('installed');
    expect(onWaiting).toHaveBeenCalledTimes(1);
  });
});
