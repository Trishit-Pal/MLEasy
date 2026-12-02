import { createElement, type ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { PlaygroundErrorBoundary } from '../../src/components/PlaygroundErrorBoundary';

function attachTestSetState(boundary: PlaygroundErrorBoundary) {
  const spy = vi.fn();
  boundary.setState = ((updater: unknown) => {
    spy(updater);
    const patch =
      typeof updater === 'function'
        ? (updater as (prev: typeof boundary.state) => Partial<typeof boundary.state>)(boundary.state)
        : (updater as Partial<typeof boundary.state>);
    boundary.state = { ...boundary.state, ...patch };
  }) as typeof boundary.setState;
  return spy;
}

describe('PlaygroundErrorBoundary', () => {
  it('renders healthy children normally', () => {
    const html = renderToStaticMarkup(
      createElement(PlaygroundErrorBoundary, null, createElement('p', null, 'Healthy graph')),
    );

    expect(html).toBe('<p>Healthy graph</p>');
  });

  it('sets hasError to true in getDerivedStateFromError', () => {
    expect(PlaygroundErrorBoundary.getDerivedStateFromError()).toEqual({
      hasError: true,
    });
  });

  it('renders an accessible plain-English fallback with a recovery button in error state', () => {
    const boundary = new PlaygroundErrorBoundary({
      children: createElement('p', null, 'Healthy graph'),
      resetLabel: 'Reset graph',
    });
    boundary.state = { hasError: true, recoveryKey: 0 };

    const html = renderToStaticMarkup(boundary.render() as ReactElement);

    expect(html).toContain('role="alert"');
    expect(html).toContain('class="playground-error"');
    expect(html).toContain('Reset graph');
    expect(html).not.toContain('Healthy graph');
    expect(html.toLowerCase()).not.toContain('undefined');
    expect(html.toLowerCase()).not.toContain('nan');
  });

  it('invokes onReset and clears hasError when handleRecover is called', () => {
    const onReset = vi.fn();
    const boundary = new PlaygroundErrorBoundary({
      children: createElement('p', null, 'Healthy graph'),
      onReset,
      resetLabel: 'Reset graph',
    });
    boundary.state = { hasError: true, recoveryKey: 0 };
    attachTestSetState(boundary);

    boundary.handleRecover();

    expect(onReset).toHaveBeenCalledTimes(1);
    expect(boundary.state.hasError).toBe(false);
    expect(boundary.state.recoveryKey).toBe(1);
  });

  it('clears hasError via clearError only when an error occurred', () => {
    const healthy = new PlaygroundErrorBoundary({
      children: createElement('p', null, 'Healthy graph'),
    });
    const healthySpy = attachTestSetState(healthy);

    healthy.clearError();
    expect(healthySpy).not.toHaveBeenCalled();
    expect(healthy.state.recoveryKey).toBe(0);

    const broken = new PlaygroundErrorBoundary({
      children: createElement('p', null, 'Healthy graph'),
    });
    broken.state = { hasError: true, recoveryKey: 0 };
    const brokenSpy = attachTestSetState(broken);

    broken.clearError();
    expect(brokenSpy).toHaveBeenCalledTimes(1);
    expect(broken.state.hasError).toBe(false);
    expect(broken.state.recoveryKey).toBe(1);
  });
});
