import { createElement, type ReactElement } from 'react';
import { renderToStaticMarkup } from 'react-dom/server';
import { describe, expect, it, vi } from 'vitest';
import { PlaygroundErrorBoundary } from '../../src/components/PlaygroundErrorBoundary';
import { withPlaygroundBoundary } from '../../src/components/withPlaygroundBoundary';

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

  it('wraps a playground component with PlaygroundErrorBoundary and preserves props', () => {
    function SampleView({ label }: { label: string }) {
      return createElement('span', null, label);
    }

    const Bounded = withPlaygroundBoundary(SampleView);
    expect(Bounded.displayName).toBe('withPlaygroundBoundary(SampleView)');
    expect(renderToStaticMarkup(createElement(Bounded, { label: 'Ready' }))).toBe('<span>Ready</span>');
  });
});
