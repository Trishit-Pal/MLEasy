import type { ComponentType } from 'react';
import { PlaygroundErrorBoundary } from './PlaygroundErrorBoundary';

/**
 * Wraps a whole playground island, so an error in its reducer or its view is caught as well as one in its graphs.
 * Recovering remounts the playground, which starts again from its first state.
 */
export function withPlaygroundBoundary<P extends object>(Inner: ComponentType<P>, resetLabel = 'Reset graph') {
  function Bounded(props: P) {
    return (
      <PlaygroundErrorBoundary resetLabel={resetLabel}>
        <Inner {...props} />
      </PlaygroundErrorBoundary>
    );
  }
  Bounded.displayName = `withPlaygroundBoundary(${Inner.displayName ?? Inner.name})`;
  return Bounded;
}
