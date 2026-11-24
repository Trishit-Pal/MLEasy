import { useReducer } from 'react';

/**
 * A Reset button that also counts its presses. Parts with their own state (like the file form of the data row)
 * use `resets` in their key, so a Reset builds them again from the start.
 */
export function useResetKey<A>(dispatch: (action: A) => void, resetAction: NoInfer<A>): { resets: number; reset: () => void } {
  const [resets, countReset] = useReducer((count: number) => count + 1, 0);
  const reset = () => {
    dispatch(resetAction);
    countReset();
  };
  return { resets, reset };
}
