import { useEffect, useState } from 'react';

/**
 * False while the page is built and during the first render in the browser, true after that.
 * A playground whose numbers depend on long chaotic calculations uses it to compute only in the browser:
 * the JavaScript engine that builds the page and the one in the browser can differ in the last digit of
 * functions such as Math.tanh, and over thousands of training steps that difference becomes visible.
 */
export function useIsBrowser(): boolean {
  const [isBrowser, setIsBrowser] = useState(false);
  useEffect(() => setIsBrowser(true), []);
  return isBrowser;
}
