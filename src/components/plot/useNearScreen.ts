import { useEffect, useState, type RefObject } from 'react';

const NARROW_SCREEN_PX = 480;
const LOAD_AHEAD = '200px'; // start loading shortly before the graph scrolls into view

/**
 * Is the graph near the screen? Which theme is on? On a narrow screen (a phone) the 3D graph
 * only loads after a tap on "Load 3D graph", so `waitsForTap` is true until then.
 */
export function useNearScreen(boxRef: RefObject<HTMLDivElement | null>) {
  const [isNear, setIsNear] = useState(false);
  const [isNarrow, setIsNarrow] = useState(false);
  const [askedFor3D, setAskedFor3D] = useState(false);
  const [theme, setTheme] = useState('light');

  useEffect(() => {
    setIsNarrow(window.innerWidth < NARROW_SCREEN_PX);
    setTheme(document.documentElement.dataset.theme ?? 'light');
    const themeWatcher = new MutationObserver(() => setTheme(document.documentElement.dataset.theme ?? 'light'));
    themeWatcher.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    const box = boxRef.current;
    const viewWatcher = new IntersectionObserver(([entry]) => {
      if (entry) setIsNear(entry.isIntersecting);
    }, { rootMargin: LOAD_AHEAD });
    if (box) viewWatcher.observe(box);
    return () => {
      themeWatcher.disconnect();
      viewWatcher.disconnect();
    };
  }, []);

  return {
    theme,
    wants3D: isNear && (!isNarrow || askedFor3D),
    waitsForTap: isNarrow && !askedFor3D,
    askFor3D: () => setAskedFor3D(true),
  };
}
