import { useEffect, useState, type RefObject } from 'react';

const DEFAULT_SIZE = { width: 640, height: 400 };

/** Follows the real pixel size of the box, so text in the graph stays readable at any width. */
export function useBoxSize(ref: RefObject<HTMLDivElement | null>) {
  const [size, setSize] = useState(DEFAULT_SIZE);
  useEffect(() => {
    const box = ref.current;
    if (!box || typeof ResizeObserver === 'undefined') return;
    const observer = new ResizeObserver(([entry]) => {
      const { width, height } = entry.contentRect;
      if (width > 0 && height > 0) setSize({ width, height });
    });
    observer.observe(box);
    return () => observer.disconnect();
  }, [ref]);
  return size;
}
