import { useEffect, useRef, useState, type RefObject } from 'react';
import type { PlotlyApi } from 'plotly.js-gl3d-dist-min';

export type Status = 'waiting' | 'ready' | 'still';

/** True when this browser can draw 3D graphics at all. */
export function canUseWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') ?? canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

/**
 * Downloads the heavy 3D library when the graph is wanted, and frees the graph again when it is
 * not wanted any more (far off screen) or goes away, because browsers only allow a few live 3D graphs at a time.
 * `isListening` is true while the camera listener is on the graph; purging the graph removes it.
 */
export function usePlotlyModule(plotRef: RefObject<HTMLDivElement | null>, wants3D: boolean) {
  const plotly = useRef<PlotlyApi | null>(null);
  const isListening = useRef(false);
  const [status, setStatus] = useState<Status>('waiting');

  useEffect(() => {
    let cancelled = false;
    if (!wants3D) {
      if (plotly.current && plotRef.current) plotly.current.purge(plotRef.current);
      isListening.current = false; // purge also removes the camera listener
      if (status === 'ready') setStatus('waiting');
      return;
    }
    if (status !== 'waiting') return;
    if (!canUseWebGL()) {
      setStatus('still');
      return;
    }
    import('plotly.js-gl3d-dist-min')
      .then((module) => {
        if (cancelled) return;
        plotly.current = module.default ?? (module as unknown as PlotlyApi);
        setStatus('ready');
      })
      .catch(() => {
        // The library could not be downloaded (for example no internet on a first visit).
        if (!cancelled) setStatus('still');
      });
    return () => {
      cancelled = true;
    };
  }, [wants3D, status]);

  // Free the 3D graph when the component goes away.
  useEffect(() => {
    const element = plotRef.current;
    return () => {
      if (plotly.current && element) plotly.current.purge(element);
    };
  }, []);

  return { plotly, isListening, status, setStatus };
}
