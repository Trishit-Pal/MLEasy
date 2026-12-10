import { useEffect, useRef } from 'react';
import { registerSurfaceExporter } from './exportPlotPng';
import { buildLayout, buildTraces, plotlyConfig, type SurfaceData } from './surfaceTraces';
import { useNearScreen } from './useNearScreen';
import { usePlotlyModule } from './usePlotlyModule';

type Props = SurfaceData & {
  ariaLabel: string;
  /** 'log' draws the height on a log scale, for surfaces whose heights span a huge range */
  zScale?: 'linear' | 'log';
  /** where the viewer stands at first, when the usual corner view would hide the shape (for example, looking along it) */
  eye?: { x: number; y: number; z: number };
  /** still picture shown when the device cannot draw 3D */
  fallbackSrc: string;
  fallbackAlt: string;
  height?: number;
};

const DEFAULT_HEIGHT = 440;

function cssColor(name: string): string {
  return getComputedStyle(document.documentElement).getPropertyValue(name).trim();
}

/**
 * A rotatable 3D surface. The heavy 3D library is only downloaded when the graph
 * comes near the screen, and is freed again when the graph scrolls far away,
 * because browsers only allow a few live 3D graphs at a time.
 */
export function Surface3D(props: Props) {
  const { x, y, z, xLabel, yLabel, zLabel, ariaLabel, path, marker, paths, points, eye, zScale = 'linear' } = props;
  const { fallbackSrc, fallbackAlt, height = DEFAULT_HEIGHT } = props;
  const boxRef = useRef<HTMLDivElement>(null);
  const plotRef = useRef<HTMLDivElement>(null);
  const camera = useRef<object | null>(null); // the angle the viewer turned the graph to
  const { theme, wants3D, waitsForTap, askFor3D } = useNearScreen(boxRef);
  const { plotly, isListening, status, setStatus } = usePlotlyModule(plotRef, wants3D);

  useEffect(() => {
    const plotEl = plotRef.current;
    if (status !== 'ready' || !plotly.current || !plotEl) return undefined;
    const api = plotly.current;
    return registerSurfaceExporter(plotEl, (w, h) =>
      api.toImage(plotEl, { format: 'png', width: Math.max(1, Math.round(w * 2)), height: Math.max(1, Math.round(h * 2)) }),
    );
  }, [status, plotly]);

  // Draw, and redraw whenever the numbers or the theme change.
  useEffect(() => {
    if (status !== 'ready' || !plotly.current || !plotRef.current) return;
    const colours = { text: cssColor('--text'), grid: cssColor('--border'), series: (index: number) => cssColor(`--s${index}`) };
    const traces = buildTraces({ x, y, z, xLabel, yLabel, zLabel, path, marker, paths, points }, colours);
    const element = plotRef.current as HTMLDivElement & { on?(event: string, handler: (change: Record<string, unknown>) => void): void };
    plotly.current
      .react(plotRef.current, traces, buildLayout({ xLabel, yLabel, zLabel, zScale, eye }, colours, camera.current), plotlyConfig())
      .then(() => {
        if (isListening.current || !element.on) return;
        isListening.current = true;
        // remember the camera, so the angle survives when the graph is freed off screen and loaded again
        element.on('plotly_relayout', (change) => {
          if (change['scene.camera']) camera.current = change['scene.camera'] as object;
        });
      })
      .catch(() => setStatus('still'));
  }, [status, theme, x, y, z, path, marker, paths, points, zScale, eye, xLabel, yLabel, zLabel]);

  const showStill = status === 'still' || waitsForTap;

  return (
    <div className="surface3d" ref={boxRef} style={{ height }}>
      <div className="surface3d-plot" ref={plotRef} role="img" aria-label={ariaLabel} hidden={showStill} />
      {showStill && (
        <div className="surface3d-still">
          <img src={fallbackSrc} alt={fallbackAlt} />
          <p>
            This is a still picture of the 3D graph.{' '}
            {status === 'still' ? (
              'This device cannot show the 3D graph that you can turn.'
            ) : (
              <button type="button" onClick={askFor3D}>
                Load 3D graph
              </button>
            )}
          </p>
        </div>
      )}
      {!showStill && status === 'waiting' && <p className="surface3d-wait">Loading the 3D graph…</p>}
    </div>
  );
}
