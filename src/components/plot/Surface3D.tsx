import { useEffect, useRef, useState } from 'react';
import type { PlotlyApi } from 'plotly.js-gl3d-dist-min';

type Props = {
  /** grid values along the two floor axes; z[i][j] is the height at y[i], x[j] */
  x: number[];
  y: number[];
  z: number[][];
  xLabel: string;
  yLabel: string;
  zLabel: string;
  ariaLabel: string;
  /** a path drawn on the surface, for example the steps of gradient descent */
  path?: { x: number[]; y: number[]; z: number[] };
  /** one highlighted spot, for example the current step */
  marker?: { x: number; y: number; z: number };
  /** several coloured paths (for example one per optimizer); each gets a dot at its last point */
  paths?: { x: number[]; y: number[]; z: number[]; series: number; name: string }[];
  /** loose dots in the space, for example the data points that a surface was fitted to */
  points?: { x: number; y: number; z: number; series?: number }[];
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
const NARROW_SCREEN_PX = 480;
const LOAD_AHEAD = '200px'; // start loading shortly before the graph scrolls into view
const PATH_COLOR = '#d55e00';

type Status = 'waiting' | 'ready' | 'still';

/** True when this browser can draw 3D graphics at all. */
export function canUseWebGL(): boolean {
  try {
    const canvas = document.createElement('canvas');
    return Boolean(canvas.getContext('webgl2') ?? canvas.getContext('webgl'));
  } catch {
    return false;
  }
}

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
  const plotly = useRef<PlotlyApi | null>(null);
  const camera = useRef<object | null>(null); // the angle the viewer turned the graph to
  const isListening = useRef(false);
  const [status, setStatus] = useState<Status>('waiting');
  const [isNear, setIsNear] = useState(false);
  const [isNarrow, setIsNarrow] = useState(false);
  const [askedFor3D, setAskedFor3D] = useState(false);
  const [theme, setTheme] = useState('light');

  // Is the graph near the screen? Is the screen narrow? Which theme is on?
  useEffect(() => {
    setIsNarrow(window.innerWidth < NARROW_SCREEN_PX);
    setTheme(document.documentElement.dataset.theme ?? 'light');
    const themeWatcher = new MutationObserver(() => setTheme(document.documentElement.dataset.theme ?? 'light'));
    themeWatcher.observe(document.documentElement, { attributes: true, attributeFilter: ['data-theme'] });

    const box = boxRef.current;
    const viewWatcher = new IntersectionObserver(([entry]) => setIsNear(entry.isIntersecting), { rootMargin: LOAD_AHEAD });
    if (box) viewWatcher.observe(box);
    return () => {
      themeWatcher.disconnect();
      viewWatcher.disconnect();
    };
  }, []);

  const wants3D = isNear && (!isNarrow || askedFor3D);

  // Load the library when wanted; free the graph when it is far from the screen.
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

  // Draw, and redraw whenever the numbers or the theme change.
  useEffect(() => {
    if (status !== 'ready' || !plotly.current || !plotRef.current) return;
    const text = cssColor('--text');
    const grid = cssColor('--border');
    const axis = (title: string) => ({
      title: { text: title },
      color: text,
      gridcolor: grid,
      zerolinecolor: grid,
      showbackground: false,
    });
    const hover = `${xLabel}: %{x:.3g}<br>${yLabel}: %{y:.3g}<br>${zLabel}: %{z:.3g}<extra></extra>`;

    const traces: object[] = [
      {
        type: 'surface',
        x,
        y,
        z,
        colorscale: 'Viridis',
        showscale: false,
        opacity: 0.88,
        hovertemplate: hover,
        contours: { z: { show: true, usecolormap: true, project: { z: true } } },
      },
    ];
    if (path && path.x.length > 0) {
      traces.push({ type: 'scatter3d', mode: 'lines', ...path, line: { color: PATH_COLOR, width: 7 }, hovertemplate: hover });
    }
    if (marker) {
      traces.push({
        type: 'scatter3d',
        mode: 'markers',
        x: [marker.x],
        y: [marker.y],
        z: [marker.z],
        marker: { color: PATH_COLOR, size: 7, line: { color: text, width: 2 } },
        hovertemplate: hover,
      });
    }
    // one trace for each colour number, so that groups of points can be told apart
    const seriesOfPoints = [...new Set((points ?? []).map((p) => p.series ?? 0))];
    for (const series of seriesOfPoints) {
      const own = (points ?? []).filter((p) => (p.series ?? 0) === series);
      traces.push({
        type: 'scatter3d',
        mode: 'markers',
        x: own.map((p) => p.x),
        y: own.map((p) => p.y),
        z: own.map((p) => p.z),
        marker: { color: cssColor(`--s${series}`), size: 4, symbol: series % 2 === 0 ? 'circle' : 'square', line: { color: text, width: 1 } },
        hovertemplate: hover,
      });
    }
    for (const item of paths ?? []) {
      if (item.x.length === 0) continue;
      const color = cssColor(`--s${item.series}`);
      const last = item.x.length - 1;
      const named = `${item.name}<br>${hover}`;
      traces.push({ type: 'scatter3d', mode: 'lines', x: item.x, y: item.y, z: item.z, line: { color, width: 7 }, hovertemplate: named });
      traces.push({
        type: 'scatter3d',
        mode: 'markers',
        x: [item.x[last]],
        y: [item.y[last]],
        z: [item.z[last]],
        marker: { color, size: 6, line: { color: text, width: 2 } },
        hovertemplate: named,
      });
    }

    const element = plotRef.current as HTMLDivElement & { on?(event: string, handler: (change: Record<string, unknown>) => void): void };
    const scene: Record<string, unknown> = {
      xaxis: axis(xLabel),
      yaxis: axis(yLabel),
      zaxis: { ...axis(zLabel), type: zScale },
      aspectmode: 'cube',
    };
    if (camera.current) scene.camera = camera.current; // put back the angle the viewer chose before the graph was freed
    else if (eye) scene.camera = { eye };

    plotly.current
      .react(
        plotRef.current,
        traces,
        {
          autosize: true,
          margin: { l: 0, r: 0, t: 0, b: 0 },
          paper_bgcolor: 'rgba(0,0,0,0)',
          font: { color: text, family: 'system-ui, sans-serif', size: 13 },
          showlegend: false,
          uirevision: 'keep-camera', // rotating the graph is not undone when the numbers change
          scene,
        },
        {
          displaylogo: false,
          showSendToCloud: false, // nothing on this site may send data anywhere
          responsive: true,
          modeBarButtonsToRemove: ['toImage'],
        },
      )
      .then(() => {
        if (isListening.current || !element.on) return;
        isListening.current = true;
        // remember the camera, so the angle survives when the graph is freed off screen and loaded again
        element.on('plotly_relayout', (change) => {
          if (change['scene.camera']) camera.current = change['scene.camera'] as object;
        });
      })
      .catch(() => setStatus('still'));
  }, [status, theme, x, y, z, path, marker, paths, points, zScale, xLabel, yLabel, zLabel]);

  // Free the 3D graph when the component goes away.
  useEffect(() => {
    const element = plotRef.current;
    return () => {
      if (plotly.current && element) plotly.current.purge(element);
    };
  }, []);

  const showStill = status === 'still' || (isNarrow && !askedFor3D);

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
              <button type="button" onClick={() => setAskedFor3D(true)}>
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
