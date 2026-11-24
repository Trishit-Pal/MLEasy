// What Plotly is asked to draw for a 3D surface: the traces, the layout and the config. Pure, so it can be tested.

const PATH_COLOR = '#d55e00';

export type SurfaceData = {
  /** grid values along the two floor axes; z[i][j] is the height at y[i], x[j] */
  x: number[];
  y: number[];
  z: number[][];
  xLabel: string;
  yLabel: string;
  zLabel: string;
  /** a path drawn on the surface, for example the steps of gradient descent */
  path?: { x: number[]; y: number[]; z: number[] };
  /** one highlighted spot, for example the current step */
  marker?: { x: number; y: number; z: number };
  /** several coloured paths (for example one per optimizer); each gets a dot at its last point */
  paths?: { x: number[]; y: number[]; z: number[]; series: number; name: string }[];
  /** loose dots in the space, for example the data points that a surface was fitted to */
  points?: { x: number; y: number; z: number; series?: number }[];
};

/** Colours from the page theme: text, grid lines, and the series colour for a colour number. */
export type SurfaceColours = { text: string; grid: string; series(index: number): string };

/** Surface first, then the path, the marker, the loose points and the coloured paths (later traces are drawn on top). */
export function buildTraces(data: SurfaceData, colours: SurfaceColours): object[] {
  const { x, y, z, xLabel, yLabel, zLabel, path, marker } = data;
  const { text } = colours;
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
  return [...traces, ...colouredTraces(data, colours, hover)];
}

/** The loose points and the coloured paths, each in its series colour. */
function colouredTraces({ points, paths }: SurfaceData, colours: SurfaceColours, hover: string): object[] {
  const { text } = colours;
  const traces: object[] = [];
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
      marker: { color: colours.series(series), size: 4, symbol: series % 2 === 0 ? 'circle' : 'square', line: { color: text, width: 1 } },
      hovertemplate: hover,
    });
  }
  for (const item of paths ?? []) {
    if (item.x.length === 0) continue;
    const color = colours.series(item.series);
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
  return traces;
}

type LayoutInput = Pick<SurfaceData, 'xLabel' | 'yLabel' | 'zLabel'> & {
  zScale: 'linear' | 'log';
  eye?: { x: number; y: number; z: number };
};

/** `camera` is the angle the viewer turned the graph to, if any; it wins over the starting `eye`. */
export function buildLayout({ xLabel, yLabel, zLabel, zScale, eye }: LayoutInput, colours: SurfaceColours, camera: object | null): object {
  const { text, grid } = colours;
  const axis = (title: string) => ({
    title: { text: title },
    color: text,
    gridcolor: grid,
    zerolinecolor: grid,
    showbackground: false,
  });
  const scene: Record<string, unknown> = {
    xaxis: axis(xLabel),
    yaxis: axis(yLabel),
    zaxis: { ...axis(zLabel), type: zScale },
    aspectmode: 'cube',
  };
  if (camera) scene.camera = camera; // put back the angle the viewer chose before the graph was freed
  else if (eye) scene.camera = { eye };
  return {
    autosize: true,
    margin: { l: 0, r: 0, t: 0, b: 0 },
    paper_bgcolor: 'rgba(0,0,0,0)',
    font: { color: text, family: 'system-ui, sans-serif', size: 13 },
    showlegend: false,
    uirevision: 'keep-camera', // rotating the graph is not undone when the numbers change
    scene,
  };
}

export function plotlyConfig(): object {
  return {
    displaylogo: false,
    showSendToCloud: false, // nothing on this site may send data anywhere
    responsive: true,
    modeBarButtonsToRemove: ['toImage'],
  };
}
