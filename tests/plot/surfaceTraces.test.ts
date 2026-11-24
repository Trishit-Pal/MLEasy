import { describe, expect, test } from 'vitest';
import { buildLayout, buildTraces, plotlyConfig, type SurfaceColours } from '../../src/components/plot/surfaceTraces';

const colours: SurfaceColours = { text: '#111111', grid: '#222222', series: (index) => `#s${index}` };
const labels = { xLabel: 'w', yLabel: 'b', zLabel: 'loss' };
const grid = { x: [0, 1, 2], y: [0, 1], z: [[1, 2, 3], [4, 5, 6]] };
const HOVER = 'w: %{x:.3g}<br>b: %{y:.3g}<br>loss: %{z:.3g}<extra></extra>';

type Trace = Record<string, unknown> & { type: string; mode?: string; x: unknown[]; y: unknown[]; z: unknown };

describe('buildTraces: what Plotly draws on a 3D surface', () => {
  test('a surface with a path and a marker: surface, then the path line, then the marker, in the path colour', () => {
    const traces = buildTraces(
      { ...grid, ...labels, path: { x: [0, 1, 2], y: [0, 0.5, 1], z: [3, 2, 1] }, marker: { x: 2, y: 1, z: 1 } },
      colours,
    ) as Trace[];
    expect(traces.map((t) => [t.type, t.mode])).toEqual([
      ['surface', undefined],
      ['scatter3d', 'lines'],
      ['scatter3d', 'markers'],
    ]);
    expect(traces[0]).toEqual({
      type: 'surface',
      x: grid.x,
      y: grid.y,
      z: grid.z,
      colorscale: 'Viridis',
      showscale: false,
      opacity: 0.88,
      hovertemplate: HOVER,
      contours: { z: { show: true, usecolormap: true, project: { z: true } } },
    });
    expect(traces[1]).toEqual({
      type: 'scatter3d',
      mode: 'lines',
      x: [0, 1, 2],
      y: [0, 0.5, 1],
      z: [3, 2, 1],
      line: { color: '#d55e00', width: 7 },
      hovertemplate: HOVER,
    });
    expect(traces[2]).toEqual({
      type: 'scatter3d',
      mode: 'markers',
      x: [2],
      y: [1],
      z: [1],
      marker: { color: '#d55e00', size: 7, line: { color: '#111111', width: 2 } },
      hovertemplate: HOVER,
    });
  });

  test('an empty path is left out, and a surface alone is one trace', () => {
    expect(buildTraces({ ...grid, ...labels, path: { x: [], y: [], z: [] } }, colours)).toHaveLength(1);
  });

  test('loose points get one trace per colour number; each coloured path gets a line and a dot at its end', () => {
    const traces = buildTraces(
      {
        ...grid,
        ...labels,
        points: [
          { x: 1, y: 1, z: 1, series: 1 },
          { x: 2, y: 2, z: 2 },
          { x: 3, y: 3, z: 3, series: 1 },
        ],
        paths: [
          { x: [0, 1], y: [0, 1], z: [5, 4], series: 2, name: 'SGD' },
          { x: [], y: [], z: [], series: 3, name: 'empty' },
        ],
      },
      colours,
    ) as Trace[];
    expect(traces.map((t) => [t.type, t.mode, t.x.length])).toEqual([
      ['surface', undefined, 3],
      ['scatter3d', 'markers', 2],
      ['scatter3d', 'markers', 1],
      ['scatter3d', 'lines', 2],
      ['scatter3d', 'markers', 1],
    ]);
    expect(traces[1].marker).toEqual({ color: '#s1', size: 4, symbol: 'square', line: { color: '#111111', width: 1 } });
    expect([traces[1].x, traces[1].y, traces[1].z]).toEqual([[1, 3], [1, 3], [1, 3]]);
    expect(traces[2].marker).toEqual({ color: '#s0', size: 4, symbol: 'circle', line: { color: '#111111', width: 1 } });
    expect(traces[3].line).toEqual({ color: '#s2', width: 7 });
    expect(traces[3].hovertemplate).toBe(`SGD<br>${HOVER}`);
    expect([traces[4].x, traces[4].y, traces[4].z]).toEqual([[1], [1], [4]]);
    expect(traces[4].marker).toEqual({ color: '#s2', size: 6, line: { color: '#111111', width: 2 } });
  });
});

describe('buildLayout and plotlyConfig', () => {
  test('the axes take the theme colours; a camera the viewer chose wins over the starting eye', () => {
    const layout = buildLayout({ ...labels, zScale: 'log', eye: { x: 1, y: 2, z: 3 } }, colours, null) as { scene: Record<string, unknown> };
    expect(layout).toMatchObject({
      autosize: true,
      margin: { l: 0, r: 0, t: 0, b: 0 },
      paper_bgcolor: 'rgba(0,0,0,0)',
      font: { color: '#111111', family: 'system-ui, sans-serif', size: 13 },
      showlegend: false,
      uirevision: 'keep-camera',
    });
    expect(layout.scene).toEqual({
      xaxis: { title: { text: 'w' }, color: '#111111', gridcolor: '#222222', zerolinecolor: '#222222', showbackground: false },
      yaxis: { title: { text: 'b' }, color: '#111111', gridcolor: '#222222', zerolinecolor: '#222222', showbackground: false },
      zaxis: { title: { text: 'loss' }, color: '#111111', gridcolor: '#222222', zerolinecolor: '#222222', showbackground: false, type: 'log' },
      aspectmode: 'cube',
      camera: { eye: { x: 1, y: 2, z: 3 } },
    });
    const saved = { eye: { x: 9, y: 9, z: 9 } };
    const turned = buildLayout({ ...labels, zScale: 'linear', eye: { x: 1, y: 2, z: 3 } }, colours, saved) as { scene: Record<string, unknown> };
    expect(turned.scene.camera).toBe(saved);
    const plain = buildLayout({ ...labels, zScale: 'linear' }, colours, null) as { scene: Record<string, unknown> };
    expect('camera' in plain.scene).toBe(false);
  });

  test('the config sends nothing anywhere and has no picture-download button', () => {
    expect(plotlyConfig()).toEqual({ displaylogo: false, showSendToCloud: false, responsive: true, modeBarButtonsToRemove: ['toImage'] });
  });
});
