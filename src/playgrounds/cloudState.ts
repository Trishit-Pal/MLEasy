// State and drawing data for the PCA lesson, part 2: three inputs that lie close to a flat sheet. They are squeezed into two
// numbers and built up again.

import { clamp, linspace, type Domain } from '../components/plot/geometry';
import type { PlotBar } from '../components/plot/Plot2D';
import cloud3d from '../data/datasets/cloud3d.json';
import type { Point } from '../ml/linearRegression';
import { pca, project, reconstruct } from '../ml/pca';

export const KEPT_RANGE: Domain = [1, 3];
const CLOUD_ROWS = cloud3d.map((p) => [p.x, p.y, p.z]);
const CLOUD_MODEL = pca(CLOUD_ROWS);
const SHEET_GRID = 21;
const SHEET_DOMAIN: Domain = [0, 10];

export type State = { kept: number };
export type Action = { type: 'reset' } | { type: 'setKept'; kept: number };
export const INITIAL: State = { kept: 2 };

export function reduce(state: State, action: Action): State {
  if (action.type === 'reset') return INITIAL;
  return Number.isFinite(action.kept) ? { kept: Math.round(clamp(action.kept, KEPT_RANGE)) } : state;
}

type Point3 = { x: number; y: number; z: number };

export type View = {
  original: Point3[];
  /** the points built up again from the kept directions only */
  rebuilt: Point3[];
  /** the flat surface through the mean that holds the first two directions: z[row][column] over y[row], x[column] */
  sheet: { x: number[]; y: number[]; z: number[][] };
  /** every row as two numbers: its place along the first and along the second direction */
  flat: Point[];
  /** the share of the spread along each of the three directions */
  shares: number[];
  bars: PlotBar[];
  keptShare: number;
  /** the mean squared distance between a point and its rebuilt copy */
  error: number;
};

export function view(state: State): View {
  const model = CLOUD_MODEL;
  const projected = project(CLOUD_ROWS, model);
  const rebuilt = reconstruct(projected.map((row) => row.slice(0, state.kept)), model);
  const [nx, ny, nz] = model.components[2];
  const along = linspace(...SHEET_DOMAIN, SHEET_GRID);
  const safe = Math.abs(nz) > 1e-9 ? nz : 1e-9;
  const error = CLOUD_ROWS.reduce((sum, row, i) => sum + row.reduce((inner, value, j) => inner + (value - rebuilt[i][j]) ** 2, 0), 0) / CLOUD_ROWS.length;

  return {
    original: cloud3d,
    rebuilt: rebuilt.map(([x, y, z]) => ({ x, y, z })),
    sheet: { x: along, y: along, z: along.map((y) => along.map((x) => model.mean[2] - (nx * (x - model.mean[0]) + ny * (y - model.mean[1])) / safe)) },
    flat: projected.map(([first, second]) => ({ x: first, y: second })),
    shares: model.ratios,
    bars: model.ratios.map((share, i) => ({ x: i + 1, width: 0.6, height: share, series: i, faint: i >= state.kept })),
    keptShare: model.ratios.slice(0, state.kept).reduce((sum, share) => sum + share, 0),
    error,
  };
}
