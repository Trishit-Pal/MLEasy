// Loss "landscapes" with two parameters, used by the optimizer lessons.
// Each has a formula for its height f and for its gradient (the uphill direction).

import type { Domain } from '../components/plot/geometry';

export type Vec2 = { x: number; y: number };
export type SurfaceId = 'bowl' | 'valley' | 'ravine' | 'bumpy';

export type Surface = {
  id: SurfaceId;
  label: string;
  /** one short sentence a beginner can read under the picker */
  about: string;
  f(p: Vec2): number;
  grad(p: Vec2): Vec2;
  start: Vec2;
  xDomain: Domain;
  yDomain: Domain;
  /** 'log' colours show detail near the bottom when heights span a huge range */
  scale: 'linear' | 'log';
};

export const SURFACES: Record<SurfaceId, Surface> = {
  bowl: {
    id: 'bowl',
    label: 'Round bowl',
    about: 'The same steepness in every direction. The easiest shape to walk down.',
    f: ({ x, y }) => x * x + y * y,
    grad: ({ x, y }) => ({ x: 2 * x, y: 2 * y }),
    start: { x: -4, y: 3 },
    xDomain: [-8, 8], // wider than tall, like the graph itself, so the round bowl is drawn round
    yDomain: [-5, 5],
    scale: 'linear',
  },
  valley: {
    id: 'valley',
    label: 'Long narrow valley',
    about: 'Very steep from side to side, almost flat along the valley. Plain gradient descent zig-zags here.',
    f: ({ x, y }) => 0.5 * x * x + 10 * y * y,
    grad: ({ x, y }) => ({ x, y: 20 * y }),
    start: { x: -4.5, y: 1.5 },
    xDomain: [-5, 5],
    yDomain: [-2.5, 2.5],
    scale: 'linear',
  },
  ravine: {
    id: 'ravine',
    label: 'Curved ravine',
    about: 'A thin, bent valley. The bottom is at (1, 1). Easy to reach the valley, hard to follow it.',
    f: ({ x, y }) => (1 - x) ** 2 + 10 * (y - x * x) ** 2,
    grad: ({ x, y }) => ({ x: -2 * (1 - x) - 40 * x * (y - x * x), y: 20 * (y - x * x) }),
    start: { x: -1.5, y: 2 },
    xDomain: [-2, 2],
    yDomain: [-1, 3],
    scale: 'log',
  },
  bumpy: {
    id: 'bumpy',
    label: 'Bumpy ground',
    about: 'A bowl with many small dips. A walker can get stuck in a dip that is not the lowest one.',
    f: ({ x, y }) => x * x + y * y + 3 * Math.sin(2 * x) * Math.sin(2 * y) + 3,
    grad: ({ x, y }) => ({
      x: 2 * x + 6 * Math.cos(2 * x) * Math.sin(2 * y),
      y: 2 * y + 6 * Math.sin(2 * x) * Math.cos(2 * y),
    }),
    start: { x: -3.5, y: 3 },
    xDomain: [-6.4, 6.4],
    yDomain: [-4, 4],
    scale: 'linear',
  },
};

/** Heights of the surface on a grid: values[row][column], row 0 at the bottom of the graph. */
export function heightGrid(surface: Surface, columns: number, rows: number): number[][] {
  const [x0, x1] = surface.xDomain;
  const [y0, y1] = surface.yDomain;
  return Array.from({ length: rows }, (_, row) =>
    Array.from({ length: columns }, (_, column) =>
      surface.f({ x: x0 + ((x1 - x0) * column) / (columns - 1), y: y0 + ((y1 - y0) * row) / (rows - 1) }),
    ),
  );
}
