// State and drawing data for the lesson on networks of several layers, part 2: the activation functions and their slopes in
// one graph.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlotPath, PlotPoint } from '../components/plot/Plot2D';
import type { Point } from '../ml/linearRegression';
import { activate, slopeOf, type Activation } from '../ml/mlp';
import { CLASS_SHAPES } from './classDataState';

export const ACTIVATION_DOMAIN: Domain = [-6, 6];
export const ACTIVATION_NAMES: { id: Activation; name: string }[] = [
  { id: 'step', name: 'Step' },
  { id: 'sigmoid', name: 'Sigmoid' },
  { id: 'tanh', name: 'Tanh' },
  { id: 'relu', name: 'ReLU' },
];
const CURVE_POINTS = 241;

export type View = {
  z: number;
  /** each function over the whole graph, and its slope */
  curves: PlotPath[];
  slopes: PlotPath[];
  /** the value of each function at the chosen input, as a point on its curve */
  marks: PlotPoint[];
  slopeMarks: PlotPoint[];
  rows: { id: Activation; name: string; value: number; slope: number }[];
};

const curveOf = (calculate: (z: number) => number): Point[] =>
  Array.from({ length: CURVE_POINTS }, (_, i) => {
    const z = ACTIVATION_DOMAIN[0] + ((ACTIVATION_DOMAIN[1] - ACTIVATION_DOMAIN[0]) * i) / (CURVE_POINTS - 1);
    return { x: z, y: calculate(z) };
  });

// the curves never change, so they are made once
const CURVES: PlotPath[] = ACTIVATION_NAMES.map(({ id, name }, series) => ({ id, points: curveOf((z) => activate(id, z)), series, label: name }));
const SLOPES: PlotPath[] = ACTIVATION_NAMES.map(({ id, name }, series) => ({ id, points: curveOf((z) => slopeOf(id, z)), series, label: `Slope of ${name}` }));

export function view(input: number): View {
  const z = Number.isFinite(input) ? clamp(input, ACTIVATION_DOMAIN) : 0;
  const rows = ACTIVATION_NAMES.map(({ id, name }) => ({ id, name, value: activate(id, z), slope: slopeOf(id, z) }));
  return {
    z,
    curves: CURVES,
    slopes: SLOPES,
    marks: rows.map((row, series) => ({ x: z, y: row.value, series, shape: CLASS_SHAPES[series] })),
    slopeMarks: rows.map((row, series) => ({ x: z, y: row.slope, series, shape: CLASS_SHAPES[series] })),
    rows,
  };
}
