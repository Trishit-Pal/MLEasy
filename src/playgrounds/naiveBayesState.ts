// State and drawing data for the naive Bayes lesson: what the model learns for each group,
// the calculation for one new point spelled out, the regions, and the "hills" of the groups in 3D.

import { clamp, type Domain } from '../components/plot/geometry';
import type { PlaygroundMessage } from '../components/plot/PlaygroundFrame';
import type { PlotHeatmap, PlotPoint } from '../components/plot/Plot2D';
import { regionGrid } from '../ml/classData';
import type { Point } from '../ml/linearRegression';
import { fitGaussianNB, type GaussianNB } from '../ml/naiveBayes';
import { normalPdf } from '../ml/probability';
import { INITIAL_DATA, domainsOf, pointsOf, reduceData, type DataAction, type DataState } from './classDataState';

const CLASS_SHAPES = ['circle', 'square', 'triangle', 'diamond'] as const;
export const POINT_CAP = 200;
const SURFACE_GRID = 31;
const BELL_POINTS = 121;

export type State = {
  data: DataState;
  /** a new point that the model is asked about */
  probe: Point;
};

export type Action = { type: 'reset' } | { type: 'data'; action: DataAction } | { type: 'moveProbe'; p: Point };

const centreOf = (data: DataState): Point => {
  const { xDomain, yDomain } = domainsOf(data);
  return { x: (xDomain[0] + xDomain[1]) / 2, y: (yDomain[0] + yDomain[1]) / 2 };
};

export const INITIAL: State = { data: INITIAL_DATA, probe: centreOf(INITIAL_DATA) };

export function reduce(state: State, action: Action): State {
  switch (action.type) {
    case 'reset':
      return INITIAL;
    case 'data': {
      const data = reduceData(state.data, action.action, POINT_CAP);
      const isNewData = action.action.type === 'setDataset' || action.action.type === 'setCsv' || action.action.type === 'clearCsv';
      return { ...state, data, probe: isNewData ? centreOf(data) : state.probe };
    }
    case 'moveProbe': {
      const { xDomain, yDomain } = domainsOf(state.data);
      return { ...state, probe: { x: clamp(action.p.x, xDomain), y: clamp(action.p.y, yDomain) } };
    }
  }
}

const along = ([low, high]: Domain, count: number) => Array.from({ length: count }, (_, i) => low + ((high - low) * i) / (count - 1));

export type Model = {
  nb: GaussianNB | null;
  /** the group with the highest chance for every small cell of the graph */
  regions: PlotHeatmap | null;
  /** for 3D: at each place the height of the highest "hill" (share of the group × its two bell curves); data points lie on the floor */
  surface: { x: number[]; y: number[]; z: number[][]; points: { x: number; y: number; z: number }[] };
};

/** Everything that depends on the data only, not on the place of the new point. */
export function computeModel(state: State): Model {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const nb = fitGaussianNB(data);
  const x = along(xDomain, SURFACE_GRID);
  const y = along(yDomain, SURFACE_GRID);
  const height = (p: Point) => (nb ? Math.max(...nb.parts(p).map((part) => part.prior * part.fitX * part.fitY)) : 0);

  return {
    nb,
    regions: nb ? { kind: 'classes', values: regionGrid((p) => nb.predict(p), xDomain, yDomain) } : null,
    surface: { x, y, z: y.map((yy) => x.map((xx) => height({ x: xx, y: yy }))), points: data.map((p) => ({ x: p.x, y: p.y, z: 0 })) },
  };
}

export type GroupFacts = { prior: number; mean: Point; spread: Point };
export type CalculationRow = { prior: number; fitX: number; fitY: number; product: number; chance: number };

export type View = {
  /** the data points, and last the new point */
  points: PlotPoint[];
  dataCount: number;
  xDomain: Domain;
  yDomain: Domain;
  regions: PlotHeatmap | null;
  surface: Model['surface'];
  /** what the model learned for each group (a group without points is left out of the page by its share of 0) */
  groups: GroupFacts[];
  /** one bell curve per group for the first input and for the second, and the height of the tallest of them */
  bells: { first: Point[][]; second: Point[][]; top: number } | null;
  /** the calculation for the new point, one row per group */
  rows: CalculationRow[] | null;
  probeLabel: number | null;
  /** the share of the data points that the model puts in their own group */
  accuracy: number | null;
  message: PlaygroundMessage | null;
};

export function view(state: State, model: Model = computeModel(state)): View {
  const data = pointsOf(state.data);
  const { xDomain, yDomain } = domainsOf(state.data);
  const points: PlotPoint[] = [
    ...data.map((p) => ({ x: p.x, y: p.y, series: p.label, shape: CLASS_SHAPES[p.label] })),
    { ...state.probe, series: 5, shape: 'cross' as const },
  ];
  const common = { points, dataCount: data.length, xDomain, yDomain, regions: model.regions, surface: model.surface };
  const { nb } = model;

  if (!nb) {
    return { ...common, groups: [], bells: null, rows: null, probeLabel: null, accuracy: null, message: { tone: 'info', text: 'The model needs examples of at least two groups.' } };
  }

  const groups: GroupFacts[] = nb.priors.map((prior, k) => ({
    prior,
    mean: nb.means[k],
    spread: { x: Math.sqrt(nb.variances[k].x), y: Math.sqrt(nb.variances[k].y) },
  }));
  const bellFor = (domain: Domain, pick: (p: Point) => number) =>
    groups.map((group) => along(domain, BELL_POINTS).map((value) => ({ x: value, y: group.prior === 0 ? 0 : normalPdf(value, pick(group.mean), pick(group.spread)) })));
  const first = bellFor(xDomain, (p) => p.x);
  const second = bellFor(yDomain, (p) => p.y);

  const chances = nb.chances(state.probe);
  const rows: CalculationRow[] = nb.parts(state.probe).map((part, k) => ({ ...part, product: part.prior * part.fitX * part.fitY, chance: chances[k] }));

  return {
    ...common,
    groups,
    bells: { first, second, top: Math.max(...first.flat().map((p) => p.y), ...second.flat().map((p) => p.y)) },
    rows,
    probeLabel: nb.predict(state.probe),
    accuracy: data.filter((p) => nb.predict(p) === p.label).length / data.length,
    message: null,
  };
}
